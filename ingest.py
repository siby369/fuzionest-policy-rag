from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "data" / "leave_policy.pdf"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "leave_policy"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 550
CHUNK_OVERLAP = 100

_EMBED_MODEL: SentenceTransformer | None = None
_CHROMA_CLIENT: chromadb.PersistentClient | None = None

_NUMBERED_HEADING_RE = re.compile(r"^\s*([1-9])\.\s+([A-Za-z].+)$")
_TOP_HEADING_RE = re.compile(
    r"^\s*(General Overview[^:]*|Eligibility|How it works|Types of leaves)\s*[:\-\u2013]*\s*$",
    re.IGNORECASE,
)


def _clean_line(line: str) -> str:
    line = line.replace("\uf0b7", "- ").replace("\u2022", "- ")
    line = re.sub(r"\s+", " ", line).strip()
    return line


def _normalize_heading(raw_line: str) -> str:
    cleaned = raw_line.rstrip(":-\u2013 ").strip()
    cleaned = re.sub(r"\s*:\s*", " ", cleaned)
    cleaned = re.sub(r"\(\s*", "(", cleaned)
    cleaned = re.sub(r"\s*\)", ")", cleaned)
    cleaned = re.sub(r"\s+-\s*", "-", cleaned)
    return re.sub(r"\s+", " ", cleaned)


def extract_sections_by_page(pdf_path: Path = PDF_PATH) -> list[dict[str, Any]]:
    """Extract cleaned text blocks tagged with page number and section heading."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Policy PDF not found at: {pdf_path.name}")

    reader = PdfReader(str(pdf_path))
    segments: list[dict[str, Any]] = []
    current_section = "General Overview"

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        buffer: list[str] = []

        for raw_line in raw_text.splitlines():
            line = _clean_line(raw_line)
            if not line or line.lower() == "leave policy":
                continue

            is_top = _TOP_HEADING_RE.match(line)
            is_num = _NUMBERED_HEADING_RE.match(line)
            if is_top or is_num:
                # Flush previous segment only if it contains body text beyond a bare heading.
                if len(buffer) > 1 or (len(buffer) == 1 and buffer[0] != current_section):
                    segments.append(
                        {
                            "page": page_num,
                            "section": current_section,
                            "text": "\n".join(buffer).strip(),
                        }
                    )
                buffer = []
                current_section = _normalize_heading(line)
                if line.lower().startswith("types of leaves"):
                    continue
                buffer.append(current_section)
            else:
                buffer.append(line)

        if len(buffer) > 1 or (len(buffer) == 1 and buffer[0] != current_section):
            segments.append(
                {
                    "page": page_num,
                    "section": current_section,
                    "text": "\n".join(buffer).strip(),
                }
            )

    return segments


def _split_text_with_overlap(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks preferring line or sentence boundaries."""
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on a newline or sentence end inside the second half of the window.
            min_split = start + chunk_size // 2
            newline_pos = text.rfind("\n", min_split, end)
            period_pos = text.rfind(". ", min_split, end)
            if newline_pos != -1:
                end = newline_pos + 1
            elif period_pos != -1:
                end = period_pos + 1
            else:
                space_pos = text.rfind(" ", min_split, end)
                if space_pos != -1:
                    end = space_pos + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - overlap, start + 1)
        start = next_start

    return chunks


def build_chunks(pdf_path: Path = PDF_PATH) -> list[dict[str, Any]]:
    """Build final chunk dicts with deterministic IDs and page/section metadata."""
    segments = extract_sections_by_page(pdf_path)
    chunks: list[dict[str, Any]] = []
    per_page_count: dict[int, int] = {}

    for seg in segments:
        pieces = _split_text_with_overlap(seg["text"])
        for piece in pieces:
            page = seg["page"]
            per_page_count[page] = per_page_count.get(page, 0) + 1
            idx = per_page_count[page]
            chunks.append(
                {
                    "id": f"chunk_p{page}_{idx:02d}",
                    "page": page,
                    "section": seg["section"],
                    "chunk_index": len(chunks),
                    "text": piece,
                }
            )

    return chunks


def _get_embed_model() -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBED_MODEL


def _get_chroma_client(chroma_dir: Path = CHROMA_DIR) -> chromadb.PersistentClient:
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is None or Path(_CHROMA_CLIENT._identifier) != chroma_dir:  # type: ignore[attr-defined]
        chroma_dir.mkdir(parents=True, exist_ok=True)
        _CHROMA_CLIENT = chromadb.PersistentClient(path=str(chroma_dir))
    return _CHROMA_CLIENT


def ingest_document(
    pdf_path: Path = PDF_PATH,
    chroma_dir: Path = CHROMA_DIR,
    verbose: bool = True,
) -> int:
    """Chunk the policy PDF, embed with all-MiniLM-L6-v2, and persist in ChromaDB."""
    chunks = build_chunks(pdf_path)
    if not chunks:
        raise ValueError(f"No readable text extracted from {pdf_path.name}")

    model = _get_embed_model()
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True).tolist()

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    existing = [col.name for col in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "page": int(c["page"]),
                "section": str(c["section"]),
                "chunk_index": int(c["chunk_index"]),
            }
            for c in chunks
        ],
    )

    if verbose:
        print(f"Ingested {len(chunks)} chunks from {pdf_path.name} into {chroma_dir.name}/")
        print("-" * 78)
        print(f"{'Chunk ID':<15} {'Page':<6} {'Chars':<7} {'Section'}")
        print("-" * 78)
        for c in chunks:
            print(f"{c['id']:<15} {c['page']:<6} {len(c['text']):<7} {c['section']}")
        print("-" * 78)

    return len(chunks)


def ensure_ingested(pdf_path: Path = PDF_PATH, chroma_dir: Path = CHROMA_DIR) -> None:
    """Ingest automatically if the ChromaDB collection does not exist or is empty."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    existing = [col.name for col in client.list_collections()]
    if COLLECTION_NAME not in existing:
        ingest_document(pdf_path=pdf_path, chroma_dir=chroma_dir, verbose=True)
        return
    collection = client.get_collection(COLLECTION_NAME)
    if collection.count() == 0:
        ingest_document(pdf_path=pdf_path, chroma_dir=chroma_dir, verbose=True)


def retrieve_top_k(
    question: str,
    k: int = 3,
    chroma_dir: Path = CHROMA_DIR,
) -> list[dict[str, Any]]:
    """Embed a user question and return the top-k chunks with metadata and distance."""
    ensure_ingested(chroma_dir=chroma_dir)
    model = _get_embed_model()
    query_vec = model.encode([question], normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(COLLECTION_NAME)
    res = collection.query(
        query_embeddings=query_vec,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    results: list[dict[str, Any]] = []
    for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
        results.append(
            {
                "id": chunk_id,
                "page": int(meta["page"]),
                "section": str(meta["section"]),
                "text": text,
                "distance": float(dist),
            }
        )
    return results


if __name__ == "__main__":
    ingest_document()
