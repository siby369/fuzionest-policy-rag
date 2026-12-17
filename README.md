# Policy Assistant: Two-Agent RAG System

A small, explainable Retrieval-Augmented Generation (RAG) system built for Fuzionest Internship Task 2. It ingests a 4-page public HR Leave Policy PDF into ChromaDB using `all-MiniLM-L6-v2` embeddings and answers questions through a two-agent loop where an **Answerer** drafts from the top 3 retrieved chunks and a **Checker** verifies every claim against those same 3 chunks.

**Author:** Siby R (B.E. CSE Final Year, KIT Coimbatore)  
**Policy Document Used:** [Himcast Pvt. Ltd. Leave Policy (4 pages)](https://himcast.in/wp-content/uploads/2023/05/Leave-Policy.pdf) saved at `data/leave_policy.pdf`.

---

## Quick Setup & Run

```bash
git clone https://github.com/siby369/fuzionest-policy-rag.git
cd fuzionest-policy-rag
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, then uncomment `LLM_PROVIDER` and its matching API key (or `OLLAMA_MODEL`) together for the free LLM you want to use:

```bash
cp .env.example .env      # Linux / macOS
copy .env.example .env    # Windows CMD / PowerShell
```

Run ingestion (chunks the PDF, computes `all-MiniLM-L6-v2` embeddings, and stores them in `chroma_db/`):

```bash
python ingest.py
```

Run the 3 demo questions (2 answerable + 1 unanswerable) and print the full agent conversation:

```bash
python main.py --demo
```

Optional: pass `--max-distance 0.65` (or set `MAX_COSINE_DISTANCE=0.65` in `.env`) to block weak off-topic matches before calling the LLM:

```bash
python main.py --demo --max-distance 0.65
```

Ask your own questions interactively or via flag:

```bash
python main.py
python main.py --question "How many days notice is required for Earned Leave?"
```

Run automated ingestion, retrieval, distance-guard, and loop verification tests:

```bash
python test_pipeline.py
```

---

## Project Files

- `data/leave_policy.pdf`: 4-page public HR leave policy document.
- `ingest.py`: Extracts page text, tracks section headings across page breaks, splits into overlapping chunks (~550 chars, 100-char overlap), embeds with `all-MiniLM-L6-v2`, and writes vectors + metadata (`page`, `section`, `chunk_index`) to ChromaDB.
- `agents.py`: Implements `answerer_agent`, `checker_agent`, optional cosine distance filtering, and the max-2-revision loop (`ask_policy_assistant`). Supports Gemini, Groq, or Ollama without wrapper frameworks.
- `main.py`: CLI runner with `--demo`, `--question`, `--max-distance`, and interactive prompt modes.
- `test_pipeline.py`: Verifies PDF chunking, vector retrieval, revision loop, 2-round cap, out-of-scope refusal, and optional distance threshold filtering.

---

## How Each Part Works (In My Own Words)

### 1. Chunking
A 4-page PDF has rules about Casual Leave, Sick Leave, Earned Leave, and Maternity Leave mixed together. If you send the whole document into the prompt every time, costs go up and the model can mix up rules between sections. If you split purely every 500 characters without checking headings, a bullet on Page 3 loses its heading from Page 2, or a formula like `Monthly Gross / 26 * Encashable Leave` gets cut in half. In `ingest.py`, I keep track of the active section heading across page breaks and split near line or sentence endings with a 100-character overlap so every chunk keeps its topic and complete rule.

### 2. Embeddings (`all-MiniLM-L6-v2`)
Keyword search misses synonyms. Someone might ask *"Can I transfer unused holidays to next year?"* when the PDF says *"carry forward any accrued but unused Earned leave"*. `all-MiniLM-L6-v2` turns each text chunk into a 384-number vector based on meaning rather than exact word spelling. Two texts about the same leave rule end up pointing in nearly the same direction in vector space, even if the user phrases the question differently.

### 3. Vector Database (ChromaDB)
Once chunks become 384-dimensional vectors, you need a place to store those vectors alongside the original text and metadata (`page`, `section`), and search them quickly. ChromaDB saves the vectors locally on disk (`chroma_db/`) and measures cosine distance between the user's question vector and every stored chunk vector. Without a vector database, you would have to re-read and re-embed the PDF from scratch on every single question.

### 4. Retrieval (Top 3 Chunks)
When a question comes in, `retrieve_top_k` embeds just that question with the exact same `all-MiniLM-L6-v2` model and asks ChromaDB for the 3 closest chunks (`n_results=3`). Passing only the top 3 chunks keeps the LLM prompt small, fast, and focused on the exact paragraphs needed to answer, along with their page and section tags for citations.

ChromaDB always returns the 3 nearest chunks even when a question is completely off-topic. On this 4-page PDF, valid leave questions match at cosine distances of about `0.2 to 0.4`, whereas off-topic questions like group health insurance score around `0.74`. By default, off-topic questions rely on the Answerer and Checker seeing that none of the 3 chunks answer the question and refusing cleanly. You can also enable `--max-distance 0.65` (or `MAX_COSINE_DISTANCE=0.65`) as a second guard to reject weak matches before calling the LLM.

### 5. Two-Agent Check (Answerer + Checker)
Even when given only 3 chunks, a single LLM call can slip in outside HR assumptions, like saying "maternity leave is 12 weeks" when the policy says 26 weeks (12 weeks only if she already has two or more children), or invent an answer when the PDF stays silent. Separating generation and verification fixes that:
- **Agent 1 (Answerer)** writes an answer strictly from the 3 chunks with `[Page X, Section: Y]` citations, or states that the document does not cover the topic.
- **Agent 2 (Checker)** audits every number, claim, and page citation against those same 3 chunks. If anything is unsupported or misquoted, it replies `VERDICT: REVISE` with specific fixes.
- The Answerer revises up to **2 rounds max** so the conversation cannot loop forever, and then the system prints the full transcript and final cited answer.

---

## Known Limitations

1. **Top-3 chunk limit on broad questions:** Asking "List every single leave type in the policy" may miss a section if those sections span more than 3 chunks. Increasing `k` or adding a section filter would solve that.
2. **Shared retrieval window:** Because the Checker inspects the same 3 chunks as the Answerer, it catches hallucinations and bad citations well, though it cannot recover a fact if retrieval missed the right chunk in the first place.
3. **Plain text PDF parsing:** `pypdf` works cleanly on text-based PDFs like this one, whereas scanned image PDFs or multi-column tables would need OCR or table-aware parsing.
