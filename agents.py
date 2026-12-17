from __future__ import annotations

import os
import re
from typing import Any, Callable

import requests
from dotenv import load_dotenv

from ingest import retrieve_top_k

LLMCallable = Callable[[str, str], str]
DEFAULT_WEAK_DISTANCE_HINT = 0.65

ANSWERER_SYSTEM_PROMPT = """You are Agent 1 (the Answerer) in a strict HR Policy Assistant.
Rules you must follow:
1. Answer ONLY using facts explicitly written in the 3 retrieved policy chunks below. Do not use outside HR knowledge or assume numbers.
2. Put a citation right after each factual statement in the exact format [Page X, Section: Y] copying the Section name verbatim from the chunk header (use separate brackets if citing two chunks; never combine two citations inside one bracket).
3. If the 3 chunks do not contain the answer to the user's question (or part of it), say clearly:
   "The provided leave policy document does not contain information about <topic>."
   Do not invent or guess an answer.
4. If Agent 2 (the Checker) sent revision feedback, fix every point in that feedback using only the same 3 chunks."""

CHECKER_SYSTEM_PROMPT = """You are Agent 2 (the Checker) verifying Agent 1's draft answer against the exact same 3 retrieved chunks.
Rules you must follow:
1. Check every single statement, number, condition, and [Page X, Section: Y] citation in Agent 1's answer against the 3 chunks.
2. If any claim, number, or citation is missing from or contradicts the 3 chunks, return VERDICT: REVISE and list exactly what must be removed or fixed.
3. If the 3 chunks genuinely do not answer the question and Agent 1 clearly states that the document does not contain the answer (without making up facts), return VERDICT: PASS.
4. Conversely, if the chunks DO contain the answer and Agent 1 falsely claims it is missing, return VERDICT: REVISE and point out which chunk contains it.
5. Output ONLY in this exact two-line format:
VERDICT: PASS (or VERDICT: REVISE)
FEEDBACK: <concise reason or specific bullet fixes>"""


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Call the configured free LLM backend (Gemini free tier, Groq, or local Ollama)."""
    load_dotenv()

    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if not gemini_key or gemini_key == "your_gemini_api_key_here":
        gemini_key = ""
    if not groq_key or groq_key == "your_groq_api_key_here":
        groq_key = ""

    if not provider:
        if gemini_key:
            provider = "gemini"
        elif groq_key:
            provider = "groq"
        elif os.getenv("OLLAMA_MODEL", "").strip():
            provider = "ollama"

    if provider == "gemini":
        if not gemini_key:
            raise RuntimeError("GEMINI_API_KEY is missing in .env.")
        from google import genai
        from google.genai import types

        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        client = genai.Client(api_key=gemini_key)
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
            ),
        )
        text = (response.text or "").strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return text

    if provider == "groq":
        if not groq_key:
            raise RuntimeError("GROQ_API_KEY is missing in .env.")
        from groq import Groq

        model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
        client = Groq(api_key=groq_key)
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("Groq returned an empty response.")
        return text

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        model_name = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
        resp = requests.post(
            f"{base_url}/api/chat",
            json={
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=90,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data.get("message", {}).get("content", "").strip()
        if not text:
            raise RuntimeError("Ollama returned an empty response.")
        return text

    raise RuntimeError(
        "No free LLM configured. Copy .env.example to .env and set GEMINI_API_KEY, "
        "GROQ_API_KEY, or LLM_PROVIDER=ollama."
    )


def format_chunks_for_prompt(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with page and section tags for both agents."""
    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Chunk {idx} | Page {chunk['page']} | Section: {chunk['section']}]\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(blocks)


def answerer_agent(
    question: str,
    chunks: list[dict[str, Any]],
    previous_answer: str | None = None,
    checker_feedback: str | None = None,
    llm_fn: LLMCallable = call_llm,
) -> str:
    """Agent 1: Drafts or revises an answer using only the 3 retrieved chunks."""
    context = format_chunks_for_prompt(chunks)
    if previous_answer and checker_feedback:
        user_prompt = (
            f"Question: {question}\n\n"
            f"Retrieved Chunks:\n{context}\n\n"
            f"Your Previous Draft:\n{previous_answer}\n\n"
            f"Checker Feedback (fix every point using only the chunks above):\n{checker_feedback}\n\n"
            f"Write the revised answer with [Page X, Section: Y] citations:"
        )
    else:
        user_prompt = (
            f"Question: {question}\n\n"
            f"Retrieved Chunks:\n{context}\n\n"
            f"Write a clear, concise answer with [Page X, Section: Y] citations:"
        )
    return llm_fn(ANSWERER_SYSTEM_PROMPT, user_prompt).strip()


def parse_checker_response(raw_response: str) -> tuple[bool, str]:
    """Parse Checker output into (approved_bool, feedback_text)."""
    lines = [line.strip() for line in raw_response.strip().splitlines() if line.strip()]
    approved = False
    feedback_lines: list[str] = []

    for line in lines:
        clean = line.replace("*", "").strip()
        upper = clean.upper()
        if upper.startswith("VERDICT:"):
            verdict_val = upper.split(":", 1)[1].strip()
            approved = verdict_val.startswith("PASS") or verdict_val.startswith("APPROVED")
        elif upper.startswith("FEEDBACK:"):
            rest = clean.split(":", 1)[1].strip()
            if rest:
                feedback_lines.append(rest)
        else:
            feedback_lines.append(line)

    feedback = "\n".join(feedback_lines).strip() or raw_response.strip()
    return approved, feedback


def checker_agent(
    question: str,
    chunks: list[dict[str, Any]],
    candidate_answer: str,
    llm_fn: LLMCallable = call_llm,
) -> tuple[bool, str, str]:
    """Agent 2: Verifies every statement and citation against the same 3 chunks."""
    context = format_chunks_for_prompt(chunks)
    user_prompt = (
        f"Question: {question}\n\n"
        f"Retrieved Chunks:\n{context}\n\n"
        f"Agent 1 Answer to Verify:\n{candidate_answer}\n\n"
        f"Verify every statement and citation strictly against the chunks above."
    )
    raw = llm_fn(CHECKER_SYSTEM_PROMPT, user_prompt).strip()
    approved, feedback = parse_checker_response(raw)
    return approved, feedback, raw


def _extract_cited_sources(final_answer: str, chunks: list[dict[str, Any]]) -> list[str]:
    """Match page/section citations appearing in the final answer against retrieved chunks."""
    lowered = final_answer.lower()
    if "does not contain" in lowered and not re.search(r"[\[【]page\s+\d+", lowered):
        return []

    cited: list[str] = []
    seen: set[tuple[int, str]] = set()

    for m in re.finditer(
        r"[\[【]Page\s+(\d+),\s*Section:\s*([^\]】]+)[\]】]",
        final_answer,
        re.IGNORECASE,
    ):
        page_num, sec = int(m.group(1)), m.group(2).strip().lower()
        for ch in chunks:
            if ch["page"] == page_num and ch["section"].lower() == sec:
                key = (ch["page"], ch["section"])
                if key not in seen:
                    seen.add(key)
                    cited.append(f"Page {ch['page']} | {ch['section']}")

    if not cited and "does not contain" not in lowered:
        for ch in chunks:
            key = (ch["page"], ch["section"])
            if key not in seen:
                seen.add(key)
                cited.append(f"Page {ch['page']} | {ch['section']}")

    return cited


def ask_policy_assistant(
    question: str,
    max_revisions: int = 2,
    max_distance: float | None = None,
    chunks: list[dict[str, Any]] | None = None,
    llm_fn: LLMCallable = call_llm,
) -> dict[str, Any]:
    """Run retrieval + optional distance guard + Answerer/Checker loop (max 2 revisions)."""
    load_dotenv()
    if max_distance is None:
        env_thresh = os.getenv("MAX_COSINE_DISTANCE", "").strip()
        if env_thresh:
            max_distance = float(env_thresh)

    retrieved = chunks if chunks is not None else retrieve_top_k(question, k=3)
    best_distance = min((c["distance"] for c in retrieved), default=1.0)

    if max_distance is not None and best_distance > max_distance:
        guard_msg = (
            f"Closest chunk cosine distance is {best_distance:.4f}, which exceeds "
            f"threshold {max_distance:.2f}. Skipping LLM call to prevent off-topic guessing."
        )
        return {
            "question": question,
            "chunks": retrieved,
            "conversation": [{"speaker": "Retrieval Distance Guard", "message": guard_msg}],
            "final_answer": (
                "The provided leave policy document does not contain information "
                "relevant to this question (filtered by retrieval distance threshold)."
            ),
            "approved": True,
            "distance_filtered": True,
            "best_distance": best_distance,
            "revision_rounds_used": 0,
            "sources": [],
        }

    conversation: list[dict[str, str]] = []

    answer = answerer_agent(question, retrieved, llm_fn=llm_fn)
    conversation.append({"speaker": "Agent 1 (Answerer - Draft 1)", "message": answer})

    approved, feedback, raw_check = checker_agent(question, retrieved, answer, llm_fn=llm_fn)
    conversation.append({"speaker": "Agent 2 (Checker - Check 1)", "message": raw_check})

    revision_round = 0
    while not approved and revision_round < max_revisions:
        revision_round += 1
        answer = answerer_agent(
            question,
            retrieved,
            previous_answer=answer,
            checker_feedback=feedback,
            llm_fn=llm_fn,
        )
        conversation.append(
            {
                "speaker": f"Agent 1 (Answerer - Revision {revision_round})",
                "message": answer,
            }
        )

        approved, feedback, raw_check = checker_agent(question, retrieved, answer, llm_fn=llm_fn)
        conversation.append(
            {
                "speaker": f"Agent 2 (Checker - Check {revision_round + 1})",
                "message": raw_check,
            }
        )

    sources = _extract_cited_sources(answer, retrieved)

    return {
        "question": question,
        "chunks": retrieved,
        "conversation": conversation,
        "final_answer": answer,
        "approved": approved,
        "distance_filtered": False,
        "best_distance": best_distance,
        "revision_rounds_used": revision_round,
        "sources": sources,
    }
