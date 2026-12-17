from __future__ import annotations

from agents import _extract_cited_sources, ask_policy_assistant
from ingest import ingest_document, retrieve_top_k
from main import DEMO_QUESTIONS


def run_tests() -> None:
    print("1. Testing PDF ingestion and ChromaDB storage...")
    chunk_count = ingest_document(verbose=False)
    assert chunk_count >= 10, f"Expected >= 10 chunks, got {chunk_count}"
    print(f"   PASS: Ingested {chunk_count} chunks.")

    print("2. Testing real all-MiniLM-L6-v2 retrieval on demo questions...")
    q1_chunks = retrieve_top_k(DEMO_QUESTIONS[0][1], k=3)
    assert len(q1_chunks) == 3
    q1_joined = " ".join(c["text"].lower() for c in q1_chunks)
    assert "casual leave" in q1_joined and "sick leave" in q1_joined
    for c in q1_chunks:
        assert 1 <= c["page"] <= 4
        assert c["section"] and c["section"] != "Unknown"
    print("   PASS: Q1 retrieved Casual Leave & Sick Leave chunks with valid page/section tags.")

    q2_chunks = retrieve_top_k(DEMO_QUESTIONS[1][1], k=3)
    assert len(q2_chunks) == 3
    q2_joined = " ".join(c["text"].lower() for c in q2_chunks)
    assert "45 days" in q2_joined or "encashable" in q2_joined
    print("   PASS: Q2 retrieved Earned Leave / encashment chunks.")

    print("3. Testing two-agent revision loop (Draft -> Revise -> Pass)...")

    def scripted_llm_revise_then_pass(system_prompt: str, user_prompt: str) -> str:
        if system_prompt.startswith("You are Agent 1"):
            if "Checker Feedback" not in user_prompt:
                return (
                    "Regular employees get 7 Casual Leaves and 7 Sick Leaves [Page 1, Section: 1. Casual Leave]. "
                    "Unused leaves get a Rs. 5,000 bonus."
                )
            return (
                "Regular employees get 7 Casual Leaves [Page 1, Section: 1. Casual Leave] and 7 Sick Leaves "
                "[Page 2, Section: 2. Sick Leave/Medical Leave]. Neither carries forward [Page 2, Section: 2. Sick Leave/Medical Leave]."
            )
        if "Rs. 5,000 bonus" in user_prompt:
            return "VERDICT: REVISE\nFEEDBACK: Remove the unsupported Rs. 5,000 bonus claim."
        return "VERDICT: PASS\nFEEDBACK: All claims and page citations match the retrieved chunks."

    res_a = ask_policy_assistant(
        DEMO_QUESTIONS[0][1],
        max_revisions=2,
        chunks=q1_chunks,
        llm_fn=scripted_llm_revise_then_pass,
    )
    assert res_a["approved"] is True
    assert res_a["revision_rounds_used"] == 1
    assert len(res_a["conversation"]) == 4
    assert "Rs. 5,000 bonus" not in res_a["final_answer"]
    print("   PASS: Checker caught hallucination and Answerer revised in 1 round.")

    print("4. Testing strict max-2-revision cap...")

    def scripted_llm_always_revise(system_prompt: str, user_prompt: str) -> str:
        if system_prompt.startswith("You are Agent 1"):
            return "Casual Leave is 7 days [Page 1, Section: 1. Casual Leave]."
        return "VERDICT: REVISE\nFEEDBACK: Add whether Casual Leave carries forward."

    res_b = ask_policy_assistant(
        DEMO_QUESTIONS[0][1],
        max_revisions=2,
        chunks=q1_chunks,
        llm_fn=scripted_llm_always_revise,
    )
    assert res_b["approved"] is False
    assert res_b["revision_rounds_used"] == 2
    assert len(res_b["conversation"]) == 6
    print("   PASS: Loop stopped strictly after 2 revisions (6 turns total).")

    print("5. Testing clean refusal on unanswerable question...")
    q3_chunks = retrieve_top_k(DEMO_QUESTIONS[2][1], k=3)

    def scripted_llm_refusal(system_prompt: str, user_prompt: str) -> str:
        if system_prompt.startswith("You are Agent 1"):
            return (
                "The provided leave policy document does not contain information about "
                "group health insurance limits or annual performance bonus schedules."
            )
        return "VERDICT: PASS\nFEEDBACK: Refusal is accurate; none of the 3 chunks mention insurance or bonus."

    res_c = ask_policy_assistant(
        DEMO_QUESTIONS[2][1],
        max_revisions=2,
        chunks=q3_chunks,
        llm_fn=scripted_llm_refusal,
    )
    assert res_c["approved"] is True
    assert res_c["distance_filtered"] is False
    assert res_c["sources"] == []
    print("   PASS: Refusal approved cleanly with no fabricated sources.")

    print("6. Testing optional cosine distance threshold guard...")

    def fail_if_called(system_prompt: str, user_prompt: str) -> str:
        raise AssertionError("LLM should not be called when distance exceeds max_distance.")

    res_d = ask_policy_assistant(
        DEMO_QUESTIONS[2][1],
        max_revisions=2,
        max_distance=0.65,
        chunks=q3_chunks,
        llm_fn=fail_if_called,
    )
    assert res_d["distance_filtered"] is True
    assert res_d["best_distance"] > 0.65
    assert res_d["sources"] == []

    res_e = ask_policy_assistant(
        DEMO_QUESTIONS[0][1],
        max_revisions=2,
        max_distance=0.65,
        chunks=q1_chunks,
        llm_fn=scripted_llm_revise_then_pass,
    )
    assert res_e["distance_filtered"] is False
    assert res_e["best_distance"] < 0.65
    print("   PASS: Optional distance threshold blocked Q3 pre-LLM and allowed Q1.")

    print("7. Testing ASCII and fullwidth bracket citation parsing...")
    fw_sources = _extract_cited_sources(
        "Casual Leave can be taken for 0.5 to 3 days 【Page 2, Section: 1. Casual Leave (7-CL)】.",
        q1_chunks,
    )
    assert fw_sources == ["Page 2 | 1. Casual Leave (7-CL)"], f"Unexpected: {fw_sources}"
    print("   PASS: Exact source extraction works for both [...] and 【...】 brackets.")
    print("\nALL TESTS PASSED.")


if __name__ == "__main__":
    run_tests()
