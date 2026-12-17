from __future__ import annotations

import argparse

from agents import DEFAULT_WEAK_DISTANCE_HINT, ask_policy_assistant
from ingest import ensure_ingested

DEMO_QUESTIONS = [
    (
        "Q1 (Direct Policy Lookup)",
        "What are the minimum and maximum days allowed for Casual Leave and Sick Leave, "
        "can unused days carry forward, and can Casual Leave be combined with Sick Leave or Earned Leave?",
    ),
    (
        "Q2 (Multi-Rule & Formula Check)",
        "How is Earned Leave accrued, how many working days advance notice is required, "
        "up to how many days can unused Earned Leave carry forward, and what is the leave encashment formula?",
    ),
    (
        "Q3 (Unanswerable Question - Not In Document)",
        "What is the company's group health insurance sum insured limit and annual performance bonus payout schedule?",
    ),
]


def print_result(result: dict) -> None:
    """Print retrieved chunks, the two-agent conversation, and the final answer."""
    print("=" * 82)
    print(f"QUESTION: {result['question']}")
    print("=" * 82)

    print("\n--- Retrieved Top 3 Chunks (from ChromaDB) ---")
    for idx, ch in enumerate(result["chunks"], start=1):
        preview = ch["text"].replace("\n", " ")
        if len(preview) > 150:
            preview = preview[:147] + "..."
        print(
            f"[{idx}] {ch['id']} | Page {ch['page']} | Section: {ch['section']} "
            f"| Cosine Distance: {ch['distance']:.4f}"
        )
        print(f"    {preview}")

    best_dist = result.get("best_distance", 0.0)
    if not result.get("distance_filtered") and best_dist > DEFAULT_WEAK_DISTANCE_HINT:
        print(
            f"\n[Retrieval Note: Closest chunk distance is {best_dist:.4f} (> {DEFAULT_WEAK_DISTANCE_HINT:.2f}), "
            "signaling a weak match. Relying on Answerer + Checker refusal; "
            f"pass --max-distance {DEFAULT_WEAK_DISTANCE_HINT:.2f} to filter before calling the LLM.]"
        )

    print("\n--- Two-Agent Conversation ---")
    for turn in result["conversation"]:
        print(f"\n[{turn['speaker']}]")
        print(turn["message"])

    print("\n--- Final Answer ---")
    if not result["approved"] and not result.get("distance_filtered"):
        print("[UNVERIFIED: Checker did not approve after max rounds]")
    print(result["final_answer"])

    print("\n--- Sources ---")
    if result["sources"]:
        for src in result["sources"]:
            print(f"- {src}")
    else:
        print("- None cited (question not covered in the leave policy document)")

    if result.get("distance_filtered"):
        status = "FILTERED BY DISTANCE THRESHOLD (0 LLM CALLS)"
    elif result["approved"]:
        status = "APPROVED BY CHECKER"
    else:
        status = "MAX ROUNDS REACHED (2)"
    print(f"\n[Status: {status} | Revision rounds used: {result['revision_rounds_used']}]\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-Agent HR Leave Policy Assistant")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the 3 showcase questions (2 answerable + 1 unanswerable).",
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Ask a single question from the command line.",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=None,
        help="Optional cosine distance cutoff (e.g. 0.65) to refuse weak matches before calling the LLM.",
    )
    args = parser.parse_args()

    ensure_ingested()

    if args.demo:
        for label, q in DEMO_QUESTIONS:
            print(f"\n>>> RUNNING {label}")
            result = ask_policy_assistant(q, max_distance=args.max_distance)
            print_result(result)
        return

    if args.question:
        result = ask_policy_assistant(args.question, max_distance=args.max_distance)
        print_result(result)
        return

    print("Policy Assistant ready. Ask questions about the 4-page Leave Policy PDF.")
    while True:
        try:
            q = input("\nAsk a policy question (or 'q' to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not q or q.lower() in {"q", "quit", "exit"}:
            print("Exiting.")
            break
        result = ask_policy_assistant(q, max_distance=args.max_distance)
        print_result(result)


if __name__ == "__main__":
    main()
