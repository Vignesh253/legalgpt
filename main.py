"""
CLI entry point for LegalGPT.

Usage:
    python main.py                       # build index, run sample test queries
    python main.py --query "..."         # build index, answer one ad-hoc question
"""
import argparse

from src.pipeline import build_index_from_pdfs, query_pipeline
from tests.test_queries import TEST_QUERIES


def print_result(question: str, result: dict) -> None:
    print(f"\n{'─' * 70}")
    print(f"Q: {question}")
    print("─" * 70)
    plan = result.get("plan", {})
    print(f"📋 Intent : {plan.get('intent', '?')}  |  Act: {plan.get('act', '?')}  "
          f"|  Section: {plan.get('section_ref', '?')}")
    if "elapsed_sec" in result:
        print(f"⏱  Time   : {result['elapsed_sec']}s")
    print(f"✅ Faithful: {result['faithful']}")
    if result.get("sources"):
        src = " | ".join(f"{s['act']} p.{s['page']} [{s['section']}]" for s in result["sources"])
        print(f"📄 Sources : {src}")
    if result.get("suspicious_numbers"):
        print(f"⚠️  Unverified refs: {result['suspicious_numbers']}")
    print(f"\n💬 Answer:\n{result['answer']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LegalGPT — Safe Multilingual Legal RAG")
    parser.add_argument("--query", type=str, help="Ask a single question instead of running the test set.")
    args = parser.parse_args()

    print("=" * 70)
    print("  🧪  LegalGPT")
    print("=" * 70)

    index = build_index_from_pdfs()

    if args.query:
        result = query_pipeline(index, args.query)
        print_result(args.query, result)
        return

    for question in TEST_QUERIES:
        try:
            result = query_pipeline(index, question)
            print_result(question, result)
        except Exception as exc:
            print(f"❌ ERROR on '{question}': {exc}")

    print(f"\n{'=' * 70}")
    print("✅ All test queries done!")
    print("=" * 70)


if __name__ == "__main__":
    main()
