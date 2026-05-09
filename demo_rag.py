"""
demo_rag.py
-----------
Interactive RAG demo for presentation.
Run this script to ask questions against the news corpus.

Usage:
    python demo_rag.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from retrieval.vector_retrieval import retrieve
from generation.answer_generator import generate_answer


def print_separator():
    print("\n" + "=" * 65 + "\n")


def print_header():
    print("=" * 65)
    print("   GraphRAG - News Analysis System (RAG Demo)")
    print("   Corpus: Tech & AI Industry News 2019-2024")
    print("=" * 65)
    print("\nType your question and press Enter.")
    print("Type 'quit' to exit.\n")


def ask(query: str, top_k: int = 5):
    """
    Full RAG pipeline — retrieve then generate.
    """
    print(f"\n🔍 Searching corpus for relevant passages...")
    chunks = retrieve(query, top_k=top_k)

    if not chunks:
        print("❌ No relevant passages found.")
        return

    print(f"✅ Found {len(chunks)} relevant passages\n")

    # Show retrieved passages
    print("─" * 65)
    print("RETRIEVED PASSAGES:")
    print("─" * 65)
    for i, chunk in enumerate(chunks):
        print(f"\n[{i+1}] Score: {chunk['score']:.4f}")
        print(f"    Title  : {chunk['title'][:70]}")
        print(f"    Source : {chunk['source']}")
        print(f"    Date   : {chunk['date']}")
        print(f"    Text   : {chunk['text'][:300]}...")

    print("\n" + "─" * 65)
    print("GENERATING ANSWER...")
    print("─" * 65)

    result = generate_answer(query, chunks)

    print(f"\n💡 ANSWER:\n")
    print(result["answer"])

    print("\n" + "─" * 65)
    print("SOURCES USED:")
    print("─" * 65)
    for s in result["sources"]:
        print(f"  [{s['index']}] {s['title'][:60]}")
        print(f"       {s['source']} | {s['date']} | relevance: {s['score']:.4f}")


def main():
    print_header()

    # Sample questions to show during presentation
    sample_questions = [
        "What investments has Microsoft made in AI companies?",
        "What is OpenAI's partnership with other tech companies?",
        "How is Nvidia involved in the AI industry?",
        "What acquisitions has Google made in the technology sector?",
        "What are the latest developments in large language models?",
    ]

    print("💡 Sample questions you can try:")
    for i, q in enumerate(sample_questions):
        print(f"   {i+1}. {q}")

    print()

    while True:
        try:
            query = input("Your question: ").strip()

            if not query:
                continue

            if query.lower() in ("quit", "exit", "q"):
                print("\nExiting demo. Goodbye!")
                break

            # Allow selecting sample questions by number
            if query.isdigit() and 1 <= int(query) <= len(sample_questions):
                query = sample_questions[int(query) - 1]
                print(f"Selected: {query}")

            print_separator()
            ask(query)
            print_separator()

        except KeyboardInterrupt:
            print("\n\nExiting demo. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again.\n")


if __name__ == "__main__":
    main()