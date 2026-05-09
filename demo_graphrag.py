"""
demo_graphrag.py
----------------
Interactive GraphRAG demo with Redis caching.

Cache behaviour:
- Checks Redis before running pipeline
- Serves cached response instantly on hit
- Stores new responses with smart TTL
- Gracefully works without Redis if unavailable

Commands:
    <question>       → run GraphRAG (or serve from cache)
    compare <query>  → show RAG vs GraphRAG side by side
    cache stats      → show cache statistics
    cache flush      → clear all cached responses
    cache clear <q>  → clear cache for specific query
    quit             → exit
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from reasoning.multihop                import reason
from generation.answer_generator_graph import generate_graphrag_answer, generate_rag_answer
from retrieval.vector_retrieval        import retrieve
from cache                             import cache


def print_separator(char="=", width=65):
    print(char * width)


def print_graphrag_result(query: str, result: dict, answer: dict,
                          from_cache: bool = False):
    print_separator()
    print(f"QUERY: {query}")
    if from_cache:
        print("⚡ SERVED FROM CACHE")
    print_separator()

    print(f"Mode              : {result['mode']}")
    print(f"Entities in graph : {result['matched_nodes']}")
    print(f"Graph paths       : {result['stats']['graph_paths_found']}")
    print(f"Vector chunks     : {result['stats']['vector_chunks_found']}")

    if result["graph_paths"]:
        print(f"\n{'─'*65}")
        print("KNOWLEDGE GRAPH REASONING:")
        print(f"{'─'*65}")
        for i, path in enumerate(result["graph_paths"][:3]):
            print(f"\n  [{i+1}] {path['hops']}-hop (score: {path['score']}):")
            print(f"       {path['chain']}")
            if path.get("sources"):
                print(f"       From: {path['sources'][0][:70]}")

    if result["vector_chunks"]:
        print(f"\n{'─'*65}")
        print("SUPPORTING PASSAGES:")
        print(f"{'─'*65}")
        for i, chunk in enumerate(result["vector_chunks"][:3]):
            print(f"\n  [{i+1}] {chunk['title'][:65]}")
            print(f"       Score: {chunk['score']} | {chunk['source']}")
            print(f"       {chunk['text'][:200]}...")

    print(f"\n{'─'*65}")
    print("GENERATED ANSWER:")
    print(f"{'─'*65}")
    print(f"\n{answer['answer']}")

    if answer.get("reasoning_path") and result.get("has_graph_evidence"):
        print(f"\n{'─'*65}")
        print("REASONING PATH:")
        print(f"{'─'*65}")
        print(f"  {answer['reasoning_path']}")

    if answer.get("sources"):
        print(f"\n{'─'*65}")
        print("SOURCES:")
        print(f"{'─'*65}")
        for s in answer["sources"][:5]:
            origin = s.get("origin", "")
            tag    = "[GRAPH]" if origin == "knowledge_graph" else "[DOC]"
            print(f"  {tag} {s['title'][:65]}")

    print_separator()


def run_pipeline(query: str) -> tuple:
    """Run full GraphRAG pipeline. Returns (result, answer)."""
    result = reason(query)
    answer = generate_graphrag_answer(query, result)
    return result, answer


def handle_query(query: str):
    """Handle query with cache check."""

    # Check cache first
    cached_data = cache.get(query)

    if cached_data:
        result = cached_data["result"]
        answer = cached_data["answer"]
        print_graphrag_result(query, result, answer, from_cache=True)
        return

    # Cache miss — run full pipeline
    print("\nRunning GraphRAG pipeline...")
    result, answer = run_pipeline(query)

    # Display
    print_graphrag_result(query, result, answer, from_cache=False)

    # Store in cache
    cache.set(query, {"result": result, "answer": answer})


def compare_mode(query: str):
    """Show Standard RAG vs GraphRAG side by side."""
    print("\n" + "=" * 65)
    print("COMPARISON: Standard RAG vs GraphRAG")
    print("=" * 65)
    print(f"Query: {query}\n")

    # Standard RAG
    print("─" * 65)
    print("STANDARD RAG (vector only):")
    print("─" * 65)
    chunks     = retrieve(query, top_k=5)
    rag_answer = generate_rag_answer(query, chunks)
    print(f"\n{rag_answer['answer']}")
    print("\nReasoning path: NONE — standard RAG cannot show reasoning")

    # GraphRAG — check cache
    print("\n" + "─" * 65)
    print("GRAPHRAG (graph + vector):")
    print("─" * 65)

    cache_key   = f"compare:{query}"
    cached      = cache.get(cache_key)

    if cached:
        result = cached["result"]
        answer = cached["answer"]
        print("⚡ GraphRAG result from cache")
    else:
        result, answer = run_pipeline(query)
        cache.set(cache_key, {"result": result, "answer": answer})

    print(f"\n{answer['answer']}")
    if answer.get("reasoning_path") and result.get("has_graph_evidence"):
        print(f"\nReasoning path: {answer['reasoning_path']}")

    print("\n" + "=" * 65)


def main():
    print("=" * 65)
    print("   GraphRAG Demo — Tech & AI Industry News")
    print("   Knowledge Graph + Vector Retrieval + Redis Cache")
    print("=" * 65)

    # Show cache status
    stats = cache.stats()
    if stats.get("enabled"):
        print(f"\n✅ Redis cache enabled")
        print(f"   Cached queries : {stats.get('cached_queries', 0)}")
        print(f"   Memory used    : {stats.get('memory_used', 'unknown')}")
    else:
        print(f"\n⚠️  Redis unavailable — running without cache")

    print("\nCommands:")
    print("  <question>         → ask a question")
    print("  compare <question> → compare RAG vs GraphRAG")
    print("  cache stats        → show cache info")
    print("  cache flush        → clear all cache")
    print("  quit               → exit\n")

    sample_questions = [
        "What companies does Microsoft collaborate with?",
        "Is Ola backed by Softbank?",
        "What has Nvidia announced recently?",
        "Which AI companies has Google invested in?",
        "What is OpenAI's relationship with Microsoft?",
    ]

    print("Sample questions:")
    for i, q in enumerate(sample_questions):
        print(f"  {i+1}. {q}")
    print()

    while True:
        try:
            user_input = input("Your question: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit", "q"):
                print("\nExiting. Goodbye!")
                break

            # Number shortcuts
            if user_input.isdigit() and 1 <= int(user_input) <= len(sample_questions):
                user_input = sample_questions[int(user_input) - 1]
                print(f"Selected: {user_input}")

            # Cache commands
            if user_input.lower() == "cache stats":
                stats = cache.stats()
                print(f"\nCache Stats:")
                for k, v in stats.items():
                    print(f"  {k:<20} : {v}")
                print()
                continue

            if user_input.lower() == "cache flush":
                cache.flush_all()
                continue

            if user_input.lower().startswith("cache clear "):
                q = user_input[12:].strip()
                cache.invalidate(q)
                continue

            # Compare mode
            if user_input.lower().startswith("compare "):
                query = user_input[8:].strip()
                compare_mode(query)
                continue

            # Normal query with cache
            handle_query(user_input)

        except KeyboardInterrupt:
            print("\n\nExiting. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.\n")


if __name__ == "__main__":
    main()