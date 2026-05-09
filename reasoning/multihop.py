"""
multihop.py
-----------
Combines subgraph retrieval from Neo4j with vector retrieval from Chroma.

Date-aware:
    - Extracts date filter from query
    - Passes to vector retrieval for date-filtered chunk search
    - For date-specific queries ("news on May 5") uses retrieve_by_date

Caching:
    - Neo4j subgraph results cached via SubgraphCache (Layer 2)
    - Key: sorted entity names
    - TTL: 24 hours
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from dotenv import load_dotenv
from retrieval.subgraph_retrieval import retrieve_subgraph
from retrieval.vector_retrieval   import retrieve, retrieve_by_date
from date_parser                  import extract_date_filter
from cache                        import subgraph_cache

load_dotenv()

TOP_K_VECTOR = 5
TOP_K_PATHS  = 5


def format_graph_context(paths: list) -> str:
    if not paths:
        return ""
    lines = ["KNOWLEDGE GRAPH REASONING PATHS:"]
    lines.append("(Indirect relationships between entities)\n")
    for i, path in enumerate(paths[:TOP_K_PATHS]):
        lines.append(f"Path {i+1} ({path['hops']} hop{'s' if path['hops'] > 1 else ''}):")
        lines.append(f"  {path['chain']}")
        if path.get("sources"):
            lines.append(f"  Source: {path['sources'][0][:80]}")
        lines.append("")
    return "\n".join(lines)


def format_vector_context(chunks: list) -> str:
    if not chunks:
        return ""
    lines = ["SUPPORTING DOCUMENT PASSAGES:"]
    lines.append("(Relevant excerpts from news articles)\n")
    for i, chunk in enumerate(chunks):
        lines.append(f"[{i+1}] {chunk['title'][:70]}")
        lines.append(f"    Source: {chunk['source']} | Date: {chunk['date']}")
        lines.append(f"    {chunk['text'][:300]}...")
        lines.append("")
    return "\n".join(lines)


def collect_all_sources(paths: list, chunks: list) -> list:
    sources = []
    seen    = set()

    for path in paths:
        for source in path.get("sources", []):
            if source and source not in seen:
                seen.add(source)
                sources.append({
                    "title":  source[:100],
                    "origin": "knowledge_graph"
                })

    for chunk in chunks:
        title = chunk.get("title", "")
        if title and title not in seen:
            seen.add(title)
            sources.append({
                "title":  title[:100],
                "source": chunk.get("source", ""),
                "date":   chunk.get("date",   ""),
                "origin": "vector_retrieval"
            })

    return sources


def is_general_date_query(query: str, date_filter) -> bool:
    """
    Detect broad "what happened on this date" queries.

    These should retrieve the day's articles directly instead of relying on a
    generic semantic embedding for "what happened", which often ranks poorly.
    """
    if date_filter.filter_type != "exact":
        return False

    q = query.lower()
    general_terms = (
        "what happened", "all news", "news on", "happened on",
        "updates on", "stories on", "articles on", "events on",
        "tell me about", "summarize", "summarise"
    )
    return any(term in q for term in general_terms)


def reason(query: str) -> dict:
    """
    Main GraphRAG reasoning pipeline.

    1. Extract date filter from query
    2. Check subgraph cache → run Neo4j traversal if miss
    3. Run date-aware vector retrieval
    4. Combine into structured context
    """

    # ── Step 1: Extract date filter ───────────────────────────────────────────
    date_filter = extract_date_filter(query)
    date_info   = date_filter.human_readable() if date_filter.filter_type != "none" else None

    # ── Step 2: Graph retrieval with subgraph cache ───────────────────────────
    graph_result  = retrieve_subgraph(query)
    matched_nodes = graph_result.get("matched_nodes", [])
    graph_paths   = graph_result.get("paths", [])

    if matched_nodes:
        cached_subgraph = subgraph_cache.get(matched_nodes)
        if cached_subgraph:
            graph_paths   = cached_subgraph.get("paths", [])
            matched_nodes = cached_subgraph.get("matched_nodes", matched_nodes)
        else:
            subgraph_cache.set(matched_nodes, {
                "paths":         graph_paths,
                "matched_nodes": matched_nodes
            })


    # ── Step 3: Date-aware vector retrieval ───────────────────────────────────
    # If query is purely date-based ("news on May 5") use date-only retrieval
    # Otherwise use semantic retrieval with optional date filter
    is_date_only_query = (
        date_filter.filter_type == "exact" and
        (len(matched_nodes) == 0 or is_general_date_query(query, date_filter))
    )

    if is_date_only_query:
        date_str      = f"{date_filter.year}-{date_filter.month:02d}-{date_filter.day:02d}"
        vector_chunks = retrieve_by_date(date_str, top_k=TOP_K_VECTOR * 2)
        print(f"Date-only query: retrieving articles from {date_str}")
    else:
        vector_chunks = retrieve(query, top_k=TOP_K_VECTOR, date_filter=date_filter)

    # ── Step 4: Combine context ───────────────────────────────────────────────
    graph_context    = format_graph_context(graph_paths)
    vector_context   = format_vector_context(vector_chunks)
    combined_parts   = []

    if graph_context:
        combined_parts.append(graph_context)
    if vector_context:
        combined_parts.append(vector_context)

    combined_context = "\n\n".join(combined_parts)
    all_sources      = collect_all_sources(graph_paths, vector_chunks)

    has_graph  = len(graph_paths)   > 0
    has_vector = len(vector_chunks) > 0

    if has_graph and has_vector:
        mode = "GraphRAG (graph + vector)"
    elif has_graph:
        mode = "Graph-only"
    elif has_vector:
        mode = "Vector-only (standard RAG fallback)"
    else:
        mode = "No evidence found"

    return {
        "query":               query,
        "mode":                mode,
        "date_filter":         date_info,
        "graph_paths":         graph_paths,
        "vector_chunks":       vector_chunks,
        "matched_nodes":       matched_nodes,
        "combined_context":    combined_context,
        "graph_context":       graph_context,
        "vector_context":      vector_context,
        "has_graph_evidence":  has_graph,
        "has_vector_evidence": has_vector,
        "all_sources":         all_sources,
        "stats": {
            "graph_paths_found":   len(graph_paths),
            "vector_chunks_found": len(vector_chunks),
            "entities_matched":    len(matched_nodes),
            "total_sources":       len(all_sources),
            "date_filter":         date_info or "none"
        }
    }


if __name__ == "__main__":
    test_queries = [
        "What companies does Microsoft collaborate with?",
        "what happened in AI today",
        "tell me all news on May 5 2026",
        "Is Ola backed by Softbank?",
    ]

    for query in test_queries:
        print(f"\n{'='*65}")
        print(f"Query: {query}")
        print(f"{'='*65}")
        result = reason(query)
        print(f"Mode         : {result['mode']}")
        print(f"Date filter  : {result['date_filter'] or 'none'}")
        print(f"Entities     : {result['matched_nodes']}")
        print(f"Graph paths  : {result['stats']['graph_paths_found']}")
        print(f"Vector chunks: {result['stats']['vector_chunks_found']}")
