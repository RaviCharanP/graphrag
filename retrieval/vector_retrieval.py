"""
vector_retrieval.py
-------------------
Queries Chroma for semantically similar chunks.
Supports date-filtered retrieval using DateFilter from date_parser.py.

When a date is detected in the query:
    - Filters Chroma results to that date/range only
    - Falls back to unfiltered search if date-filtered results < min_results

Max 2 chunks per article for source diversity.
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from date_parser import extract_date_filter, DateFilter

load_dotenv()

# ─── Chroma ───────────────────────────────────────────────────────────────────
chroma_client = chromadb.HttpClient(
    host=os.getenv("CHROMA_HOST", "localhost"),
    port=int(os.getenv("CHROMA_PORT", 8000))
)
chroma_collection = chroma_client.get_or_create_collection(
    name="graphrag_articles",
    metadata={"hnsw:space": "cosine"}
)

# ─── Embedding model ──────────────────────────────────────────────────────────
# Lazy-loaded so exact date lookups can work even when the model is unavailable.
_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder

MAX_CHUNKS_PER_ARTICLE = 2
MIN_RESULTS_THRESHOLD  = 2   # if non-exact date filter returns < this, fall back to unfiltered


def _format_results(results: dict) -> list:
    """Format Chroma query results into list of dicts."""
    formatted  = []
    documents  = results["documents"][0]
    metadatas  = results["metadatas"][0]
    distances  = results["distances"][0]

    article_chunk_count = {}

    for doc, meta, dist in zip(documents, metadatas, distances):
        article_id = meta.get("article_id", "unknown")
        count      = article_chunk_count.get(article_id, 0)

        if count >= MAX_CHUNKS_PER_ARTICLE:
            continue

        similarity = 1 - dist
        formatted.append({
            "text":        doc,
            "score":       round(similarity, 4),
            "title":       meta.get("title",      "Unknown"),
            "source":      meta.get("source",     "Unknown"),
            "date":        meta.get("date",        "Unknown"),
            "article_id":  article_id,
            "chunk_index": meta.get("chunk_index", 0)
        })
        article_chunk_count[article_id] = count + 1

    formatted.sort(key=lambda x: x["score"], reverse=True)
    return formatted


def retrieve(query: str, top_k: int = 5,
             date_filter: DateFilter = None) -> list:
    """
    Retrieve top_k most relevant chunks for a query.

    If date_filter is provided (or auto-extracted from query):
        - First tries date-filtered Chroma query
        - Falls back to unfiltered if too few results

    Returns list of result dicts with text, score, metadata.
    """
    # Auto-extract date filter from query if not provided
    if date_filter is None:
        date_filter = extract_date_filter(query)

    # Embed query
    query_embedding = get_embedder().encode(
        query, convert_to_numpy=True
    ).tolist()

    chroma_filter = date_filter.to_chroma_filter() if date_filter else None

    # ── Try date-filtered retrieval first ─────────────────────────────────────
    if chroma_filter:
        try:
            results = chroma_collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k * 3, chroma_collection.count()),
                include=["documents", "metadatas", "distances"],
                where=chroma_filter
            )

            formatted = _format_results(results)

            min_results = 1 if date_filter.filter_type == "exact" else MIN_RESULTS_THRESHOLD

            if len(formatted) >= min_results:
                print(f"Date filter applied: {date_filter.human_readable()} "
                      f"-> {len(formatted)} results")
                return formatted[:top_k]
            elif date_filter.filter_type == "exact":
                print(f"Date filter '{date_filter.human_readable()}' returned no results")
                return []
            else:
                print(f"Date filter '{date_filter.human_readable()}' "
                      f"returned only {len(formatted)} results; "
                      f"falling back to unfiltered search")

        except Exception as e:
            print(f"Date-filtered query failed: {e}; using unfiltered")

    # ── Unfiltered retrieval (fallback or no date) ────────────────────────────
    results = chroma_collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k * 3, chroma_collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    formatted = _format_results(results)
    return formatted[:top_k]


def retrieve_by_date(date_str: str, top_k: int = 10) -> list:
    """
    Retrieve all chunks from a specific date.
    date_str format: "YYYY-MM-DD"
    Used for queries like "summarise all news from May 5 2026"
    """
    try:
        results = chroma_collection.get(
            limit=min(top_k * 10, chroma_collection.count()),
            include=["documents", "metadatas"],
            where={"date": {"$eq": date_str}}
        )

        formatted  = []
        seen_titles = set()

        docs      = results.get("documents", [])
        metadatas = results.get("metadatas", [])

        for doc, meta in zip(docs, metadatas):
            title = meta.get("title", "")
            if title not in seen_titles:
                seen_titles.add(title)
                formatted.append({
                    "text":       doc,
                    "score":      1.0,
                    "title":      title,
                    "source":     meta.get("source", "Unknown"),
                    "date":       meta.get("date",   date_str),
                    "article_id": meta.get("article_id", ""),
                    "chunk_index": meta.get("chunk_index", 0),
                })

        return formatted[:top_k]

    except Exception as e:
        print(f"Date retrieval error: {e}")
        return []


if __name__ == "__main__":
    test_queries = [
        ("what happened in AI today",              None),
        ("Microsoft acquisitions on May 5 2026",   None),
        ("latest Nvidia news",                     None),
    ]

    for query, _ in test_queries:
        df = extract_date_filter(query)
        print(f"\nQuery  : {query}")
        print(f"Date   : {df.human_readable()}")
        results = retrieve(query, top_k=3)
        print(f"Results: {len(results)}")
        for r in results:
            print(f"  [{r['date']}] {r['title'][:60]} (score: {r['score']})")
