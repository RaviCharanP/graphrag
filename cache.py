"""
cache.py
--------
Redis cache with two layers:

Layer 1: Semantic Query Cache
    - Embeds queries using all-MiniLM-L6-v2
    - Caches full pipeline responses
    - On new query: compares embedding similarity against cached queries
    - If similarity > SEMANTIC_THRESHOLD → cache hit
    - Handles "latest Nvidia news" and "what is Nvidia doing today" as same query
    - Smart TTL based on query time-sensitivity

Layer 2: Neo4j Subgraph Cache
    - Caches graph traversal results per entity
    - Key: sorted entity names (e.g. "microsoft,openai")
    - TTL: 24 hours — graph rarely changes between queries
    - Avoids repeated Neo4j traversal for same entities

Both layers degrade gracefully if Redis is unavailable.

Usage:
    from cache import cache, subgraph_cache
"""

import os
import re
import json
import hashlib
import logging
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from date_parser import extract_date_filter

load_dotenv()

# ─── Redis import with graceful fallback ──────────────────────────────────────
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    logging.warning("redis-py not installed. Run: pip install redis")

# ─── Embedding model — reuse same model as embeddings.py ─────────────────────
_embedder = None

def get_embedder():
    """Lazy load embedder — only initialised when first needed."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


# ─── TTL Config (seconds) ─────────────────────────────────────────────────────
TTL_REALTIME = 60 * 60           # 1 hour   — today/latest/breaking
TTL_SHORT    = 60 * 60 * 6       # 6 hours  — this week/recent
TTL_MEDIUM   = 60 * 60 * 24      # 24 hours — entity queries
TTL_LONG     = 60 * 60 * 24 * 7  # 7 days   — historical

# ─── Semantic similarity threshold ───────────────────────────────────────────
SEMANTIC_THRESHOLD = 0.85  # cosine similarity above this = cache hit

# ─── Query time-sensitivity keywords ──────────────────────────────────────────
REALTIME_KEYWORDS  = {
    "today", "tonight", "now", "current", "latest", "breaking",
    "just", "recently", "this morning", "happening", "live",
    "right now", "at the moment", "this hour"
}
SHORT_KEYWORDS     = {
    "this week", "past week", "last week", "few days",
    "this month", "recent", "new", "upcoming"
}
HISTORICAL_KEYWORDS = {
    "founded", "history", "originally", "years ago", "since",
    "first", "early", "began", "started", "when did", "how did"
}


def cosine_similarity(a: list, b: list) -> float:
    """Compute cosine similarity between two embedding vectors."""
    a = np.array(a)
    b = np.array(b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def get_ttl(query: str) -> int:
    """Determine TTL based on query time-sensitivity."""
    q = query.lower()
    if any(kw in q for kw in REALTIME_KEYWORDS):
        return TTL_REALTIME
    if any(kw in q for kw in SHORT_KEYWORDS):
        return TTL_SHORT
    if any(kw in q for kw in HISTORICAL_KEYWORDS):
        return TTL_LONG
    return TTL_MEDIUM


def ttl_human(ttl_seconds: int) -> str:
    if ttl_seconds >= 86400:
        return f"{ttl_seconds // 86400} days"
    elif ttl_seconds >= 3600:
        return f"{ttl_seconds // 3600} hours"
    elif ttl_seconds >= 60:
        return f"{ttl_seconds // 60} minutes"
    return f"{ttl_seconds} seconds"


def query_has_date_filter(query: str) -> bool:
    try:
        return extract_date_filter(query).filter_type != "none"
    except Exception:
        return False


# ─── Layer 1: Semantic Query Cache ────────────────────────────────────────────

class SemanticQueryCache:
    """
    Semantic cache for full GraphRAG pipeline responses.

    Storage structure in Redis:
        graphrag:sem:index      → JSON list of {key, embedding, query, ttl}
        graphrag:sem:<key>      → JSON {query, response, cached_at, ttl}

    On lookup:
        1. Embed incoming query
        2. Compare against all cached embeddings
        3. If max similarity >= SEMANTIC_THRESHOLD → return that response
        4. Otherwise → cache miss
    """

    INDEX_KEY   = "graphrag:sem:index"
    PREFIX      = "graphrag:sem:"

    def __init__(self, redis_client):
        self.r       = redis_client
        self.enabled = redis_client is not None

    def _embed(self, text: str) -> list:
        """Embed text to 384-dim vector."""
        return get_embedder().encode(text, convert_to_numpy=True).tolist()

    def _load_index(self) -> list:
        """Load embedding index from Redis."""
        try:
            raw = self.r.get(self.INDEX_KEY)
            return json.loads(raw) if raw else []
        except Exception:
            return []

    def _save_index(self, index: list):
        """Save embedding index to Redis. Index never expires."""
        try:
            self.r.set(self.INDEX_KEY, json.dumps(index))
        except Exception:
            pass

    def _cache_key(self, query: str) -> str:
        return hashlib.md5(query.lower().strip().encode()).hexdigest()

    def _get_exact(self, query: str) -> dict | None:
        key = self._cache_key(query)
        raw = self.r.get(f"{self.PREFIX}{key}")
        if not raw:
            return None
        data = json.loads(raw)
        ttl_left = self.r.ttl(f"{self.PREFIX}{key}")
        print(f"âš¡ Exact cache HIT (TTL remaining: {ttl_human(ttl_left)})")
        return data.get("response")

    def get(self, query: str) -> dict | None:
        """
        Semantic lookup.
        Embeds query and finds most similar cached query.
        Returns cached response if similarity >= threshold.
        """
        if not self.enabled:
            return None

        try:
            exact = self._get_exact(query)
            if exact:
                return exact

            # Dates must never use semantic similarity. Similar date questions
            # can be close in embedding space but require different evidence.
            if query_has_date_filter(query):
                return None

            index = self._load_index()
            if not index:
                return None

            query_emb = self._embed(query)

            # Find most similar cached query
            best_sim  = 0.0
            best_key  = None
            best_query = None

            for entry in index:
                if query_has_date_filter(entry.get("query", "")):
                    continue
                sim = cosine_similarity(query_emb, entry["embedding"])
                if sim > best_sim:
                    best_sim   = sim
                    best_key   = entry["key"]
                    best_query = entry["query"]

            if best_sim >= SEMANTIC_THRESHOLD:
                # Verify the response still exists (may have expired)
                raw = self.r.get(f"{self.PREFIX}{best_key}")
                if raw:
                    data = json.loads(raw)
                    ttl_left = self.r.ttl(f"{self.PREFIX}{best_key}")
                    print(f"⚡ Semantic cache HIT (similarity: {best_sim:.3f})")
                    print(f"   Matched query : {best_query[:60]}")
                    print(f"   TTL remaining : {ttl_human(ttl_left)}")
                    return data.get("response")
                else:
                    # Entry expired — remove from index
                    index = [e for e in index if e["key"] != best_key]
                    self._save_index(index)

        except Exception as e:
            print(f"⚠️  Semantic cache get error: {e}")

        return None

    def set(self, query: str, response: dict) -> bool:
        """
        Cache response with semantic index entry.
        """
        if not self.enabled:
            return False

        try:
            ttl       = get_ttl(query)
            key       = self._cache_key(query)

            # Store response
            payload = {
                "query":     query,
                "response":  response,
                "cached_at": datetime.utcnow().isoformat(),
                "ttl":       ttl
            }
            self.r.setex(f"{self.PREFIX}{key}", ttl, json.dumps(payload))

            # Update index — add or replace entry for this key
            index   = self._load_index()
            index   = [e for e in index if e["key"] != key]
            if not query_has_date_filter(query):
                query_emb = self._embed(query)
                index.append({
                    "key":       key,
                    "embedding": query_emb,
                    "query":     query,
                    "ttl":       ttl
                })
            self._save_index(index)

            print(f"💾 Semantic cache SET (TTL: {ttl_human(ttl)})")
            return True

        except Exception as e:
            print(f"⚠️  Semantic cache set error: {e}")
            return False

    def invalidate(self, query: str) -> bool:
        """Remove specific query from cache and index."""
        if not self.enabled:
            return False
        try:
            key   = self._cache_key(query)
            self.r.delete(f"{self.PREFIX}{key}")
            index = [e for e in self._load_index() if e["key"] != key]
            self._save_index(index)
            print(f"🗑️  Cache invalidated: {query[:50]}")
            return True
        except Exception as e:
            print(f"⚠️  Cache invalidate error: {e}")
            return False

    def flush_all(self) -> bool:
        """Clear all semantic cache entries."""
        if not self.enabled:
            return False
        try:
            keys = self.r.keys(f"{self.PREFIX}*")
            if keys:
                self.r.delete(*keys)
            self.r.delete(self.INDEX_KEY)
            print(f"🗑️  Flushed {len(keys)} semantic cache entries")
            return True
        except Exception as e:
            print(f"⚠️  Cache flush error: {e}")
            return False

    def stats(self) -> dict:
        if not self.enabled:
            return {"enabled": False, "type": "semantic"}
        try:
            index    = self._load_index()
            info     = self.r.info("memory")
            return {
                "enabled":        True,
                "type":           "semantic",
                "cached_queries": len(index),
                "threshold":      SEMANTIC_THRESHOLD,
                "memory_used":    info.get("used_memory_human", "unknown"),
            }
        except Exception as e:
            return {"enabled": True, "error": str(e)}


# ─── Layer 2: Neo4j Subgraph Cache ────────────────────────────────────────────

class SubgraphCache:
    """
    Cache for Neo4j graph traversal results.

    Keyed by sorted entity names — not full query.
    "Microsoft acquisitions" and "what has Microsoft bought"
    both use the same subgraph cache for ["microsoft"].

    TTL: 24 hours — graph doesn't change between user sessions.
    """

    PREFIX = "graphrag:subgraph:"
    TTL    = 60 * 60 * 24  # 24 hours

    def __init__(self, redis_client):
        self.r       = redis_client
        self.enabled = redis_client is not None

    def _make_key(self, entities: list) -> str:
        """Key from sorted, lowercased entity names."""
        normalised = sorted([e.lower().strip() for e in entities if e])
        key_str    = ",".join(normalised)
        return f"{self.PREFIX}{hashlib.md5(key_str.encode()).hexdigest()}"

    def get(self, entities: list) -> dict | None:
        """Get cached subgraph for entity list."""
        if not self.enabled or not entities:
            return None
        try:
            key = self._make_key(entities)
            raw = self.r.get(key)
            if raw:
                ttl_left = self.r.ttl(key)
                print(f"⚡ Subgraph cache HIT for {entities} (TTL: {ttl_human(ttl_left)})")
                return json.loads(raw)
        except Exception as e:
            print(f"⚠️  Subgraph cache get error: {e}")
        return None

    def set(self, entities: list, subgraph_result: dict) -> bool:
        """Cache subgraph traversal result for entity list."""
        if not self.enabled or not entities:
            return False
        try:
            key = self._make_key(entities)
            self.r.setex(key, self.TTL, json.dumps(subgraph_result))
            return True
        except Exception as e:
            print(f"⚠️  Subgraph cache set error: {e}")
            return False

    def flush_all(self) -> bool:
        if not self.enabled:
            return False
        try:
            keys = self.r.keys(f"{self.PREFIX}*")
            if keys:
                self.r.delete(*keys)
            print(f"🗑️  Flushed {len(keys)} subgraph cache entries")
            return True
        except Exception as e:
            return False

    def stats(self) -> dict:
        if not self.enabled:
            return {"enabled": False, "type": "subgraph"}
        try:
            keys = self.r.keys(f"{self.PREFIX}*")
            return {
                "enabled":          True,
                "type":             "subgraph",
                "cached_subgraphs": len(keys),
                "ttl":              ttl_human(self.TTL),
            }
        except Exception as e:
            return {"enabled": True, "error": str(e)}


# ─── Redis Connection ─────────────────────────────────────────────────────────

def _connect_redis():
    """Connect to Redis. Returns client or None on failure."""
    if not REDIS_AVAILABLE:
        print("Redis unavailable: redis-py not installed; caching disabled")
        return None
    try:
        client = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", 6379)),
            db=0,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2
        )
        client.ping()
        print("Redis connected: semantic + subgraph caching enabled")
        return client
    except Exception as e:
        print(f"Redis unavailable: {e}; caching disabled")
        return None


# ─── Singleton instances ──────────────────────────────────────────────────────
_redis_client  = _connect_redis()
cache          = SemanticQueryCache(_redis_client)   # Layer 1
subgraph_cache = SubgraphCache(_redis_client)        # Layer 2


# ─── Test ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("Cache System Test")
    print("=" * 55)

    # Test TTL logic
    print("\nTTL assignment:")
    for q in [
        "what happened in AI today",
        "Microsoft news this week",
        "Is Nvidia competing with AMD",
        "when was OpenAI founded",
    ]:
        t = get_ttl(q)
        print(f"  {q:<45} → {ttl_human(t)}")

    # Test semantic cache
    print("\nSemantic cache stats:")
    print(cache.stats())

    # Test subgraph cache
    print("\nSubgraph cache stats:")
    print(subgraph_cache.stats())

    # Test semantic similarity
    if _redis_client:
        print("\nTesting semantic cache...")
        cache.set("latest Nvidia news", {"test": "response_1"})

        result = cache.get("what is Nvidia doing today")
        if result:
            print("✅ Semantic match worked — similar query hit the cache")
        else:
            print("❌ Semantic match failed — queries too dissimilar")
