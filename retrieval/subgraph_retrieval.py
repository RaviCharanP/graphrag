"""
subgraph_retrieval.py
---------------------
Retrieves relevant subgraphs from Neo4j for a given query.

Fixes in this version:
1. Better entity extraction from query:
   - spaCy NER (catches standard named entities)
   - Capitalised word extraction (catches spaCy misses like "Ola", "Softbank")
   - Fuzzy matching against Neo4j nodes (handles case variations)

2. Bidirectional graph traversal:
   - Traverses both incoming and outgoing edges
   - Finds "Softbank → BACKED_BY → Ola" when query mentions "Ola"
   - Previously only found outgoing edges — missed reverse relationships

3. Multi-entity path finding:
   - If query mentions two entities, finds paths connecting them specifically
   - More targeted than general neighborhood traversal
"""

import os
import re
import sys
from itertools import combinations
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from dotenv import load_dotenv
from graph.neo4j_client import Neo4jClient
import spacy

load_dotenv()

# ─── spaCy ────────────────────────────────────────────────────────────────────
nlp = spacy.load("en_core_web_sm")

# ─── Config ───────────────────────────────────────────────────────────────────
MAX_HOPS  = 3
MAX_PATHS = 15
MIN_NAME_LEN = 2   # minimum length for capitalised word to be a candidate entity


QUERY_STOPWORDS = {
    "what", "which", "who", "where", "when", "how", "why",
    "is", "are", "was", "were", "has", "have", "had",
    "did", "does", "do", "can", "could", "would", "should",
    "the", "a", "an", "and", "or", "but",
    "in", "on", "at", "to", "for", "of", "by", "from", "that",
    "this", "these", "those", "me", "about", "show", "find",
    "list", "give", "tell", "describe", "explain",
    "news", "latest", "recent", "today", "yesterday",
    "company", "companies", "startup", "startups", "business",
    "work", "works", "working", "collaborate", "collaborates",
    "partner", "partners", "partnership", "partnerships",
    "relationship", "related", "connected", "connection",
    "between", "with", "against", "versus", "vs", "v",
    "lawsuit", "trial", "case", "conflict", "dispute",
    "compare", "comparison", "backed", "funded", "invested",
    "all", "happened", "happen", "happening",
    "january", "jan", "february", "feb", "march", "mar",
    "april", "apr", "may", "june", "jun", "july", "jul",
    "august", "aug", "september", "sep", "sept",
    "october", "oct", "november", "nov", "december", "dec",
}




def _normalise_text(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> list:
    normalised = _normalise_text(text)
    return normalised.split() if normalised else []


def _add_candidate(candidates: list, seen: set, name: str):
    tokens = _tokens(name)
    while tokens and tokens[0] in QUERY_STOPWORDS:
        tokens.pop(0)
    while tokens and tokens[-1] in QUERY_STOPWORDS:
        tokens.pop()

    if not tokens:
        return

    clean_name = " ".join(tokens)
    if all(token.isdigit() for token in tokens):
        return
    if all(token in QUERY_STOPWORDS or token.isdigit() for token in tokens):
        return
    if len(clean_name) < MIN_NAME_LEN or clean_name in QUERY_STOPWORDS:
        return
    if clean_name not in seen:
        candidates.append(clean_name)
        seen.add(clean_name)


def _phrase_candidates_from_query(query: str) -> list:
    raw_tokens = _tokens(query)
    segments = []
    current = []

    for token in raw_tokens:
        if token in QUERY_STOPWORDS:
            if current:
                segments.append(current)
                current = []
        else:
            current.append(token)

    if current:
        segments.append(current)

    candidates = []
    seen = set()
    for segment in segments:
        max_len = min(4, len(segment))
        for size in range(max_len, 0, -1):
            for start in range(0, len(segment) - size + 1):
                _add_candidate(
                    candidates,
                    seen,
                    " ".join(segment[start:start + size])
                )

    return candidates


def _contains_token_sequence(haystack: list, needle: list) -> bool:
    if not haystack or not needle or len(needle) > len(haystack):
        return False
    for i in range(0, len(haystack) - len(needle) + 1):
        if haystack[i:i + len(needle)] == needle:
            return True
    return False


def _entity_matches_node(entity: str, node: str) -> bool:
    entity_tokens = _tokens(entity)
    node_tokens = _tokens(node)

    if not entity_tokens or not node_tokens:
        return False
    if entity_tokens == node_tokens:
        return True
    if len(entity_tokens) == 1:
        return entity_tokens[0] in node_tokens
    return _contains_token_sequence(node_tokens, entity_tokens)


def _path_entity_match_count(path: dict, entities: list) -> int:
    matched = set()
    for entity in entities:
        entity_key = _normalise_text(entity)
        if entity_key and any(
            _entity_matches_node(entity, node)
            for node in path.get("nodes", [])
        ):
            matched.add(entity_key)
    return len(matched)


def _filter_connecting_paths(paths: list, matched_nodes: list) -> list:
    return [
        path for path in paths
        if _path_entity_match_count(path, matched_nodes) >= 2
    ]





def _suppress_redundant_nodes(nodes: list) -> list:
    unique = []
    seen = set()
    for node in nodes:
        key = _normalise_text(node)
        if key and key not in seen:
            unique.append(node)
            seen.add(key)

    result = []
    token_sets = [(node, set(_tokens(node))) for node in unique]

    for node, node_tokens in token_sets:
        is_fragment = False
        for other, other_tokens in token_sets:
            if node == other or len(other_tokens) <= len(node_tokens):
                continue
            if node_tokens.issubset(other_tokens):
                is_fragment = True
                break
        if not is_fragment:
            result.append(node)

    return result


def extract_query_entities(query: str) -> list:
    """
    Extract entity candidates from query using two methods:

    Method 1: spaCy NER
        Catches standard named entities spaCy knows about.

    Method 2: Capitalised word extraction
        Catches entities spaCy misses — company names, product names,
        people names that aren't in spaCy's vocabulary.
        e.g. "Ola", "Softbank", "Mapbox", "Maluuba"

    Returns deduplicated list of candidate strings.
    """
    candidates = []
    seen       = set()

    # ── Method 1: spaCy NER ───────────────────────────────────────────────────
    doc = nlp(query)
    for ent in doc.ents:
        if ent.label_ in ("ORG", "PERSON", "PRODUCT", "GPE", "NORP"):
            _add_candidate(candidates, seen, ent.text.strip())

    for phrase in _phrase_candidates_from_query(query):
        _add_candidate(candidates, seen, phrase)

    # ── Method 2: Capitalised words spaCy missed ──────────────────────────────
    # Split on spaces and punctuation
    tokens = re.split(r"[\s,\.\?!;:]+", query)
    for token in tokens:
        token = token.strip("\"'()[]")
        # Check if starts with capital letter and is long enough
        if len(token) >= MIN_NAME_LEN and token[0].isupper():
            _add_candidate(candidates, seen, token)

    # ── Method 3: Extract multi-word capitalised phrases ──────────────────────
    # Catches "Softbank Vision Fund", "Google DeepMind" etc
    multi_word = re.findall(
        r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b',
        query
    )
    for phrase in multi_word:
        _add_candidate(candidates, seen, phrase)

    return candidates


def find_graph_nodes(client: Neo4jClient, entity_names: list, query: str = "") -> list:
    matched = []
    seen    = set()

    all_candidates = list(entity_names)

    if query and not all_candidates:
        all_candidates = _phrase_candidates_from_query(query)

    for name in all_candidates:
        if not name or len(name) < 2 or _normalise_text(name) in QUERY_STOPWORDS:
            continue

        name_tokens = _tokens(name)
        if (
            len(name_tokens) == 1
            and any(
                name_tokens[0] in _tokens(node) and len(_tokens(node)) > 1
                for node in matched
            )
        ):
            continue

        # Always try exact match first
        result = client.run("""
            MATCH (n:Entity)
            WHERE toLower(n.name) = toLower($name)
            RETURN n.name as name, n.type as type
            LIMIT 1
        """, {"name": name})

        if result:
            node_name = result[0]["name"]
            if node_name not in seen:
                matched.append(node_name)
                seen.add(node_name)

        # Resolve short person-name fragments like "elon" or "altman" to
        # fuller graph nodes, while requiring token boundaries so "sam" does
        # not match "Samsung".
        if len(name_tokens) == 1 and len(name_tokens[0]) >= 3:
            token_matches = client.run("""
                MATCH (n:Entity)
                WHERE toLower(n.name) CONTAINS toLower($name)
                RETURN n.name as name, n.type as type
                ORDER BY size(n.name) ASC
                LIMIT 10
            """, {"name": name})

            for r in token_matches:
                node_name = r["name"]
                node_type = (r.get("type") or "").upper()
                if not _entity_matches_node(name, node_name):
                    continue
                if node_type == "PERSON" and len(_tokens(node_name)) > 1:
                    if node_name not in seen:
                        matched.append(node_name)
                        seen.add(node_name)
                    break

            if result:
                continue

        elif result:
            continue

        # Only use contains for longer names (5+ chars)
        # Short words like "ola" cause too many false matches with contains
        if len(name) >= 5:
            result = client.run("""
                MATCH (n:Entity)
                WHERE toLower(n.name) CONTAINS toLower($name)
                RETURN n.name as name, n.type as type
                ORDER BY size(n.name) ASC
                LIMIT 2
            """, {"name": name})

            for r in result:
                node_name = r["name"]
                if node_name not in seen:
                    matched.append(node_name)
                    seen.add(node_name)

    return _suppress_redundant_nodes(matched)

def find_direct_path(client: Neo4jClient,
                     entity_a: str, entity_b: str) -> list:
                    #  allowed_relations: set = None,
                    #  strict: bool = False) -> list:
    """
    Find direct paths between two specific entities.
    Used when query mentions two entities — finds their connection.
    Bidirectional — finds paths in either direction.
    """
    result = client.run("""
        MATCH path = (a:Entity)-[rels:RELATES*1..3]-(b:Entity)
        WHERE toLower(a.name) = toLower($entity_a)
          AND toLower(b.name) = toLower($entity_b)
        WITH path, a, b, rels,
             length(path) as hops,
             [r in rels | r.confidence] as confidences,
             [r in rels | r.relation] as relations,
             [n in nodes(path) | n.name] as node_names,
             [r in rels | coalesce(r.article_title, '')] as article_titles
        RETURN node_names, relations, confidences, article_titles, hops
        ORDER BY hops ASC
        LIMIT 10
    """, {"entity_a": entity_a, "entity_b": entity_b})

    return _format_paths(result)




def traverse_subgraph(client: Neo4jClient,start_node: str) -> list:
                    
    """
    Traverse graph BIDIRECTIONALLY from start_node up to MAX_HOPS.
    Bidirectional means it finds BOTH:
    - Ola → invested_in → X  (outgoing)
    - Softbank → backed_by → Ola  (incoming — previously missed)
    """
    result = client.run("""
        MATCH path = (start:Entity {name: $start})-[rels:RELATES*1..3]-(end:Entity)
        WHERE start <> end
        WITH path, start, end, rels,
             length(path) as hops,
             [r in rels | r.confidence] as confidences,
             [r in rels | r.relation] as relations,
             [n in nodes(path) | n.name] as node_names,
             [r in rels | coalesce(r.article_title, '')] as article_titles
        RETURN node_names, relations, confidences, article_titles, hops,
               end.name as end_node, end.type as end_type
        ORDER BY hops ASC
        LIMIT 50
    """, {"start": start_node})
    
    return _format_paths(result)




def _format_paths(results: list) -> list:
    """Format raw Neo4j results into path dicts."""
    paths      = []
    seen_chains = set()

    for r in results:
        node_names     = r.get("node_names",    [])
        relations      = r.get("relations",     [])
        confidences    = r.get("confidences",   [])
        article_titles = r.get("article_titles",[])
        hops           = r.get("hops", 1)

        # Build readable chain
        chain_parts = []
        for i, node in enumerate(node_names):
            chain_parts.append(node)
            if i < len(relations):
                chain_parts.append(f"→ {relations[i]} →")

        chain = " ".join(chain_parts)

        if chain in seen_chains:
            continue
        seen_chains.add(chain)

        avg_conf  = sum(confidences) / len(confidences) if confidences else 0.5
        hop_score = 1.0 / hops
        score     = round(avg_conf * hop_score, 4)

        sources = list(set([
            t for t in article_titles
            if t and len(t) > 5
        ]))

        paths.append({
            "chain":      chain,
            "nodes":      node_names,
            "relations":  relations,
            "hops":       hops,
            "score":      score,
            "confidence": avg_conf,
            "sources":    sources,
            "end_node":   node_names[-1] if node_names else "",
        })

    paths.sort(key=lambda x: x["score"], reverse=True)
    return paths[:MAX_PATHS]


def retrieve_subgraph(query: str) -> dict:
    """
    Main entry point.
    Takes user query → returns relevant subgraph paths.
    """
    client = Neo4jClient()

    try:


        # Step 1: Extract entities from query
        query_entities = extract_query_entities(query)

        # Step 2: Find matching nodes in graph
        matched_nodes = find_graph_nodes(client, query_entities, query)

        if not matched_nodes:
            return {
                "query_entities": query_entities,
                "matched_nodes":  [],
    
            }

        # Step 3: If two+ entities matched — find direct connecting paths FIRST
        all_paths = []

        if len(matched_nodes) >= 2:
            for entity_a, entity_b in combinations(matched_nodes[:4], 2):
                direct = find_direct_path(client,entity_a,entity_b)
                for p in direct:
                    p["score"] = p["score"] + 10
                    p["direct_connection"] = True
                all_paths.extend(direct)

            all_paths = _filter_connecting_paths(all_paths, matched_nodes)
        else:
            for node in matched_nodes[:3]:
                paths = traverse_subgraph(client,node)

                all_paths.extend(paths)

        # Deduplicate and sort
        seen   = set()
        unique = []
        for p in all_paths:
            if p["chain"] not in seen:
                seen.add(p["chain"])
                unique.append(p)

        unique.sort(key=lambda x: x["score"], reverse=True)
        top_paths = unique[:MAX_PATHS]

        # Build summary
        if top_paths:
            summary = (
                f"Found {len(top_paths)} reasoning paths "
                f"from {len(matched_nodes)} entities. "
                f"Best: {top_paths[0]['chain']}"
            )
        else:
            summary= "Entities found in graph but no traversable paths."
            

        return {
            "query_entities": query_entities,
            "matched_nodes":  matched_nodes,
            "paths":          top_paths,

            "summary":        summary
        }

    finally:
        client.close()


if __name__ == "__main__":
    test_queries = [
        "is ola backed by softbank",
        "What companies does Microsoft work with?",
        "What is Softbank investing in?",
        "Which companies compete with Google Maps?",
        "Is there a connection between Intel and Mapbox?",
    ]

    for query in test_queries:
        print(f"\n{'='*65}")
        print(f"Query: {query}")
        print(f"{'='*65}")

        result = retrieve_subgraph(query)

        print(f"Entities extracted : {result['query_entities']}")
        print(f"Matched in graph   : {result['matched_nodes']}")
        print(f"Paths found        : {len(result['paths'])}")

        for i, path in enumerate(result["paths"][:3]):
            print(f"\n  [{i+1}] {path['hops']}-hop | score: {path['score']}")
            print(f"       {path['chain']}")
            if path["sources"]:
                print(f"       Source: {path['sources'][0][:70]}")
