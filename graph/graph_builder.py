"""
graph_builder.py
----------------
Reads extracted triples from MongoDB and builds the
knowledge graph in Neo4j.

Creates nodes for entities and edges for relationships.
Uses MERGE to prevent duplicate nodes.
Stores article_id on each relationship for traceability.

Run after triple_extractor.py.
Safe to rerun - MERGE handles duplicates automatically.
"""

import os
import re
from dotenv import load_dotenv
from pymongo import MongoClient
from tqdm import tqdm
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from neo4j_client import Neo4jClient

load_dotenv()

# ─── MongoDB Setup ────────────────────────────────────────────────────────────
mongo_client = MongoClient(os.getenv("MONGODB_URI"))
db           = mongo_client["graphrag"]
collection   = db["articles"]

# Use the normal triples field by default. Set TRIPLES_FIELD=triples_v2 only
# if you deliberately run a separate comparison extraction.
TRIPLES_FIELD = os.getenv("TRIPLES_FIELD", "triples")

# ─── Suffixes to strip for entity normalisation ───────────────────────────────
STRIP_SUFFIXES = [
    " group corp", " group inc", " group llc", " group ltd",
    " corporation", " incorporated", " limited", " holdings",
    " technologies", " technology", " solutions", " systems",
    " corp", " inc", " llc", " ltd", " co", " group",
    " ai", " labs"
]


def normalise_entity_name(name: str) -> str:
    """
    Normalise entity name for consistent graph nodes.
    Strips common corporate suffixes and normalises case.
    """
    name = name.strip().title()

    name_lower = name.lower()
    for suffix in STRIP_SUFFIXES:
        if name_lower.endswith(suffix):
            name = name[:len(name) - len(suffix)].strip()
            name_lower = name.lower()
            break

    # Remove possessives
    name = re.sub(r"'S$|'S$", "", name, flags=re.IGNORECASE).strip()

    return name


def setup_indexes(client: Neo4jClient):
    """Create indexes for fast node lookup."""
    indexes = [
        "CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)",
        "CREATE INDEX company_name IF NOT EXISTS FOR (n:Company) ON (n.name)",
        "CREATE INDEX person_name IF NOT EXISTS FOR (n:Person) ON (n.name)",
        "CREATE INDEX product_name IF NOT EXISTS FOR (n:Product) ON (n.name)",
    ]
    for idx in indexes:
        try:
            client.run(idx)
        except Exception:
            pass
    print("✅ Neo4j indexes created")


def clear_graph(client: Neo4jClient):
    """Clear all nodes and relationships — use carefully."""
    client.run("MATCH (n) DETACH DELETE n")
    print("🗑️  Graph cleared")


def insert_triple(client: Neo4jClient, triple: dict, article_title: str = ""):
    """
    Insert a single triple into Neo4j.
    Uses MERGE to prevent duplicate nodes.
    Creates relationship with metadata.
    """
    subject      = normalise_entity_name(triple["subject"])
    obj          = normalise_entity_name(triple["object"])
    relation     = triple["relation"]
    subject_type = triple.get("subject_type", "Company")
    object_type  = triple.get("object_type",  "Company")
    confidence   = float(triple.get("confidence", 0.0))
    article_id   = triple.get("article_id", "")

    if not subject or not obj or subject == obj:
        return False

    # Use MERGE to create or match existing nodes
    # Dynamic labels require APOC in Neo4j — use workaround with base label + type property
    query = """
    MERGE (s:Entity {name: $subject})
    ON CREATE SET s.type = $subject_type, s.created = timestamp()
    ON MATCH SET  s.type = CASE WHEN s.type IS NULL THEN $subject_type ELSE s.type END

    MERGE (o:Entity {name: $object})
    ON CREATE SET o.type = $object_type, o.created = timestamp()
    ON MATCH SET  o.type = CASE WHEN o.type IS NULL THEN $object_type ELSE o.type END

    MERGE (s)-[r:RELATES {relation: $relation, article_id: $article_id}]->(o)
    ON CREATE SET
        r.confidence   = $confidence,
        r.relation     = $relation,
        r.article_id   = $article_id,
        r.article_title = $article_title,
        r.created      = timestamp()
    """

    try:
        client.run(query, {
            "subject":       subject,
            "subject_type":  subject_type,
            "object":        obj,
            "object_type":   object_type,
            "relation":      relation,
            "confidence":    confidence,
            "article_id":    article_id,
            "article_title": article_title[:200]
        })
        return True
    except Exception as e:
        print(f"\n  ⚠️ Insert failed: {e}")
        return False


def main():
    print("=" * 60)
    print("GraphRAG - Graph Builder")
    print(f"Triple field: {TRIPLES_FIELD}")
    print("=" * 60)

    # Connect to Neo4j
    neo4j = Neo4jClient()
    try:
        neo4j.verify()
        print("✅ Neo4j connected")
    except Exception as e:
        print(f"❌ Neo4j connection failed: {e}")
        return

    # Setup indexes
    setup_indexes(neo4j)

    graph_status_field = f"processing_status.graph_inserted_from_{TRIPLES_FIELD}"

    # Count articles with triples that have not already been inserted
    articles_with_triples = list(
        collection.find(
            {
                TRIPLES_FIELD: {
                    "$exists": True,
                    "$type": "array",
                    "$ne": []
                },
                "$or": [
                    {graph_status_field: {"$exists": False}},
                    {graph_status_field: False}
                ]
            },
            {"_id": 1, "title": 1, TRIPLES_FIELD: 1}
        )
    )

    total_articles = len(articles_with_triples)
    print(f"\n📄 Articles pending graph insert : {total_articles}")

    if total_articles == 0:
        print("No pending triples to insert.")
        print_graph_stats(neo4j)
        neo4j.close()
        return

    # Count total triples
    total_triples_count = sum(len(a.get(TRIPLES_FIELD, [])) for a in articles_with_triples)
    print(f"🔗 Total triples to insert: {total_triples_count}")

    # ─── Insert Triples ───────────────────────────────────────────────────────
    inserted  = 0
    failed    = 0
    skipped   = 0

    progress = tqdm(articles_with_triples, desc="Building graph", unit=" articles")

    for article in progress:
        title   = article.get("title", "")
        triples = article.get(TRIPLES_FIELD, [])

        for triple in triples:
            success = insert_triple(neo4j, triple, title)
            if success:
                inserted += 1
            else:
                failed += 1

        progress.set_postfix({"inserted": inserted, "failed": failed})

    # Mark articles as graph inserted in MongoDB
    for article in articles_with_triples:
        collection.update_one(
            {"_id": article["_id"]},
            {"$set": {graph_status_field: True}}
        )

    # ─── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("✅ Graph Building Complete")
    print("=" * 60)
    print(f"  Triples inserted : {inserted}")
    print(f"  Failed           : {failed}")

    print_graph_stats(neo4j)
    neo4j.close()


def print_graph_stats(client: Neo4jClient):
    """Print current graph statistics."""
    node_count = client.run("MATCH (n) RETURN count(n) as count")[0]["count"]
    edge_count = client.run("MATCH ()-[r]->() RETURN count(r) as count")[0]["count"]

    print(f"\n📊 Neo4j Graph Stats:")
    print(f"  Total nodes        : {node_count}")
    print(f"  Total relationships: {edge_count}")

    # Node type breakdown
    type_counts = client.run("""
        MATCH (n:Entity)
        RETURN n.type as type, count(n) as count
        ORDER BY count DESC
    """)
    if type_counts:
        print(f"  Node types:")
        for r in type_counts:
            print(f"    {r['type']:<20} : {r['count']}")

    # Relationship type breakdown
    rel_counts = client.run("""
        MATCH ()-[r:RELATES]->()
        RETURN r.relation as relation, count(r) as count
        ORDER BY count DESC
    """)
    if rel_counts:
        print(f"  Relationship types:")
        for r in rel_counts:
            print(f"    {r['relation']:<25} : {r['count']}")


if __name__ == "__main__":
    main()
