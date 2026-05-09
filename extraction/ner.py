"""
ner.py
------
Runs spaCy NER on articles stored in MongoDB.
Extracts entities and maps them to the 6 node types in our graph schema.
Saves results back to MongoDB and marks ner_done: True.

Run after fetch_articles.py.
Safe to rerun - skips already processed articles.
"""

import os
import re
from dotenv import load_dotenv
from pymongo import MongoClient
import spacy
from tqdm import tqdm

load_dotenv()

# ─── MongoDB Setup ────────────────────────────────────────────────────────────
client = MongoClient(os.getenv("MONGODB_URI"))
db     = client["graphrag"]
collection = db["articles"]

# ─── Load spaCy Model ─────────────────────────────────────────────────────────
print("Loading spaCy model...")
nlp = spacy.load("en_core_web_sm")
print("spaCy model loaded.")

# ─── Known Investment Firms ───────────────────────────────────────────────────
# spaCy tags these as ORG — we need to disambiguate them
INVESTMENT_FIRMS = {
    "sequoia", "sequoia capital", "andreessen horowitz", "a16z",
    "softbank", "softbank vision fund", "tiger global", "tiger global management",
    "kleiner perkins", "benchmark", "greylock", "accel", "accel partners",
    "general catalyst", "lightspeed", "lightspeed venture partners",
    "khosla ventures", "founders fund", "yc", "y combinator",
    "insight partners", "coatue", "dragoneer", "bessemer",
    "bessemer venture partners", "first round capital", "index ventures",
    "spark capital", "union square ventures", "redpoint ventures",
    "battery ventures", "neo", "neo capital", "gv", "google ventures",
    "microsoft ventures", "intel capital", "qualcomm ventures",
    "salesforce ventures", "blackrock", "fidelity", "vanguard",
    "ark invest", "ark innovation"
}

# ─── Known Technology Terms ───────────────────────────────────────────────────
# spaCy has no TECHNOLOGY label — we maintain this list manually
TECHNOLOGY_TERMS = {
    "gpt-4", "gpt-3", "gpt-3.5", "gpt4", "gpt3", "gpt",
    "chatgpt", "claude", "gemini", "bard", "llama", "llama2", "llama 2",
    "bert", "transformer", "cuda", "tensorflow", "pytorch",
    "stable diffusion", "dall-e", "dall e", "midjourney",
    "whisper", "codex", "copilot", "github copilot",
    "large language model", "llm", "generative ai",
    "reinforcement learning", "rlhf", "diffusion model",
    "neural network", "deep learning", "machine learning",
    "computer vision", "natural language processing", "nlp",
    "autonomous driving", "self-driving", "autopilot",
    "h100", "a100", "v100", "tpu", "gpu", "arm architecture",
    "risc-v", "5g", "6g", "quantum computing",
}

# ─── Known Regulations ────────────────────────────────────────────────────────
REGULATION_TERMS = {
    "eu ai act", "ai act", "gdpr", "ccpa", "hipaa",
    "us ai executive order", "ai executive order", "executive order on ai",
    "digital markets act", "dma", "digital services act", "dsa",
    "ftc act", "sherman act", "antitrust", "cfius",
    "national ai initiative", "chips act", "chips and science act",
}

# ─── Entity Stopwords ─────────────────────────────────────────────────────────
# Generic words spaCy incorrectly tags as entities
ENTITY_STOPWORDS = {
    "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "january", "february", "march", "april",
    "may", "june", "july", "august", "september", "october",
    "november", "december", "reuters", "associated press", "ap",
    "bloomberg", "cnn", "bbc", "techcrunch", "the verge", "wired",
    "ceo", "cto", "cfo", "coo", "president", "director", "chairman",
    "founder", "co-founder", "vice president", "vp", "svp", "evp",
    "subscribe", "newsletter", "click", "read more", "advertisement",
    "inc", "corp", "llc", "ltd", "co", "the company", "the firm",
    "investors", "analysts", "officials", "sources", "spokesperson",
}

# ─── Batch Size ───────────────────────────────────────────────────────────────
BATCH_SIZE = 50
# Process only first N words of article — front-loaded with key entities
MAX_WORDS = 1000


def normalise_name(name: str) -> str:
    """
    Light normalisation for entity names.
    Heavy normalisation happens in graph_builder.py.
    """
    # Strip whitespace
    name = name.strip()
    # Remove possessives
    name = re.sub(r"'s$|'s$", "", name)
    # Remove trailing punctuation
    name = name.strip(".,;:!?\"'")
    # Title case
    name = name.title()
    # Collapse multiple spaces
    name = re.sub(r"\s+", " ", name)
    return name.strip()


def classify_entity(text: str, spacy_label: str) -> str:
    """
    Map spaCy entity label to our 6 node types.
    Returns None if entity should be skipped.
    """
    text_lower = text.lower().strip()

    # Check regulation terms first
    if any(reg in text_lower for reg in REGULATION_TERMS):
        return "Regulation"

    # Check technology terms
    if any(tech in text_lower for tech in TECHNOLOGY_TERMS):
        return "Technology"

    # Check investment firms
    if text_lower in INVESTMENT_FIRMS or any(firm in text_lower for firm in INVESTMENT_FIRMS):
        return "InvestmentFirm"

    # Map spaCy labels
    if spacy_label == "PERSON":
        return "Person"

    if spacy_label == "PRODUCT":
        return "Product"

    if spacy_label in ("ORG",):
        return "Company"

    if spacy_label == "LAW":
        return "Regulation"

    # Skip everything else
    return None


def is_valid_entity(name: str) -> bool:
    """
    Filter out garbage entities spaCy commonly extracts.
    """
    if not name or len(name) < 3:
        return False

    # Skip purely numeric
    if re.match(r"^\d+$", name):
        return False

    # Skip if in stopwords
    if name.lower().strip() in ENTITY_STOPWORDS:
        return False

    # Skip if contains only special characters
    if re.match(r"^[^a-zA-Z]+$", name):
        return False

    # Skip very long entities (likely extraction error)
    if len(name.split()) > 6:
        return False

    return True


def truncate_to_words(text: str, max_words: int) -> str:
    """Truncate article to first N words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def extract_entities_from_doc(doc) -> list:
    """
    Extract and classify entities from a spaCy doc.
    Returns list of entity dicts.
    """
    entities = []
    seen_names = set()

    for ent in doc.ents:
        raw_name  = ent.text
        norm_name = normalise_name(raw_name)

        # Skip invalid entities
        if not is_valid_entity(norm_name):
            continue

        # Skip duplicates within same article
        if norm_name.lower() in seen_names:
            continue

        # Classify to our node types
        node_type = classify_entity(norm_name, ent.label_)
        if node_type is None:
            continue

        entities.append({
            "name":      norm_name,
            "type":      node_type,
            "raw_text":  raw_name,
            "spacy_label": ent.label_
        })

        seen_names.add(norm_name.lower())

    return entities


def process_batch(batch: list) -> int:
    """
    Process a batch of articles through spaCy NER.
    Returns number of articles successfully processed.
    """
    # Prepare texts — truncate to MAX_WORDS for speed
    texts = [
        truncate_to_words(article.get("content", ""), MAX_WORDS)
        for article in batch
    ]

    # Run spaCy on all texts simultaneously
    docs = list(nlp.pipe(texts, batch_size=BATCH_SIZE))

    processed = 0

    for article, doc in zip(batch, docs):
        entities = extract_entities_from_doc(doc)

        # Update MongoDB
        collection.update_one(
            {"_id": article["_id"]},
            {
                "$set": {
                    "entities": entities,
                    "processing_status.ner_done": True
                }
            }
        )
        processed += 1

    return processed


def main():
    print("=" * 60)
    print("GraphRAG - NER Pipeline")
    print("=" * 60)

    # Count articles needing NER
    total_pending = collection.count_documents({
        "processing_status.ner_done": False
    })

    print(f"\n📄 Articles pending NER: {total_pending}")

    if total_pending == 0:
        print("✅ All articles already processed. Nothing to do.")
        print_stats()
        return

    # ─── Process in Batches ───────────────────────────────────────────────────
    processed_total  = 0
    entity_counts    = []

    progress = tqdm(total=total_pending, desc="Processing articles", unit=" articles")

    while True:
        # Fetch next batch of unprocessed articles
        batch = list(
            collection.find(
                {"processing_status.ner_done": False},
                {"_id": 1, "content": 1, "title": 1}
            ).limit(BATCH_SIZE)
        )

        if not batch:
            break

        # Process batch
        count = process_batch(batch)
        processed_total += count
        progress.update(count)

        # Track entity counts for stats
        for article in batch:
            updated = collection.find_one(
                {"_id": article["_id"]},
                {"entities": 1}
            )
            if updated:
                entity_counts.append(len(updated.get("entities", [])))

    progress.close()

    # ─── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("✅ NER Complete")
    print("=" * 60)
    print(f"  Articles processed  : {processed_total}")

    if entity_counts:
        avg = sum(entity_counts) / len(entity_counts)
        print(f"  Avg entities/article: {avg:.1f}")
        print(f"  Max entities        : {max(entity_counts)}")
        print(f"  Min entities        : {min(entity_counts)}")
        print(f"  Articles with 0 ents: {entity_counts.count(0)}")

    print("=" * 60)
    print_stats()


def print_stats():
    """Print entity type breakdown across all articles."""
    pipeline = [
        {"$unwind": "$entities"},
        {"$group": {
            "_id":   "$entities.type",
            "count": {"$sum": 1}
        }},
        {"$sort": {"count": -1}}
    ]

    results = list(collection.aggregate(pipeline))

    if not results:
        return

    print(f"\n📊 Entity Type Breakdown:")
    for r in results:
        print(f"  {r['_id']:<20} : {r['count']:,}")


if __name__ == "__main__":
    main()