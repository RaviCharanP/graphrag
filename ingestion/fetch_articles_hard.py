"""
fetch_articles.py
-----------------
Company-name based article filtering for CC-News.

Core insight: Articles that explicitly mention major tech/business
company names are almost always tech or business news.
Sports, crime, lifestyle, politics articles rarely mention
"Nvidia" or "OpenAI" or "Sequoia Capital".

This approach is:
- Fast: simple string matching, no ML model needed
- Accurate: company names are strong domain signals
- Scalable: runs at full CC-News streaming speed
- Transparent: you know exactly why each article was accepted

Strategy:
- Check title + first 300 chars of content for company names
- Title match = strong signal (weight 2)
- Content match = supporting signal (weight 1)
- Need combined score >= 1 to accept

Target: 1000 articles per run. Run 5 times for 5000 total.
Safe to rerun — skips already stored articles.
"""

import os
import re
import hashlib
from datetime import datetime
from dotenv import load_dotenv
from pymongo import MongoClient, ASCENDING
from datasets import load_dataset
from tqdm import tqdm

load_dotenv()

# ─── MongoDB ──────────────────────────────────────────────────────────────────
client     = MongoClient(os.getenv("MONGODB_URI"))
db         = client["graphrag"]
collection = db["articles"]

collection.create_index([("url_hash",          ASCENDING)], unique=True)
collection.create_index([("processing_status", ASCENDING)])
collection.create_index([("published_date",    ASCENDING)])

# ─── Config ───────────────────────────────────────────────────────────────────
TARGET_COUNT = 1000
MIN_WORDS    = 100   # minimum article length

# ─── Company Names ────────────────────────────────────────────────────────────
# Major tech and business companies that appear frequently in news
# When an article mentions these companies it's almost certainly
# tech or business news — not sports, crime, or lifestyle
#
# Rules for this list:
# 1. Company must be a major tech/business entity
# 2. Name must be specific enough to not false-match
#    (e.g. "Apple" could match unrelated content so we include
#     it but pair it with content checks)
# 3. Covers: Big Tech, AI companies, semiconductors,
#    cloud providers, fintech, major VC firms, major exchanges

COMPANY_NAMES = {

    # ── Core Big Tech ─────────────────────────────────
    "microsoft", "google", "alphabet", "apple", "amazon", "meta",
    "tesla", "netflix","Relanto",

    # ── AI Ecosystem (VERY IMPORTANT) ─────────────────
    "openai", "anthropic", "deepmind",
    "mistral", "cohere", "stability ai",
    "hugging face", "xai", "perplexity",
    "character ai", "aleph alpha",
    "databricks", "together ai",

    # ── Semiconductors (CRITICAL for tech graph) ─────
    "nvidia", "amd", "tsmc", "arm",
    "asml", "applied materials", "lam research",
    "synopsys", "cadence",

    # ── Cloud & Infra ────────────────────────────────
    "aws", "azure", "google cloud",
    "cloudflare", "snowflake", "datadog",
    "splunk", "palantir",

    # ── Dev / AI Tools (VERY IMPORTANT FOR RAG) ──────
    "langchain", "llamaindex",
    "pinecone", "weaviate", "qdrant", "milvus", "chroma",

    # ── Enterprise & SaaS ────────────────────────────
    "salesforce", "adobe", "oracle", "sap",
    "servicenow", "workday", "atlassian",
    "slack", "zoom",

    # ── Platforms / Internet ─────────────────────────
    "linkedin", "tiktok", "bytedance",
    "reddit", "discord", "spotify",
    "uber", "airbnb",

    # ── VC / Startup Ecosystem ───────────────────────
    "sequoia", "andreessen horowitz", "a16z",
    "y combinator", "accel", "benchmark",

    # ── Automotive / AI Mobility ─────────────────────
    "tesla", "waymo", "cruise", "mobileye",

    # ── Asian Tech Giants ────────────────────────────
    "alibaba", "tencent", "baidu", "xiaomi"
}

# ─── Helper: check article mentions a company ─────────────────────────────────

def mentions_company(title: str, content: str) -> tuple:
    """
    Check if article mentions a major company.
    Checks title (strong signal) and first 300 chars of content.
    Returns (bool, matched_company).

    Title match alone is sufficient.
    Content match alone is sufficient.
    """
    title_lower   = title.lower()
    content_lower = content[:300].lower()

    for company in COMPANY_NAMES:
        # Use word boundary matching for short names to avoid false positives
        # e.g. "arm" should not match "farm" or "army"
        if len(company) <= 4:
            # Wrap in spaces for short names
            padded = f" {company} "
            if padded in f" {title_lower} " or padded in f" {content_lower} ":
                return True, company
        else:
            if company in title_lower or company in content_lower:
                return True, company

    return False, None


def get_url_hash(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()


def get_title_hash(title: str) -> str:
    normalized = re.sub(r"\s+", " ", title.lower().strip())
    return hashlib.md5(normalized.encode()).hexdigest()


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^\w\s.,!?;:'\"-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_date(date_raw) -> dict:
    if date_raw is None:
        return None
    try:
        if hasattr(date_raw, "year"):
            return {
                "year":  date_raw.year,
                "month": date_raw.month,
                "day":   date_raw.day,
                "raw":   str(date_raw)
            }
        if isinstance(date_raw, str):
            for fmt, ln in [
                ("%Y-%m-%d", 10), ("%Y/%m/%d", 10),
                ("%Y-%m-%dT%H:%M:%S", 19), ("%Y-%m-%d %H:%M:%S", 19)
            ]:
                try:
                    dt = datetime.strptime(date_raw.strip()[:ln], fmt)
                    return {
                        "year": dt.year, "month": dt.month,
                        "day": dt.day, "raw": date_raw
                    }
                except ValueError:
                    continue
    except Exception:
        pass
    return None


def main():
    print("=" * 60)
    print("GraphRAG - Company-Name Based Article Filter")
    print(f"Companies tracked : {len(COMPANY_NAMES)}")
    print(f"Target            : {TARGET_COUNT} articles")
    print(f"Min words         : {MIN_WORDS}")
    print("=" * 60)

    existing = collection.count_documents({})
    print(f"\nArticles in MongoDB : {existing}")
    print(f"Adding              : {TARGET_COUNT} more\n")

    print("Loading CC-News (streaming)...")
    dataset = load_dataset(
        "cc_news",
        split="train",
        streaming=True,
        trust_remote_code=True
    )

    # ── Counters ──────────────────────────────────────────────────────────────
    stored            = 0
    scanned           = 0
    rejected_company  = 0
    rejected_short    = 0
    rejected_dup      = 0
    company_hits      = {}   # track which companies are mentioned most

    seen_title_hashes = set()
    for doc in collection.find({}, {"title_hash": 1}):
        if "title_hash" in doc:
            seen_title_hashes.add(doc["title_hash"])

    progress = tqdm(dataset, desc="Scanning CC-News", unit=" articles")

    for article in progress:
        scanned += 1

        if stored >= TARGET_COUNT:
            break

        title    = article.get("title",        "") or ""
        content  = article.get("text",         "") or ""
        url      = article.get("url",          "") or ""
        domain   = article.get("domain",       "") or ""
        desc     = article.get("description",  "") or ""
        date_raw = article.get("publish_date",  None)

        # ── Length check ──────────────────────────────────────────────────────
        if len(content.split()) < MIN_WORDS:
            rejected_short += 1
            continue

        # ── Company name check ────────────────────────────────────────────────
        matched, company = mentions_company(title, content)
        if not matched:
            rejected_company += 1
            continue

        # Track company frequency
        company_hits[company] = company_hits.get(company, 0) + 1

        # ── Deduplication ─────────────────────────────────────────────────────
        url_hash   = get_url_hash(url) if url else get_url_hash(title)
        title_hash = get_title_hash(title)

        if title_hash in seen_title_hashes:
            rejected_dup += 1
            continue

        if collection.find_one({"url_hash": url_hash}):
            rejected_dup += 1
            continue

        # ── Store ─────────────────────────────────────────────────────────────
        doc = {
            "url_hash":        url_hash,
            "title_hash":      title_hash,
            "title":           clean_text(title),
            "description":     clean_text(desc),
            "content":         clean_text(content),
            "source":          domain,
            "url":             url,
            "published_date":  parse_date(date_raw),
            "word_count":      len(content.split()),
            "data_source":     "cc_news",
            "matched_company": company,

            "processing_status": {
                "ner_done":          False,
                "triples_extracted": False,
                "graph_inserted":    False,
                "embedded":          False,
            },

            "entities": [],
            "triples":  [],
            "chunks":   [],

            "ingested_at": datetime.utcnow().isoformat()
        }

        try:
            collection.insert_one(doc)
            seen_title_hashes.add(title_hash)
            stored += 1
            progress.set_postfix({
                "stored":  stored,
                "scanned": f"{scanned:,}",
            })
        except Exception:
            rejected_dup += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Ingestion Complete")
    print("=" * 60)
    print(f"  Scanned              : {scanned:,}")
    print(f"  Stored               : {stored}")
    print(f"  Rejected (no company): {rejected_company:,}")
    print(f"  Rejected (short)     : {rejected_short:,}")
    print(f"  Rejected (duplicate) : {rejected_dup:,}")
    print(f"  Total in MongoDB     : {collection.count_documents({})}")

    print(f"\nTop 20 companies matched:")
    for company, count in sorted(
        company_hits.items(), key=lambda x: x[1], reverse=True
    )[:20]:
        bar = "█" * (count // 5)
        print(f"  {company:<35} : {count:>4}  {bar}")

    print(f"\nNext steps:")
    print(f"  1. python audit_articles.py       <- verify quality")
    print(f"  2. python extraction/ner.py")
    print(f"  3. python extraction/triple_extractor.py")
    print(f"  4. python graph/graph_builder.py")
    print(f"  5. python vector/embeddings.py")
    print(f"  6. Run this script again for next 1000 articles")


if __name__ == "__main__":
    main()