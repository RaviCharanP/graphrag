"""
rss_scraper.py
--------------
Scrapes tech/AI news articles from RSS feeds with pagination.
Uses title + description as content fallback when full article fetch fails.
Stores articles in MongoDB using same schema as fetch_articles.py.

Run repeatedly to collect more articles — safe to rerun.
Skips already stored URLs automatically.

Install dependencies:
    pip install feedparser newspaper3k requests
"""

import os
import re
import time
import hashlib
from datetime import datetime
from dotenv import load_dotenv
from pymongo import MongoClient, ASCENDING
import feedparser

load_dotenv()

# ─── MongoDB Setup ────────────────────────────────────────────────────────────
client     = MongoClient(os.getenv("MONGODB_URI"))
db         = client["graphrag"]
collection = db["articles"]

collection.create_index([("url_hash",          ASCENDING)], unique=True)
collection.create_index([("processing_status", ASCENDING)])

# ─── Target RSS Feeds with Pagination ────────────────────────────────────────
RSS_FEEDS = [
    # TechCrunch — startup funding, acquisitions, AI news
    {"url": "https://techcrunch.com/feed/",           "source": "techcrunch.com",       "label": "TechCrunch P1"},
    {"url": "https://techcrunch.com/feed/?paged=2",   "source": "techcrunch.com",       "label": "TechCrunch P2"},
    {"url": "https://techcrunch.com/feed/?paged=3",   "source": "techcrunch.com",       "label": "TechCrunch P3"},
    {"url": "https://techcrunch.com/feed/?paged=4",   "source": "techcrunch.com",       "label": "TechCrunch P4"},
    {"url": "https://techcrunch.com/feed/?paged=5",   "source": "techcrunch.com",       "label": "TechCrunch P5"},

    # VentureBeat — AI/ML focused, funding rounds, enterprise tech
    {"url": "https://venturebeat.com/feed/",          "source": "venturebeat.com",      "label": "VentureBeat P1"},
    {"url": "https://venturebeat.com/feed/?paged=2",  "source": "venturebeat.com",      "label": "VentureBeat P2"},
    {"url": "https://venturebeat.com/feed/?paged=3",  "source": "venturebeat.com",      "label": "VentureBeat P3"},
    {"url": "https://venturebeat.com/feed/?paged=4",  "source": "venturebeat.com",      "label": "VentureBeat P4"},
    {"url": "https://venturebeat.com/feed/?paged=5",  "source": "venturebeat.com",      "label": "VentureBeat P5"},

    # Ars Technica — tech news, company news
    {"url": "https://feeds.arstechnica.com/arstechnica/index",         "source": "arstechnica.com",      "label": "Ars Technica"},
    {"url": "https://feeds.arstechnica.com/arstechnica/technology-lab","source": "arstechnica.com",      "label": "Ars Technica Tech"},

    # MIT Technology Review — AI research, tech business
    {"url": "https://www.technologyreview.com/feed/",  "source": "technologyreview.com", "label": "MIT Tech Review"},

    # The Register — enterprise tech, company news
    {"url": "https://www.theregister.com/headlines.atom", "source": "theregister.com",  "label": "The Register"},

    # ZDNet — enterprise tech, company partnerships
    {"url": "https://www.zdnet.com/news/rss.xml",      "source": "zdnet.com",           "label": "ZDNet"},
]

# ─── Config ───────────────────────────────────────────────────────────────────
FETCH_DELAY           = 1     # seconds between article fetches
MIN_CONTENT_WORDS     = 30    # minimum words to store article
MAX_ARTICLES_PER_FEED = 50    # max articles per feed per run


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
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fetch_full_article(url: str) -> str:
    """
    Attempt to fetch full article text using newspaper3k.
    Returns empty string on any failure — caller handles fallback.
    """
    try:
        from newspaper import Article
        article = Article(url, request_timeout=10)
        article.download()
        article.parse()
        text = article.text.strip()
        return text if len(text.split()) >= MIN_CONTENT_WORDS else ""
    except Exception:
        return ""


def parse_rss_date(entry) -> dict:
    """Parse date from RSS entry. Falls back to today if unavailable."""
    try:
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            t = entry.published_parsed
            return {"year": t.tm_year, "month": t.tm_mon, "day": t.tm_mday, "raw": entry.get("published", "")}
        if hasattr(entry, "updated_parsed") and entry.updated_parsed:
            t = entry.updated_parsed
            return {"year": t.tm_year, "month": t.tm_mon, "day": t.tm_mday, "raw": entry.get("updated", "")}
    except Exception:
        pass
    now = datetime.utcnow()
    return {"year": now.year, "month": now.month, "day": now.day, "raw": "unknown"}


def scrape_feed(feed_config: dict) -> dict:
    """Scrape one RSS feed and store new articles in MongoDB."""
    label  = feed_config["label"]
    url    = feed_config["url"]
    source = feed_config["source"]

    stats = {"label": label, "stored": 0, "skipped": 0, "failed": 0, "too_short": 0}

    # Parse RSS feed
    try:
        feed    = feedparser.parse(url)
        entries = feed.entries[:MAX_ARTICLES_PER_FEED]
    except Exception as e:
        print(f"  ❌ {label}: Feed fetch failed — {e}")
        return stats

    if not entries:
        print(f"  ⚠️  {label}: No entries found")
        return stats

    print(f"  📡 {label}: {len(entries)} entries found")

    for entry in entries:
        title       = clean_text(entry.get("title",   ""))
        description = clean_text(entry.get("summary", ""))
        article_url = entry.get("link", "")

        if not title or not article_url:
            stats["failed"] += 1
            continue

        # Skip duplicates by URL
        url_hash = get_url_hash(article_url)
        if collection.find_one({"url_hash": url_hash}):
            stats["skipped"] += 1
            continue

        # Skip duplicates by title
        title_hash = get_title_hash(title)
        if collection.find_one({"title_hash": title_hash}):
            stats["skipped"] += 1
            continue

        # Try fetching full article — fall back to title + description
        time.sleep(FETCH_DELAY)
        content = fetch_full_article(article_url)

        # Fallback: build content from title + description
        if not content or len(content.split()) < MIN_CONTENT_WORDS:
            content = f"{title}. {description}"

        # Final length check
        if len(content.split()) < MIN_CONTENT_WORDS:
            stats["too_short"] += 1
            continue

        date_info = parse_rss_date(entry)

        doc = {
            "url_hash":    url_hash,
            "title_hash":  title_hash,
            "title":       title,
            "description": description,
            "content":     clean_text(content),
            "source":      source,
            "url":         article_url,
            "published_date": date_info,
            "word_count":  len(content.split()),

            "processing_status": {
                "ner_done":          False,
                "triples_extracted": False,
                "graph_inserted":    False,
                "embedded":          False,
            },

            "entities": [],
            "triples":  [],
            "chunks":   [],

            "ingested_at": datetime.utcnow().isoformat(),
            "data_source": "rss"
        }

        try:
            collection.insert_one(doc)
            stats["stored"] += 1
        except Exception:
            stats["skipped"] += 1

    return stats


def main():
    print("=" * 60)
    print("GraphRAG - RSS News Scraper v2")
    print("=" * 60)

    existing = collection.count_documents({})
    print(f"\n📦 Articles currently in MongoDB : {existing}")
    print(f"🔗 Target feeds                  : {len(RSS_FEEDS)}")
    print(f"📰 Max per feed                  : {MAX_ARTICLES_PER_FEED}")
    print(f"📝 Min content words             : {MIN_CONTENT_WORDS}")
    print()

    all_stats  = []
    total_new  = 0

    for feed_config in RSS_FEEDS:
        stats = scrape_feed(feed_config)
        all_stats.append(stats)
        total_new += stats["stored"]

    # ─── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("✅ Scraping Complete")
    print("=" * 60)

    for s in all_stats:
        if s["stored"] > 0 or s["failed"] > 0:
            print(f"  {s['label']:<22} stored:{s['stored']:>3}  skipped:{s['skipped']:>3}  short:{s['too_short']:>3}  failed:{s['failed']:>3}")

    print(f"\n  Total new articles : {total_new}")
    print(f"  Total in MongoDB   : {collection.count_documents({})}")
    print("=" * 60)

    if total_new > 0:
        print("\n⚡ Run pipeline on new articles:")
        print("  python extraction/ner.py")
        print("  python extraction/triple_extractor.py")
        print("  python graph/graph_builder.py")
        print("  python vector/embeddings.py")
    else:
        print("\n💡 No new articles found.")
        print("   Try running again tomorrow when feeds refresh.")
        print("   Or add more feed URLs to RSS_FEEDS list.")


if __name__ == "__main__":
    main()