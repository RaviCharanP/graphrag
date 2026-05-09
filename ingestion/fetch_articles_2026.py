"""
fetch_articles.py
-----------------
RSS-based article fetcher targeting 2026 tech and tech business news.

Strategy: Source IS the filter.
- Tier 1 feeds: Pure tech news (TechCrunch, VentureBeat, Ars Technica etc)
- Tier 2 feeds: Tech business news (Reuters Tech, CNBC Tech etc)
- Date filter: Jan 1 2026 onwards only
- Content extraction: trafilatura (better than newspaper3k on modern sites)
- Fallback: title + description if full text unavailable

No NLI model. No keyword scoring. No hardcoding beyond feed URLs.
The RSS feed source guarantees domain relevance.

Run daily to accumulate articles.
Target: 50-100 new articles per run.
Safe to rerun — skips already stored URLs.

Install:
    pip install feedparser trafilatura requests
"""

import os
import re
import time
import hashlib
import requests
from datetime import datetime, timezone
from dotenv import load_dotenv
from pymongo import MongoClient, ASCENDING
import feedparser
import trafilatura

load_dotenv()

# ─── MongoDB ──────────────────────────────────────────────────────────────────
client     = MongoClient(os.getenv("MONGODB_URI"))
db         = client["graphrag"]
collection = db["articles"]

collection.create_index([("url_hash",          ASCENDING)], unique=True)
collection.create_index([("processing_status", ASCENDING)])
collection.create_index([("published_date",    ASCENDING)])

# ─── Date Filter — Jan 1 2026 onwards ────────────────────────────────────────
CUTOFF_DATE = datetime(2026, 1, 1, tzinfo=timezone.utc)

# ─── Config ───────────────────────────────────────────────────────────────────
MIN_WORDS          = 80    # minimum words to store article
FETCH_DELAY        = 1.5   # seconds between article fetches — be polite
REQUEST_TIMEOUT    = 15    # seconds before giving up on a URL

# ─── RSS Feeds ────────────────────────────────────────────────────────────────
# Tier 1: Pure Tech News — highest priority
# These publish ONLY tech news — no filtering needed
TIER1_FEEDS = [
    {
        "url":    "https://techcrunch.com/feed/",
        "source": "techcrunch.com",
        "label":  "TechCrunch",
        "tier":   1
    },
    {
        "url":    "https://venturebeat.com/feed/",
        "source": "venturebeat.com",
        "label":  "VentureBeat",
        "tier":   1
    },

    {
        "url":    "https://thenextweb.com/feed/",
        "source": "thenextweb.com",
        "label":  "The Next Web",
        "tier":   1
    },
    {
        "url":    "https://www.technologyreview.com/feed/",
        "source": "technologyreview.com",
        "label":  "MIT Tech Review",
        "tier":   1
    },
]

# Tier 2: Tech Business News — second priority
# Business/finance angle on technology
TIER2_FEEDS = [
    {
        "url":    "https://feeds.reuters.com/reuters/technologyNews",
        "source": "reuters.com",
        "label":  "Reuters Technology",
        "tier":   2
    },
    {
        "url":    "https://www.cnbc.com/id/19854910/device/rss/rss.html",
        "source": "cnbc.com",
        "label":  "CNBC Technology",
        "tier":   2
    },
    {
        "url":    "https://feeds.feedburner.com/entrepreneur/latest",
        "source": "entrepreneur.com",
        "label":  "Entrepreneur",
        "tier":   2
    },
    {
        "url":    "https://www.businessinsider.com/rss",
        "source": "businessinsider.com",
        "label":  "Business Insider",
        "tier":   2
    },
    {
        "url":    "https://fortune.com/feed/",
        "source": "fortune.com",
        "label":  "Fortune",
        "tier":   2
    },
    {
        "url":    "https://www.theregister.com/headlines.atom",
        "source": "theregister.com",
        "label":  "The Register",
        "tier":   2
    },
]

ALL_FEEDS = TIER1_FEEDS + TIER2_FEEDS


# ─── Helper Functions ─────────────────────────────────────────────────────────

def get_url_hash(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()


def get_title_hash(title: str) -> str:
    normalized = re.sub(r"\s+", " ", title.lower().strip())
    return hashlib.md5(normalized.encode()).hexdigest()


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>",           " ", text)
    text = re.sub(r"http\S+|www\S+",    " ", text)
    text = re.sub(r"[^\w\s.,!?;:'\"-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_rss_date(entry) -> dict:
    """
    Parse date from RSS entry.
    Returns dict with year/month/day or None.
    Also returns datetime object for date filtering.
    """
    dt = None

    try:
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            import calendar
            ts = calendar.timegm(entry.published_parsed)
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)

        elif hasattr(entry, "updated_parsed") and entry.updated_parsed:
            import calendar
            ts = calendar.timegm(entry.updated_parsed)
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)

    except Exception:
        pass

    if dt:
        return {
            "datetime": dt,
            "year":     dt.year,
            "month":    dt.month,
            "day":      dt.day,
            "raw":      str(dt)
        }

    return None


def fetch_full_text(url: str) -> str:
    """
    Fetch full article text using trafilatura.
    trafilatura is significantly better than newspaper3k on modern news sites.
    Returns empty string on failure.
    """
    try:
        # Download with trafilatura's built-in fetcher
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return ""

        # Extract main content
        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=False,
            no_fallback=False,
            favor_precision=True,   # prefer precision over recall
        )

        return text.strip() if text else ""

    except Exception:
        return ""


def fetch_with_requests_fallback(url: str) -> str:
    """
    Fallback: use requests + trafilatura if direct fetch fails.
    """
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; GraphRAG-Research-Bot/1.0)"
        }
        response = requests.get(url, timeout=REQUEST_TIMEOUT, headers=headers)
        if response.status_code == 200:
            text = trafilatura.extract(response.text, favor_precision=True)
            return text.strip() if text else ""
    except Exception:
        pass
    return ""


# ─── Feed Scraper ─────────────────────────────────────────────────────────────

def scrape_feed(feed_config: dict, seen_hashes: set) -> dict:
    """
    Scrape one RSS feed and store new 2026 articles.
    Returns stats dict.
    """
    label  = feed_config["label"]
    url    = feed_config["url"]
    source = feed_config["source"]
    tier   = feed_config["tier"]

    stats = {
        "label":         label,
        "tier":          tier,
        "stored":        0,
        "skipped_date":  0,
        "skipped_dup":   0,
        "skipped_short": 0,
        "failed":        0,
        "no_date":       0,
    }

    # Parse RSS feed
    try:
        feed    = feedparser.parse(url)
        entries = feed.entries
    except Exception as e:
        print(f"  ❌ {label}: Feed failed — {e}")
        return stats

    if not entries:
        print(f"  ⚠️  {label}: No entries found")
        return stats

    print(f"  📡 {label} (Tier {tier}): {len(entries)} entries")

    for entry in entries:
        title       = clean_text(entry.get("title",   ""))
        description = clean_text(entry.get("summary", ""))
        article_url = entry.get("link", "")

        if not title or not article_url:
            stats["failed"] += 1
            continue

        # ── Date filter — 2026 only ───────────────────────────────────────────
        date_info = parse_rss_date(entry)

        if date_info is None:
            # No date in RSS — skip to be safe
            # We don't want undated articles polluting our 2026 corpus
            stats["no_date"] += 1
            continue

        if date_info["datetime"] < CUTOFF_DATE:
            stats["skipped_date"] += 1
            continue

        # ── Deduplication ─────────────────────────────────────────────────────
        url_hash   = get_url_hash(article_url)
        title_hash = get_title_hash(title)

        if url_hash in seen_hashes or title_hash in seen_hashes:
            stats["skipped_dup"] += 1
            continue

        if collection.find_one({"url_hash": url_hash}):
            seen_hashes.add(url_hash)
            stats["skipped_dup"] += 1
            continue

        # ── Fetch full content ────────────────────────────────────────────────
        time.sleep(FETCH_DELAY)
        content = fetch_full_text(article_url)

        # Fallback 1: requests + trafilatura
        if not content or len(content.split()) < MIN_WORDS:
            content = fetch_with_requests_fallback(article_url)

        # Fallback 2: use title + description from RSS
        if not content or len(content.split()) < MIN_WORDS:
            content = f"{title}. {description}"

        # Final length check
        if len(content.split()) < MIN_WORDS:
            stats["skipped_short"] += 1
            continue

        # ── Build and store document ──────────────────────────────────────────
        doc = {
            "url_hash":    url_hash,
            "title_hash":  title_hash,
            "title":       title,
            "description": description,
            "content":     clean_text(content),
            "source":      source,
            "url":         article_url,
            "published_date": {
                "year":  date_info["year"],
                "month": date_info["month"],
                "day":   date_info["day"],
                "raw":   date_info["raw"]
            },
            "word_count":  len(content.split()),
            "data_source": "rss_2026",
            "feed_tier":   tier,
            "feed_label":  label,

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
            seen_hashes.add(url_hash)
            seen_hashes.add(title_hash)
            stats["stored"] += 1
            print(f"    ✅ [{date_info['year']}-{date_info['month']:02d}-{date_info['day']:02d}] {title[:65]}")
        except Exception:
            stats["skipped_dup"] += 1

    return stats


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("GraphRAG - 2026 Tech News RSS Fetcher")
    print(f"  Date filter  : Jan 1 2026 onwards")
    print(f"  Tier 1 feeds : {len(TIER1_FEEDS)} (pure tech news)")
    print(f"  Tier 2 feeds : {len(TIER2_FEEDS)} (tech business news)")
    print(f"  Min words    : {MIN_WORDS}")
    print(f"  Fetch delay  : {FETCH_DELAY}s between articles")
    print("=" * 65)

    existing = collection.count_documents({})
    rss_2026 = collection.count_documents({"data_source": "rss_2026"})
    print(f"\nArticles in MongoDB  : {existing}")
    print(f"2026 RSS articles    : {rss_2026}")

    # Load seen hashes for deduplication
    seen_hashes = set()
    for doc in collection.find({}, {"url_hash": 1, "title_hash": 1}):
        if "url_hash"   in doc: seen_hashes.add(doc["url_hash"])
        if "title_hash" in doc: seen_hashes.add(doc["title_hash"])

    all_stats  = []
    total_new  = 0

    # ── Process Tier 1 first (higher priority) ────────────────────────────────
    print(f"\n{'─'*65}")
    print("TIER 1 — Tech News")
    print(f"{'─'*65}")

    for feed in TIER1_FEEDS:
        stats = scrape_feed(feed, seen_hashes)
        all_stats.append(stats)
        total_new += stats["stored"]

    # ── Process Tier 2 ────────────────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print("TIER 2 — Tech Business News")
    print(f"{'─'*65}")

    for feed in TIER2_FEEDS:
        stats = scrape_feed(feed, seen_hashes)
        all_stats.append(stats)
        total_new += stats["stored"]

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("Scraping Complete")
    print("=" * 65)

    tier1_stored = sum(s["stored"] for s in all_stats if s["tier"] == 1)
    tier2_stored = sum(s["stored"] for s in all_stats if s["tier"] == 2)

    print(f"\n  {'Feed':<25} {'Stored':>6} {'SkipDate':>8} {'SkipDup':>8} {'Short':>6} {'NoDate':>7}")
    print(f"  {'─'*25} {'─'*6} {'─'*8} {'─'*8} {'─'*6} {'─'*7}")

    for s in all_stats:
        print(
            f"  {s['label']:<25} "
            f"{s['stored']:>6} "
            f"{s['skipped_date']:>8} "
            f"{s['skipped_dup']:>8} "
            f"{s['skipped_short']:>6} "
            f"{s['no_date']:>7}"
        )

    print(f"\n  Tier 1 (tech news)     : {tier1_stored} new articles")
    print(f"  Tier 2 (tech business) : {tier2_stored} new articles")
    print(f"  Total new              : {total_new}")
    print(f"  Total in MongoDB       : {collection.count_documents({})}")
    print(f"  2026 articles total    : {collection.count_documents({'data_source': 'rss_2026'})}")

    if total_new == 0:
        print(f"\n  💡 No new articles found.")
        print(f"     Feeds refresh every few hours — run again later today.")
        print(f"     Or check if date filter is too strict.")
    else:
        print(f"\n  ⚡ Run pipeline on new articles:")
        print(f"     python extraction/ner.py")
        print(f"     python extraction/triple_extractor.py")
        print(f"     python graph/graph_builder.py")
        print(f"     python vector/embeddings.py")

    print(f"\n  📅 Run this script daily to accumulate 2026 articles.")
    print(f"     4 months × 30 days × ~10 articles/day = ~1200 articles")


if __name__ == "__main__":
    main()