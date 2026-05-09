"""
fetch_articles.py
-----------------
Strict Three-Signal Article Ingestion v9

Key improvements over v8:
1. DUAL SIGNAL REQUIREMENT for direct acceptance
   - Company match ALONE is not enough
   - Relationship phrase ALONE goes to NLI
   - BOTH company + relationship → direct accept (highest confidence)
   - EITHER alone → NLI decides

2. COMPANY QUOTA SYSTEM (diversity control)
   - Each company capped at MAX_PER_COMPANY articles
   - Prevents Twitter/Intel from dominating corpus
   - Forces diverse company coverage

3. STRICTER NLI — only accept tech/business/financial/corporate
   - Rejects: sports, entertainment, crime, political, local, health, lifestyle
   - Accepts ONLY clearly professional tech/business content

4. RELATIONSHIP PHRASES refined
   - Removed weak phrases like "launched", "unveiled" (too generic)
   - Kept only explicitly business relationship phrases

DECISION LOGIC:
    Score 5+ (company + relationship)  → Direct accept
    Score 3-4 (company only)           → NLI verify
    Score 2   (relationship only)      → NLI verify
    Score 0-1                          → Reject immediately

COMPANY QUOTA:
    Max 30 articles per company per run
    Forces corpus diversity across companies

Target: 1000 articles per run. Run 5 times for 5000 total.
Safe to rerun — skips already stored articles.
"""

import os
import re
import hashlib
import threading
import queue
from datetime import datetime
from dotenv import load_dotenv
from pymongo import MongoClient, ASCENDING
from datasets import load_dataset
from tqdm import tqdm
import torch
from transformers import pipeline

load_dotenv()

# ─── MongoDB ──────────────────────────────────────────────────────────────────
mongo_client = MongoClient(os.getenv("MONGODB_URI"))
db           = mongo_client["graphrag"]
collection   = db["articles"]

collection.create_index([("url_hash",          ASCENDING)], unique=True)
collection.create_index([("processing_status", ASCENDING)])
collection.create_index([("published_date",    ASCENDING)])

# ─── Config ───────────────────────────────────────────────────────────────────
TARGET_COUNT    = 1000
MIN_WORDS       = 150    # increased from 100 — short articles rarely have relationships
NLI_CONFIDENCE  = 0.60   # increased from 0.55 — stricter NLI acceptance
BATCH_SIZE      = 32
QUEUE_SIZE      = 300
MAX_PER_COMPANY = 30     # max articles per company per run — diversity control

# ─── Signal 1: Unambiguous Company Names ──────────────────────────────────────
# These are specific enough to match safely without context
UNAMBIGUOUS_COMPANIES = {
    # AI companies — very specific names
    "openai", "anthropic", "deepmind", "google deepmind", "mistral",
    "cohere", "inflection ai", "stability ai", "hugging face",
    "scale ai", "midjourney", "eleven labs", "perplexity ai",
    "character ai", "aleph alpha", "together ai", "databricks",
    "pinecone", "weaviate", "qdrant", "langchain",

    # Big Tech — unambiguous
    "microsoft", "alphabet", "nvidia", "salesforce", "adobe",
    "qualcomm", "broadcom", "hewlett packard", "lenovo",

    # Semiconductors
    "tsmc", "arm holdings", "mediatek", "marvell", "asml",
    "lam research", "applied materials", "synopsys", "cadence",
    "nxp semiconductors", "infineon", "stmicroelectronics",

    # Cloud & Enterprise SaaS
    "amazon web services", "google cloud", "alibaba cloud",
    "cloudflare", "twilio", "datadog", "splunk", "snowflake",
    "palantir", "servicenow", "workday", "zendesk", "hubspot",
    "atlassian", "docusign", "okta", "crowdstrike",
    "palo alto networks", "fortinet", "zscaler",

    # Fintech — unambiguous
    "stripe", "adyen", "klarna", "affirm", "coinbase", "binance",

    # Platforms — specific enough
    "bytedance", "tiktok", "discord", "spotify", "airbnb",
    "doordash", "shopify",

    # Telecom
    "verizon", "t-mobile", "vodafone", "deutsche telekom",
    "softbank", "ericsson", "nokia",

    # Automotive tech
    "rivian", "lucid motors", "waymo", "mobileye",

    # VC & Investment — very specific
    "sequoia capital", "andreessen horowitz", "a16z",
    "softbank vision fund", "tiger global", "kleiner perkins",
    "general catalyst", "khosla ventures", "founders fund",
    "y combinator", "insight partners", "coatue management",
    "bessemer venture", "index ventures",

    # Global tech — unambiguous
    "alibaba", "tencent", "baidu", "infosys", "wipro",
    "tata consultancy", "cognizant", "accenture",

    # Financial institutions
    "jp morgan", "goldman sachs", "morgan stanley", "blackrock",
}

# Ambiguous names — require business context
AMBIGUOUS_COMPANIES = {
    "apple", "amazon", "google", "meta", "facebook", "ibm",
    "oracle", "uber", "lyft", "netflix", "tesla", "cisco",
    "intel", "twitter", "snap", "block", "square", "zoom",
    "slack", "aws", "ebay", "reddit", "paypal",
}

BUSINESS_CONTEXT_WORDS = {
    "ceo", "cto", "cfo", "chairman", "board",
    "corp", "inc", "ltd", "plc", "llc",
    "billion", "million", "trillion",
    "acquisition", "merger", "partnership", "investment",
    "funding", "valuation", "ipo", "revenue", "earnings",
    "nasdaq", "nyse", "stock", "shares", "investor",
    "startup", "venture capital", "series a", "series b",
    "cloud", "software", "hardware", "semiconductor",
    "artificial intelligence", "machine learning",
    "quarterly", "fiscal", "annual report",
}

# ─── Signal 2: Business Relationship Phrases ──────────────────────────────────
# STRICT — only explicit business relationship phrases
# Removed: "launched", "unveiled", "announced" — too generic
# Kept: only phrases that strongly imply entity-entity relationships

RELATIONSHIP_PHRASES = {
    # M&A
    "acquired", "acquisition", "merger", "takeover",
    "buyout", "divested", "spun off", "bought out",

    # Investment & Funding
    "series a", "series b", "series c", "series d",
    "seed funding", "venture capital", "angel investment",
    "raised $", "raised million", "raised billion",
    "funding round", "led the round", "backed by",
    "valued at", "valuation of", "pre-money", "post-money",
    "ipo filing", "went public", "initial public offering",
    "private equity", "growth equity",

    # Partnerships
    "partnered with", "partnership with", "joint venture",
    "strategic alliance", "collaboration agreement",
    "signed deal", "inked deal", "memorandum of understanding",
    "licensing agreement", "supply agreement",

    # Leadership
    "appointed ceo", "named ceo", "appointed as ceo",
    "steps down as ceo", "resigned as ceo", "new ceo",
    "appointed as president", "named president",
    "co-founded", "founded by",

    # Business actions — specific
    "integrated with", "powers", "supplies to",
    "open sourced", "open-sourced",
    "antitrust", "sec investigation", "ftc investigation",
    "quarterly earnings", "annual revenue", "profit margin",
    "market share", "competing with", "rival of",
}

# ─── NLI Setup — STRICT accept labels ────────────────────────────────────────
# Only these labels result in acceptance
STRICT_ACCEPT_LABELS = {
    "technology business news",
    "corporate merger and acquisition news",
    "startup funding news",
    "financial market news",
    "artificial intelligence industry news",
    "enterprise technology news",
}

STRICT_REJECT_LABELS = {
    "sports news",
    "celebrity entertainment news",
    "crime and legal news",
    "political news",
    "local community news",
    "health and lifestyle news",
    "general interest news",
}

ALL_NLI_LABELS = sorted(STRICT_ACCEPT_LABELS | STRICT_REJECT_LABELS)

# ─── Load NLI Model ───────────────────────────────────────────────────────────
print("Loading NLI model...")
device = 0 if torch.cuda.is_available() else -1
print(f"Device: {'GPU' if device == 0 else 'CPU'}")

nli_classifier = pipeline(
    "zero-shot-classification",
    model="cross-encoder/nli-MiniLM2-L6-H768",
    device=device,
    batch_size=BATCH_SIZE
)
print("Model loaded.\n")


# ─── Signal Scoring ───────────────────────────────────────────────────────────

def compute_signals(title: str, content: str) -> tuple:
    """
    Compute two independent signals.
    Returns (company_score, relationship_score, matched_company, matched_phrase)

    company_score: 3 if company matched, 0 otherwise
    relationship_score: 2 if relationship phrase matched, 0 otherwise
    Total score = company_score + relationship_score
    Max score = 5 (both matched)
    """
    title_lower   = title.lower()
    content_lower = content[:400].lower()
    combined      = f" {title_lower} {content_lower} "

    company_score   = 0
    rel_score       = 0
    matched_company = None
    matched_phrase  = None

    # ── Company signal ────────────────────────────────────────────────────────
    for company in UNAMBIGUOUS_COMPANIES:
        if len(company) <= 3:
            if f" {company} " in combined:
                company_score   = 3
                matched_company = company
                break
        else:
            if company in combined:
                company_score   = 3
                matched_company = company
                break

    if not matched_company:
        has_context = any(ctx in combined for ctx in BUSINESS_CONTEXT_WORDS)
        if has_context:
            for company in AMBIGUOUS_COMPANIES:
                if len(company) <= 3:
                    if f" {company} " in combined:
                        company_score   = 3
                        matched_company = company
                        break
                else:
                    if company in combined:
                        company_score   = 3
                        matched_company = company
                        break

    # ── Relationship signal ───────────────────────────────────────────────────
    for phrase in RELATIONSHIP_PHRASES:
        if phrase in combined:
            rel_score      = 2
            matched_phrase = phrase
            break

    total_score = company_score + rel_score
    return total_score, company_score, rel_score, matched_company, matched_phrase


# ─── NLI Batch Classification ─────────────────────────────────────────────────

def classify_batch_nli(batch: list) -> list:
    """Classify borderline articles using NLI in batch."""
    # Use title + description + first 300 chars of content for better context
    texts = []
    for a in batch:
        text = f"{a['title']}. {a['desc']}. {a['content'][:300]}".strip()
        texts.append(text if len(text) > 10 else a['title'])

    valid_idx   = [i for i, t in enumerate(texts) if len(t) > 10]
    valid_texts = [texts[i] for i in valid_idx]
    results     = [(False, "empty", 0.0)] * len(batch)

    if not valid_texts:
        return results

    try:
        outputs = nli_classifier(valid_texts, ALL_NLI_LABELS, multi_label=False)
        if not isinstance(outputs, list):
            outputs = [outputs]

        for idx, out in zip(valid_idx, outputs):
            label = out["labels"][0]
            conf  = out["scores"][0]
            results[idx] = (
                label in STRICT_ACCEPT_LABELS and conf >= NLI_CONFIDENCE,
                label,
                conf
            )
    except Exception as e:
        print(f"\n  ⚠️ NLI error: {e}")

    return results


# ─── Helper Functions ─────────────────────────────────────────────────────────

def get_url_hash(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()


def get_title_hash(title: str) -> str:
    return hashlib.md5(
        re.sub(r"\s+", " ", title.lower().strip()).encode()
    ).hexdigest()


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>",           " ", text)
    text = re.sub(r"http\S+|www\S+",    " ", text)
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
                        "day":  dt.day,  "raw":   date_raw
                    }
                except ValueError:
                    continue
    except Exception:
        pass
    return None


def build_doc(a: dict, score: int, company: str,
              phrase: str, path: str, label: str, conf: float) -> dict:
    return {
        "url_hash":        get_url_hash(a["url"]) if a["url"] else get_url_hash(a["title"]),
        "title_hash":      get_title_hash(a["title"]),
        "title":           clean_text(a["title"]),
        "description":     clean_text(a["desc"]),
        "content":         clean_text(a["content"]),
        "source":          a["domain"],
        "url":             a["url"],
        "published_date":  parse_date(a["date"]),
        "word_count":      len(a["content"].split()),
        "data_source":     "cc_news",
        "signal_score":    score,
        "matched_company": company,
        "matched_phrase":  phrase,
        "filter_path":     path,
        "nli_label":       label,
        "nli_confidence":  round(conf, 3),

        "processing_status": {
            "ner_done":          False,
            "triples_extracted": False,
            "graph_inserted":    False,
            "embedded":          False,
        },
        "entities":    [],
        "triples":     [],
        "chunks":      [],
        "ingested_at": datetime.utcnow().isoformat()
    }


def try_store(doc: dict, seen_hashes: set) -> bool:
    th = doc["title_hash"]
    if th in seen_hashes:
        return False
    try:
        collection.insert_one(doc)
        seen_hashes.add(th)
        return True
    except Exception:
        return False


# ─── Data Loader Thread ───────────────────────────────────────────────────────

def data_loader(dataset, article_queue, stop_event):
    """
    Separate thread: streams CC-News → queue.
    Pre-filters: length only.
    Always signals completion even on crash.
    """
    try:
        for article in dataset:
            if stop_event.is_set():
                break

            content = article.get("text", "") or ""
            if len(content.split()) < MIN_WORDS:
                continue

            article_queue.put({
                "title":   article.get("title",       "") or "",
                "content": content,
                "domain":  article.get("domain",      "") or "",
                "desc":    article.get("description", "") or "",
                "url":     article.get("url",         "") or "",
                "date":    article.get("publish_date", None),
            })

    except Exception as e:
        print(f"\n  ❌ Loader error: {e}")
    finally:
        article_queue.put(None)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("GraphRAG - Strict Dual-Signal Ingestion v9")
    print(f"  Unambiguous companies : {len(UNAMBIGUOUS_COMPANIES)}")
    print(f"  Ambiguous companies   : {len(AMBIGUOUS_COMPANIES)}")
    print(f"  Relationship phrases  : {len(RELATIONSHIP_PHRASES)}")
    print(f"  Direct accept         : company(3) + relationship(2) = score 5")
    print(f"  NLI verify            : score 2-4 (single signal)")
    print(f"  NLI confidence        : >= {NLI_CONFIDENCE}")
    print(f"  Max per company       : {MAX_PER_COMPANY} articles (diversity)")
    print(f"  Min words             : {MIN_WORDS}")
    print(f"  Target                : {TARGET_COUNT} articles")
    print("=" * 65)

    existing = collection.count_documents({})
    print(f"\nArticles in MongoDB : {existing}")

    seen_hashes = set()
    for doc in collection.find({}, {"title_hash": 1}):
        if "title_hash" in doc:
            seen_hashes.add(doc["title_hash"])

    print("Loading CC-News stream...")
    dataset = load_dataset(
        "cc_news",
        split="train",
        streaming=True
    )

    # ── Start loader thread ───────────────────────────────────────────────────
    article_queue = queue.Queue(maxsize=QUEUE_SIZE)
    stop_event    = threading.Event()

    loader = threading.Thread(
        target=data_loader,
        args=(dataset, article_queue, stop_event),
        daemon=True
    )
    loader.start()
    print("Loader thread started.\n")

    # ── Counters ──────────────────────────────────────────────────────────────
    stored          = 0
    scanned         = 0
    direct_accepted = 0
    nli_accepted    = 0
    nli_rejected    = 0
    score_zero      = 0
    quota_rejected  = 0
    label_dist      = {}
    company_hits    = {}   # total matches
    company_stored  = {}   # stored per company (quota tracking)
    phrase_hits     = {}

    nli_pending = []

    progress = tqdm(desc="Processing", unit=" articles")

    def flush_nli_batch():
        nonlocal stored, nli_accepted, nli_rejected, quota_rejected

        if not nli_pending:
            return

        classifications = classify_batch_nli(nli_pending)

        for article, (accepted, label, conf) in zip(nli_pending, classifications):
            label_dist[label] = label_dist.get(label, 0) + 1

            if not accepted:
                nli_rejected += 1
                continue

            if stored >= TARGET_COUNT:
                continue

            # Check company quota
            company = article.get("company")
            if company:
                if company_stored.get(company, 0) >= MAX_PER_COMPANY:
                    quota_rejected += 1
                    continue

            doc = build_doc(
                article, article["score"],
                article.get("company"), article.get("phrase"),
                "nli_verified", label, conf
            )

            if try_store(doc, seen_hashes):
                stored       += 1
                nli_accepted += 1
                if company:
                    company_stored[company] = company_stored.get(company, 0) + 1

        nli_pending.clear()

    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        if stored >= TARGET_COUNT:
            stop_event.set()
            break

        try:
            article = article_queue.get(timeout=60)
        except queue.Empty:
            print("\n  ⚠️ Queue timeout — flushing and stopping")
            flush_nli_batch()
            break

        if article is None:
            flush_nli_batch()
            break

        scanned += 1

        # ── Score article ─────────────────────────────────────────────────────
        total_score, company_score, rel_score, company, phrase = compute_signals(
            article["title"], article["content"]
        )

        if company:
            company_hits[company] = company_hits.get(company, 0) + 1
        if phrase:
            phrase_hits[phrase] = phrase_hits.get(phrase, 0) + 1

        # ── Decision ─────────────────────────────────────────────────────────
        if total_score >= 5:
            # BOTH company AND relationship matched — direct accept
            # Still check quota
            if company and company_stored.get(company, 0) >= MAX_PER_COMPANY:
                quota_rejected += 1
            else:
                doc = build_doc(
                    article, total_score, company, phrase,
                    "direct_dual", "high_signal", 1.0
                )
                if try_store(doc, seen_hashes):
                    stored          += 1
                    direct_accepted += 1
                    if company:
                        company_stored[company] = company_stored.get(company, 0) + 1

        elif total_score >= 2:
            # Single signal — send to NLI for verification
            article["score"]   = total_score
            article["company"] = company
            article["phrase"]  = phrase
            nli_pending.append(article)

            if len(nli_pending) >= BATCH_SIZE:
                flush_nli_batch()

        else:
            score_zero += 1

        progress.update(1)
        progress.set_postfix({
            "stored":  stored,
            "direct":  direct_accepted,
            "nli_acc": nli_accepted,
            "quota_r": quota_rejected,
        })

    progress.close()
    stop_event.set()
    flush_nli_batch()

    # ── Summary ───────────────────────────────────────────────────────────────
    nli_total = nli_accepted + nli_rejected
    nli_rate  = round(100 * nli_accepted / nli_total, 1) if nli_total > 0 else 0

    print("\n" + "=" * 65)
    print("Ingestion Complete")
    print("=" * 65)
    print(f"  Scanned              : {scanned:,}")
    print(f"  Stored total         : {stored}")
    print(f"  Direct (dual signal) : {direct_accepted}")
    print(f"  NLI verified         : {nli_accepted}")
    print(f"  NLI rejected         : {nli_rejected:,}")
    print(f"  NLI acceptance rate  : {nli_rate}%")
    print(f"  Quota rejected       : {quota_rejected}")
    print(f"  No signal rejected   : {score_zero:,}")
    print(f"  Total in MongoDB     : {collection.count_documents({})}")

    print(f"\nCompany distribution (stored):")
    for c, n in sorted(
        company_stored.items(), key=lambda x: x[1], reverse=True
    ):
        bar = "█" * n
        print(f"  {c:<35} : {n:>3}  {bar}")

    print(f"\nTop relationship phrases matched:")
    for p, n in sorted(
        phrase_hits.items(), key=lambda x: x[1], reverse=True
    )[:10]:
        print(f"  {p:<35} : {n}")

    if label_dist:
        print(f"\nNLI label distribution:")
        for label, count in sorted(
            label_dist.items(), key=lambda x: x[1], reverse=True
        ):
            print(f"  {label:<45} : {count}")

    print(f"\nNext steps:")
    print(f"  1. python audit_articles.py")
    print(f"  2. python extraction/ner.py")
    print(f"  3. python extraction/triple_extractor.py")
    print(f"  4. python graph/graph_builder.py")
    print(f"  5. python vector/embeddings.py")
    print(f"  6. Run this script again for next 1000 articles")


if __name__ == "__main__":
    main()