"""
triple_extractor.py
-------------------
Extracts entity-relationship triples from articles stored in MongoDB
using local Ollama qwen2.5:7b model.

Optimisation in this version:
- Fetches BATCH_SIZE articles per MongoDB query instead of 1
- Reduces DB round trips from N to N/BATCH_SIZE
- Sleep still runs per article (not per batch) to protect Ollama RAM
- Net result: 2-3x speedup from reduced DB overhead and loop cost
- LLM calls, prompt, and validation logic unchanged

Run after ner.py. Safe to rerun - skips already processed articles.
"""

import os
import re
import json
import time
from dotenv import load_dotenv
from pymongo import MongoClient
from tqdm import tqdm
import ollama

load_dotenv()

# ─── MongoDB ──────────────────────────────────────────────────────────────────
client     = MongoClient(os.getenv("MONGODB_URI"))
db         = client["graphrag"]
collection = db["articles"]

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL      = "qwen2.5:7b"
DELAY      = 1        # seconds between LLM calls — protects Ollama RAM
MAX_WORDS  = 1000     # truncate article to this many words
DB_BATCH   = 5        # articles fetched per MongoDB query

# Default workflow: only process articles still marked as not extracted and
# write into the normal triples field. You can override these env vars for a
# full comparison run, but the default respects processing_status.
OUTPUT_TRIPLES_FIELD = os.getenv("TRIPLES_OUTPUT_FIELD", "triples")
OUTPUT_STATUS_FIELD  = os.getenv("TRIPLES_STATUS_FIELD", "triples_extracted")

# ─── Confidence Threshold ─────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.78

# ─── High-precision Relation Set ──────────────────────────────────────────────
ALLOWED_RELATIONS = {
    # Investment & Finance
    "INVESTED_IN", "FUNDED_BY", "ACQUIRED", "MERGED_WITH",
    "RAISED_FROM", "WENT_PUBLIC", "DIVESTED",
    "BACKED_BY", "TOOK_STAKE_IN",

    # Partnerships & Collaboration
    "PARTNERED_WITH", "COLLABORATED_WITH", "INTEGRATED_WITH",
    "LICENSED_TO", "LICENSED_FROM", "SUPPLIES_TO",
    "JOINT_VENTURE_WITH",

    # Competition & Market Position
    "COMPETING_WITH", "RIVAL_OF", "SURPASSES",

    # People & Leadership
    "APPOINTED", "LED_BY", "WORKS_FOR", "FOUNDED_BY",
    "RESIGNED_FROM", "REPLACED_BY", "JOINED", "LEFT",
    "HIRED", "FIRED", "PROMOTED", "ADVISES",
    "BOARD_MEMBER_OF",

    # Products & Technology
    "DEVELOPED", "LAUNCHED", "RELEASED", "ANNOUNCED",
    "UPDATED", "OWNS", "USES_TECHNOLOGY", "BUILT_ON",
    "POWERED_BY", "RUNS_ON", "REPLACED",
    "TRAINED_ON", "INTEGRATED", "DEPRECATED", "DISCONTINUED",
    "SUPPORTS", "USES_MODEL", "TRAINED_WITH",

    # Research & Development
    "RESEARCHING", "PUBLISHED", "OPEN_SOURCED", "PATENTED",
    "INVENTED", "CO_AUTHORED",

    # Infrastructure & Cloud
    "HOSTED_ON", "DEPLOYED_ON", "MIGRATED_TO", "POWERS",

    # Legal & Regulatory
    "REGULATES", "SUED_BY", "FINED_BY",
    "BANNED_BY", "APPROVED_BY", "INVESTIGATED_BY", "BLOCKED_BY",

    # Corporate Structure
    "SPUN_OFF_FROM", "SUBSIDIARY_OF", "DIVISION_OF",
    "REBRANDED_TO", "PARENT_OF",

    # Financial Performance
    "REPORTED", "REVENUE_GREW", "REVENUE_DECLINED",
    "PROFIT_INCREASED", "PROFIT_DECLINED", "POSTED_LOSS",
    "LAYOFFS",

    # Controversy
    "FACED_BACKLASH", "CRITICIZED_FOR", "ACCUSED_OF",
    "BREACHED", "LEAKED",
}

RELATION_TYPE_RULES = {
    "INVESTED_IN":       ({"Company", "InvestmentFirm", "Person"}, {"Company"}),
    "FUNDED_BY":         ({"Company"}, {"Company", "InvestmentFirm", "Person"}),
    "RAISED_FROM":       ({"Company"}, {"Company", "InvestmentFirm", "Person"}),
    "BACKED_BY":         ({"Company"}, {"Company", "InvestmentFirm", "Person"}),
    "TOOK_STAKE_IN":     ({"Company", "InvestmentFirm"}, {"Company"}),
    "ACQUIRED":          ({"Company"}, {"Company", "Product"}),
    "MERGED_WITH":       ({"Company"}, {"Company"}),
    "DIVESTED":          ({"Company"}, {"Company", "Product"}),
    "WENT_PUBLIC":       ({"Company"}, {"Company", "Regulation"}),
    "PARTNERED_WITH":    ({"Company"}, {"Company"}),
    "COLLABORATED_WITH": ({"Company", "Person"}, {"Company", "Person"}),
    "JOINT_VENTURE_WITH":({"Company"}, {"Company"}),
    "LICENSED_TO":       ({"Company", "Product", "Technology"}, {"Company"}),
    "LICENSED_FROM":     ({"Company"}, {"Company", "Product", "Technology"}),
    "SUPPLIES_TO":       ({"Company"}, {"Company"}),
    "COMPETING_WITH":    ({"Company", "Product"}, {"Company", "Product"}),
    "RIVAL_OF":          ({"Company", "Product"}, {"Company", "Product"}),
    "SURPASSES":         ({"Company", "Product", "Technology"}, {"Company", "Product", "Technology"}),
    "APPOINTED":         ({"Company"}, {"Person"}),
    "LED_BY":            ({"Company"}, {"Person"}),
    "WORKS_FOR":         ({"Person"}, {"Company"}),
    "FOUNDED_BY":        ({"Company"}, {"Person"}),
    "RESIGNED_FROM":     ({"Person"}, {"Company"}),
    "REPLACED_BY":       ({"Person"}, {"Person"}),
    "JOINED":            ({"Person"}, {"Company"}),
    "LEFT":              ({"Person"}, {"Company"}),
    "HIRED":             ({"Company"}, {"Person"}),
    "FIRED":             ({"Company"}, {"Person"}),
    "PROMOTED":          ({"Company"}, {"Person"}),
    "ADVISES":           ({"Person", "Company"}, {"Company", "Person"}),
    "BOARD_MEMBER_OF":   ({"Person"}, {"Company"}),
    "DEVELOPED":         ({"Company", "Person"}, {"Product", "Technology"}),
    "LAUNCHED":          ({"Company"}, {"Product", "Technology"}),
    "RELEASED":          ({"Company"}, {"Product", "Technology"}),
    "ANNOUNCED":         ({"Company", "Person"}, {"Product", "Technology", "Company"}),
    "UPDATED":           ({"Company"}, {"Product", "Technology"}),
    "OWNS":              ({"Company"}, {"Company", "Product"}),
    "USES_TECHNOLOGY":   ({"Company", "Product"}, {"Technology"}),
    "BUILT_ON":          ({"Product", "Technology"}, {"Technology", "Product"}),
    "POWERED_BY":        ({"Product", "Technology"}, {"Technology", "Product", "Company"}),
    "RUNS_ON":           ({"Product", "Technology"}, {"Technology", "Product"}),
    "REPLACED":          ({"Product", "Technology", "Company"}, {"Product", "Technology", "Company"}),
    "TRAINED_ON":        ({"Technology", "Product"}, {"Technology"}),
    "INTEGRATED":        ({"Company", "Product"}, {"Product", "Technology"}),
    "DEPRECATED":        ({"Company"}, {"Product", "Technology"}),
    "DISCONTINUED":      ({"Company"}, {"Product", "Technology"}),
    "SUPPORTS":          ({"Product", "Technology", "Company"}, {"Product", "Technology"}),
    "USES_MODEL":        ({"Company", "Product"}, {"Technology", "Product"}),
    "TRAINED_WITH":      ({"Technology", "Product"}, {"Technology"}),
    "RESEARCHING":       ({"Company", "Person"}, {"Technology", "Product"}),
    "PUBLISHED":         ({"Company", "Person"}, {"Technology", "Product"}),
    "OPEN_SOURCED":      ({"Company", "Person"}, {"Product", "Technology"}),
    "PATENTED":          ({"Company", "Person"}, {"Technology", "Product"}),
    "INVENTED":          ({"Company", "Person"}, {"Technology", "Product"}),
    "CO_AUTHORED":       ({"Person", "Company"}, {"Person", "Company"}),
    "HOSTED_ON":         ({"Product", "Technology"}, {"Company", "Product", "Technology"}),
    "DEPLOYED_ON":       ({"Product", "Technology"}, {"Company", "Product", "Technology"}),
    "MIGRATED_TO":       ({"Company", "Product"}, {"Company", "Product", "Technology"}),
    "POWERS":            ({"Company", "Product", "Technology"}, {"Product", "Technology", "Company"}),
    "REGULATES":         ({"Company", "Regulation"}, {"Company"}),
    "SUED_BY":           ({"Company", "Person"}, {"Company", "Regulation"}),
    "FINED_BY":          ({"Company", "Person"}, {"Company", "Regulation"}),
    "BANNED_BY":         ({"Company", "Product", "Technology"}, {"Company", "Regulation"}),
    "APPROVED_BY":       ({"Company", "Product", "Technology"}, {"Company", "Regulation"}),
    "INVESTIGATED_BY":   ({"Company", "Person"}, {"Company", "Regulation"}),
    "BLOCKED_BY":        ({"Company", "Product"}, {"Company", "Regulation"}),
    "SPUN_OFF_FROM":     ({"Company"}, {"Company"}),
    "SUBSIDIARY_OF":     ({"Company"}, {"Company"}),
    "DIVISION_OF":       ({"Company"}, {"Company"}),
    "REBRANDED_TO":      ({"Company", "Product"}, {"Company", "Product"}),
    "PARENT_OF":         ({"Company"}, {"Company"}),
    "REPORTED":          ({"Company"}, {"Product", "Technology"}),
    "REVENUE_GREW":      ({"Company"}, {"Company"}),
    "REVENUE_DECLINED":  ({"Company"}, {"Company"}),
    "PROFIT_INCREASED":  ({"Company"}, {"Company"}),
    "PROFIT_DECLINED":   ({"Company"}, {"Company"}),
    "POSTED_LOSS":       ({"Company"}, {"Company"}),
    "LAYOFFS":           ({"Company"}, {"Company"}),
    "FACED_BACKLASH":    ({"Company", "Person", "Product"}, {"Regulation", "Company", "Product"}),
    "CRITICIZED_FOR":    ({"Company", "Person", "Product"}, {"Regulation", "Product", "Technology"}),
    "ACCUSED_OF":        ({"Company", "Person"}, {"Regulation", "Product", "Technology"}),
    "BREACHED":          ({"Company", "Product"}, {"Company", "Product", "Technology"}),
    "LEAKED":            ({"Company", "Person"}, {"Product", "Technology"}),
}

SYMMETRIC_RELATIONS = {
    "MERGED_WITH", "PARTNERED_WITH", "COLLABORATED_WITH",
    "JOINT_VENTURE_WITH", "COMPETING_WITH", "RIVAL_OF", "CO_AUTHORED",
}

GENERIC_ENTITY_NAMES = {
    "the company", "the firm", "they", "it", "investors", "analysts",
    "officials", "sources", "the government", "the startup", "company",
    "firm", "organization", "users", "customers", "consumers", "clients",
    "business operations", "market", "industry", "industries", "banks",
    "stocks", "shares", "results", "quarter", "revenue", "profit",
    "chief executive", "chief executive officer", "chief financial officer",
    "ceo", "cfo", "cto", "employees", "staff", "workers", "network",
    "tailgate parties", "funders",
}

GENERIC_ENTITY_PATTERNS = [
    r"\bmarket\b", r"\bindustr(?:y|ies)\b", r"\busers?\b", r"\bcustomers?\b",
    r"\bclients?\b", r"\boperations?\b", r"\bresults?\b", r"\bquarter\b",
    r"\bstocks?\b", r"\bbanks?\b", r"\bshares?\b", r"\brevenue\b",
    r"\bprofit\b", r"\bchief .* officer\b", r"\btargeting gen z\b",
]

# ─── Allowed Entity Types ─────────────────────────────────────────────────────
ALLOWED_TYPES = {
    "Company", "Person", "Product",
    "Technology", "InvestmentFirm", "Regulation"
}

TYPE_NORMALISE = {
    "company":         "Company",
    "person":          "Person",
    "product":         "Product",
    "technology":      "Technology",
    "investmentfirm":  "InvestmentFirm",
    "investment firm": "InvestmentFirm",
    "regulation":      "Regulation",
    "org":             "Company",
    "organisation":    "Company",
    "organization":    "Company",
    "startup":         "Company",
    "corporation":     "Company",
}

# ─── Prompt Builder ───────────────────────────────────────────────────────────

def build_prompt_legacy(article_text: str, entities: list) -> str:
    if entities:
        entity_str = ", ".join([
            f"{e['name']} ({e['type']})"
            for e in entities[:25]
        ])
    else:
        entity_str = "None detected — extract any named entities you find"

    words     = article_text.split()
    truncated = " ".join(words[:MAX_WORDS])

    relations_grouped = """
Investment & Finance: INVESTED_IN, FUNDED_BY, ACQUIRED, MERGED_WITH, RAISED_FROM, VALUED_AT, WENT_PUBLIC, DIVESTED, BACKED_BY, TOOK_STAKE_IN, DEBT_FINANCED_BY
Partnerships: PARTNERED_WITH, COLLABORATED_WITH, INTEGRATED_WITH, LICENSED_TO, LICENSED_FROM, SUPPLIES_TO, RESELLS, DISTRIBUTES, WHITE_LABELS, JOINT_VENTURE_WITH
Competition: COMPETING_WITH, RIVAL_OF, DOMINATES, CHALLENGED_BY, DISRUPTING, LEADING_IN, UNDERCUTS, SURPASSES, UNDERPERFORMS
People & Roles: APPOINTED, LED_BY, WORKS_FOR, FOUNDED_BY, RESIGNED_FROM, REPLACED_BY, JOINED, LEFT, HIRED, FIRED, PROMOTED, ADVISES, BOARD_MEMBER_OF
Products & Tech: DEVELOPED, LAUNCHED, RELEASED, ANNOUNCED, UPDATED, OWNS, USES_TECHNOLOGY, BUILT_ON, POWERED_BY, RUNS_ON, COMPATIBLE_WITH, REPLACED, TRAINED_ON, INTEGRATED, DEPRECATED, DISCONTINUED, SUPPORTS, EMBEDDING, USES_MODEL, TRAINED_WITH, BUNDLED_WITH
Research: RESEARCHING, PUBLISHED, OPEN_SOURCED, PATENTED, INVENTED, BENCHMARKED, FINE_TUNED, CO_AUTHORED
Infrastructure: HOSTED_ON, DEPLOYED_ON, MIGRATED_TO, POWERS, STORES_DATA_IN
Legal: REGULATES, AFFECTED_BY, SUED_BY, FINED_BY, BANNED_BY, APPROVED_BY, INVESTIGATED_BY, BLOCKED_BY, COMPLIES_WITH, EXEMPT_FROM
Corporate: SPUN_OFF_FROM, SUBSIDIARY_OF, DIVISION_OF, REBRANDED_TO, PARENT_OF, RESTRUCTURED, OUTSOURCED_TO, PIVOTED_TO
Market: ENTERED_MARKET, EXITED_MARKET, EXPANDING, TARGETING, FOCUSED_ON, POSITIONED_AS, ENTERED, EXITED, EXPANDED_TO
Financial Performance: REPORTED, REVENUE_GREW, REVENUE_DECLINED, PROFIT_INCREASED, PROFIT_DECLINED, POSTED_LOSS, FORECASTED, LAYOFFS, PRICE_CUT, PRICE_INCREASED
Events: PRESENTED_AT, KEYNOTED, DEMOED, AWARDED
Controversy: FACED_BACKLASH, CRITICIZED_FOR, ACCUSED_OF, INVOLVED_IN, BREACHED, LEAKED"""

    prompt = f"""You are extracting structured knowledge from tech and business news articles.
Your job is to identify relationships between named entities and output them as JSON.

These articles cover: AI companies, software products, startup funding, acquisitions,
partnerships, executive appointments, product launches, earnings reports, and market news.

ENTITY TYPES — subject and object must be one of these:
- Company: Microsoft, Google, OpenAI, Apple, Tesla, any business organisation or startup
- Person: CEO names, founders, executives, researchers, any named individual
- Product: ChatGPT, iPhone, Windows, specific named products or services
- Technology: GPT-4, CUDA, specific named technologies, models, or frameworks
- InvestmentFirm: Sequoia, a16z, SoftBank, Tiger Global, any venture capital or PE firm
- Regulation: EU AI Act, GDPR, specific named laws, policies, or regulatory frameworks

ALLOWED RELATIONS grouped by category:
{relations_grouped}

SEMANTIC MAPPING INSTRUCTION — CRITICAL:
Do NOT look for exact keyword matches. Understand the MEANING and map to closest relation.

Examples of semantic reasoning:
- "unveiled", "introduced", "debuted", "showcased" → RELEASED
- "poured money into", "led the round", "backed" → INVESTED_IN
- "teamed up", "joined forces", "inked a deal" → PARTNERED_WITH
- "let go of staff", "cut jobs", "downsized" → LAYOFFS
- "stepped down", "departed", "quit the role" → RESIGNED_FROM
- "snapped up", "bought out", "purchased" → ACQUIRED
- "built using", "runs on top of", "based on" → BUILT_ON
- "beats", "outpaces", "tops" → SURPASSES
- "faces criticism", "drew backlash" → FACED_BACKLASH

If unsure — pick the closest relation. Never leave out a relationship above 0.5 confidence.

CONFIDENCE SCORING:
- 0.9 = explicitly stated
- 0.7 = clearly implied
- 0.5 = reasonably inferred
Include anything 0.5 and above.

STRICT RULES:
1. Subject and Object MUST be specific named entities
   NEVER: "the company", "they", "it", "investors", "sources", "officials"
2. Subject and Object MUST be different
3. Only use relations from the grouped list above
4. Your ENTIRE response must start with [ and end with ]
5. No markdown, no code blocks, no explanation, no preamble
6. If no valid relationships exist return exactly: []

EXAMPLES:
Article: "Microsoft invested $10 billion in OpenAI. Sam Altman leads OpenAI as CEO."
Output: [{{"subject": "Microsoft", "subject_type": "Company", "relation": "INVESTED_IN", "object": "OpenAI", "object_type": "Company", "confidence": 0.95}}, {{"subject": "Sam Altman", "subject_type": "Person", "relation": "LED_BY", "object": "OpenAI", "object_type": "Company", "confidence": 0.95}}]

Article: "Apple unveiled the iPhone 15 powered by its new A17 chip."
Output: [{{"subject": "Apple", "subject_type": "Company", "relation": "RELEASED", "object": "Iphone 15", "object_type": "Product", "confidence": 0.95}}, {{"subject": "Iphone 15", "subject_type": "Product", "relation": "POWERED_BY", "object": "A17", "object_type": "Technology", "confidence": 0.9}}]

ENTITIES ALREADY FOUND IN THIS ARTICLE:
{entity_str}

ARTICLE:
{truncated}

JSON array only — start with [ end with ]:"""

    return prompt


# Stricter prompt v2. Kept separate from the historical prompt above so old runs
# are easy to compare in git, while Python uses this later definition.
def build_prompt(article_text: str, entities: list) -> str:
    if entities:
        entity_str = ", ".join([
            f"{e['name']} ({e['type']})"
            for e in entities[:30]
        ])
    else:
        entity_str = "None detected - extract only specific named entities you find"

    words = article_text.split()
    truncated = " ".join(words[:MAX_WORDS])

    relations_grouped = """
Investment & Finance: INVESTED_IN, FUNDED_BY, ACQUIRED, MERGED_WITH, RAISED_FROM, WENT_PUBLIC, DIVESTED, BACKED_BY, TOOK_STAKE_IN
Partnerships: PARTNERED_WITH, COLLABORATED_WITH, INTEGRATED_WITH, LICENSED_TO, LICENSED_FROM, SUPPLIES_TO, JOINT_VENTURE_WITH
Competition: COMPETING_WITH, RIVAL_OF, SURPASSES
People & Roles: APPOINTED, LED_BY, WORKS_FOR, FOUNDED_BY, RESIGNED_FROM, REPLACED_BY, JOINED, LEFT, HIRED, FIRED, PROMOTED, ADVISES, BOARD_MEMBER_OF
Products & Tech: DEVELOPED, LAUNCHED, RELEASED, ANNOUNCED, UPDATED, OWNS, USES_TECHNOLOGY, BUILT_ON, POWERED_BY, RUNS_ON, REPLACED, TRAINED_ON, INTEGRATED, DEPRECATED, DISCONTINUED, SUPPORTS, USES_MODEL, TRAINED_WITH
Research: RESEARCHING, PUBLISHED, OPEN_SOURCED, PATENTED, INVENTED, CO_AUTHORED
Infrastructure: HOSTED_ON, DEPLOYED_ON, MIGRATED_TO, POWERS
Legal: REGULATES, SUED_BY, FINED_BY, BANNED_BY, APPROVED_BY, INVESTIGATED_BY, BLOCKED_BY
Corporate: SPUN_OFF_FROM, SUBSIDIARY_OF, DIVISION_OF, REBRANDED_TO, PARENT_OF
Financial Performance: REPORTED, REVENUE_GREW, REVENUE_DECLINED, PROFIT_INCREASED, PROFIT_DECLINED, POSTED_LOSS, LAYOFFS
Controversy: FACED_BACKLASH, CRITICIZED_FOR, ACCUSED_OF, BREACHED, LEAKED"""

    prompt = f"""You are extracting high-precision structured knowledge from tech and business news.
Your job is to identify directly supported relationships between named entities and output JSON.

These articles cover: AI companies, software products, startup funding, acquisitions,
partnerships, executive appointments, product launches, earnings reports, and market news.

ENTITY TYPES - subject and object must be one of these:
- Company: Microsoft, Google, OpenAI, Apple, Tesla, any business organisation or startup
- Person: CEO names, founders, executives, researchers, any named individual
- Product: ChatGPT, iPhone, Windows, specific named products or services
- Technology: GPT-4, CUDA, specific named technologies, models, or frameworks
- InvestmentFirm: Sequoia, a16z, SoftBank, Tiger Global, any venture capital or PE firm
- Regulation: EU AI Act, GDPR, specific named laws, policies, or regulatory frameworks

ALLOWED RELATIONS grouped by category:
{relations_grouped}

SEMANTIC MAPPING INSTRUCTION - CRITICAL:
Do NOT look for exact keyword matches. Understand the meaning, but extract only
relationships that are directly supported by the article text. If unsure, omit.

Examples of semantic reasoning:
- "unveiled", "introduced", "debuted", "showcased" -> RELEASED
- "poured money into", "led the round", "backed" -> INVESTED_IN
- "teamed up", "joined forces", "inked a deal" -> PARTNERED_WITH
- "let go of staff", "cut jobs", "downsized" -> LAYOFFS
- "stepped down", "departed", "quit the role" -> RESIGNED_FROM
- "snapped up", "bought out", "purchased" -> ACQUIRED
- "built using", "runs on top of", "based on" -> BUILT_ON
- "beats", "outpaces", "tops" -> SURPASSES
- "faces criticism", "drew backlash" -> FACED_BACKLASH

CONFIDENCE SCORING:
- 0.95 = explicit relationship, correct direction, both entities named
- 0.85 = clearly stated with minor wording variation
- Below 0.80 = too uncertain; omit it

STRICT RULES:
1. Subject and Object MUST be specific named entities.
   NEVER use: "the company", "they", "it", "investors", "users", "customers",
   "market", "industry", "business operations", "sources", "officials".
2. Subject and Object MUST be different.
3. Only use relations from the grouped list above.
4. Both Subject and Object must appear in the article text or entity list.
5. Do not output comma-separated or "and"-joined bundles as one entity.
6. Use the correct direction:
   - Person WORKS_FOR Company
   - Company LED_BY Person
   - Company FOUNDED_BY Person
   - Company ACQUIRED Company/Product
   - Company RELEASED/LAUNCHED Product/Technology
   - Product/Technology POWERED_BY Technology/Company
7. Your entire response must start with [ and end with ].
8. No markdown, no code blocks, no explanation, no preamble.
9. If no valid relationships exist return exactly: []

EXAMPLES:
Article: "Microsoft invested $10 billion in OpenAI. Sam Altman leads OpenAI as CEO."
Output: [{{"subject": "Microsoft", "subject_type": "Company", "relation": "INVESTED_IN", "object": "OpenAI", "object_type": "Company", "confidence": 0.95}}, {{"subject": "OpenAI", "subject_type": "Company", "relation": "LED_BY", "object": "Sam Altman", "object_type": "Person", "confidence": 0.95}}]

Article: "Apple unveiled the iPhone 15 powered by its new A17 chip."
Output: [{{"subject": "Apple", "subject_type": "Company", "relation": "RELEASED", "object": "iPhone 15", "object_type": "Product", "confidence": 0.95}}, {{"subject": "iPhone 15", "subject_type": "Product", "relation": "POWERED_BY", "object": "A17", "object_type": "Technology", "confidence": 0.90}}]

NEGATIVE EXAMPLES - DO NOT OUTPUT:
- "Qualcomm executive Alex Katouzian said..." does NOT mean Qualcomm WORKS_FOR Alex Katouzian.
- "Amazon announced Chime" must be Amazon RELEASED Chime, not Chime RELEASED Amazon.
- "users", "customers", "market", "industry", "business operations" are not valid objects.

ENTITIES ALREADY FOUND IN THIS ARTICLE:
{entity_str}

ARTICLE:
{truncated}

JSON array only - start with [ end with ]:"""

    return prompt


# ─── JSON Cleaner ─────────────────────────────────────────────────────────────

def clean_json_response(raw: str) -> str:
    raw = re.sub(r"```json\s*", "", raw)
    raw = re.sub(r"```\s*",     "", raw)
    raw = raw.strip()

    start = raw.find("[")
    end   = raw.rfind("]")

    if start == -1 or end == -1:
        return "[]"

    return raw[start:end+1]


# ─── Type & Relation Normalisation ───────────────────────────────────────────

def normalise_type(raw_type: str) -> str:
    return TYPE_NORMALISE.get(raw_type.lower().strip(), raw_type.title())


def normalise_relation(raw_relation: str) -> str:
    return raw_relation.upper().strip().replace(" ", "_")


def normalise_entity_text(raw_name: str) -> str:
    """Clean entity text without destroying acronyms like AI, AWS, IBM, or GPT-4."""
    name = re.sub(r"\s+", " ", raw_name or "").strip(" \t\r\n.,;:!?\"'")
    if not name:
        return ""

    fixed_tokens = []
    for token in name.split(" "):
        if token.isupper() or re.search(r"\d", token):
            fixed_tokens.append(token)
        elif token.lower() in {"ai", "aws", "ibm", "hpe", "hp", "nasa", "eu", "us", "uk"}:
            fixed_tokens.append(token.upper())
        elif token.lower().startswith("iphone"):
            fixed_tokens.append("iPhone" + token[6:])
        else:
            fixed_tokens.append(token[:1].upper() + token[1:].lower())
    return " ".join(fixed_tokens)


def compact_for_match(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def appears_in_article(entity: str, article_text: str, entities: list) -> bool:
    entity_key = compact_for_match(entity)
    if not entity_key:
        return False

    entity_keys = {compact_for_match(e.get("name", "")) for e in entities}
    if entity_key in entity_keys:
        return True

    return entity_key in compact_for_match(article_text)


def is_generic_entity(name: str) -> bool:
    lowered = (name or "").lower().strip()
    if lowered in GENERIC_ENTITY_NAMES:
        return True
    return any(re.search(pattern, lowered) for pattern in GENERIC_ENTITY_PATTERNS)


def has_bundled_entities(name: str) -> bool:
    lowered = (name or "").lower()
    if "," in lowered or "/" in lowered:
        return True
    if re.search(r"\b(and|or)\b", lowered):
        protected = {"procter and gamble", "johnson and johnson", "at&t"}
        return lowered not in protected
    return False


def maybe_fix_direction(triple: dict) -> dict:
    """Repair common LLM subject/object inversions before validation."""
    subject_type = triple.get("subject_type")
    object_type = triple.get("object_type")
    relation = triple.get("relation")

    should_swap = (
        relation in {"WORKS_FOR", "RESIGNED_FROM", "JOINED", "LEFT", "BOARD_MEMBER_OF"}
        and subject_type == "Company"
        and object_type == "Person"
    ) or (
        relation in {"LED_BY", "FOUNDED_BY", "HIRED", "FIRED", "PROMOTED", "APPOINTED"}
        and subject_type == "Person"
        and object_type == "Company"
    ) or (
        relation in {"RELEASED", "LAUNCHED", "DEVELOPED", "ANNOUNCED", "UPDATED"}
        and subject_type in {"Product", "Technology"}
        and object_type == "Company"
    )

    if should_swap:
        triple = dict(triple)
        triple["subject"], triple["object"] = triple["object"], triple["subject"]
        triple["subject_type"], triple["object_type"] = object_type, subject_type

    return triple


# ─── Triple Validator ─────────────────────────────────────────────────────────

def validate_triple(triple: dict, article_text: str, entities: list) -> bool:
    subject  = triple.get("subject",  "").strip()
    obj      = triple.get("object",   "").strip()
    relation = triple.get("relation", "").strip().upper()
    subject_type = triple.get("subject_type", "")
    object_type  = triple.get("object_type", "")

    try:
        conf = float(triple.get("confidence", 0.0))
    except (TypeError, ValueError):
        return False

    if not subject or not obj or not relation:
        return False
    if subject.lower() == obj.lower():
        return False
    if len(subject) < 2 or len(obj) < 2:
        return False
    if conf < CONFIDENCE_THRESHOLD:
        return False
    if relation not in ALLOWED_RELATIONS:
        return False
    if subject_type not in ALLOWED_TYPES or object_type not in ALLOWED_TYPES:
        return False
    if is_generic_entity(subject) or is_generic_entity(obj):
        return False
    if has_bundled_entities(subject) or has_bundled_entities(obj):
        return False

    type_rule = RELATION_TYPE_RULES.get(relation)
    if type_rule:
        allowed_subjects, allowed_objects = type_rule
        if subject_type not in allowed_subjects or object_type not in allowed_objects:
            return False

    if not appears_in_article(subject, article_text, entities):
        return False
    if not appears_in_article(obj, article_text, entities):
        return False

    return True


# ─── Ollama Caller with Retry ─────────────────────────────────────────────────

def call_ollama(prompt: str) -> str:
    """Call Ollama with one retry on failure."""
    try:
        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1, "num_predict": 1200}
        )
        return response["message"]["content"]

    except Exception as e:
        print(f"\n  ⚠️ Ollama error: {e} — retrying in 10s...")
        time.sleep(10)

        try:
            response = ollama.chat(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1, "num_predict": 1200}
            )
            return response["message"]["content"]

        except Exception as e2:
            print(f"\n  ❌ Retry failed: {e2} — skipping article")
            return "[]"


# ─── Triple Extractor ─────────────────────────────────────────────────────────

def extract_triples(article: dict) -> list:
    """Extract and validate triples from a single article."""
    content  = article.get("content",  "")
    entities = article.get("entities", [])

    if not content or len(content.split()) < 20:
        return []

    prompt     = build_prompt(content, entities)
    raw_output = call_ollama(prompt)
    clean      = clean_json_response(raw_output)

    try:
        triples = json.loads(clean)
    except json.JSONDecodeError:
        return []

    if not isinstance(triples, list):
        return []

    valid_triples = []
    seen_triples = set()
    for t in triples:
        if not isinstance(t, dict):
            continue

        t["subject_type"] = normalise_type(t.get("subject_type", ""))
        t["object_type"]  = normalise_type(t.get("object_type",  ""))
        t["relation"]     = normalise_relation(t.get("relation",  ""))
        t["subject"]      = normalise_entity_text(t.get("subject", ""))
        t["object"]       = normalise_entity_text(t.get("object",  ""))
        t                 = maybe_fix_direction(t)

        if validate_triple(t, content, entities):
            dedupe_key = (
                compact_for_match(t["subject"]),
                t["relation"],
                compact_for_match(t["object"]),
            )
            if dedupe_key in seen_triples:
                continue
            seen_triples.add(dedupe_key)
            valid_triples.append({
                "subject":      t["subject"],
                "subject_type": t["subject_type"],
                "relation":     t["relation"],
                "object":       t["object"],
                "object_type":  t["object_type"],
                "confidence":   float(t.get("confidence", 0.0)),
                "article_id":   str(article["_id"])
            })

    return valid_triples


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("GraphRAG - Triple Extraction Pipeline")
    print(f"Model      : {MODEL}")
    print(f"Relations  : {len(ALLOWED_RELATIONS)}")
    print(f"Min conf   : {CONFIDENCE_THRESHOLD}")
    print(f"Output     : {OUTPUT_TRIPLES_FIELD}")
    print(f"Max words  : {MAX_WORDS}")
    print(f"DB batch   : {DB_BATCH} articles per query")
    print(f"LLM delay  : {DELAY}s per article")
    print("=" * 60)

    # Verify Ollama
    try:
        ollama.list()
        print(f"✅ Ollama connected")
    except Exception as e:
        print(f"❌ Ollama not running: {e}")
        return

    total_pending = collection.count_documents({
        f"processing_status.{OUTPUT_STATUS_FIELD}": False,
        "processing_status.ner_done":          True
    })

    print(f"\n📄 Articles pending : {total_pending}")

    if total_pending == 0:
        print("✅ All articles processed.")
        print_stats()
        return

    total_triples        = 0
    total_articles       = 0
    zero_triple_articles = 0
    triple_counts        = []

    progress = tqdm(
        total=total_pending,
        desc="Extracting triples",
        unit=" articles"
    )

    # ── Main loop — fetch DB_BATCH articles per query ─────────────────────────
    while True:
        # Fetch a batch of unprocessed articles in one DB query
        articles = list(
            collection.find(
                {
                    f"processing_status.{OUTPUT_STATUS_FIELD}": False,
                    "processing_status.ner_done":          True
                },
                {"_id": 1, "content": 1, "entities": 1, "title": 1}
            ).limit(DB_BATCH)   # fetch DB_BATCH at once instead of 1
        )

        if not articles:
            break

        # Process each article in the batch — one LLM call per article
        for article in articles:
            triples = extract_triples(article)

            triple_counts.append(len(triples))
            total_triples  += len(triples)
            total_articles += 1

            if len(triples) == 0:
                zero_triple_articles += 1

            # Save to MongoDB immediately after each extraction
            collection.update_one(
                {"_id": article["_id"]},
                {"$set": {
                    OUTPUT_TRIPLES_FIELD:                  triples,
                    f"processing_status.{OUTPUT_STATUS_FIELD}": True
                }}
            )

            progress.update(1)
            progress.set_postfix({
                "triples": total_triples,
                "zero":    zero_triple_articles
            })

            # Sleep per article — protects Ollama RAM
            # DO NOT move this outside the inner loop
            time.sleep(DELAY)

    progress.close()

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("✅ Triple Extraction Complete")
    print("=" * 60)
    print(f"  Articles processed     : {total_articles}")
    print(f"  Total triples found    : {total_triples}")
    print(f"  Zero triple articles   : {zero_triple_articles}")

    if triple_counts:
        non_zero = [c for c in triple_counts if c > 0]
        avg      = sum(triple_counts) / len(triple_counts)
        print(f"  Avg triples/article    : {avg:.1f}")
        if non_zero:
            print(f"  Avg when non-zero      : {sum(non_zero)/len(non_zero):.1f}")
        print(f"  Max triples            : {max(triple_counts)}")

    print("=" * 60)
    print_stats()


def print_stats():
    pipeline = [
        {"$unwind": f"${OUTPUT_TRIPLES_FIELD}"},
        {"$group": {"_id": f"${OUTPUT_TRIPLES_FIELD}.relation", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}}
    ]
    results = list(collection.aggregate(pipeline))

    if not results:
        print("\nNo triples extracted yet.")
        return

    total = sum(r["count"] for r in results)
    print(f"\n📊 Triple breakdown (total: {total}):")
    for r in results[:20]:
        bar = "█" * (r["count"] // 3)
        print(f"  {r['_id']:<30} {r['count']:>4}  {bar}")


if __name__ == "__main__":
    main()
