"""
scan_domains.py
---------------
Scans CC-News dataset and counts articles per domain.
Run this BEFORE fetch_articles.py to build an accurate whitelist.

Shows top 200 domains so you can identify which ones are
tech/business relevant for your whitelist.

Usage:
    python ingestion/scan_domains.py
"""

from datasets import load_dataset
from collections import Counter
from tqdm import tqdm

SCAN_LIMIT = 500000  # scan first 500k articles

print("=" * 60)
print("CC-News Domain Scanner")
print(f"Scanning first {SCAN_LIMIT:,} articles...")
print("=" * 60)

dataset = load_dataset(
    "cc_news",
    split="train",
    streaming=True,
    trust_remote_code=True
)

domain_counts = Counter()
scanned       = 0

progress = tqdm(dataset, total=SCAN_LIMIT, desc="Scanning", unit=" articles")

for article in progress:
    scanned += 1
    if scanned >= SCAN_LIMIT:
        break

    domain = article.get("domain", "") or ""
    domain = domain.lower().strip()
    if domain.startswith("www."):
        domain = domain[4:]

    if domain:
        domain_counts[domain] += 1

print(f"\n✅ Scanned {scanned:,} articles")
print(f"📊 Unique domains found: {len(domain_counts):,}")

print("\n" + "=" * 60)
print("Top 200 domains in CC-News:")
print("=" * 60)
print(f"{'RANK':<6} {'DOMAIN':<45} {'ARTICLES':>8}")
print("─" * 60)

for i, (domain, count) in enumerate(domain_counts.most_common(200)):
    print(f"{i+1:<6} {domain:<45} {count:>8}")

# Save to file for reference
with open("domain_scan_results.txt", "w") as f:
    f.write(f"Scanned {scanned:,} articles\n")
    f.write(f"Unique domains: {len(domain_counts):,}\n\n")
    f.write(f"{'RANK':<6} {'DOMAIN':<45} {'ARTICLES':>8}\n")
    f.write("─" * 60 + "\n")
    for i, (domain, count) in enumerate(domain_counts.most_common(200)):
        f.write(f"{i+1:<6} {domain:<45} {count:>8}\n")

print("\n✅ Results also saved to domain_scan_results.txt")
print("Use this list to build your whitelist in fetch_articles.py")