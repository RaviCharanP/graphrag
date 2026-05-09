"""
date_parser.py
--------------
Extracts date mentions from natural language queries.
Used to enable date-filtered retrieval in GraphRAG pipeline.

Handles:
    Explicit dates : "May 5 2026", "5th May 2026", "2026-05-05"
    Relative dates : "today", "yesterday", "last week", "this month"
    Partial dates  : "May 2026" (month only), "2026" (year only)

Returns DateFilter object with year/month/day and filter_type.
"""

import re
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from typing import Optional


@dataclass
class DateFilter:
    """
    Represents a date filter extracted from a query.

    filter_type:
        "exact"   — specific day (year + month + day)
        "month"   — specific month (year + month)
        "year"    — specific year only
        "range"   — date range (start_date to end_date)
        "none"    — no date found in query
    """
    filter_type : str = "none"
    year        : Optional[int] = None
    month       : Optional[int] = None
    day         : Optional[int] = None
    start_date  : Optional[str] = None
    end_date    : Optional[str] = None
    raw_text    : str = ""

    def to_chroma_filter(self) -> Optional[dict]:
        """
        Convert to Chroma metadata filter.
        Returns None if no date filter applicable.
        """
        if self.filter_type == "none":
            return None

        if self.filter_type == "exact" and self.year and self.month and self.day:
            date_str = f"{self.year}-{self.month:02d}-{self.day:02d}"
            return {"date": {"$eq": date_str}}

        if self.filter_type == "month" and self.year and self.month:
            # Match all dates in that month using prefix
            prefix = f"{self.year}-{self.month:02d}"
            # Chroma doesn't support LIKE — use range instead
            start = f"{self.year}-{self.month:02d}-01"
            end   = f"{self.year}-{self.month:02d}-31"
            return {"$and": [
                {"date": {"$gte": start}},
                {"date": {"$lte": end}}
            ]}

        if self.filter_type == "year" and self.year:
            start = f"{self.year}-01-01"
            end   = f"{self.year}-12-31"
            return {"$and": [
                {"date": {"$gte": start}},
                {"date": {"$lte": end}}
            ]}

        if self.filter_type == "range" and self.start_date and self.end_date:
            return {"$and": [
                {"date": {"$gte": self.start_date}},
                {"date": {"$lte": self.end_date}}
            ]}

        return None

    def human_readable(self) -> str:
        if self.filter_type == "none":
            return "no date filter"
        if self.filter_type == "exact":
            return f"{self.year}-{self.month:02d}-{self.day:02d}"
        if self.filter_type == "month":
            months = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                      "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            return f"{months[self.month]} {self.year}"
        if self.filter_type == "year":
            return f"year {self.year}"
        if self.filter_type == "range":
            return f"{self.start_date} to {self.end_date}"
        return "unknown"


# ─── Month name mappings ──────────────────────────────────────────────────────
MONTH_NAMES = {
    "january": 1,  "jan": 1,
    "february": 2, "feb": 2,
    "march": 3,    "mar": 3,
    "april": 4,    "apr": 4,
    "may": 5,
    "june": 6,     "jun": 6,
    "july": 7,     "jul": 7,
    "august": 8,   "aug": 8,
    "september": 9,"sep": 9,  "sept": 9,
    "october": 10, "oct": 10,
    "november": 11,"nov": 11,
    "december": 12,"dec": 12,
}


def _today() -> datetime:
    return datetime.now(tz=timezone.utc)


def extract_date_filter(query: str) -> DateFilter:
    """
    Extract date filter from natural language query.
    Returns DateFilter with filter_type="none" if no date found.
    """
    q     = query.lower().strip()
    today = _today()

    # ── Relative dates ────────────────────────────────────────────────────────

    if re.search(r'\btoday\b', q):
        return DateFilter(
            filter_type="exact",
            year=today.year, month=today.month, day=today.day,
            raw_text="today"
        )

    if re.search(r'\byesterday\b', q):
        yesterday = today - timedelta(days=1)
        return DateFilter(
            filter_type="exact",
            year=yesterday.year, month=yesterday.month, day=yesterday.day,
            raw_text="yesterday"
        )

    if re.search(r'\bthis week\b|\blast 7 days\b|\bpast week\b', q):
        start = today - timedelta(days=7)
        return DateFilter(
            filter_type="range",
            start_date=start.strftime("%Y-%m-%d"),
            end_date=today.strftime("%Y-%m-%d"),
            raw_text="this week"
        )

    if re.search(r'\blast week\b', q):
        start = today - timedelta(days=14)
        end   = today - timedelta(days=7)
        return DateFilter(
            filter_type="range",
            start_date=start.strftime("%Y-%m-%d"),
            end_date=end.strftime("%Y-%m-%d"),
            raw_text="last week"
        )

    if re.search(r'\bthis month\b|\bcurrent month\b', q):
        return DateFilter(
            filter_type="month",
            year=today.year, month=today.month,
            raw_text="this month"
        )

    if re.search(r'\blast month\b', q):
        if today.month == 1:
            year, month = today.year - 1, 12
        else:
            year, month = today.year, today.month - 1
        return DateFilter(
            filter_type="month",
            year=year, month=month,
            raw_text="last month"
        )

    if re.search(r'\bthis year\b|\bcurrent year\b', q):
        return DateFilter(
            filter_type="year",
            year=today.year,
            raw_text="this year"
        )

    # ── Explicit date patterns ────────────────────────────────────────────────

    # Pattern: "May 5 2026", "May 5th 2026", "5 May 2026",
    # and spaced ordinals like "5 th May 2026".
    for month_name, month_num in MONTH_NAMES.items():
        # "Month DD YYYY" or "Month DDth YYYY"
        match = re.search(
            rf'\b{month_name}\s+(\d{{1,2}})\s*(?:st|nd|rd|th)?\s+(\d{{4}})\b',
            q
        )
        if match:
            day, year = int(match.group(1)), int(match.group(2))
            if 1 <= day <= 31 and 2020 <= year <= 2030:
                return DateFilter(
                    filter_type="exact",
                    year=year, month=month_num, day=day,
                    raw_text=match.group(0)
                )

        # "DD Month YYYY" or "DDth Month YYYY"
        match = re.search(
            rf'\b(\d{{1,2}})\s*(?:st|nd|rd|th)?\s+{month_name}\s+(\d{{4}})\b',
            q
        )
        if match:
            day, year = int(match.group(1)), int(match.group(2))
            if 1 <= day <= 31 and 2020 <= year <= 2030:
                return DateFilter(
                    filter_type="exact",
                    year=year, month=month_num, day=day,
                    raw_text=match.group(0)
                )

        # "Month YYYY" — month only
        match = re.search(
            rf'\b{month_name}\s+(\d{{4}})\b',
            q
        )
        if match:
            year = int(match.group(1))
            if 2020 <= year <= 2030:
                return DateFilter(
                    filter_type="month",
                    year=year, month=month_num,
                    raw_text=match.group(0)
                )

    # Pattern: "YYYY-MM-DD" or "DD/MM/YYYY" or "MM/DD/YYYY"
    match = re.search(r'\b(\d{4})-(\d{2})-(\d{2})\b', q)
    if match:
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 2020 <= year <= 2030 and 1 <= month <= 12 and 1 <= day <= 31:
            return DateFilter(
                filter_type="exact",
                year=year, month=month, day=day,
                raw_text=match.group(0)
            )

    # Pattern: "DD/MM/YYYY"

    match = re.search(r'\b(\d{1,2})/(\d{1,2})/(\d{4})\b', q)
    if match:
        day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 2020 <= year <= 2030 and 1 <= month <= 12 and 1 <= day <= 31:
            return DateFilter(
                filter_type="exact",
                year=year, month=month, day=day,
                raw_text=match.group(0)
            )

    # Pattern: standalone year "in 2026"
    match = re.search(r'\bin\s+(202[0-9])\b|\b(202[0-9])\b', q)
    if match:
        year = int(match.group(1) or match.group(2))
        return DateFilter(
            filter_type="year",
            year=year,
            raw_text=str(year)
        )

    return DateFilter(filter_type="none")


if __name__ == "__main__":
    test_queries = [
        "what happened on May 5 2026",
        "tell me all news on 5-5-2026",
        "latest AI news today",
        "what did Microsoft announce yesterday",
        "news from this week",
        "OpenAI updates this month",
        "what happened in January 2026",
        "Microsoft acquisitions in 2026",
        "latest Nvidia news",  # no date
        "what happened on 15/05/2026",
    ]

    print("Date Filter Extraction Test")
    print("=" * 60)
    for q in test_queries:
        f = extract_date_filter(q)
        print(f"\nQuery  : {q}")
        print(f"Filter : {f.filter_type} → {f.human_readable()}")
        print(f"Chroma : {f.to_chroma_filter()}")
