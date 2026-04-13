"""
src/search/query_parser.py
──────────────────────────
Converts a raw natural-language query like:
    "brake pad for 2020 Honda Civic under $40"
into:
    1. A semantic search text (for embedding)
    2. A Pinecone metadata filter dict

Approach: regex + keyword heuristics (no LLM needed for this step).
This keeps the hot path fast (~0ms) and deterministic.
The caller can override or augment with explicit filter params.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# ── Known vocabularies ────────────────────────────────────────────────────

MAKES = [
    "Honda", "Toyota", "Ford", "Chevrolet", "Chevy", "BMW", "Mercedes", "Mercedes-Benz",
    "Nissan", "Subaru", "Volkswagen", "VW", "Hyundai", "Kia", "Jeep", "Ram", "Dodge",
    "Lexus", "Audi", "Mazda", "Mitsubishi", "Volvo", "Acura", "Infiniti",
]

CONDITIONS = ["new", "remanufactured", "reman", "oem surplus", "surplus"]

MAKE_ALIASES = {"chevy": "Chevrolet", "vw": "Volkswagen", "mercedes": "Mercedes-Benz"}


# ── Parsed query dataclass ────────────────────────────────────────────────

@dataclass
class ParsedQuery:
    # Raw user input (unchanged)
    raw: str

    # Text sent to the embedding model
    semantic_text: str

    # Pinecone metadata filter dict (may be empty)
    filters: dict = field(default_factory=dict)

    # Extracted structured fields (for display / debug)
    make:  str | None = None
    model: str | None = None
    year:  int | None = None
    price_max: float | None = None
    price_min: float | None = None
    condition: str | None = None
    in_stock_only: bool = False

    def __str__(self):
        parts = [f"  query:     '{self.raw}'"]
        if self.make:       parts.append(f"  make:      {self.make}")
        if self.model:      parts.append(f"  model:     {self.model}")
        if self.year:       parts.append(f"  year:      {self.year}")
        if self.price_max:  parts.append(f"  price ≤    ${self.price_max}")
        if self.price_min:  parts.append(f"  price ≥    ${self.price_min}")
        if self.condition:  parts.append(f"  condition: {self.condition}")
        if self.in_stock_only: parts.append("  in_stock:  True")
        if self.filters:    parts.append(f"  filters:   {self.filters}")
        return "\n".join(parts)


# ── Parser ────────────────────────────────────────────────────────────────

class QueryParser:
    """
    Stateless parser — call parse() on every query.
    Extra kwargs override/augment extracted values (useful for UI form fields).
    """

    # Pre-compiled patterns
    _YEAR_RE      = re.compile(r"\b(20\d{2}|19[89]\d)\b")
    _PRICE_MAX_RE = re.compile(r"(?:under|less than|below|<|max|≤)\s*\$?\s*(\d+(?:\.\d+)?)")
    _PRICE_MIN_RE = re.compile(r"(?:over|more than|above|>|min|≥|at least)\s*\$?\s*(\d+(?:\.\d+)?)")
    _PRICE_RANGE  = re.compile(r"\$?\s*(\d+(?:\.\d+)?)\s*(?:to|-)\s*\$?\s*(\d+(?:\.\d+)?)")
    _INSTOCK_RE   = re.compile(r"\bin[\s-]?stock\b|\bavailable\b", re.I)

    def parse(
        self,
        raw: str,
        *,
        make: str  | None = None,
        model: str | None = None,
        year: int  | None = None,
        price_max: float | None = None,
        price_min: float | None = None,
        condition: str | None = None,
        in_stock_only: bool = False,
        category: str | None = None,
    ) -> ParsedQuery:

        text = raw.lower()
        filters: dict = {}

        # ── Year ────────────────────────────────────────────────────────
        if year is None:
            m = self._YEAR_RE.search(raw)
            if m:
                year = int(m.group(1))
        if year is not None:
            filters["year"] = {"$eq": year}

        # ── Make ────────────────────────────────────────────────────────
        if make is None:
            for m_name in sorted(MAKES, key=len, reverse=True):   # longer first avoids partial matches
                # Word-boundary match so "ceramic" doesn't hit "Ram"
                if re.search(r'\b' + re.escape(m_name) + r'\b', raw, re.I):
                    make = MAKE_ALIASES.get(m_name.lower(), m_name)
                    break
        if make is not None:
            resolved = MAKE_ALIASES.get(make.lower(), make)
            # Title-case normalise
            filters["make"] = {"$eq": resolved}

        # ── Model ───────────────────────────────────────────────────────
        if model is not None:
            filters["model"] = {"$eq": model}

        # ── Price ────────────────────────────────────────────────────────
        # Check range first ("$20 to $50")
        rng = self._PRICE_RANGE.search(raw)
        if rng:
            price_min = price_min or float(rng.group(1))
            price_max = price_max or float(rng.group(2))
        else:
            if price_max is None:
                m = self._PRICE_MAX_RE.search(text)
                if m:
                    price_max = float(m.group(1))
            if price_min is None:
                m = self._PRICE_MIN_RE.search(text)
                if m:
                    price_min = float(m.group(1))

        price_filter: dict = {}
        if price_max is not None:
            price_filter["$lte"] = price_max
        if price_min is not None:
            price_filter["$gte"] = price_min
        if price_filter:
            filters["price"] = price_filter

        # ── Condition ────────────────────────────────────────────────────
        if condition is None:
            for c in CONDITIONS:
                if c in text:
                    condition = "Remanufactured" if "reman" in c else c.title()
                    break
        if condition is not None:
            filters["condition"] = {"$eq": condition}

        # ── Category ─────────────────────────────────────────────────────
        if category is not None:
            filters["category"] = {"$eq": category}

        # ── In-stock ─────────────────────────────────────────────────────
        if not in_stock_only:
            in_stock_only = bool(self._INSTOCK_RE.search(text))
        if in_stock_only:
            filters["in_stock"] = {"$eq": True}

        # ── Build semantic text ───────────────────────────────────────────
        # Strip price / stock phrases to get cleaner part-description embedding
        semantic = re.sub(
            r"(?:under|less than|below|over|more than|above|in[\s-]?stock|available)\s*\$?\s*\d*",
            "",
            raw,
            flags=re.I,
        ).strip()
        semantic = re.sub(r"\s{2,}", " ", semantic)

        return ParsedQuery(
            raw           = raw,
            semantic_text = semantic,
            filters       = filters,
            make          = make,
            model         = model,
            year          = year,
            price_max     = price_max,
            price_min     = price_min,
            condition     = condition,
            in_stock_only = in_stock_only,
        )


# ── Quick demo ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = QueryParser()
    queries = [
        "brake pad for 2020 Honda Civic under $40",
        "remanufactured alternator Toyota Camry 2018",
        "shock absorbers Ford F-150 2019 in stock",
        "BMW 3 Series oil filter $10 to $25",
        "NGK spark plugs Subaru WRX",
    ]
    for q in queries:
        pq = parser.parse(q)
        print(f"\n{'─'*60}")
        print(pq)
