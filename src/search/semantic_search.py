"""
src/search/semantic_search.py
──────────────────────────────
Semantic search over the Pinecone parts index.

Key design decisions:
  • Same embedding model as ingestion (all-MiniLM-L6-v2) — must match.
  • Pinecone metadata filters applied SERVER-SIDE before ANN scoring.
    This means only vectors matching the filter are considered,
    making the effective result space much smaller and more accurate.
  • top_k=20 fetched, re-ranked by relevance score, returned top_k_return.
  • Optional image search hook (stub) for the Next Level feature.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

from src.search.query_parser import ParsedQuery, QueryParser

load_dotenv()

INDEX_NAME  = os.getenv("PINECONE_INDEX", "auto-parts-kb")
NAMESPACE   = "parts-catalog"
EMBED_MODEL = "all-MiniLM-L6-v2"


@dataclass
class SearchResult:
    part_id:      str
    part_name:    str
    brand:        str
    make:         str
    model:        str
    year:         int
    price:        float
    condition:    str
    in_stock:     bool
    oem_number:   str
    description:  str
    score:        float          # cosine similarity [0, 1]

    def __str__(self):
        stock = "✓ In Stock" if self.in_stock else "✗ Out of Stock"
        return (
            f"[{self.score:.3f}] {self.brand} {self.part_name} — "
            f"{self.year} {self.make} {self.model} — "
            f"${self.price:.2f} — {self.condition} — {stock}"
        )


class PartsSearchEngine:
    """
    Thin wrapper around Pinecone query + query_parser.
    One instance per process; model is loaded once.
    """

    def __init__(self):
        api_key = os.getenv("PINECONE_API_KEY", "")
        if not api_key:
            raise EnvironmentError("PINECONE_API_KEY not set.")
        self.pc     = Pinecone(api_key=api_key)
        self.index  = self.pc.Index(INDEX_NAME)
        self.model  = SentenceTransformer(EMBED_MODEL)
        self.parser = QueryParser()

    # ── Core search ───────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 10,
        *,
        # Optional structured overrides (from UI form fields)
        make:         str   | None = None,
        model:        str   | None = None,
        year:         int   | None = None,
        price_max:    float | None = None,
        price_min:    float | None = None,
        condition:    str   | None = None,
        in_stock_only: bool        = False,
        category:     str   | None = None,
    ) -> tuple[list[SearchResult], ParsedQuery]:
        """
        Returns (results, parsed_query).
        parsed_query is exposed so callers can show the user what filters
        were applied (great for debugging and UX transparency).
        """
        pq = self.parser.parse(
            query,
            make=make, model=model, year=year,
            price_max=price_max, price_min=price_min,
            condition=condition, in_stock_only=in_stock_only,
            category=category,
        )

        # Embed the semantic portion of the query
        vector = self.model.encode(pq.semantic_text).tolist()

        # Pinecone query — metadata filter is applied server-side
        response = self.index.query(
            vector    = vector,
            top_k     = top_k,
            namespace = NAMESPACE,
            filter    = pq.filters if pq.filters else None,
            include_metadata = True,
        )

        results = [self._match_to_result(m) for m in response.matches]
        return results, pq

    # ── Image search (Next Level stub) ────────────────────────────────────

    def search_by_image(self, image_bytes: bytes, top_k: int = 10) -> list[SearchResult]:
        """
        [NEXT LEVEL] Upload a photo of a part → find similar parts.

        Production implementation would:
        1. Run image through a CLIP or BLIP-2 vision encoder.
        2. Project into the same embedding space as text vectors.
        3. Query Pinecone with the image embedding.

        For Day 22 the index is text-only (all-MiniLM-L6-v2 is text-only).
        A dual-encoder upgrade path:
          - Re-ingest with CLIP (ViT-B/32, dim=512) for multimodal search.
          - Or: use a vision LLM to caption the image, then call text search.
        """
        # Stub: use vision LLM caption → text search
        caption = self._caption_image(image_bytes)
        results, _ = self.search(caption, top_k=top_k)
        return results

    def _caption_image(self, image_bytes: bytes) -> str:
        """
        Placeholder: in production, call Groq vision or local LLaVA model.
        """
        return "automotive part"

    # ── Internal ─────────────────────────────────────────────────────────

    @staticmethod
    def _match_to_result(match: Any) -> SearchResult:
        m = match.metadata
        return SearchResult(
            part_id     = m.get("part_id", match.id),
            part_name   = m.get("part_name", ""),
            brand       = m.get("brand", ""),
            make        = m.get("make", ""),
            model       = m.get("model", ""),
            year        = int(m.get("year", 0)),
            price       = float(m.get("price", 0)),
            condition   = m.get("condition", ""),
            in_stock    = bool(m.get("in_stock", False)),
            oem_number  = m.get("oem_number", ""),
            description = m.get("description", ""),
            score       = match.score,
        )


# ── CLI demo ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    engine = PartsSearchEngine()

    demo_queries = [
        "brake pad for 2020 Honda Civic under $40",
        "remanufactured alternator 2018 Toyota Camry",
        "shock absorbers Ford F-150 2019 in stock",
    ]

    for q in demo_queries:
        print(f"\n{'═'*60}")
        print(f"QUERY: {q}")
        results, pq = engine.search(q, top_k=5)
        print(pq)
        print("\nResults:")
        for r in results:
            print(f"  {r}")
