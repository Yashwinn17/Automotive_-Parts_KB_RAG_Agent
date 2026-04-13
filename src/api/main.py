"""
src/api/main.py
───────────────
FastAPI application for the Automotive Parts Knowledge Base.

Endpoints:
  POST /search          — Semantic search with metadata filters
  POST /ingest          — Trigger ingestion from the catalog CSV
  GET  /health          — Liveness check
  GET  /index/stats     — Pinecone index statistics

Run:
  uvicorn src.api.main:app --reload --port 8000
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(
    title        = "Automotive Parts Knowledge Base API",
    description  = (
        "Production-grade semantic search over 10K+ automotive parts. "
        "Combines vector similarity with Pinecone metadata filters for "
        "precision retrieval (make, model, year, price range, condition)."
    ),
    version      = "1.0.0",
    docs_url     = "/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# ── Lazy-load heavy objects (avoids import-time crashes if keys missing) ──
_search_engine = None
_ingestor      = None


def get_search_engine():
    global _search_engine
    if _search_engine is None:
        from src.search.semantic_search import PartsSearchEngine
        _search_engine = PartsSearchEngine()
    return _search_engine


def get_ingestor():
    global _ingestor
    if _ingestor is None:
        from src.ingestion.pinecone_ingestor import PartsIngestor
        _ingestor = PartsIngestor()
    return _ingestor


# ── Request / Response models ─────────────────────────────────────────────

class SearchRequest(BaseModel):
    query:          str   = Field(...,  example="brake pad for 2020 Honda Civic under $40")
    top_k:          int   = Field(10,   ge=1, le=50)
    make:           Optional[str]   = Field(None, example="Honda")
    model:          Optional[str]   = Field(None, example="Civic")
    year:           Optional[int]   = Field(None, ge=1990, le=2025, example=2020)
    price_max:      Optional[float] = Field(None, ge=0, example=40.0)
    price_min:      Optional[float] = Field(None, ge=0)
    condition:      Optional[str]   = Field(None, example="New")
    in_stock_only:  bool            = Field(False)
    category:       Optional[str]   = Field(None, example="Brakes")

    class Config:
        json_schema_extra = {
            "example": {
                "query":     "brake pad for 2020 Honda Civic under $40",
                "top_k":     10,
                "in_stock_only": True,
            }
        }


class PartResult(BaseModel):
    part_id:     str
    part_name:   str
    brand:       str
    make:        str
    model:       str
    year:        int
    price:       float
    condition:   str
    in_stock:    bool
    oem_number:  str
    description: str
    score:       float


class SearchResponse(BaseModel):
    query:        str
    filters_used: dict
    total:        int
    results:      list[PartResult]


class IngestResponse(BaseModel):
    status:    str
    upserted:  int
    message:   str


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "auto-parts-kb"}


@app.get("/index/stats")
def index_stats():
    """Returns Pinecone index statistics (vector count, namespace info)."""
    try:
        engine = get_search_engine()
        stats  = engine.index.describe_index_stats()
        return {"stats": stats.to_dict()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    """
    Semantic search over the automotive parts catalog.

    Supports natural-language queries like:
    - "brake pad for 2020 Honda Civic under $40"
    - "remanufactured alternator Toyota Camry"
    - "NGK spark plugs Subaru WRX in stock"

    Structured filter fields (make, model, year, price_max etc.) are
    extracted automatically from the query text, OR can be passed
    explicitly to override.
    """
    try:
        engine = get_search_engine()
        results, pq = engine.search(
            req.query,
            top_k        = req.top_k,
            make         = req.make,
            model        = req.model,
            year         = req.year,
            price_max    = req.price_max,
            price_min    = req.price_min,
            condition    = req.condition,
            in_stock_only = req.in_stock_only,
            category     = req.category,
        )
        return SearchResponse(
            query        = req.query,
            filters_used = pq.filters,
            total        = len(results),
            results      = [
                PartResult(
                    part_id     = r.part_id,
                    part_name   = r.part_name,
                    brand       = r.brand,
                    make        = r.make,
                    model       = r.model,
                    year        = r.year,
                    price       = r.price,
                    condition   = r.condition,
                    in_stock    = r.in_stock,
                    oem_number  = r.oem_number,
                    description = r.description,
                    score       = round(r.score, 4),
                )
                for r in results
            ],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search/image", response_model=SearchResponse)
async def search_by_image(file: UploadFile = File(...), top_k: int = 10):
    """
    [NEXT LEVEL] Upload a photo of an automotive part to find matches.
    The image is captioned by a vision model and then searched semantically.
    """
    try:
        image_bytes = await file.read()
        engine  = get_search_engine()
        results = engine.search_by_image(image_bytes, top_k=top_k)
        return SearchResponse(
            query        = f"[image: {file.filename}]",
            filters_used = {},
            total        = len(results),
            results      = [
                PartResult(**{
                    k: getattr(r, k) for k in PartResult.model_fields
                })
                for r in results
            ],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
def ingest(csv_path: str = "data/parts_catalog.csv"):
    """
    Trigger ingestion of the parts catalog CSV into Pinecone.
    Idempotent — safe to re-run; existing vectors are updated in place.
    """
    path = Path(csv_path)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"CSV not found: {csv_path}. Run scripts/generate_catalog.py first."
        )
    try:
        ingestor = get_ingestor()
        result   = ingestor.ingest(path)
        return IngestResponse(
            status   = "success",
            upserted = result["upserted"],
            message  = f"Successfully upserted {result['upserted']:,} vectors into Pinecone.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
