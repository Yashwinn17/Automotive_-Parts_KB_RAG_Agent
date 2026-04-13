# 🔧 Day 22 — Automotive Parts Knowledge Base
### 84-Day Agentic AI Engineer Blueprint · Week 4: Advanced RAG + Vector Databases

> **"Brake pad for 2020 Honda Civic under $40"** — this single query exposes why keyword search is broken for parts catalogs. Semantic search + Pinecone metadata filtering fixes it.

---

## What This Builds

A **production-grade vector search system** over 10,500+ automotive parts:

| Component | Technology |
|-----------|-----------|
| Vector DB | Pinecone (Serverless, cosine similarity) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, free) |
| API | FastAPI with `/search` and `/ingest` endpoints |
| UI | Streamlit live demo |
| Filters | Pinecone server-side metadata filters |

## Architecture

```
CSV Catalog (10,500 rows)
        │
        ▼
Data Loader ──► SentenceTransformer ──► Pinecone Upsert (batch=100)
                (all-MiniLM-L6-v2)       namespace: parts-catalog
                                          metadata: make, model, year,
                                                    price, condition, etc.

User Query: "brake pad for 2020 Honda Civic under $40"
        │
        ▼
QueryParser ──► ParsedQuery
  • year    → {$eq: 2020}         ← server-side filter
  • make    → {$eq: "Honda"}      ← server-side filter
  • price   → {$lte: 40.0}        ← server-side filter
  • semantic_text → "brake pad for 2020 Honda Civic"
        │
        ▼
SentenceTransformer.encode(semantic_text) → 384-dim vector
        │
        ▼
Pinecone.query(vector, filter={...}, top_k=10)
  [Only 2020 Honda parts ≤ $40 are even considered]
        │
        ▼
Ranked Results by cosine similarity
```

## Pinecone Metadata Schema

```python
{
    "part_id":      str,   # UUID
    "part_name":    str,   # "Brake Pads"
    "category":     str,   # "Brakes"
    "sub_category": str,   # "Disc Brakes"
    "brand":        str,   # "Bosch"
    "condition":    str,   # "New" | "Remanufactured" | "OEM Surplus"
    "make":         str,   # "Honda"
    "model":        str,   # "Civic"
    "year":         int,   # 2020  ← numeric, enables $lte/$gte
    "price":        float, # 32.99 ← numeric, enables $lte/$gte
    "oem_number":   str,   # "OEM-BP-HON-2020-00042"
    "in_stock":     bool,  # True
    "description":  str,   # truncated to 500 chars
}
```

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/Yashwinn17/day22-auto-parts-kb
cd day22-auto-parts-kb
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# → Add your Pinecone API key (free tier at pinecone.io)

# 3. Generate the catalog
python scripts/generate_catalog.py
# ✅ Generated 10,500 rows → data/parts_catalog.csv
# Honda 2020 brake pads ≤ $40: 12 rows

# 4. Ingest into Pinecone
python -m src.ingestion.pinecone_ingestor
# ~5-10 min for 10,500 vectors on free tier

# 5. Run the Streamlit UI
streamlit run app.py

# OR: Run the FastAPI backend
uvicorn src.api.main:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

## Key Design Decisions

### Why sentence-transformers instead of OpenAI embeddings?

The blueprint constraint: **$0 budget, no paid API keys**.  
`all-MiniLM-L6-v2` is:
- Free and runs locally
- 384-dim (Pinecone free tier supports up to 1536-dim)  
- 5x faster than larger models, good enough for retrieval tasks
- Compatible with Pinecone's cosine similarity

For production: upgrade to `text-embedding-3-small` (OpenAI) or `mxbai-embed-large` for better recall.

### Upsert Strategy

```python
# Batch of 100 = safe for Pinecone free tier rate limits
# part_id = Pinecone vector ID → idempotent re-ingestion
vectors = [{"id": part_id, "values": embedding, "metadata": metadata}]
index.upsert(vectors=vectors, namespace="parts-catalog")
```

### Server-side Metadata Filtering

**Critical insight**: Pinecone applies metadata filters **before** ANN search.  
This means for `{year: 2020, make: "Honda", price: {$lte: 40}}`:
- Only ~50 vectors (out of 10,500) are in the ANN search space
- 200x smaller candidate set → higher precision, lower latency

Compare to **post-filter** (search all, then filter results): worse precision, can return 0 results even when matches exist.

## API Reference

### POST /search
```json
{
  "query": "brake pad for 2020 Honda Civic under $40",
  "top_k": 10,
  "in_stock_only": true
}
```

Response includes `filters_used` so you can show users exactly what was applied.

### POST /ingest
```
POST /ingest?csv_path=data/parts_catalog.csv
```
Idempotent — safe to re-run.

## Tests

```bash
pytest tests/ -v
# 22 tests, 0 dependencies on Pinecone (pure query parser logic)
```

## Next Level: Image-Based Search

`POST /search/image` (upload a photo of a part):

**Current stub**: Vision LLM captions the image → text search.  
**Production upgrade path**:
1. Re-ingest with CLIP (ViT-B/32, 512-dim) for true multimodal embeddings
2. Or: use LLaVA / Groq vision to generate a detailed caption → MiniLM search

## Folder Structure

```
day22-auto-parts-kb/
├── src/
│   ├── ingestion/
│   │   └── pinecone_ingestor.py  # Batch upsert pipeline
│   ├── search/
│   │   ├── query_parser.py       # NL → structured filters
│   │   └── semantic_search.py    # Core search engine
│   └── api/
│       └── main.py               # FastAPI endpoints
├── scripts/
│   └── generate_catalog.py       # 10,500-row CSV generator
├── tests/
│   └── test_query_parser.py      # 22 unit tests
├── data/                         # (generated, gitignored)
├── app.py                        # Streamlit UI
├── .env.example
└── requirements.txt
```

---



*Day 22 of 84 · github.com/Yashwinn17 · linkedin.com/in/yashwin-vasanth*
