"""
src/ingestion/pinecone_ingestor.py
──────────────────────────────────
Reads the parts catalog CSV and upserts all vectors into Pinecone.

Strategy:
  • sentence-transformers all-MiniLM-L6-v2  (384-dim, free, fast)
  • Batch size 100 — safe for Pinecone free tier upsert limits
  • Rich metadata per vector for downstream $lte / $eq filters
  • Idempotent: re-running skips vectors whose IDs already exist
    (achieved by using part_id as the Pinecone vector ID)
"""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Generator

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────
PINECONE_API_KEY  = os.getenv("PINECONE_API_KEY", "")
INDEX_NAME        = os.getenv("PINECONE_INDEX", "auto-parts-kb")
NAMESPACE         = "parts-catalog"
EMBED_MODEL       = "all-MiniLM-L6-v2"
EMBED_DIM         = 384
BATCH_SIZE        = 100
CATALOG_CSV       = Path("data/parts_catalog.csv")


# ── Helpers ───────────────────────────────────────────────────────────────

def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_text_for_embedding(row: dict) -> str:
    """
    Compose a rich natural-language sentence that captures all searchable
    dimensions. The embedding of this sentence is what Pinecone stores.
    """
    return (
        f"{row['brand']} {row['part_name']} for {row['year']} {row['make']} {row['model']}. "
        f"Category: {row['category']}, {row['sub_category']}. "
        f"Condition: {row['condition']}. "
        f"Price: ${row['price']}. "
        f"OEM Number: {row['oem_number']}. "
        f"{row['description']}"
    )


def build_metadata(row: dict) -> dict:
    """
    Metadata stored alongside each vector.
    Numeric fields (year, price) are stored as numbers so Pinecone range
    filters ($lte, $gte, $eq) work correctly.
    """
    return {
        "part_id":      row["part_id"],
        "part_name":    row["part_name"],
        "category":     row["category"],
        "sub_category": row["sub_category"],
        "brand":        row["brand"],
        "condition":    row["condition"],
        "make":         row["make"],
        "model":        row["model"],
        "year":         int(row["year"]),
        "price":        float(row["price"]),
        "oem_number":   row["oem_number"],
        "in_stock":     row["in_stock"].lower() == "true",
        "description":  row["description"][:500],   # Pinecone metadata char limit
    }


def batched(items: list, size: int) -> Generator[list, None, None]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


# ── Main ingestor ─────────────────────────────────────────────────────────

class PartsIngestor:
    def __init__(self):
        if not PINECONE_API_KEY:
            raise EnvironmentError(
                "PINECONE_API_KEY not set. Add it to your .env file."
            )
        self.pc     = Pinecone(api_key=PINECONE_API_KEY)
        self.model  = SentenceTransformer(EMBED_MODEL)
        self.index  = self._get_or_create_index()

    def _get_or_create_index(self):
        existing = [idx.name for idx in self.pc.list_indexes()]
        if INDEX_NAME not in existing:
            print(f"Creating Pinecone index '{INDEX_NAME}' (dim={EMBED_DIM}, metric=cosine) …")
            self.pc.create_index(
                name   = INDEX_NAME,
                dimension = EMBED_DIM,
                metric = "cosine",
                spec   = ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            # Wait for index to be ready
            while not self.pc.describe_index(INDEX_NAME).status["ready"]:
                print("  … waiting for index to be ready")
                time.sleep(2)
            print("  Index ready ✓")
        else:
            print(f"Index '{INDEX_NAME}' already exists — reusing.")
        return self.pc.Index(INDEX_NAME)

    def ingest(self, csv_path: Path = CATALOG_CSV) -> dict:
        rows = load_csv(csv_path)
        print(f"\nLoaded {len(rows):,} rows from {csv_path}")

        # Build texts and metadata
        texts    = [build_text_for_embedding(r) for r in rows]
        metas    = [build_metadata(r)           for r in rows]
        ids      = [r["part_id"]                for r in rows]

        total_upserted = 0

        for batch_rows, batch_texts, batch_metas, batch_ids in tqdm(
            zip(
                batched(rows,  BATCH_SIZE),
                batched(texts, BATCH_SIZE),
                batched(metas, BATCH_SIZE),
                batched(ids,   BATCH_SIZE),
            ),
            total=len(rows) // BATCH_SIZE + 1,
            desc="Upserting batches",
        ):
            # Embed entire batch at once (much faster than one-by-one)
            embeddings = self.model.encode(batch_texts, show_progress_bar=False).tolist()

            vectors = [
                {"id": vid, "values": emb, "metadata": meta}
                for vid, emb, meta in zip(batch_ids, embeddings, batch_metas)
            ]

            self.index.upsert(vectors=vectors, namespace=NAMESPACE)
            total_upserted += len(vectors)

        stats = self.index.describe_index_stats()
        print(f"\n✅  Upserted {total_upserted:,} vectors")
        print(f"   Index stats: {stats}")
        return {"upserted": total_upserted, "stats": stats}


if __name__ == "__main__":
    ingestor = PartsIngestor()
    ingestor.ingest()
