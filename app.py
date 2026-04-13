"""
app.py — Streamlit UI for the Automotive Parts Knowledge Base
─────────────────────────────────────────────────────────────
Run:
  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent))
load_dotenv()

st.set_page_config(
    page_title = "AutoParts KB — Semantic Search",
    page_icon  = "🔧",
    layout     = "wide",
)

# ── Header ─────────────────────────────────────────────────────────────────

st.title("🔧 Automotive Parts Knowledge Base")
st.caption(
    "Day 22 — 84-Day Agentic AI Blueprint  |  "
    "Pinecone · sentence-transformers · FastAPI"
)
st.markdown("---")

# ── Sidebar: Structured Filters ────────────────────────────────────────────

with st.sidebar:
    st.header("Structured Filters")
    st.caption("Override auto-extracted values from query text")

    make   = st.selectbox("Make",  ["(auto)", "Honda", "Toyota", "Ford", "Chevrolet",
                                     "BMW", "Mercedes-Benz", "Nissan", "Subaru",
                                     "Volkswagen", "Hyundai", "Kia", "Jeep"])
    model  = st.text_input("Model", placeholder="e.g. Civic, F-150")
    year   = st.number_input("Year", min_value=0, max_value=2024, value=0, step=1,
                              help="0 = auto-detect from query")
    price  = st.slider("Max Price ($)", 0, 600, 0,
                       help="0 = auto-detect from query")
    cond   = st.selectbox("Condition", ["(any)", "New", "Remanufactured", "OEM Surplus"])
    stock  = st.checkbox("In-stock only", value=False)
    cat    = st.selectbox("Category", ["(any)", "Brakes", "Filters", "Suspension",
                                        "Engine", "Electrical", "Drivetrain",
                                        "Fuel System", "Exhaust"])
    top_k  = st.slider("Results to show", 3, 20, 8)

    st.markdown("---")
    st.caption("**Architecture**")
    st.code(
        "Pinecone  ← upsert (batch 100)\n"
        "Namespace : parts-catalog\n"
        "Dim       : 384 (MiniLM-L6)\n"
        "Metric    : cosine\n"
        "Filters   : server-side ANN",
        language="",
    )

# ── Main: Search Bar ───────────────────────────────────────────────────────

query = st.text_input(
    "🔍  Search query",
    placeholder="brake pad for 2020 Honda Civic under $40",
    help="Natural language. Price, year, make, model are auto-extracted.",
)

col1, col2 = st.columns([1, 5])
with col1:
    search_btn = st.button("Search", type="primary", use_container_width=True)

# ── Resolve sidebar values ─────────────────────────────────────────────────

_make  = None  if make  == "(auto)" else make
_model = model if model else None
_year  = int(year) if year > 0 else None
_price = float(price) if price > 0 else None
_cond  = None  if cond  == "(any)"  else cond
_cat   = None  if cat   == "(any)"  else cat

# ── Lazy init search engine ────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading search engine…")
def load_engine():
    if not os.getenv("PINECONE_API_KEY"):
        return None
    try:
        from src.search.semantic_search import PartsSearchEngine
        return PartsSearchEngine()
    except Exception as e:
        st.error(f"Could not load search engine: {e}")
        return None


engine = load_engine()

# ── Demo mode (no Pinecone key) ────────────────────────────────────────────

DEMO_RESULTS = [
    {"part_name": "Brake Pads", "brand": "Bosch", "make": "Honda", "model": "Civic",
     "year": 2020, "price": 32.99, "condition": "New", "in_stock": True,
     "oem_number": "OEM-BP-HON-2020-00042", "score": 0.951,
     "description": "Bosch new brake pads for 2020 Honda Civic. Low-dust ceramic compound, hardware kit included."},
    {"part_name": "Brake Pads", "brand": "Wagner", "make": "Honda", "model": "Civic",
     "year": 2020, "price": 28.50, "condition": "New", "in_stock": True,
     "oem_number": "OEM-BP-HON-2020-00189", "score": 0.934,
     "description": "Wagner new brake pads for 2020 Honda Civic. Direct OE replacement."},
    {"part_name": "Brake Pads", "brand": "Raybestos", "make": "Honda", "model": "Civic",
     "year": 2020, "price": 38.75, "condition": "New", "in_stock": False,
     "oem_number": "OEM-BP-HON-2020-00337", "score": 0.921,
     "description": "Raybestos new brake pads for 2020 Honda Civic. Quality-tested, ready to install."},
]

# ── Search Execution ───────────────────────────────────────────────────────

if search_btn and query:
    if engine is None:
        st.warning("⚠️  No PINECONE_API_KEY found — showing demo results.")
        results   = DEMO_RESULTS
        filters   = {"year": {"$eq": 2020}, "make": {"$eq": "Honda"}, "price": {"$lte": 40.0}}
        pq_text   = query
    else:
        with st.spinner("Searching…"):
            res_list, pq = engine.search(
                query,
                top_k        = top_k,
                make         = _make,
                model        = _model,
                year         = _year,
                price_max    = _price,
                condition    = _cond,
                in_stock_only = stock,
                category     = _cat,
            )
        results = [
            {
                "part_name":   r.part_name,
                "brand":       r.brand,
                "make":        r.make,
                "model":       r.model,
                "year":        r.year,
                "price":       r.price,
                "condition":   r.condition,
                "in_stock":    r.in_stock,
                "oem_number":  r.oem_number,
                "description": r.description,
                "score":       r.score,
            }
            for r in res_list
        ]
        filters = pq.filters
        pq_text = pq.semantic_text

    # ── Results display ────────────────────────────────────────────────

    st.markdown(f"**{len(results)} results** for `{query}`")

    with st.expander("Applied Pinecone filters", expanded=True):
        if filters:
            st.json(filters)
        else:
            st.caption("No metadata filters applied — pure semantic search")
        if engine is not None:
            st.caption(f"Semantic text sent to embedder: `{pq_text}`")

    for r in results:
        stock_badge = "🟢 In Stock" if r["in_stock"] else "🔴 Out of Stock"
        score_pct   = f"{r['score']*100:.1f}%"
        with st.container():
            cols = st.columns([3, 1, 1, 1, 1])
            with cols[0]:
                st.markdown(f"**{r['brand']} {r['part_name']}**  ·  {r['year']} {r['make']} {r['model']}")
                st.caption(r["description"][:120] + "…")
                st.caption(f"OEM: `{r['oem_number']}`")
            with cols[1]:
                st.metric("Price", f"${r['price']:.2f}")
            with cols[2]:
                st.metric("Score", score_pct)
            with cols[3]:
                st.caption(r["condition"])
            with cols[4]:
                st.caption(stock_badge)
            st.markdown("---")

    # ── Comparison table ────────────────────────────────────────────────
    if results:
        df = pd.DataFrame(results)[["brand", "part_name", "year", "make", "model",
                                     "price", "condition", "in_stock", "score"]]
        df.columns = ["Brand", "Part", "Year", "Make", "Model",
                       "Price $", "Condition", "In Stock", "Score"]
        st.dataframe(df.style.highlight_max(subset=["Score"], color="#d4edda"), use_container_width=True)

elif search_btn and not query:
    st.warning("Please enter a search query.")

# ── How it works section ────────────────────────────────────────────────────

with st.expander("📖 How this works"):
    st.markdown("""
**Why keyword search fails for parts catalogs:**
- "brake pad" matches 10,000 rows with no ranking
- User intent (year, make, price) is ignored
- Synonyms ("disc brake pad", "front pads") not matched

**Why semantic + metadata filtering wins:**
1. **Embedding** → Converts query to a 384-dim vector (MiniLM-L6-v2)
2. **Server-side metadata filter** → Pinecone narrows the search space to only vectors matching `{year: 2020, make: "Honda", price: {$lte: 40}}`
3. **ANN (Approximate Nearest Neighbor)** → Cosine similarity over the filtered subset
4. **Re-rank** → Top-k by semantic score

Result: "brake pad for 2020 Honda Civic under $40" instantly finds the 3 best-matching pads, not 10,000 random hits.
    """)

st.markdown(
    "<div style='text-align:center;color:gray;font-size:12px;margin-top:2rem'>"
    "Day 22 · 84-Day Agentic AI Blueprint · github.com/Yashwinn17"
    "</div>",
    unsafe_allow_html=True,
)
