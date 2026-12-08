"""
src/ui/search_explorer.py

A small web page for trying the search by hand: type a query, drag the alpha slider,
(optionally) set filters, press "Apply", and see the results.

Run from the project root, with the virtual environment active:
    python -m streamlit run src/ui/search_explorer.py

Nothing is searched until you press Apply, so dragging sliders costs no Cohere calls.
Each Apply costs 1 Cohere embedding call (+1 rerank call if you tick the rerank box).
"""

import sys
import time
from pathlib import Path

# Streamlit runs this file as a script, so make sure the project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src import config
from src.client import get_client
from src.ingestion.clean_listings import VALID_STATES
from src.retrieval.search import VALID_FACILITIES, VALID_PROPERTY_TYPES, search_listings

STATES = sorted(set(VALID_STATES.values()))            # the state names, without duplicates

st.set_page_config(page_title="Listings search explorer", layout="wide")
st.title("Listings search explorer")
st.caption("Type a query, set alpha (0 = keyword only, 1 = vector only), then press Apply.")


@st.cache_resource
def connect():
    """Streamlit re-runs this whole file on every click. cache_resource makes the connection
    to Weaviate happen ONCE and be reused. We return the client too so it stays alive."""
    client = get_client()
    return client, client.collections.use(config.LISTINGS_COLLECTION)


_client, listings = connect()

# ---------- the form: nothing inside it runs until "Apply" is pressed ----------
with st.form("search_form"):
    query = st.text_input("Search", value="family-friendly condo near a mall with a swimming pool and gym")
    alpha = st.slider("alpha (0 = keyword only, 1 = vector only)", min_value=0.0, max_value=1.0, value=0.5, step=0.1)

    left, right = st.columns(2)
    limit = left.slider("Number of results", min_value=1, max_value=10, value=5)
    rerank = right.checkbox("Rerank with Cohere (fetch 20 candidates, keep the best)")

    with st.expander("Filters (all optional; leave on 'Any' / 0 to ignore)"):
        c1, c2, c3 = st.columns(3)
        state = c1.selectbox("State", ["Any"] + STATES)
        property_type = c2.selectbox("Property type", ["Any"] + VALID_PROPERTY_TYPES)
        facilities = c3.multiselect("Must have all of these facilities", VALID_FACILITIES)
        d1, d2, d3 = st.columns(3)
        min_bedrooms = d1.number_input("Min bedrooms (0 = any)", min_value=0, max_value=10, value=0)
        min_price = d2.number_input("Min price in RM (0 = any)", min_value=0, max_value=20_000_000, value=0, step=50_000)
        max_price = d3.number_input("Max price in RM (0 = any)", min_value=0, max_value=20_000_000, value=0, step=50_000)

    applied = st.form_submit_button("Apply")

# ---------- turn the widgets into the filters dictionary (only the ones that are set) ----------
filters = {}
if state != "Any":
    filters["state"] = state
if property_type != "Any":
    filters["property_type"] = property_type
if facilities:
    filters["facilities"] = facilities
if min_bedrooms > 0:
    filters["min_bedrooms"] = int(min_bedrooms)
if min_price > 0:
    filters["min_price"] = int(min_price)
if max_price > 0:
    filters["max_price"] = int(max_price)

# ---------- run the search when Apply is pressed, and show the results ----------
if applied:
    if not query.strip():
        st.warning("Please type a search first.")
        st.stop()

    started = time.perf_counter()
    try:
        results = search_listings(listings, query, alpha=round(alpha, 1), limit=limit,
                                  rerank=rerank, **filters)
    except Exception as error:                          # show the problem on the page instead of crashing
        st.error(f"Search failed: {error}")
        st.stop()
    elapsed_ms = (time.perf_counter() - started) * 1000

    st.write(f"**{len(results)} results** in {elapsed_ms:.0f} ms | alpha={round(alpha, 1)} | "
             f"rerank={rerank} | filters={filters or 'none'}")
    if not results:
        st.info("No listings matched. Try fewer filters.")

    for r in results:
        p = r["properties"]
        price = p.get("price_rm")
        with st.container(border=True):
            st.markdown(f"**{r['rank']}. {p.get('building_name') or 'Unnamed building'}** "
                        f"| {p.get('city')}, {p.get('state')} | ad_id `{r['ad_id']}`")
            st.write(f"{p.get('property_type')} | {p.get('bedrooms')} bed | {p.get('bathrooms')} bath | "
                     f"{p.get('size_sqft')} sq ft | " + (f"RM {price:,}" if price else "price n/a"))
            st.write("Facilities: " + (", ".join(p.get("facilities") or []) or "none listed"))
            score_text = f"hybrid score {r['score']:.3f}" if r["score"] is not None else "no score"
            if r["rerank_score"] is not None:
                score_text += f" | rerank score {r['rerank_score']:.3f}"
            st.caption(score_text)
            with st.expander("Description"):
                st.write(p.get("description_clean") or "")