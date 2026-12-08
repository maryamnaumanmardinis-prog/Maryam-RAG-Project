"""
src/retrieval/search.py

ONE search function for the Listings collection, plus the four setups from the results table.

How the options work:
  alpha        0.0 = keyword search only (BM25) | 1.0 = vector search only | in between = hybrid
  filters      every filter is optional; only the ones you pass are applied (combined with AND)
  rerank       True = fetch a wider set of candidates, let Cohere re-sort them, keep the best 'limit'

Typical use:
    from src.retrieval.search import open_listings, search_listings

    with open_listings() as listings:                      # connects once, closes at the end
        results = search_listings(listings, "quiet condo near an LRT", alpha=0.5,
                                  state="Kuala Lumpur", max_price=500000, rerank=True)
        print([r["ad_id"] for r in results])

Try it:   python -m src.retrieval.search
"""

from contextlib import contextmanager

from weaviate.classes.query import Filter, MetadataQuery, Rerank

from src import config
from src.client import get_client
from src.ingestion.clean_listings import VALID_STATES, normalise_piece   # same spelling rules as the cleaning
from src.ingestion.schema import BM25_PROPERTIES                         # where keyword search looks

VECTOR_NAME = "default"          # the name of the vector we created in schema.py
DEFAULT_CANDIDATES = 20          # when reranking: how many results to fetch before re-sorting

# The properties returned with every result.
DISPLAY_PROPERTIES = [
    "ad_id", "building_name", "city", "state", "property_type", "tenure", "land_title",
    "bedrooms", "bathrooms", "size_sqft", "parking", "price_rm",
    "facilities", "description_clean",
]

# The exact spellings stored in Weaviate (taken from your cleaning output). Filters on these
# properties are exact-match, so we correct upper/lower case before filtering.
VALID_FACILITIES = ["Parking", "Security", "Playground", "Swimming Pool", "Lift", "Gymnasium", "Minimart",
                    "Barbeque area", "Jogging Track", "Multipurpose hall", "Sauna", "Tennis Court",
                    "Club house", "Squash Court"]
VALID_PROPERTY_TYPES = ["Condominium", "Apartment", "Service Residence", "Flat", "Others",
                        "Studio", "Duplex", "Townhouse Condo"]
_FACILITY_LOOKUP = {name.lower(): name for name in VALID_FACILITIES}
_PROPERTY_TYPE_LOOKUP = {name.lower(): name for name in VALID_PROPERTY_TYPES}


@contextmanager
def open_listings():
    """Opens ONE connection to Weaviate, hands back the Listings collection, and closes
    the connection when the 'with' block ends (even if an error happens inside it)."""
    client = get_client()
    try:
        yield client.collections.use(config.LISTINGS_COLLECTION)
    finally:
        client.close()


# =====================================================================
# FILTERS
# =====================================================================

def normalise_state(value):
    """'kl', 'W.P. Kuala Lumpur', 'Pulau Pinang' -> the exact name stored in Weaviate."""
    return VALID_STATES.get(normalise_piece(value), value)


def build_filter(*, min_price=None, max_price=None, min_bedrooms=None, max_bedrooms=None,
                 min_bathrooms=None, max_bathrooms=None, min_size_sqft=None, max_size_sqft=None,
                 min_parking=None, state=None, city=None, property_type=None, tenure=None,
                 land_title=None, building_name=None, facilities=None):
    """Turns whichever filters you passed into ONE Weaviate filter (AND of all of them).
    Returns None if you passed none, meaning "no filtering"."""
    conditions = []

    # numbers: (property name, lowest allowed, highest allowed)
    for prop, low, high in [("price_rm", min_price, max_price),
                            ("bedrooms", min_bedrooms, max_bedrooms),
                            ("bathrooms", min_bathrooms, max_bathrooms),
                            ("size_sqft", min_size_sqft, max_size_sqft)]:
        if low is not None:
            conditions.append(Filter.by_property(prop).greater_or_equal(low))
        if high is not None:
            conditions.append(Filter.by_property(prop).less_or_equal(high))
    if min_parking is not None:
        conditions.append(Filter.by_property("parking").greater_or_equal(min_parking))

    # text values that must match exactly
    if state is not None:
        conditions.append(Filter.by_property("state").equal(normalise_state(state)))
    if property_type is not None:
        corrected = _PROPERTY_TYPE_LOOKUP.get(property_type.strip().lower(), property_type)
        conditions.append(Filter.by_property("property_type").equal(corrected))
    for prop, value in [("city", city), ("tenure", tenure), ("land_title", land_title),
                        ("building_name", building_name)]:
        if value is not None:
            conditions.append(Filter.by_property(prop).equal(value))

    # facilities: the listing must have ALL of the ones you ask for
    if facilities:
        if isinstance(facilities, str):
            facilities = [facilities]                  # a single name is allowed
        wanted = [_FACILITY_LOOKUP.get(f.strip().lower(), f) for f in facilities]
        conditions.append(Filter.by_property("facilities").contains_all(wanted))

    return Filter.all_of(conditions) if conditions else None


# =====================================================================
# THE SEARCH
# =====================================================================

def search_listings(collection, query, *, alpha=0.5, limit=5, rerank=False,
                    candidates=DEFAULT_CANDIDATES, **filters):
    """Searches the Listings collection and returns the best 'limit' listings.

    collection: from open_listings()
    query:      what the user typed, e.g. "3 bedroom condo in Penang with a pool"
    alpha:      0.0 keyword only | 1.0 vector only | in between = hybrid
    limit:      how many listings to return
    rerank:     True = fetch 'candidates' results, let Cohere re-sort them, keep the top 'limit'
    **filters:  any of the optional filters in build_filter(), e.g. state="Penang", max_price=500000

    Returns a list of dicts: rank, ad_id, score, rerank_score, uuid, properties.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    if limit < 1:
        raise ValueError("limit must be at least 1")

    # Reranking happens AFTER the search, on whatever the search returned. So when reranking
    # we cast a wider net first and cut down to 'limit' afterwards.
    fetch = max(candidates, limit) if rerank else limit

    response = collection.query.hybrid(
        query=query,
        alpha=alpha,
        limit=fetch,
        query_properties=BM25_PROPERTIES,              # keyword search looks in these properties
        target_vector=VECTOR_NAME,                     # required: names the vector to search
        filters=build_filter(**filters),               # None = no filtering
        rerank=Rerank(prop="embed_text", query=query) if rerank else None,
        return_properties=DISPLAY_PROPERTIES,
        return_metadata=MetadataQuery(score=True),
    )

    results = []
    for rank, obj in enumerate(response.objects[:limit], start=1):    # [:limit] trims after reranking
        results.append({
            "rank": rank,
            "ad_id": obj.properties.get("ad_id"),
            "score": obj.metadata.score,                              # the hybrid score
            "rerank_score": getattr(obj.metadata, "rerank_score", None),   # only set when rerank=True
            "uuid": str(obj.uuid),                                    # Weaviate's own ID (we mostly ignore it)
            "properties": obj.properties,
        })
    return results


# =====================================================================
# THE FOUR SETUPS FROM THE RESULTS TABLE (same order, same settings)
# The evaluator and the demo both read this dictionary, so the README table is built
# from exactly these definitions.
# =====================================================================
#   use_filters: whether the question's filters are applied
#   rerank:      True = wide net of 20 candidates -> Cohere rerank -> best 5
# alpha_adjustable: False = this setup is DEFINED by its alpha (pure vector must stay at 1.0);
#                   True  = 0.5 is only the default, and callers (the evaluator) may override it.
PIPELINES = {
    "1. Pure vector search (baseline)":   dict(alpha=1.0, alpha_adjustable=False, use_filters=False, rerank=False),
    "2. Hybrid search":                   dict(alpha=0.5, alpha_adjustable=True,  use_filters=False, rerank=False),
    "3. Hybrid + metadata filtering":     dict(alpha=0.5, alpha_adjustable=True,  use_filters=True,  rerank=False),
    "4. Full pipeline (+ Cohere rerank)": dict(alpha=0.5, alpha_adjustable=True,  use_filters=True,  rerank=True),
}

def run_pipeline(collection, pipeline_name, query, filters=None, limit=5, alpha=None):
    """Runs one of the four setups. 'filters' is a dict such as {"state": "Penang", "max_price": 500000}.
    Setups 1 and 2 ignore it; setups 3 and 4 apply it.
    alpha: optional override for setups 2-4 (setup 1 always uses 1.0)."""
    settings = PIPELINES[pipeline_name]
    chosen_alpha = alpha if (alpha is not None and settings["alpha_adjustable"]) else settings["alpha"]
    applied_filters = (filters or {}) if settings["use_filters"] else {}
    return search_listings(collection, query, alpha=chosen_alpha, limit=limit,
                           rerank=settings["rerank"], **applied_filters)
# =====================================================================
# A SMALL DEMO:  python -m src.retrieval.search
# =====================================================================

def show(title, results):
    print(f"\n=== {title} ===")
    for r in results:
        p = r["properties"]
        price = p.get("price_rm")
        price_text = f"RM{price:,}" if price else "price n/a"
        score = f"{r['score']:.3f}" if r["score"] is not None else "n/a"
        rerank_text = f" | rerank={r['rerank_score']:.3f}" if r["rerank_score"] is not None else ""
        print(f"{r['rank']}. ad_id={r['ad_id']} | {p.get('building_name')} | {p.get('city')}, {p.get('state')} | "
              f"{p.get('bedrooms')} bed | {price_text} | score={score}{rerank_text}")


def main():
    query = "family-friendly condo near a mall with a swimming pool and gym"
    filters = dict(state="Penang", min_bedrooms=3, max_price=600000, facilities=["swimming pool", "gymnasium"])
    with open_listings() as listings:
        for name in PIPELINES:                          # the four setups, in table order
            show(name, run_pipeline(listings, name, query, filters=filters))


if __name__ == "__main__":
    main()