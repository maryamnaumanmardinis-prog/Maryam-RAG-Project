"""
src/retrieval/search.py
=======================

WHAT THIS FILE DOES
    You give it a question, such as "3 bedroom condo in Penang with a pool", and it finds the
    best matching listings in Weaviate. It does this in four pipeline stages. Each stage adds
    exactly ONE new idea to the stage before it, so you can see what each idea is worth.

    STAGE 1  Pure vector search      "find listings that MEAN the same as the question"
    STAGE 2  Hybrid search           "...and also reward listings with the same WORDS"
    STAGE 3  Hybrid + filters        "...but only look at listings that pass hard rules"
    STAGE 4  Hybrid + filters + rerank
                                     "...then let Cohere re-read the best 20 and keep the best 5"

HOW THE REST OF THE PROJECT USES IT
    tests/evaluate.py runs the stages one after another and measures how often the correct
    listing shows up near the top. The chatbot will end up using Stage 4.

TRY IT FROM THE TERMINAL (from the project root, with the virtual environment active)
    python -m src.retrieval.search "condo near a mall with a pool" --stage 2 --alpha 0.5
    python -m src.retrieval.search "condo near a mall with a pool" --stage 4 --alpha 0.5 --state Penang --min-bedrooms 3

    (--stage 1 ignores --alpha. Stages 1 and 2 ignore the filters. Every search costs 1 Cohere
    call, and stage 4 costs 1 more for the rerank.)
"""

import argparse
from contextlib import contextmanager

from weaviate.classes.query import Filter, MetadataQuery, Rerank

from src import config
from src.client import get_client
from src.ingestion.clean_listings import VALID_STATES, normalise_piece   # spelling rules for state names
from src.ingestion.schema import BM25_PROPERTIES                         # which fields keyword search reads


# =============================================================================
# SETTINGS YOU MAY WANT TO CHANGE
# =============================================================================

# The alpha values that Stage 2 tries. The evaluation reports which one works best, and
# Stages 3 and 4 then use that winner.
ALPHAS_TO_TRY = [0.25, 0.5, 0.75]

# Stage 4 first fetches this many candidates ("a wide net"), lets Cohere re-sort them,
# and then keeps only the best few.
RERANK_CANDIDATES = 20

# The name of the vector we created in schema.py. Weaviate insists that vector searches say
# which stored vector to compare against, even though we only have one.
VECTOR_NAME = "default"

# The fields returned with every result.
DISPLAY_PROPERTIES = [
    "ad_id", "building_name", "city", "state", "property_type", "tenure", "land_title",
    "bedrooms", "bathrooms", "size_sqft", "parking", "price_rm",
    "facilities", "description_clean",
]

# The exact spellings stored in Weaviate. Filters on these fields are exact-match, so
# build_filter() corrects upper/lower case ("swimming pool" -> "Swimming Pool").
VALID_FACILITIES = ["Parking", "Security", "Playground", "Swimming Pool", "Lift", "Gymnasium", "Minimart",
                    "Barbeque area", "Jogging Track", "Multipurpose hall", "Sauna", "Tennis Court",
                    "Club house", "Squash Court"]
VALID_PROPERTY_TYPES = ["Condominium", "Apartment", "Service Residence", "Flat", "Others",
                        "Studio", "Duplex", "Townhouse Condo"]
_FACILITY_LOOKUP = {name.lower(): name for name in VALID_FACILITIES}
_PROPERTY_TYPE_LOOKUP = {name.lower(): name for name in VALID_PROPERTY_TYPES}


# =============================================================================
# CONNECTING TO WEAVIATE
# =============================================================================

@contextmanager
def open_listings():
    """Opens ONE connection to Weaviate, hands you the Listings collection, and closes the
    connection when the 'with' block ends. Connecting takes about a second, so do it once
    and run many searches inside the block:

        with open_listings() as listings:
            results = stage2_hybrid_search(listings, "condo with a pool", alpha=0.5)
    """
    client = get_client()
    try:
        yield client.collections.use(config.LISTINGS_COLLECTION)
    finally:
        client.close()                      # always runs, even if an error happens inside


# =============================================================================
# FILTERS  (used by stages 3 and 4)
# =============================================================================
# A filter is a hard yes/no rule, such as "price at most RM 500,000" or "state is Penang".
# Weaviate removes every listing that fails a rule BEFORE it ranks anything, so filtered-out
# listings can never appear in the results, however well they match the words.
#
# Every filter is OPTIONAL. None means "I don't care", so only the filters you pass are used,
# and when you pass several, a listing must pass ALL of them.
# (Where do the values come from? In the evaluation, from the golden set. In the chatbot,
# from Command A+, which reads the user's sentence and fills them in.)

def normalise_state(value):
    """'kl', 'W.P. Kuala Lumpur', 'Pulau Pinang' -> the exact name stored in Weaviate."""
    return VALID_STATES.get(normalise_piece(value), value)


def build_filter(*, min_price=None, max_price=None, min_bedrooms=None, max_bedrooms=None,
                 min_bathrooms=None, max_bathrooms=None, min_size_sqft=None, max_size_sqft=None,
                 min_parking=None, state=None, city=None, property_type=None, tenure=None,
                 land_title=None, building_name=None, facilities=None):
    """Turns the filters you passed into ONE Weaviate filter, or None if you passed none."""
    rules = []                                           # one entry per rule we were given

    # --- number rules: (field name, lowest allowed, highest allowed) ---
    for field, low, high in [("price_rm", min_price, max_price),
                             ("bedrooms", min_bedrooms, max_bedrooms),
                             ("bathrooms", min_bathrooms, max_bathrooms),
                             ("size_sqft", min_size_sqft, max_size_sqft)]:
        if low is not None:                              # "is not None" so that 0 still counts as a value
            rules.append(Filter.by_property(field).greater_or_equal(low))
        if high is not None:
            rules.append(Filter.by_property(field).less_or_equal(high))
    if min_parking is not None:
        rules.append(Filter.by_property("parking").greater_or_equal(min_parking))

    # --- text rules: the value must match exactly ---
    if state is not None:
        rules.append(Filter.by_property("state").equal(normalise_state(state)))
    if property_type is not None:
        corrected = _PROPERTY_TYPE_LOOKUP.get(property_type.strip().lower(), property_type)
        rules.append(Filter.by_property("property_type").equal(corrected))
    for field, value in [("city", city), ("tenure", tenure), ("land_title", land_title),
                         ("building_name", building_name)]:
        if value is not None:
            rules.append(Filter.by_property(field).equal(value))

    # --- facilities: the listing must have ALL of the ones you ask for ---
    if facilities:
        if isinstance(facilities, str):
            facilities = [facilities]                    # a single name is fine too
        wanted = [_FACILITY_LOOKUP.get(f.strip().lower(), f) for f in facilities]
        rules.append(Filter.by_property("facilities").contains_all(wanted))

    return Filter.all_of(rules) if rules else None       # all_of = "must pass every rule"


# =============================================================================
# THE ENGINE  (the four stages below are thin wrappers around this one function)
# =============================================================================

def search_listings(collection, query, *, alpha, limit=5, rerank=False, **filters):
    """Runs one search and returns the best 'limit' listings.

    collection: from open_listings()
    query:      the user's question, e.g. "3 bedroom condo in Penang with a pool"
    alpha:      the blend between the two kinds of search
                    0.0 = keyword only | 0.5 = half and half | 1.0 = vector only
    limit:      how many listings to return
    rerank:     True = fetch 20 candidates, let Cohere re-sort them, then keep the best 'limit'
    **filters:  any of the optional filters from build_filter(), e.g. state="Penang".
                (A misspelled filter name raises an error, which catches typos.)

    Returns a list of dicts, best first:
        rank          1 = best
        ad_id         the listing's ID: this is what the evaluation checks against the golden set
        score         Weaviate's hybrid score (higher is better; only comparable within one search)
        rerank_score  Cohere's score (only when rerank=True, otherwise None)
        uuid          Weaviate's internal ID (we mostly ignore it)
        properties    all the fields in DISPLAY_PROPERTIES
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    if limit < 1:
        raise ValueError("limit must be at least 1")

    # Reranking happens AFTER the search, on whatever the search returned. So when reranking
    # we cast a wider net first, then trim to 'limit' at the end.
    how_many_to_fetch = max(RERANK_CANDIDATES, limit) if rerank else limit

    response = collection.query.hybrid(
        query=query,
        alpha=alpha,                                      # the blend dial (see above)
        limit=how_many_to_fetch,
        query_properties=BM25_PROPERTIES,                 # the fields the KEYWORD half reads
        target_vector=VECTOR_NAME,                        # which stored vector the VECTOR half uses
        filters=build_filter(**filters),                  # None = no filtering
        rerank=Rerank(prop="embed_text", query=query) if rerank else None,   # Cohere re-reads embed_text
        return_properties=DISPLAY_PROPERTIES,
        return_metadata=MetadataQuery(score=True),
    )

    results = []
    for rank, obj in enumerate(response.objects[:limit], start=1):     # [:limit] trims the wide net
        results.append({
            "rank": rank,
            "ad_id": obj.properties.get("ad_id"),
            "score": obj.metadata.score,
            "rerank_score": getattr(obj.metadata, "rerank_score", None),
            "uuid": str(obj.uuid),
            "properties": obj.properties,
        })
    return results


# =============================================================================
# PIPELINE STAGE 1: PURE VECTOR SEARCH      ("search by meaning only")
# =============================================================================
# What happens:
#   1. Cohere turns the question into a vector: a long list of numbers that captures its
#      MEANING. (Every listing already has such a vector, made when we imported it.)
#   2. Weaviate returns the listings whose vectors are closest in meaning.
#
# Good at: paraphrases ("flat" is close to "apartment", "near a train" is close to "close to LRT").
# Bad at:  exact things, such as a building name or a number, because meaning is fuzzy.
#
# alpha = 1.0 means "100% vector, 0% keyword", so this is hybrid search with the keyword
# half switched off. That gives us the baseline that the later stages have to beat.

def stage1_vector_search(collection, query, limit=5):
    return search_listings(collection, query, alpha=1.0, limit=limit)


# =============================================================================
# PIPELINE STAGE 2: HYBRID SEARCH           ("meaning + exact words")
# =============================================================================
# What is new compared with stage 1:
#   A second search runs at the same time. KEYWORD search (BM25) rewards listings that
#   contain the same words as the question ("Penang", "gym", a building name). Weaviate then
#   blends the two rankings into one.
#
# alpha is the blend dial:
#       0.0  keyword only          0.5  half and half          1.0  vector only
#
# We don't know the best blend in advance, so the evaluation tries ALPHAS_TO_TRY
# (0.25, 0.5, 0.75) and tells us the winner. Stages 3 and 4 reuse that winner.

def stage2_hybrid_search(collection, query, alpha, limit=5):
    return search_listings(collection, query, alpha=alpha, limit=limit)


# =============================================================================
# PIPELINE STAGE 3: HYBRID + METADATA FILTERING   ("hybrid, but obey the hard rules")
# =============================================================================
# What is new compared with stage 2:
#   Hard filters (price, state, bedrooms, facilities, ...). Words and meaning are fuzzy, but
#   "under RM 500,000" is not: a listing either passes or it doesn't. Removing the listings
#   that fail leaves a smaller, cleaner pool for the ranking to work on.
#
# 'alpha' here is the best value found in stage 2.
# 'filters' is a dictionary such as {"state": "Penang", "min_bedrooms": 3, "max_price": 500000}.
# An empty dictionary {} means no filtering, so the stage still works if the user gave no rules.

def stage3_hybrid_with_filters(collection, query, alpha, filters, limit=5):
    return search_listings(collection, query, alpha=alpha, limit=limit, **filters)


# =============================================================================
# PIPELINE STAGE 4: HYBRID + FILTERS + COHERE RERANK   ("get a second opinion")
# =============================================================================
# What is new compared with stage 3:
#   Stages 1 to 3 rank each listing by comparing numbers or counting words. Cohere's rerank
#   model instead READS the question together with each candidate's text and scores how well
#   they fit. It is slower and costs one more Cohere call, so we only run it on a short list:
#
#       stage 3 fetches the best 20 candidates  ->  Cohere re-reads them  ->  we keep the best 5
#
# Trial keys allow only 10 rerank calls per minute, so the evaluation pauses between questions.

def stage4_hybrid_filters_rerank(collection, query, alpha, filters, limit=5):
    return search_listings(collection, query, alpha=alpha, limit=limit, rerank=True, **filters)


# =============================================================================
# TRY IT FROM THE TERMINAL
# =============================================================================

def show(title, results):
    """Prints the results as readable lines."""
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
    parser = argparse.ArgumentParser(description="Try one pipeline stage from the terminal.")
    parser.add_argument("query", help='the question, in quotes, e.g. "condo near a mall with a pool"')
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4], default=2, help="which pipeline stage (default 2)")
    parser.add_argument("--alpha", type=float, default=0.5, help="0 = keyword only, 1 = vector only (stages 2-4)")
    parser.add_argument("--limit", type=int, default=5, help="how many results")
    # a few filters (stages 3 and 4 only); the full list lives in build_filter()
    parser.add_argument("--state")
    parser.add_argument("--min-bedrooms", type=int)
    parser.add_argument("--max-price", type=int)
    parser.add_argument("--facilities", nargs="+", help='e.g. --facilities "swimming pool" gymnasium')
    args = parser.parse_args()

    filters = {name: value for name, value in {
        "state": args.state, "min_bedrooms": args.min_bedrooms,
        "max_price": args.max_price, "facilities": args.facilities}.items() if value is not None}
    if filters and args.stage < 3:
        print("(note: filters are ignored in stages 1 and 2)")

    with open_listings() as listings:
        if args.stage == 1:
            results = stage1_vector_search(listings, args.query, args.limit)
        elif args.stage == 2:
            results = stage2_hybrid_search(listings, args.query, args.alpha, args.limit)
        elif args.stage == 3:
            results = stage3_hybrid_with_filters(listings, args.query, args.alpha, filters, args.limit)
        else:
            results = stage4_hybrid_filters_rerank(listings, args.query, args.alpha, filters, args.limit)
    show(f"stage {args.stage}", results)


if __name__ == "__main__":
    main()