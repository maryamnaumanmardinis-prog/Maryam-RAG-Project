"""
src/ingestion/schema.py

Creates the "Listings" collection in Weaviate. This is a ONE-TIME setup step:
it tells Weaviate what a listing looks like and how it should be searched.

Run from the project root, with the virtual environment active:
    python -m src.ingestion.schema               # create it (does nothing if it already exists)
    python -m src.ingestion.schema --recreate    # DELETE it and build it again (removes all imported data!)

IMPORTANT: the embedding model is fixed when the collection is created. To change
EMBED_MODEL later you must run with --recreate and import everything again.
"""

import argparse

from weaviate.classes.config import Configure, DataType, Property, Tokenization

from src import config
from src.client import get_client      # assumption: client.py defines get_client()


# =====================================================================
# HELPERS: one small function per kind of property, so the settings stay consistent
# =====================================================================
# Two ideas to know:
#   "filterable" = we can narrow results with it (price < 400000, state = "Penang")
#   "searchable" = keyword (BM25) search looks inside it
# A property can be neither: it is then just stored, and comes back with search results for display.

def text_property(name, description, filterable=False, searchable=False, tokenization=None):
    """A text property. 'tokenization' says how text is cut up for the indexes:
    FIELD = the whole value is one unit, matched exactly ("Kuala Lumpur" must match "Kuala Lumpur")
    WORD  = split into lowercase words ("Pandan Residence" can be found by "pandan")"""
    options = {"index_filterable": filterable, "index_searchable": searchable}
    if (filterable or searchable) and tokenization is not None:
        options["tokenization"] = tokenization       # only meaningful if the property is indexed
    return Property(name=name, data_type=DataType.TEXT, description=description, **options)


def text_list_property(name, description, filterable=False, tokenization=None):
    """A list of text values (like facilities)."""
    options = {"index_filterable": filterable}
    if filterable and tokenization is not None:
        options["tokenization"] = tokenization
    return Property(name=name, data_type=DataType.TEXT_ARRAY, description=description, **options)


def int_property(name, description, filterable=False):
    """A whole-number property. (Only text can be 'searchable', so numbers get just 'filterable'.)"""
    return Property(name=name, data_type=DataType.INT, description=description, index_filterable=filterable)


# =====================================================================
# THE PROPERTIES (one per column in listings_clean.jsonl: 29 in total)
# The descriptions are read by Weaviate's Query Agent later, so keep them accurate.
# =====================================================================

PROPERTIES = [
    # ---- identity ----
    int_property("ad_id", "The listing's ID on the source website. Our unique key.", filterable=True),
    text_property("source_type", "What kind of record this is. Always 'listing' for now.",
                  filterable=True, tokenization=Tokenization.FIELD),

    # ---- the text that is embedded (searched by meaning AND by keyword) ----
    text_property("embed_text", "Text used for search: key facts plus the cleaned description.",
                  searchable=True, tokenization=Tokenization.WORD),

    # ---- display only: stored and returned with results, but not searched or filtered ----
    text_property("description_clean", "The cleaned listing description, for display."),
    text_property("developer", "The property developer."),
    text_property("floor_range", "Floor range of the unit, e.g. 'Mid'."),
    text_property("address", "The full address as listed."),

    # ---- names: searchable by keyword AND usable as filters ----
    text_property("building_name", "Name of the building or development.",
                  filterable=True, searchable=True, tokenization=Tokenization.WORD),
    text_property("city", "City, town or neighbourhood extracted from the address.",
                  filterable=True, searchable=True, tokenization=Tokenization.WORD),

    # ---- categories: exact-match filters ----
    text_property("state", "Malaysian state or federal territory, e.g. 'Selangor'.",
                  filterable=True, tokenization=Tokenization.FIELD),
    text_property("property_type", "Type of property, e.g. 'Condominium', 'Apartment', 'Service Residence'.",
                  filterable=True, tokenization=Tokenization.FIELD),
    text_property("tenure", "Tenure, e.g. 'Freehold' or 'Leasehold'.",
                  filterable=True, tokenization=Tokenization.FIELD),
    text_property("land_title", "Land title, e.g. 'Bumi Lot' or 'Non Bumi Lot'.",
                  filterable=True, tokenization=Tokenization.FIELD),

    # ---- numbers: filterable (a missing value is simply absent, never 0) ----
    int_property("price_rm", "Asking price in Malaysian ringgit (RM).", filterable=True),
    int_property("bedrooms", "Number of bedrooms.", filterable=True),
    int_property("bathrooms", "Number of bathrooms.", filterable=True),
    int_property("parking", "Number of parking lots (many listings leave this blank).", filterable=True),
    int_property("size_sqft", "Built-up size in square feet.", filterable=True),

    # ---- sparse numbers (about half missing): stored for display only ----
    int_property("floors", "Number of floors in the building (often missing)."),
    int_property("total_units", "Total units in the development (often missing)."),
    int_property("completion_year", "Year the building was completed (often missing)."),

    # ---- facilities: a list we can filter with "has a pool AND a gym" ----
    text_list_property("facilities", "Facilities, e.g. ['Swimming Pool', 'Gymnasium'].",
                       filterable=True, tokenization=Tokenization.FIELD),

    # ---- nearby places: sparse (4-24% filled), so display only; they are also inside embed_text ----
    text_list_property("schools", "Nearby schools."),
    text_list_property("malls", "Nearby malls."),
    text_list_property("train_stations", "Nearby train stations."),
    text_list_property("bus_stops", "Nearby bus stops."),
    text_list_property("parks", "Nearby parks."),
    text_list_property("hospitals", "Nearby hospitals."),
    text_list_property("highways", "Nearby highways."),
]

# Keyword (BM25) search will look inside these three properties. All must be "searchable" above.
BM25_PROPERTIES = ["embed_text", "building_name", "city"]


# =====================================================================
# CREATE THE COLLECTION
# =====================================================================

def create_listings_collection(client, recreate=False):
    name = config.LISTINGS_COLLECTION

    # The free Weaviate plan allows ONE collection, so warn if another one is taking the slot.
    others = [n for n in client.collections.list_all() if n != name]
    if others:
        print(f"WARNING: other collections exist: {others}. The free plan allows only one collection.")

    if client.collections.exists(name):
        if not recreate:
            print(f"'{name}' already exists, so nothing was changed. "
                  f"Use --recreate to delete it and rebuild it (this deletes all imported data).")
            return client.collections.use(name)
        print(f"Deleting the existing '{name}' collection ...")
        client.collections.delete(name)

    collection = client.collections.create(
        name=name,
        description="Property listings for sale in Malaysia (condominiums, apartments, service residences).",
        properties=PROPERTIES,

        # The embedding: Weaviate sends ONLY "embed_text" to Cohere and stores the returned vector
        # on each object. It uses the Cohere key that client.py passes in the headers.
        vector_config=[
            Configure.Vectors.text2vec_cohere(
                name="default",
                source_properties=["embed_text"],
                model=config.EMBED_MODEL,
            )
        ],

        # The reranker: used later, at query time, to reorder the top results.
        reranker_config=Configure.Reranker.cohere(model=config.RERANK_MODEL),
    )
    print(f"Created the '{name}' collection with {len(PROPERTIES)} properties.")
    return collection


def main():
    parser = argparse.ArgumentParser(description="Create the Listings collection in Weaviate.")
    parser.add_argument("--recreate", action="store_true",
                        help="delete the collection if it exists and build it again (loses all data)")
    args = parser.parse_args()

    client = get_client()
    try:
        create_listings_collection(client, recreate=args.recreate)
    finally:
        client.close()          # always close the connection, even if something above fails


if __name__ == "__main__":
    main()