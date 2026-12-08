"""
src/ingestion/import_listings.py

Loads data/processed/listings_clean.jsonl into the Weaviate "Listings" collection.

Run from the project root, with the virtual environment active:
    python -m src.ingestion.import_listings          # imports the sample (LISTINGS_SAMPLE_SIZE rows from config.py)
    python -m src.ingestion.import_listings --all    # imports EVERY listing

It is safe to run more than once: each listing gets a fixed ID made from its ad_id, so
running again updates the same objects instead of creating duplicates.
(That is also why importing 150 rows first and then --all works: the 150 are simply overwritten.)

What happens to each row:
    1. missing values are left out entirely (so a missing price is absent, never 0)
    2. the row is sent to Weaviate in a batch
    3. Weaviate sends the row's "embed_text" to Cohere and stores the returned vector
"""

import argparse
import json
import random

from weaviate.util import generate_uuid5

from src import config
from src.client import get_client
from src.ingestion.clean_listings import OUTPUT_PATH     # where clean_listings.py saved the file
from src.ingestion.schema import PROPERTIES

# Only these keys are sent. Anything else would make Weaviate quietly invent a new property.
ALLOWED_PROPERTIES = {p.name for p in PROPERTIES}

# How many objects go in one request. Kept modest so a trial Cohere key is less likely to hit
# rate limits. concurrent_requests=1 means one batch at a time.
BATCH_SIZE = 50


def load_rows(path):
    """Reads the JSONL file: one JSON object (one listing) per line."""
    rows = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pick_rows(rows, sample_size):
    """Returns all rows, or a random sample of 'sample_size' rows.
    The seed (RANDOM_SEED in config.py) makes the 'random' pick identical on every run."""
    if sample_size is None or sample_size >= len(rows):
        return rows
    return random.Random(config.RANDOM_SEED).sample(rows, sample_size)


def to_properties(row):
    """Turns one row into the properties we send to Weaviate."""
    properties = {}
    for key, value in row.items():
        if key not in ALLOWED_PROPERTIES:
            continue                                   # not in the schema -> skip
        if value is None:
            continue                                   # missing -> leave out
        if isinstance(value, str) and value.strip() == "":
            continue                                   # blank text -> leave out
        if isinstance(value, list) and len(value) == 0:
            continue                                   # empty list -> leave out
        if isinstance(value, float) and value.is_integer():
            value = int(value)                         # 3.0 -> 3 (safety net for whole numbers)
        properties[key] = value
    return properties


def count_objects(collection):
    """How many objects the collection currently holds."""
    return collection.aggregate.over_all(total_count=True).total_count


def import_rows(collection, rows):
    """Sends the rows to Weaviate in batches and reports any failures."""
    skipped = 0
    with collection.batch.fixed_size(batch_size=BATCH_SIZE, concurrent_requests=1) as batch:
        for row in rows:
            properties = to_properties(row)
            if "ad_id" not in properties:
                skipped += 1                           # a listing without an ID can't be matched later
                continue
            batch.add_object(
                properties=properties,
                # a fixed ID built from the ad_id: same listing -> same Weaviate ID, every time
                uuid=generate_uuid5(f"listing:{properties['ad_id']}"),
            )

    failed = collection.batch.failed_objects           # collected while the batches ran
    print(f"sent {len(rows) - skipped} objects | rows skipped (no ad_id): {skipped} | failed: {len(failed)}")
    for item in failed[:5]:                            # show the first few error messages
        print("   FAILED:", getattr(item, "message", item))
    return len(failed)


def main():
    parser = argparse.ArgumentParser(description="Import cleaned listings into Weaviate.")
    parser.add_argument("--all", action="store_true",
                        help="import every listing instead of just the sample")
    args = parser.parse_args()

    rows = load_rows(OUTPUT_PATH)
    rows = pick_rows(rows, None if args.all else config.LISTINGS_SAMPLE_SIZE)
    print(f"read {len(rows)} listings from {OUTPUT_PATH.name} to import")

    client = get_client()
    try:
        if not client.collections.exists(config.LISTINGS_COLLECTION):
            raise SystemExit(f"The '{config.LISTINGS_COLLECTION}' collection does not exist. "
                             f"Run: python -m src.ingestion.schema")
        collection = client.collections.use(config.LISTINGS_COLLECTION)

        print("objects in the collection before:", count_objects(collection))
        import_rows(collection, rows)
        print("objects in the collection after: ", count_objects(collection))
    finally:
        client.close()                                 # always close the connection


if __name__ == "__main__":
    main()