"""
src/ingestion/import_listings.py

Loads data/processed/listings_clean.jsonl into the Weaviate "Listings" collection.

Run from the project root, with the virtual environment active:
    python -m src.ingestion.import_listings          # imports the sample (LISTINGS_SAMPLE_SIZE rows from config.py)
    python -m src.ingestion.import_listings --all    # imports EVERY listing
    python -m src.ingestion.import_listings --all --force   # re-sends listings that are already stored too

Safe to run more than once, and safe to stop (Ctrl+C) and resume:
  - each listing gets a fixed ID made from its ad_id, so re-sending updates the same object
  - listings already stored in Weaviate are skipped, so no Cohere tokens are wasted

Why it is paced: every listing's "embed_text" is sent to Cohere to be turned into a vector.
A Cohere trial key allows only about 100,000 tokens per minute (roughly 500 listings), so we
send small batches, pause between them, and wait + retry if Cohere answers "429 rate limit".
"""

import argparse
import json
import random
import time

from weaviate.classes.data import DataObject
from weaviate.util import generate_uuid5

from src import config
from src.client import get_client
from src.ingestion.clean_listings import OUTPUT_PATH     # where clean_listings.py saved the file
from src.ingestion.schema import PROPERTIES

# Only these keys are sent. Anything else would make Weaviate quietly invent a new property.
ALLOWED_PROPERTIES = {p.name for p in PROPERTIES}

# ---------- pacing settings (tune these if you still hit rate limits) ----------
BATCH_SIZE = 25            # listings per request (~25 x 200 tokens = ~5,000 tokens)
PAUSE_SECONDS = 4          # pause after every batch, to stay under the per-minute limit
RETRY_WAIT_SECONDS = 65    # after a rate-limit error, wait a bit more than a minute
MAX_ATTEMPTS = 5           # give up on a batch after this many tries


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


def stored_ad_ids(collection):
    """The set of ad_ids that are already stored in Weaviate (so we can skip them)."""
    found = set()
    for obj in collection.iterator(return_properties=["ad_id"]):    # walks through every object
        found.add(obj.properties["ad_id"])
    return found


def is_rate_limit(message):
    """True if an error message is Cohere saying 'too many requests'."""
    text = str(message).lower()
    return "429" in text or "rate limit" in text


def send_with_retries(collection, data_objects):
    """Sends one batch. If some objects fail because of the rate limit, waits and resends
    ONLY the failed ones. Returns the list of objects that still failed at the end."""
    pending = data_objects
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            result = collection.data.insert_many(pending)
            errors = result.errors                      # dict: position in 'pending' -> error info
        except Exception as error:                      # e.g. EVERY object in the batch failed
            errors = {i: error for i in range(len(pending))}

        if not errors:
            return []                                   # everything went through

        rate_limited = any(is_rate_limit(getattr(e, "message", e)) for e in errors.values())
        pending = [pending[i] for i in errors]          # keep only the objects that failed
        if attempt == MAX_ATTEMPTS or not rate_limited:
            first_error = next(iter(errors.values()))
            print("   giving up on", len(pending), "objects:", getattr(first_error, "message", first_error))
            return pending
        print(f"   rate limit hit ({len(pending)} objects not stored). "
              f"Waiting {RETRY_WAIT_SECONDS}s, then retrying (attempt {attempt + 1}/{MAX_ATTEMPTS}) ...")
        time.sleep(RETRY_WAIT_SECONDS)
    return pending


def import_rows(collection, rows):
    """Sends the rows to Weaviate in small paced batches. Returns the objects that failed."""
    data_objects, skipped = [], 0
    for row in rows:
        properties = to_properties(row)
        if "ad_id" not in properties:
            skipped += 1                               # a listing without an ID can't be matched later
            continue
        data_objects.append(DataObject(
            properties=properties,
            # a fixed ID built from the ad_id: same listing -> same Weaviate ID, every time
            uuid=generate_uuid5(f"listing:{properties['ad_id']}"),
        ))
    if skipped:
        print("rows skipped (no ad_id):", skipped)

    total, failed, started = len(data_objects), [], time.time()
    for start in range(0, total, BATCH_SIZE):
        failed.extend(send_with_retries(collection, data_objects[start:start + BATCH_SIZE]))
        done = min(start + BATCH_SIZE, total)
        if (start // BATCH_SIZE) % 10 == 9 or done == total:          # print progress every 10 batches
            print(f"  {done}/{total} processed | failed so far: {len(failed)} | {int(time.time() - started)}s elapsed")
        time.sleep(PAUSE_SECONDS)
    return failed


def main():
    parser = argparse.ArgumentParser(description="Import cleaned listings into Weaviate.")
    parser.add_argument("--all", action="store_true",
                        help="import every listing instead of just the sample")
    parser.add_argument("--force", action="store_true",
                        help="also re-send listings that are already stored (spends Cohere tokens again)")
    args = parser.parse_args()

    rows = load_rows(OUTPUT_PATH)
    rows = pick_rows(rows, None if args.all else config.LISTINGS_SAMPLE_SIZE)
    print(f"read {len(rows)} listings from {OUTPUT_PATH.name}")

    client = get_client()
    try:
        if not client.collections.exists(config.LISTINGS_COLLECTION):
            raise SystemExit(f"The '{config.LISTINGS_COLLECTION}' collection does not exist. "
                             f"Run: python -m src.ingestion.schema")
        collection = client.collections.use(config.LISTINGS_COLLECTION)
        print("objects in the collection before:", count_objects(collection))

        if not args.force:
            stored = stored_ad_ids(collection)
            wanted = len(rows)
            rows = [r for r in rows if r.get("ad_id") not in stored]
            print(f"skipping {wanted - len(rows)} listings that are already stored; {len(rows)} left to send")

        if rows:
            failed = import_rows(collection, rows)
            if failed:
                ids = [f.properties.get("ad_id") for f in failed[:5]]
                print(f"\n{len(failed)} listings still failed (first ad_ids: {ids}). "
                      f"Run the same command again: only the missing ones are sent.")
            else:
                print("\nall listings were stored.")
        print("objects in the collection after: ", count_objects(collection))
    finally:
        client.close()                                 # always close the connection


if __name__ == "__main__":
    main()