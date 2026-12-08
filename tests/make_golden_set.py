"""
tests/make_golden_set.py

Picks 50 listings for the golden question set and writes them to a text file that you
can attach to the chat, so the questions can be written from the real listing text.

Run from the project root, with the virtual environment active:
    python -m tests.make_golden_set

Output: tests/golden_candidates.txt   (do NOT commit this file: it contains scraped listing text)
"""

import json
import random
from collections import Counter

from src import config
from src.ingestion.clean_listings import OUTPUT_PATH     # data/processed/listings_clean.jsonl

N_RICH = 40                  # listings with plenty of text
N_THIN = 10                  # listings with little text (so the results are not flattered)
MIN_RICH_CHARS = 200         # "rich" = the cleaned description has at least this many characters
MAX_PER_STATE = 14           # no single state may take more than this many of the 50 slots
OUT_PATH = config.PROJECT_ROOT / "tests" / "golden_candidates.txt"


def load_rows(path):
    """Reads the JSONL file: one JSON object (one listing) per line."""
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def pick(rows, wanted, rich, rng, state_counts, used_buildings):
    """Picks 'wanted' listings that are rich (or thin), at most one per building,
    and respecting the per-state cap."""
    pool = []
    for r in rows:
        is_rich = len(r.get("description_clean") or "") >= MIN_RICH_CHARS
        if is_rich != rich:
            continue
        if not (r.get("state") and r.get("building_name") and r.get("price_rm")):
            continue                                        # we need these to write a good question
        if not rich and len(r.get("facilities") or []) < 3:
            continue                                        # a thin listing still needs some facts to ask about
        pool.append(r)

    rng.shuffle(pool)                                       # random order (the same every run: fixed seed)
    chosen = []
    for r in pool:
        if len(chosen) == wanted:
            break
        if r["building_name"] in used_buildings:
            continue                                        # one listing per building
        if state_counts.get(r["state"], 0) >= MAX_PER_STATE:
            continue
        chosen.append(r)
        used_buildings.add(r["building_name"])
        state_counts[r["state"]] = state_counts.get(r["state"], 0) + 1
    return chosen


def show(value):
    return "n/a" if value is None else str(value)


def block(number, r):
    """One readable block of text per listing."""
    kind = "rich" if len(r["description_clean"]) >= MIN_RICH_CHARS else "thin"
    price = f"RM {r['price_rm']:,}" if r.get("price_rm") else "price n/a"
    return "\n".join([
        f"### {number}   ad_id: {r['ad_id']}   ({kind} text)",
        f"{r.get('building_name')} | {r.get('property_type')} | {price} | {show(r.get('bedrooms'))} bed | "
        f"{show(r.get('bathrooms'))} bath | {show(r.get('size_sqft'))} sq ft | parking {show(r.get('parking'))} | "
        f"{r.get('tenure')} | {r.get('land_title')} | {r.get('city')}, {r.get('state')}",
        "TEXT THE SEARCH ENGINE SEES (embed_text):",
        r["embed_text"],
        "",
    ])


def main():
    rows = load_rows(OUTPUT_PATH)
    rng = random.Random(config.RANDOM_SEED)
    state_counts, used_buildings = {}, set()

    chosen = (pick(rows, N_RICH, True, rng, state_counts, used_buildings)
              + pick(rows, N_THIN, False, rng, state_counts, used_buildings))
    if len(chosen) < N_RICH + N_THIN:
        print(f"WARNING: only found {len(chosen)} listings. Try raising MAX_PER_STATE.")
    rng.shuffle(chosen)                                     # so rich and thin ones are mixed together

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(block(i, r) for i, r in enumerate(chosen, start=1)), encoding="utf-8")

    prices = sorted(r["price_rm"] for r in chosen)
    print(f"wrote {len(chosen)} listings to {OUT_PATH}")
    print("states:", dict(Counter(r["state"] for r in chosen)))
    print("property types:", dict(Counter(r["property_type"] for r in chosen)))
    print("price range: RM", f"{prices[0]:,}", "to", f"{prices[-1]:,}", "| median", f"{prices[len(prices) // 2]:,}")


if __name__ == "__main__":
    main()