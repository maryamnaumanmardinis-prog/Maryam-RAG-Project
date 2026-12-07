"""
src/ingestion/clean_listings.py

Turns the raw Kaggle CSV into a clean file that is ready to load into Weaviate.

Run it from the project root, with the virtual environment active:
    python -m src.ingestion.clean_listings

What it does, in order:
    1. reads the raw CSV (the raw file is only READ, never modified)
    2. cleans the structured columns (price, bedrooms, size, state/city, facilities, ...)
    3. cleans the free-text description and builds "embed_text" (the text that gets embedded)
    4. saves the result to data/processed/listings_clean.jsonl

The file written here is what import_listings.py will read later.
"""

import re

import numpy as np
import pandas as pd

from src import config

# Where the cleaned file is written. import_listings.py will import this same path.
OUTPUT_PATH = config.PROCESSED_DIR / "listings_clean.jsonl"


# =====================================================================
# SETTINGS (everything you might want to tweak is in this section)
# =====================================================================

# Sizes outside this range (in square feet) are treated as typos and become "unknown".
MIN_SQFT, MAX_SQFT = 150, 10000
# A building with more floors than this is a scraping slip (we saw 435), so it becomes "unknown".
MAX_FLOORS = 100
# Cap very long descriptions so the embedded text stays focused.
MAX_DESC_CHARS = 1200
# In embed_text, mention at most this many schools, malls, ... per listing.
MAX_PLACES_PER_TYPE = 3

# Columns that are already numbers once "-" is read as missing: old name -> new name.
NUMERIC_COLUMNS = {
    "Bedroom": "bedrooms",
    "Bathroom": "bathrooms",
    "Parking Lot": "parking",
    "# of Floors": "floors",
    "Total Units": "total_units",
    "Completion Year": "completion_year",
}

# Nearby places: new list column -> the raw CSV column(s) it is built from.
PLACE_SOURCES = {
    "schools":        ["Nearby School", "School"],
    "malls":          ["Nearby Mall", "Mall"],
    "train_stations": ["Nearby Railway Station", "Railway Station"],
    "bus_stops":      ["Bus Stop"],
    "parks":          ["Park"],
    "hospitals":      ["Hospital"],
    "highways":       ["Highway"],
}

# Friendlier column names: old name -> new name.
RENAMES = {
    "Ad List": "ad_id",
    "Building Name": "building_name",
    "Developer": "developer",
    "Tenure Type": "tenure",
    "Land Title": "land_title",
    "Property Type": "property_type",
    "Floor Range": "floor_range",
    "Address": "address",
}

# WHITELIST of columns to keep (after renaming). Anything not listed here is dropped.
# That removes the agent-identifying columns (Firm Type, Firm Number, REN Number),
# the constant "Category" column, the raw columns we replaced with cleaned ones,
# and the raw nearby-place columns.
KEEP_COLUMNS = [
    "ad_id", "source_type", "description",
    "building_name", "developer", "property_type", "tenure", "land_title", "floor_range",
    "price_rm", "bedrooms", "bathrooms", "parking", "size_sqft",
    "floors", "total_units", "completion_year",
    "address", "city", "state",
    "facilities", "schools", "malls", "train_stations", "bus_stops", "parks", "hospitals", "highways",
]

# Whole-number columns. We store them as "Int64" (integers that allow blanks), so 3.0 becomes 3.
INTEGER_COLUMNS = ["price_rm", "bedrooms", "bathrooms", "parking", "size_sqft",
                   "floors", "total_units", "completion_year"]

# Malaysia's states and territories. Keys are lowercase spellings we may meet in an
# address; values are the single name we store.
VALID_STATES = {
    "johor": "Johor", "kedah": "Kedah", "kelantan": "Kelantan",
    "melaka": "Melaka", "malacca": "Melaka",
    "negeri sembilan": "Negeri Sembilan",
    "pahang": "Pahang", "perak": "Perak", "perlis": "Perlis",
    "penang": "Penang", "pulau pinang": "Penang",
    "sabah": "Sabah", "sarawak": "Sarawak", "selangor": "Selangor", "terengganu": "Terengganu",
    "kuala lumpur": "Kuala Lumpur", "kl": "Kuala Lumpur",
    "putrajaya": "Putrajaya", "labuan": "Labuan",
}


# =====================================================================
# PART 1: HELPERS FOR THE STRUCTURED COLUMNS
# =====================================================================

def split_unique(value, separator_pattern):
    """Turns ONE messy text cell into a clean Python list.

    value:             the cell's text (or NaN if the cell is missing)
    separator_pattern: a regex marking where one item ends and the next begins

    Steps: split -> trim spaces -> drop empty pieces -> drop repeats (ignoring
    upper/lower case) -> drop junk that has no letters (e.g. a stray "10").
    The first-seen order is kept.
    """
    if not isinstance(value, str):        # a missing cell is a float (NaN), not text -> no items
        return []
    items, seen = [], set()
    for piece in re.split(separator_pattern, value):
        piece = piece.strip()
        key = piece.lower()               # compare in lowercase so "Pool" and "pool" count as repeats
        # keep the piece only if it isn't empty, we haven't kept it yet,
        # and it contains at least one letter
        if piece and key not in seen and re.search(r"[A-Za-z]", piece):
            seen.add(key)
            items.append(piece)
    return items


def normalise_piece(piece):
    """Makes one address piece comparable: lowercase, no dots, single spaces,
    and without a leading 'Wilayah Persekutuan' / 'W.P.'
    (so 'W.P. Kuala Lumpur' becomes 'kuala lumpur')."""
    p = piece.lower().replace(".", "")
    p = re.sub(r"\s+", " ", p).strip()
    return re.sub(r"^(wilayah persekutuan|wp) ", "", p)


def split_address(address):
    """Returns (state, city) for one address.

    We scan the comma-separated pieces from the END and take the first piece that is a
    real Malaysian state. The piece just before it is the city.
    If no piece is a state, state is None and the city is the last piece.
    """
    if not isinstance(address, str):      # missing address
        return (None, None)
    # split on commas, trim, and ignore empty pieces (this handles "Jalan Tampoi,, Johor Bahru")
    pieces = [p.strip() for p in address.split(",") if p.strip()]
    for k in range(len(pieces) - 1, -1, -1):          # k goes from the last piece down to the first
        state = VALID_STATES.get(normalise_piece(pieces[k]))
        if state:
            city = pieces[k - 1] if k > 0 else None
            return (state, city)
    return (None, pieces[-1] if pieces else None)


# =====================================================================
# PART 2: CLEAN THE STRUCTURED COLUMNS
# =====================================================================

def clean_structured(df_raw):
    """Takes the raw table and returns the cleaned table (one row per listing)."""

    # 1. Remove duplicate listings (same Ad List ID), keeping the first.
    #    .copy() so we never touch df_raw.
    df = df_raw.drop_duplicates(subset="Ad List").copy()
    print(f"removed duplicate Ad Lists: {len(df_raw) - len(df)} | rows now: {len(df)}")

    # 2. Price: "RM 340 000" -> 340000.
    #    \D means "any character that is NOT a digit"; we delete all of them.
    #    errors="coerce": anything that still isn't a number becomes NaN instead of crashing.
    df["price_rm"] = pd.to_numeric(df["price"].str.replace(r"\D", "", regex=True), errors="coerce")

    # 3. Columns that are already numeric (the "-" cells were read as missing).
    for old_name, new_name in NUMERIC_COLUMNS.items():
        df[new_name] = pd.to_numeric(df[old_name], errors="coerce")

    # 4. Size: "1,000 sq.ft." -> 1000 (remove commas, then pull out the first number).
    df["size_sqft"] = pd.to_numeric(
        df["Property Size"].str.replace(",", "", regex=False).str.extract(r"(\d+(?:\.\d+)?)", expand=False),
        errors="coerce")

    # 5. Implausible values become "unknown" (NaN) instead of poisoning filters.
    bad_size = (df["size_sqft"] < MIN_SQFT) | (df["size_sqft"] > MAX_SQFT)
    print(f"implausible sizes set to missing: {int(bad_size.sum())}")
    df.loc[bad_size, "size_sqft"] = np.nan
    df.loc[df["floors"] > MAX_FLOORS, "floors"] = np.nan

    # 6. Address -> state and city.
    state_and_city = df["Address"].apply(split_address)       # one (state, city) pair per row
    df["state"] = state_and_city.apply(lambda pair: pair[0])
    df["city"] = state_and_city.apply(lambda pair: pair[1])

    # 7. Facilities: "Pool, Gym, Pool" -> ["Pool", "Gym"].
    df["facilities"] = df["Facilities"].apply(lambda v: split_unique(v, r","))

    # 8. Nearby places: ONE clean list per place type.
    #    One cell can hold several places separated by line breaks, so we join this
    #    listing's source cells with a line break and then split + dedupe the whole thing.
    for new_column, source_columns in PLACE_SOURCES.items():
        lists = [
            split_unique("\n".join(v for v in values if isinstance(v, str)), r"[\r\n]+")
            for values in df[source_columns].itertuples(index=False, name=None)
        ]
        df[new_column] = pd.Series(lists, index=df.index)     # Series() keeps each list in one cell

    # 9. Tag every row with what kind of thing it is (ready for FAQ rows later).
    df["source_type"] = "listing"

    # 10. Rename, keep only the whitelisted columns, and require price + description.
    df = df.rename(columns=RENAMES)
    listings = (df[KEEP_COLUMNS]
                .dropna(subset=["price_rm", "description"])
                .reset_index(drop=True)
                .copy())

    # Whole-number columns become integers that allow blanks.
    for column in INTEGER_COLUMNS:
        listings[column] = listings[column].round().astype("Int64")

    return listings


# =====================================================================
# PART 3: CLEAN THE DESCRIPTION AND BUILD THE TEXT TO EMBED
# =====================================================================

# --- patterns (regular expressions = text-matching rules) ---
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")                      # web links
# Malaysian phone numbers such as 012-345 6789, +6012 3456789, 03-1234 5678:
PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?60|0)(?:1\d[-\s]?\d{3,4}|[3-9][-\s]?\d{3,4})[-\s]?\d{4}(?!\d)")
# Emoji, decorative symbols, and invisible characters (zero-width spaces, joiners, ...).
EMOJI_PATTERN = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\u20E3\u200B\u200C\uFEFF]+")
# A line containing any of these phrases is agent boilerplate, so the whole line is dropped.
BOILERPLATE_PATTERN = re.compile(
    r"whats?app|watsap|wasap|show contact number|for more (details|info)|showroom viewing|"
    r"\bcontact\b|for info|viewing appointment|arrange (for )?viewing|see more details|read more",
    re.IGNORECASE)
# The scraper writes "Show contact number" where the agent's phone number was.
# The agent's NAME is usually on the 1-2 lines just above it.
CONTACT_MARKER = re.compile(r"show contact number", re.IGNORECASE)
# Everything AFTER a line starting with one of these repeats data we already store in columns.
STOP_MARKERS = ("continue reading", "property highlights")
# A line that states a price ("RM 280,800", "RM298k") or a size ("1,001 Sq.ft", "1410sf").
PRICE_OR_SIZE_PATTERN = re.compile(r"\bRM\s?\d|\d[\d,\.]*\s?(?:sq\.?\s?ft|sqft|sf)\b", re.IGNORECASE)


def clean_description(text):
    """Takes one raw description and returns the cleaned version, one idea per line."""
    lines = str(text).split("\n")                      # the text, as a list of lines

    # --- step A: find the agent-name lines so we can skip them in step B ---
    lines_to_drop = set()                              # positions (line numbers) to throw away
    for i, line in enumerate(lines):
        if CONTACT_MARKER.search(line):                # found a "Show contact number" line
            j, dropped = i - 1, 0                      # walk upward, starting at the line above it
            while j >= 0 and dropped < 2:              # look at no more than 2 lines
                if lines[j].strip() == "":             # blank line: skip it without counting it
                    j -= 1
                    continue
                if len(lines[j].split()) <= 4:         # short line (4 words or fewer) = likely a name
                    lines_to_drop.add(j)
                    dropped += 1
                    j -= 1
                else:                                  # a long line is real content, so stop
                    break

    # --- step B: clean the remaining lines one by one ---
    kept_lines, seen = [], set()                       # seen = lines already kept (to skip repeats)
    for i, line in enumerate(lines):
        if i in lines_to_drop:                         # an agent-name line found in step A
            continue
        if line.strip().lower().startswith(STOP_MARKERS):   # the repeated tail starts here
            break
        line = URL_PATTERN.sub("", line)               # remove links
        # IMPORTANT: emoji and invisible characters are removed BEFORE phone numbers.
        # A number written with such characters between its digits would not match the
        # phone pattern until they are gone. (This is the fix for the one number that slipped through.)
        line = EMOJI_PATTERN.sub("", line)
        line = PHONE_PATTERN.sub("", line)             # remove phone numbers
        line = re.sub(r"\s+", " ", line).strip(" -_=*•|~")   # tidy spaces and edge symbols
        if len(line) < 3 or BOILERPLATE_PATTERN.search(line):
            continue                                   # empty line or agent boilerplate -> skip
        if line.lower() in seen:                       # exact repeat of a line we kept -> skip
            continue
        seen.add(line.lower())
        kept_lines.append(line)
    return "\n".join(kept_lines)


def has(value):
    """True if ONE value is present (not missing and not blank)."""
    return pd.notna(value) and str(value).strip() != ""


def description_for_embedding(clean_text):
    """The cleaned description minus any line that states a price or a size.
    Those numbers can disagree with the structured columns, which are our source of
    truth for numbers. (description_clean itself keeps them, for display.)"""
    lines = [l for l in clean_text.split("\n") if not PRICE_OR_SIZE_PATTERN.search(l)]
    return " ".join(lines)[:MAX_DESC_CHARS]


def build_embed_text(row):
    """Builds the ONE text that Cohere will turn into a vector for this listing:
    short factual phrases first, then the cleaned description."""
    facts = []                                         # short factual phrases about this listing
    if has(row["building_name"]): facts.append(f"Building: {row['building_name']}")
    if has(row["property_type"]): facts.append(f"Property type: {row['property_type']}")
    location = ", ".join(str(x) for x in (row["city"], row["state"]) if has(x))
    if location:                  facts.append(f"Location: {location}")
    if has(row["bedrooms"]):      facts.append(f"{int(row['bedrooms'])} bedrooms")
    if has(row["bathrooms"]):     facts.append(f"{int(row['bathrooms'])} bathrooms")
    if has(row["size_sqft"]):     facts.append(f"{int(row['size_sqft'])} sq ft")
    if has(row["tenure"]):        facts.append(f"Tenure: {row['tenure']}")
    if has(row["developer"]):     facts.append(f"Developer: {row['developer']}")
    if row["facilities"]:         facts.append("Facilities: " + ", ".join(row["facilities"]))

    nearby = []                                        # e.g. "schools: A, B", "malls: C"
    for label, column in [("schools", "schools"), ("malls", "malls"),
                          ("train stations", "train_stations"), ("bus stops", "bus_stops"),
                          ("parks", "parks"), ("hospitals", "hospitals"), ("highways", "highways")]:
        if row[column]:
            nearby.append(f"{label}: " + ", ".join(row[column][:MAX_PLACES_PER_TYPE]))
    if nearby:                    facts.append("Nearby " + "; ".join(nearby))

    description = description_for_embedding(row["description_clean"])
    # Price is deliberately NOT embedded: numbers are handled by filters instead.
    return ". ".join(part for part in (". ".join(facts), description) if part)


def add_text_columns(listings):
    """Adds description_clean and embed_text to the table (modifies it and returns it)."""
    listings["description_clean"] = listings["description"].apply(clean_description)
    listings["embed_text"] = listings.apply(build_embed_text, axis=1)
    return listings


# =====================================================================
# PART 4: PUT IT ALL TOGETHER, CHECK IT, SAVE IT
# =====================================================================

def build_listings():
    """Raw CSV in -> finished table out (nothing is saved here)."""
    # The raw file is only READ. na_values=["-"] means a cell containing just "-" is "missing".
    df_raw = pd.read_csv(config.LISTINGS_CSV, na_values=["-"])
    print("raw shape:", df_raw.shape)                  # expect (4000, 32)
    listings = clean_structured(df_raw)
    return add_text_columns(listings)


def print_report(listings):
    """Prints quick sanity checks. Compare these with what you saw in the notebook."""
    print("\n----- CHECKS -----")
    print("rows:", len(listings))
    print("distinct states:", listings["state"].nunique(), "| state missing:", int(listings["state"].isna().sum()))
    print("distinct facilities:", listings["facilities"].explode().nunique())          # expect 14

    # Phone numbers that survived cleaning (we want 0). Digits are shown as # so the
    # number itself is never printed.
    snippets = []
    for text in listings["description_clean"]:
        match = PHONE_PATTERN.search(text)
        if match:
            start = max(0, match.start() - 40)
            snippets.append(re.sub(r"\d", "#", text[start:match.end() + 40]))
    print("rows still containing a phone number:", len(snippets))
    for snippet in snippets[:3]:
        print("   ", repr(snippet))

    print("rows whose cleaned text still says 'contact':",
          int(listings["description_clean"].str.contains("contact", case=False).sum()))
    print("cleaned descriptions under 30 characters:", int((listings["description_clean"].str.len() < 30).sum()))
    print("median description length before/after:",
          listings["description"].str.len().median(), "->", listings["description_clean"].str.len().median())
    print("median embed_text length:", listings["embed_text"].str.len().median())


def save_listings(listings):
    """Writes the cleaned table to data/processed/listings_clean.jsonl (one JSON object per line).
    JSONL keeps each list as a real list (a CSV would flatten it into text).
    The raw "description" is left out so agent text is never stored."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)    # create the folder if it is missing
    to_save = listings.drop(columns=["description"])
    to_save.to_json(OUTPUT_PATH, orient="records", lines=True, force_ascii=False)
    print(f"\nsaved {to_save.shape[0]} rows x {to_save.shape[1]} columns to {OUTPUT_PATH}")


def main():
    listings = build_listings()
    print_report(listings)
    save_listings(listings)


if __name__ == "__main__":      # only runs when you start this file directly, not when it is imported
    main()