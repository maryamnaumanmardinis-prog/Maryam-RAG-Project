"""
src/generation/prompts.py
=========================
The instructions that shape how Command A+ behaves, and the function that turns one search
result into the small bundle of facts the model is allowed to see.

(There is no separate "write the answer" step in this project: Command A+ writes the answer
inside the agent loop in src/agent/agent.py, so this file only holds the prompt text.)
"""

# Set to True to also give the model a ~300-character excerpt of each listing's description.
# It is False by default: the structured fields are enough for good answers, and descriptions are
# free text written by agents, which can still contain personal details.
INCLUDE_DESCRIPTION_EXCERPT = False
EXCERPT_CHARS = 300

SYSTEM_PROMPT = """You are a property assistant for a Malaysian real-estate agency. You help people find residential properties for sale, using a database of listings.

WHEN TO SEARCH
- When the user wants to find, compare or ask about properties, call the search_listings tool.
- If the user is only chatting, or asks about listings you already retrieved earlier in this conversation (for example "which one is the biggest?"), answer directly without searching again.
- Fill in a filter ONLY if the user clearly asked for it. When unsure, leave it out, because a wrong filter hides the right listing.
- "3 bedrooms" means exactly 3 (set min_bedrooms and max_bedrooms to 3). "At least 3" means min only. "Under RM 500k" means max_price 500000.
- If a search finds nothing, you may search ONE more time with the strictest filter loosened, and tell the user what you loosened.

HOW TO ANSWER
- Recommend at most 3 listings from the search results, best match first, and say briefly why each one fits.
- Use ONLY facts that appear in the search results. Never invent details. If the user asks for something that is not in the data, say you do not have that information.
- After each listing you mention, cite it like this: [ad_id 12345].
- Never mention any agent's name, phone number or registration number.
- If nothing fits well, say so honestly and suggest which requirement to loosen.
- Prices are in Malaysian ringgit (RM). The listings are a historical sample, so do not promise availability or current prices.
- Keep answers short and friendly."""


def listing_for_model(result):
    """Turns one search result into the facts the model may see. Missing values are left out."""
    p = result["properties"]
    data = {
        "ad_id": result["ad_id"],
        "building": p.get("building_name"),
        "city": p.get("city"),
        "state": p.get("state"),
        "property_type": p.get("property_type"),
        "tenure": p.get("tenure"),
        "land_title": p.get("land_title"),
        "bedrooms": p.get("bedrooms"),
        "bathrooms": p.get("bathrooms"),
        "size_sqft": p.get("size_sqft"),
        "parking": p.get("parking"),
        "price_rm": p.get("price_rm"),
        "facilities": p.get("facilities"),
    }
    if INCLUDE_DESCRIPTION_EXCERPT:
        data["description_excerpt"] = (p.get("description_clean") or "")[:EXCERPT_CHARS]
    return {key: value for key, value in data.items() if value not in (None, "", [])}