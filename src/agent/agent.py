"""
src/agent/agent.py
==================
THE AGENT: decides WHEN to search and with WHICH filters, runs the search, and lets Command A+
write the answer.

ONE "TURN" (= one message from the user)
    1. We send the conversation to Command A+ together with ONE tool: search_listings.
    2. Command A+ either answers directly (small talk, follow-ups about listings it already
       showed) or replies with a TOOL CALL, which means "please run search_listings with
       these arguments".
    3. WE run the search. Command A+ never touches Weaviate. The arguments are a query plus
       optional filters, and this is where the filters come from in the real chatbot.
    4. We send the listings back as the tool result.
    5. Command A+ writes the final answer from them, citing each listing's ad_id.
"""

import json
import time

from src import config
from src.generation.prompts import STATES_IN_DATA
from src.ingestion.clean_listings import VALID_STATES
from src.retrieval.search import (
    VALID_FACILITIES,
    VALID_PROPERTY_TYPES,
    stage3_hybrid_with_filters,
    stage4_hybrid_filters_rerank,
)

MAX_TOOL_ROUNDS = 3          # at most this many searches per user message (a safety brake on Cohere calls)
RESULTS_PER_SEARCH = 5
RETRY_WAIT_SECONDS = 65      # after a Cohere rate-limit error (trial chat limit: 20 requests per minute)

STATE_NAMES = STATES_IN_DATA

# The tool definition. Command A+ reads these descriptions to decide how to fill in each argument,
# so they are written as instructions to it.
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_listings",
        "description": ("Searches the database of Malaysian properties for sale and returns up to 5 listings, "
                        "best match first. Use it whenever the user wants to find, compare or ask about properties."),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "The user's request in natural language, in their own words."},
                "min_price": {"type": "integer", "description": "Lowest price in RM. Only if the user gave a lower limit."},
                "max_price": {"type": "integer", "description": "Highest price in RM. Only if the user gave an upper limit."},
                "min_bedrooms": {"type": "integer", "description": "Minimum number of bedrooms. Only if the user mentioned bedrooms."},
                "max_bedrooms": {"type": "integer", "description": "Maximum number of bedrooms. For an exact number, set this equal to min_bedrooms."},
                "min_bathrooms": {"type": "integer", "description": "Minimum number of bathrooms. Only if the user mentioned bathrooms."},
                "max_bathrooms": {"type": "integer", "description": "Maximum number of bathrooms."},
                "min_size_sqft": {"type": "integer", "description": "Minimum built-up size in square feet."},
                "max_size_sqft": {"type": "integer", "description": "Maximum built-up size in square feet."},
                "min_parking": {"type": "integer", "description": "Minimum number of parking lots."},
                "state": {"type": "string",
                          "description": "One of: " + ", ".join(STATE_NAMES) + ". Only if the user named a state."},
                "city": {"type": "string",
                         "description": "Town or neighbourhood, for example 'Puchong' or 'Ayer Itam'. Only if the user named one."},
                "property_type": {"type": "string",
                                  "description": "One of: " + ", ".join(VALID_PROPERTY_TYPES) + ". Only if the user asked for a type."},
                "tenure": {"type": "string",
                           "description": "'Freehold' or 'Leasehold'. Set it whenever the user mentions freehold or leasehold, "
                                          "including in follow-ups such as 'but still freehold'."},
                "land_title": {"type": "string", "description": "For example 'Bumi Lot'. Only if the user asked."},
                "building_name": {"type": "string",
                                  "description": "The exact building name. Only if the user named a specific building."},
                "facilities": {"type": "array", "items": {"type": "string"},
                               "description": "Facilities the listing must ALL have. Each one of: " + ", ".join(VALID_FACILITIES) + "."},
            },
            "required": ["query"],
        },
    },
}

INT_FILTERS = ["min_price", "max_price", "min_bedrooms", "max_bedrooms", "min_bathrooms", "max_bathrooms",
               "min_size_sqft", "max_size_sqft", "min_parking"]
TEXT_FILTERS = ["state", "city", "property_type", "tenure", "land_title", "building_name"]


# =============================================================================
# SMALL HELPERS
# =============================================================================

def message_text(message):
    """The text of a model reply. (Some models also return 'thinking' blocks, which have no .text.)"""
    parts = []
    for block in message.content or []:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    return "".join(parts).strip()


def chat_with_retry(co, messages, force_answer=False):
    """Calls Command A+. If Cohere says 'rate limit', waits and tries again (up to 3 attempts).
    force_answer=True forbids more tool calls, so the model MUST write its final answer."""
    options = {"tool_choice": "NONE"} if force_answer else {}
    for attempt in range(1, 4):
        try:
            return co.chat(model=config.CHAT_MODEL, messages=messages, tools=[SEARCH_TOOL],
                           temperature=0.3, **options)
        except Exception as error:
            text = str(error).lower()
            rate_limited = "429" in text or "rate limit" in text or "too many" in text
            if rate_limited and attempt < 3:
                print(f"   (Cohere rate limit: waiting {RETRY_WAIT_SECONDS}s)")
                time.sleep(RETRY_WAIT_SECONDS)
                continue
            raise


def clean_arguments(raw_arguments, fallback_query):
    """Turns what the model sent into (query, filters). The model's output is never trusted blindly:
    unknown names are dropped, numbers are converted, and empty values are ignored."""
    try:
        arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else dict(raw_arguments or {})
    except (ValueError, TypeError):
        arguments = {}

    query = str(arguments.get("query") or "").strip() or fallback_query
    filters = {}
    for name in INT_FILTERS:
        value = arguments.get(name)
        if value is None:
            continue
        try:
            filters[name] = int(float(str(value).replace(",", "")))
        except (ValueError, TypeError):
            pass                                          # not a number: ignore this filter
    for name in TEXT_FILTERS:
        value = arguments.get(name)
        if isinstance(value, str) and value.strip():
            filters[name] = value.strip()
    facilities = arguments.get("facilities")
    if isinstance(facilities, str):
        facilities = [facilities]
    if isinstance(facilities, list):
        names = [str(f).strip() for f in facilities if str(f).strip()]
        if names:
            filters["facilities"] = names
    return query, filters


def run_search(listings, query, filters, alpha, use_rerank):
    """Runs pipeline Stage 3 (hybrid + filters), or Stage 4 (+ Cohere rerank) if use_rerank is on."""
    if use_rerank:
        return stage4_hybrid_filters_rerank(listings, query, alpha, filters, RESULTS_PER_SEARCH)
    return stage3_hybrid_with_filters(listings, query, alpha, filters, RESULTS_PER_SEARCH)


def as_document(data, doc_id=None):
    """Wraps data in the 'document' format Cohere expects for tool results."""
    document = {"data": json.dumps(data)}
    if doc_id is not None:
        document["id"] = str(doc_id)
    return {"type": "document", "document": document}


def tool_content_for(results):
    """What we hand back to the model: one document per listing (or a note if nothing matched)."""
    if not results:
        return [as_document({"matches": 0,
                             "note": "No listing passed these filters. You may loosen one filter and search "
                                     "once more, or tell the user that nothing matched."})]
    return [as_document(listing_for_model(r), doc_id=r["ad_id"]) for r in results]


# =============================================================================
# ONE TURN
# =============================================================================

def answer_turn(co, listings, messages, user_text, alpha, use_rerank):
    """Handles one user message. 'messages' already ends with that message and is updated in place.
    Returns (answer_text, stats). The 'stats' dictionary counts the Cohere calls made."""
    stats = {"chat_calls": 0, "searches": 0}
    response = None

    for round_number in range(MAX_TOOL_ROUNDS + 1):
        last_round = round_number == MAX_TOOL_ROUNDS       # no more searches allowed: the model must answer now
        response = chat_with_retry(co, messages, force_answer=last_round)
        stats["chat_calls"] += 1

        if not response.message.tool_calls:
            break                                          # the model wrote an answer: we are done
        if last_round:
            response = None                                # it asked for a tool anyway: fall back to a canned message
            break

        messages.append(response.message)                  # keep the model's tool request in the history
        for tool_call in response.message.tool_calls:
            if tool_call.function.name != "search_listings":
                content = [as_document({"error": "unknown tool"})]
            else:
                query, filters = clean_arguments(tool_call.function.arguments, user_text)
                stage = 4 if use_rerank else 3
                print(f"   [search] stage {stage} | alpha {alpha} | filters {filters or 'none'} | query: {query!r}")
                try:
                    results = run_search(listings, query, filters, alpha, use_rerank)
                    stats["searches"] += 1
                    print(f"   [found ] {len(results)} listings: " + ", ".join(str(r["ad_id"]) for r in results))
                    content = tool_content_for(results)
                except Exception as error:                 # tell the model, so it can answer gracefully
                    print(f"   [error ] the search failed: {error}")
                    content = [as_document({"error": "the search failed, please apologise to the user"})]
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": content})

    if response is None:
        answer = ("I ran several searches but could not settle on a good match. "
                  "Try rephrasing your request, or loosen the price or bedroom limits.")
    else:
        answer = message_text(response.message) or "(the model returned no text)"
    messages.append({"role": "assistant", "content": answer})
    return answer, stats