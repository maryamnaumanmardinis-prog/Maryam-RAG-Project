"""
src/main.py: the terminal chatbot.

Run from the project root, with the virtual environment active:
    python -m src.main

Commands inside the chat:
    /rerank   switch between Stage 3 (hybrid + filters) and Stage 4 (+ Cohere rerank)
    /reset    forget the conversation so far
    /help     show the commands
    /quit     leave
"""

import warnings

import cohere
from src import config
from src.generation.prompts import SYSTEM_PROMPT
from src.agent.agent import answer_turn
from src.retrieval.search import open_listings

warnings.filterwarnings("ignore", category=DeprecationWarning, module="cohere")

HELP = ("Commands:  /rerank (switch Stage 3 <-> Stage 4)   /reset (new conversation)   /help   /quit\n"
        "Try:       3 bedroom condo in Penang with a pool and gym under RM 600k")


def pipeline_label(use_rerank):
    return "Stage 4 (hybrid + filters + rerank)" if use_rerank else "Stage 3 (hybrid + filters)"


def main():
    co = cohere.ClientV2(api_key=config.COHERE_API_KEY)
    use_rerank = config.AGENT_USE_RERANK
    new_conversation = lambda: [{"role": "system", "content": SYSTEM_PROMPT}]
    messages = new_conversation()

    print("Property assistant. Type /help for commands.")
    print(f"model: {config.CHAT_MODEL} | alpha {config.HYBRID_ALPHA} | pipeline: {pipeline_label(use_rerank)}")

    with open_listings() as listings:                      # one connection for the whole chat
        while True:
            try:
                text = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue

            command = text.lower()
            if command in ("/quit", "/exit"):
                break
            if command == "/help":
                print(HELP)
                continue
            if command == "/reset":
                messages = new_conversation()
                print("(conversation cleared)")
                continue
            if command == "/rerank":
                use_rerank = not use_rerank
                print(f"(now using {pipeline_label(use_rerank)})")
                continue

            start = len(messages)                          # so a failure can be rolled back cleanly
            messages.append({"role": "user", "content": text})
            try:
                answer, stats = answer_turn(co, listings, messages, text, config.HYBRID_ALPHA, use_rerank)
            except Exception as error:
                del messages[start:]                       # drop the half-finished turn
                print(f"\nSomething went wrong: {error}")
                continue

            print(f"\nassistant> {answer}")
            rerank_calls = stats["searches"] if use_rerank else 0
            print(f"\n(Cohere calls this turn: {stats['chat_calls']} chat + {stats['searches']} embedding "
                  f"+ {rerank_calls} rerank)")


if __name__ == "__main__":
    main()