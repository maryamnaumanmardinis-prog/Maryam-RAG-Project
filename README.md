# Real Estate RAG Chatbot

A terminal chatbot that recommends Malaysian condominium listings. It combines **Weaviate** (vector + keyword search and metadata filtering) with **Cohere** (embeddings and reranking) and a **Command A+** agent that turns a plain-English request into search filters and writes an answer that cites its sources.

I built it to learn how RAG works end to end, and I measured each design choice on a set of test questions.

## What it does

You type a request like *"3 bedroom condo in Penang with a pool and gym under 600k"*. The agent:

1. reads the request and decides whether it needs a search (small talk and follow-ups about listings already shown don't)
2. extracts filters such as state, bedrooms, price, and facilities
3. searches the listings (hybrid search + filters, optionally Cohere rerank)
4. writes a short answer that recommends up to 3 listings and cites each one as `[ad_id 12345]`

## How it works

```mermaid
flowchart LR
    A["Kaggle CSV"] --> B["clean_listings.py"]
    B --> C["listings_clean.jsonl"]
    C --> D["import_listings.py"]
    D --> E[("Weaviate: Listings collection with Cohere embeddings")]
    U["User question"] --> F["Command A+ extracts filters"]
    F --> G["search_listings"]
    E --> G
    G --> H["Command A+ writes a cited answer"]
```

### Data
- Source: [Malaysian Condominium Prices Data](https://www.kaggle.com/datasets/mcpenguin/raw-malaysian-housing-prices-data) on Kaggle (scraped from mudah.my). The data file is **not** in this repo; see Setup.
- 4,000 raw rows became **3,793 listings** after removing 207 duplicate ad IDs.
- Cleaning: prices and sizes converted to numbers, missing values kept as nulls (never 0), implausible sizes set to unknown, addresses split into state and city, facilities and nearby places turned into lists, agent contact details and listing boilerplate stripped from descriptions.
- Each listing gets one `embed_text`: key facts (building, type, location, bedrooms, facilities, nearby places) plus the cleaned description. **Prices are deliberately not embedded**, because embeddings handle numbers poorly. Prices are filtered instead.

### Search: four pipeline stages
Each stage adds one idea to the one before it.

| Stage | What it adds |
|---|---|
| 1. Pure vector search | Finds listings that mean the same as the question (Cohere `embed-v5.0-pro` embeddings) |
| 2. Hybrid search | Adds keyword search (BM25) and blends the two rankings |
| 3. Hybrid + metadata filters | Hard rules (price, state, bedrooms, facilities) applied before ranking |
| 4. + Cohere rerank | Cohere re-reads the best 20 candidates and keeps the best 5 (`rerank-v5.0-fast`) |

**What `alpha` is.** In hybrid search, `alpha` blends the two searches: **0 = keyword only, 1 = vector only**. I compared 0.25, 0.5, and 0.75 on a separate set of tuning questions and kept the best.

### The agent
Command A+ gets one tool, `search_listings`, and decides when to use it. My code runs the search (the model never touches the database), and the model writes the answer from the results, citing each listing's `ad_id`. In the terminal, `/rerank` switches between Stage 3 and Stage 4.

## Evaluation

**Golden set.** 50 questions, each with exactly **one** correct listing (`tests/golden_set.jsonl`). They were drafted with an AI assistant from sampled listings and reviewed by me. They are a mix of 20 descriptive, 18 filter-heavy, and 12 vague questions. Each also stores the "ideal" filters a perfect assistant would extract.

**Train/test split.** 20 questions were used only to choose `alpha`; the other 30 are used for the results below, so no result was tuned on the questions it is reported on.

**Metrics** (one correct listing per question, so precision isn't informative):
- **Hit Rate@5** is the share of questions where the correct listing was in the top 5. With one correct listing this is Recall@5.
- **MRR@5** is the average of 1/rank of the correct listing: 1 for first place, 0.5 for second, 0.33 for third, and 0 if it is missing from the top 5.

### Choosing alpha (20 tune questions)

| alpha | Hit Rate@5 | MRR@5 | Avg latency (ms) |
|---|---|---|---|
| 0.25 | 90.0% | 0.713 | 406 |
| 0.5 | 90.0% | 0.771 | 400 |
| **0.75** | 90.0% | **0.804** | 393 |

### Results on the 30 test questions

Stages 3 and 4 use the ideal filters stored in the golden set, so they are **upper bounds** for what the agent achieves with filters it extracts itself.

| Stage | Setup | Hit Rate@5 | MRR@5 | Avg latency (ms) |
|---|---|---|---|---|
| 1 | Pure vector search (alpha 1.0) | 83.3% | 0.723 | 391 |
| 2 | Hybrid search (alpha 0.75) | 86.7% | 0.723 | 391 |
| 3 | Hybrid + metadata filters | 96.7% | 0.826 | 406 |
| 4 | Hybrid + filters + Cohere rerank | 96.7% | 0.872 | 954 |

| Stage | Hit@1 | Hit@3 | Hit@5 |
|---|---|---|---|
| 1 | 67% | 80% | 83% |
| 2 | 63% | 83% | 87% |
| 3 | 73% | 90% | 97% |
| 4 | 80% | 97% | 97% |

By question type (Hit Rate / MRR):

| Stage | descriptive (n=12) | filter-heavy (n=11) | vague (n=7) |
|---|---|---|---|
| 1 | 100% / 1.00 | 73% / 0.49 | 71% / 0.62 |
| 2 | 100% / 1.00 | 73% / 0.52 | 86% / 0.58 |
| 3 | 100% / 1.00 | 100% / 0.80 | 86% / 0.58 |
| 4 | 100% / 0.96 | 100% / 0.89 | 86% / 0.69 |

### What I learned
- **Filters were the biggest gain.** Questions with numbers (price, bedrooms, parking) went from 73% to 100% found, because embeddings can't compare numbers but filters can.
- **Hybrid barely beat pure vector.** The questions are written in natural language, so meaning mattered more than exact words. The tuning favored a vector-heavy blend.
- **Rerank helped ranking, not coverage.** Same hit rate, but the correct listing was first more often (80% vs 73%) and cost about 550 ms extra. 7 questions improved and 2 got worse, so with 30 questions this is a hint, not proof.
- **One vague question was never found at any stage.** "A newer unit in Cheras close to an MRT station and a shopping centre" fits dozens of Cheras listings equally well, and its correct listing has a very short description, so nothing separates it from its neighbours. In the chatbot, a request this loose is better handled by asking a follow-up question.

### Limitations
- Only 30 test questions, so differences under about 10 points can be luck.
- Stages 3 and 4 use ideal filters; the real agent can mis-extract (during testing it once ignored "still freehold"). I did not measure the chatbot's own end-to-end accuracy, and in manual testing it sometimes added unsupported claims until I tightened its prompt.
- The golden set has one correct listing per question, but other listings may also fit, so scores are conservative.
- Free-text descriptions may still contain agents' names or registration codes. The chatbot is told never to repeat them.
- The listings are a 3-year-old scrape, so prices are historical.
- Scope: listings only. FAQ and lease-document search were planned and cut.
- Cohere trial keys limit usage (tokens per minute, calls per month), so the evaluation paces itself.
- "Cheapest" or "biggest" in the chatbot means among the 5 results it retrieved, not across the whole database.
- Nearby places (train stations, malls, schools) exist for only about 4% to 24% of listings, so the chatbot often says it cannot confirm what is nearby.

## Setup

Requires Python 3 (developed on 3.15), a free [Weaviate Cloud](https://weaviate.io) cluster, and a [Cohere](https://cohere.com) API key.

```bash
git clone <your-repo-url>
cd <repo-folder>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in WEAVIATE_URL, WEAVIATE_API_KEY, COHERE_API_KEY
```

mkdir -p data/raw/listings

Download `houses.csv` from the Kaggle page above into `data/raw/listings/`, then:

```bash
python -m src.ingestion.clean_listings       # raw CSV -> data/processed/listings_clean.jsonl
python -m src.ingestion.schema               # create the Weaviate collection (once)
python -m src.ingestion.import_listings --all   # embed and load all listings (~15 min on a trial key)
python -m tests.evaluate                     # stage-by-stage evaluation, results in tests/results/
python -m src.main                           # the chatbot
```

## Project structure

```
src/
  config.py                settings and the chosen alpha
  client.py                Weaviate connection
  main.py                  terminal chatbot
  agent/agent.py           tool-use loop with Command A+
  generation/prompts.py    system prompt
  ingestion/               clean_listings.py, schema.py, import_listings.py
  retrieval/search.py      the four pipeline stages
tests/
  golden_set.jsonl         the 50 questions
  make_golden_set.py       picks the listings the questions were written from
  evaluate.py              stage-by-stage evaluation runner
  extra_metrics.py         Hit@1 / Hit@3 / Hit@5 from the saved results
  show_misses.py           lists the questions each stage missed
  results/                 saved results and summary.md
.env.example               template for your API keys
requirements.txt
```
## How this was built
I built this project with Claude as an AI pair-programmer. It wrote most of the code. I chose the scope and dataset, designed the four pipeline stages and the evaluation, ran every experiment, debugged the failures, and tuned the agent's prompts.

## Credits
Data: Marcus Chan, [Malaysian Condominium Prices Data](https://www.kaggle.com/datasets/mcpenguin/raw-malaysian-housing-prices-data) (Kaggle). Built with Weaviate and Cohere. The listings are public ads from a scrape; the repo contains no listing data.

