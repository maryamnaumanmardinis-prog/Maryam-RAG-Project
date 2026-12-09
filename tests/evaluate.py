"""
tests/evaluate.py
=================

Measures how well each pipeline stage finds the CORRECT listing for each golden question.

Run from the project root, with the virtual environment active:
    python -m tests.evaluate

THE PLAN
    The 50 golden questions are split in two:
        tune (20)   used ONLY to choose alpha (the keyword/vector blend)
        test (30)   used to report Stages 1-4  (none of these questions chose anything)

    0. pre-flight check   free: makes sure every question is fair (no Cohere calls)
    1. alpha sweep        stage-2 search at each alpha on the tune questions; best MRR wins
    2. stage 1            pure vector search                       (test questions)
    3. stage 2            hybrid search at the winning alpha       (test questions)
    4. stage 3            hybrid + metadata filters                (test questions)
    5. stage 4            hybrid + filters + Cohere rerank         (test questions)
    The script asks yes/no before every step, so you decide when Cohere calls are spent.

THE TWO NUMBERS WE REPORT (for each question there is exactly ONE correct listing)
    Hit Rate@5   what fraction of questions had the correct listing in the top 5
                 (with one correct listing per question, this IS Recall@5)
    MRR@5        the average of 1/rank of the correct listing: 1 for rank 1, 0.5 for rank 2,
                 0.33 for rank 3, 0.25 for rank 4, 0.2 for rank 5, 0 if it is not in the top 5

SAVED RESULTS (in tests/results/)
    *.jsonl       one line per question, written as soon as that question finishes
    *.txt         readable per-question table for each stage
    summary.md    the final table for your README

    If you stop and run again, finished questions are NOT searched again (no Cohere calls).
    If you change the golden set or the search code, delete the tests/results folder first,
    otherwise old results get reused.
"""

import json
import time

from weaviate.classes.query import Filter

from src import config
from src.retrieval.search import (
    ALPHAS_TO_TRY,
    build_filter,
    open_listings,
    stage1_vector_search,
    stage2_hybrid_search,
    stage3_hybrid_with_filters,
    stage4_hybrid_filters_rerank,
)

GOLDEN_PATH = config.PROJECT_ROOT / "tests" / "golden_set.jsonl"
RESULTS_DIR = config.PROJECT_ROOT / "tests" / "results"

TOP_K = 5                    # we only look at the top 5 results
TIE_MARGIN = 0.02            # alphas whose MRR is within this of the best count as "tied" (just noise)
PAUSE_SECONDS = 0.5          # small pause between searches
PAUSE_RERANK_SECONDS = 7     # trial keys allow only 10 rerank calls per minute, so go slowly in stage 4
RETRY_WAIT_SECONDS = 65      # after a rate-limit error, wait a bit more than a minute
MAX_ATTEMPTS = 3             # tries per search before giving up


# =============================================================================
# SMALL HELPERS
# =============================================================================

def load_questions():
    """Reads tests/golden_set.jsonl: one question (a dictionary) per line."""
    questions = []
    with open(GOLDEN_PATH, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                questions.append(json.loads(line))
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise SystemExit("golden_set.jsonl contains duplicate question ids.")
    return questions


def ask(prompt):
    """Asks a yes/no question in the terminal. Returns True for yes."""
    while True:
        answer = input(f"\n{prompt} [y/n] ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False


def make_table(headers, rows):
    """Builds a text table (it is also valid Markdown, so it pastes straight into the README)."""
    widths = [max([len(str(h))] + [len(str(row[i])) for row in rows]) for i, h in enumerate(headers)]

    def line(cells):
        return "| " + " | ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(cells)) + " |"

    separator = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    return "\n".join([line(headers), separator] + [line(row) for row in rows])


def load_records(path):
    """Reads a results file into a dictionary: question id -> its saved result."""
    records = {}
    if path.exists():
        with open(path, encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    record = json.loads(line)
                    records[record["id"]] = record
    return records


def append_record(path, record):
    """Adds ONE result to the end of a results file (so a crash never loses finished work)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def summarize(records):
    """Turns a list of per-question results into the headline numbers."""
    n = len(records)
    if n == 0:
        return {"n": 0, "hit": 0.0, "mrr": 0.0, "ms": 0.0}
    return {
        "n": n,
        "hit": sum(1 for r in records if r["rank"] is not None) / n,    # Hit Rate@5
        "mrr": sum(r["rr"] for r in records) / n,                       # MRR@5
        "ms": sum(r["ms"] for r in records) / n,                        # average latency
    }


def find_rank(expected_ad_id, results):
    """Where is the correct listing in the results? 1 = first, None = not in the top 5."""
    for position, result in enumerate(results[:TOP_K], start=1):
        if result["ad_id"] is not None and int(result["ad_id"]) == int(expected_ad_id):
            return position
    return None


def timed_search(run):
    """Runs run() (a function that performs ONE search). Returns (results, milliseconds).
    If Cohere answers 'rate limit', waits and tries again. The waiting is not counted in the time."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = time.perf_counter()
        try:
            results = run()
            return results, (time.perf_counter() - started) * 1000
        except Exception as error:
            text = str(error).lower()
            rate_limited = "429" in text or "rate limit" in text or "too many requests" in text
            if not rate_limited or attempt == MAX_ATTEMPTS:
                raise                                    # a real problem: stop (saved results are safe)
            print(f"      rate limit hit: waiting {RETRY_WAIT_SECONDS}s, then retrying ({attempt}/{MAX_ATTEMPTS - 1})")
            time.sleep(RETRY_WAIT_SECONDS)


def remaining(stem, questions):
    """How many of these questions have NO saved result yet (so would cost Cohere calls)?"""
    saved = load_records(RESULTS_DIR / f"{stem}.jsonl")
    return sum(1 for q in questions if q["id"] not in saved)


def load_complete(stem, questions):
    """The saved results for ALL these questions, or None if any is missing."""
    saved = load_records(RESULTS_DIR / f"{stem}.jsonl")
    if questions and all(q["id"] in saved for q in questions):
        return [saved[q["id"]] for q in questions]
    return None


# =============================================================================
# RUNNING ONE SET OF QUESTIONS THROUGH ONE SEARCH SETUP
# =============================================================================

def run_questions(stem, questions, search_fn, pause, extra_fn=None):
    """Runs every question that has no saved result yet, saving each result immediately.

    stem:      name of the results file (without extension)
    search_fn: function(listings, question) -> list of results (one of the stage functions)
    pause:     seconds to wait between searches
    extra_fn:  optional function(listings, question) -> dictionary of extra facts to store
    Returns the results for ALL the questions (saved ones plus the new ones).
    """
    path = RESULTS_DIR / f"{stem}.jsonl"
    saved = load_records(path)
    todo = [q for q in questions if q["id"] not in saved]
    if saved:
        print(f"   {len(saved)} questions were already saved; {len(todo)} left to run "
              f"(delete {path.name} to start this one over)")

    if todo:
        with open_listings() as listings:                # one connection for the whole batch
            for number, q in enumerate(todo, start=1):
                results, ms = timed_search(lambda: search_fn(listings, q))
                rank = find_rank(q["ad_id"], results)
                record = {
                    "id": q["id"],
                    "style": q["style"],
                    "expected_ad_id": q["ad_id"],
                    "rank": rank,                                    # None = not in the top 5
                    "rr": (1.0 / rank) if rank else 0.0,             # reciprocal rank
                    "ms": round(ms, 1),
                    "top5": [r["ad_id"] for r in results[:TOP_K]],
                }
                if extra_fn is not None:
                    record.update(extra_fn(listings, q))
                append_record(path, record)
                saved[q["id"]] = record
                status = f"rank {rank}" if rank else "not in the top 5"
                print(f"   [{number}/{len(todo)}] {q['id']}: {status} ({ms:.0f} ms)")
                time.sleep(pause)

    return [saved[q["id"]] for q in questions]


# =============================================================================
# THE FREE PRE-FLIGHT CHECK
# =============================================================================

def preflight(questions):
    """Checks that every question is fair, WITHOUT using any Cohere calls:
       (a) the correct listing exists in Weaviate
       (b) the question's own filters do not exclude its correct listing
    A question failing (b) would make Stages 3 and 4 miss it no matter how good the search is."""
    print("\nPRE-FLIGHT CHECK (free, no Cohere calls) ...")
    problems = []
    with open_listings() as listings:
        for q in questions:
            try:
                is_target = Filter.by_property("ad_id").equal(q["ad_id"])
                if not listings.query.fetch_objects(filters=is_target, limit=1).objects:
                    problems.append(f"{q['id']}: ad_id {q['ad_id']} is not in Weaviate")
                    continue
                question_filter = build_filter(**q["filters"])
                if question_filter is not None:
                    both = Filter.all_of([is_target, question_filter])
                    if not listings.query.fetch_objects(filters=both, limit=1).objects:
                        problems.append(f"{q['id']}: its own filters exclude its correct listing {q['filters']}")
            except Exception as error:
                problems.append(f"{q['id']}: could not be checked ({error})")
    if problems:
        print(f"   {len(problems)} problem(s) found:")
        for problem in problems:
            print("   -", problem)
        print("   Answer 'n' below and fix these in tests/golden_set.jsonl first.")
    else:
        print(f"   all {len(questions)} questions are fair")


def count_passing(listings, q):
    """How many listings pass this question's filters? (This is how big the haystack is.)"""
    total = listings.aggregate.over_all(filters=build_filter(**q["filters"]), total_count=True).total_count
    return {"candidates": total}


# =============================================================================
# THE ALPHA SWEEP (tune questions only)
# =============================================================================

def alpha_stem(alpha):
    return f"tune_alpha_{alpha}"


def hybrid_search_at(alpha):
    """Builds a search function that always uses this alpha."""
    return lambda listings, q: stage2_hybrid_search(listings, q["question"], alpha)


def sweep_rows(tune):
    """(alpha, headline numbers) for every alpha, or None if a result is missing."""
    rows = []
    for alpha in ALPHAS_TO_TRY:
        records = load_complete(alpha_stem(alpha), tune)
        if records is None:
            return None
        rows.append((alpha, summarize(records)))
    return rows


def choose_alpha(rows):
    """The alpha with the best MRR. If several are within TIE_MARGIN of the best, their
    difference is just noise, so we take the one closest to 0.5 (a neutral default)."""
    best = max(summary["mrr"] for _, summary in rows)
    close = [alpha for alpha, summary in rows if best - summary["mrr"] <= TIE_MARGIN]
    return min(close, key=lambda alpha: abs(alpha - 0.5))


def sweep_table(rows, chosen):
    table_rows = [(alpha, f"{s['hit']:.1%}", f"{s['mrr']:.3f}", f"{s['ms']:.0f}",
                   "<- chosen" if alpha == chosen else "") for alpha, s in rows]
    return make_table(["alpha", f"Hit Rate@{TOP_K}", f"MRR@{TOP_K}", "avg ms", ""], table_rows)


# =============================================================================
# REPORTS
# =============================================================================

def compare(previous_records, current_records):
    """For each question: did this stage do better or worse than the previous one?
    Returns (gained, lost, higher, lower, same)."""
    before = {r["id"]: r for r in previous_records}
    gained = lost = higher = lower = same = 0
    for now in current_records:
        was = before.get(now["id"])
        if was is None:
            continue
        if was["rank"] is None and now["rank"] is not None:
            gained += 1                                  # missed before, found now
        elif was["rank"] is not None and now["rank"] is None:
            lost += 1                                    # found before, missed now
        elif now["rr"] > was["rr"]:
            higher += 1                                  # found in both, ranked higher now
        elif now["rr"] < was["rr"]:
            lower += 1
        else:
            same += 1
    return gained, lost, higher, lower, same


def write_stage_report(stem, title, records, previous):
    """Prints the headline numbers for a stage and saves a per-question table to a text file."""
    s = summarize(records)
    header = [title, "=" * len(title), "",
              f"questions: {s['n']} | Hit Rate@{TOP_K}: {s['hit']:.1%} | MRR@{TOP_K}: {s['mrr']:.3f} "
              f"| average latency: {s['ms']:.0f} ms"]
    if previous is not None:
        previous_title, previous_records = previous
        gained, lost, higher, lower, same = compare(previous_records, records)
        header += ["", f"compared with the previous stage ({previous_title}):",
                   f"   found now, missed before:           {gained}",
                   f"   found before, missed now:           {lost}",
                   f"   found in both, ranked higher now:   {higher}",
                   f"   found in both, ranked lower now:    {lower}",
                   f"   unchanged:                          {same}"]

    has_candidates = any("candidates" in r for r in records)
    headers = ["question", "style", "expected ad_id", "rank", "RR", "ms"]
    if has_candidates:
        headers.append("listings passing the filters")
    rows = []
    for r in records:
        row = [r["id"], r["style"], r["expected_ad_id"], r["rank"] if r["rank"] else "-",
               f"{r['rr']:.2f}", f"{r['ms']:.0f}"]
        if has_candidates:
            row.append(r.get("candidates", ""))
        rows.append(row)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{stem}.txt").write_text(
        "\n".join(header) + "\n\n" + make_table(headers, rows) + "\n", encoding="utf-8")
    print("\n" + "\n".join(header))
    print(f"\n   per-question table saved to tests/results/{stem}.txt")


def write_summary(alpha, tune, test):
    """Rebuilds tests/results/summary.md from whatever has been finished so far."""
    lines = ["# Evaluation results", ""]

    sweep = sweep_rows(tune)
    if sweep:
        lines += [f"## Choosing alpha ({len(tune)} tune questions, hybrid search)", "",
                  sweep_table(sweep, alpha), ""]

    stage_definitions = [
        ("1", "Pure vector search (alpha 1.0)", "stage1_vector"),
        ("2", f"Hybrid search (alpha {alpha})", f"stage2_hybrid_alpha{alpha}"),
        ("3", f"Hybrid + metadata filters (alpha {alpha})", f"stage3_filters_alpha{alpha}"),
        ("4", f"Hybrid + filters + Cohere rerank (alpha {alpha})", f"stage4_rerank_alpha{alpha}"),
    ]
    styles = sorted({q["style"] for q in test})
    main_rows, style_rows = [], []
    for number, setup, stem in stage_definitions:
        records = load_complete(stem, test)
        if records is None:
            continue
        s = summarize(records)
        main_rows.append((number, setup, f"{s['hit']:.1%}", f"{s['mrr']:.3f}", f"{s['ms']:.0f}"))
        cells = []
        for style in styles:
            part = summarize([r for r in records if r["style"] == style])
            cells.append(f"{part['hit']:.0%} / {part['mrr']:.2f}")
        style_rows.append((number, *cells))

    if main_rows:
        lines += [f"## Results on the {len(test)} test questions", "",
                  make_table(["Stage", "Setup", f"Hit Rate@{TOP_K}", f"MRR@{TOP_K}", "Avg latency (ms)"], main_rows), "",
                  "Stages 3 and 4 use the ideal filters stored in the golden set.", "",
                  "## By question style (Hit Rate / MRR)", "",
                  make_table(["Stage"] + [f"{style} (n={sum(1 for q in test if q['style'] == style)})"
                                          for style in styles], style_rows), ""]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("   summary saved to tests/results/summary.md")


# =============================================================================
# THE MAIN FLOW
# =============================================================================

def main():
    questions = load_questions()
    tune = [q for q in questions if q["split"] == "tune"]
    test = [q for q in questions if q["split"] == "test"]
    print(f"golden set: {len(questions)} questions = {len(tune)} tune (choose alpha) + {len(test)} test (report)")
    if not tune or not test:
        raise SystemExit("The golden set needs questions in both the tune and the test split.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- step 0 + 1: pre-flight check, then the alpha sweep ----------
    preflight(questions)
    sweep_calls = sum(remaining(alpha_stem(a), tune) for a in ALPHAS_TO_TRY)
    if not ask(f"STEP 1: choose alpha using the {len(tune)} tune questions (about {sweep_calls} Cohere calls). Run it?"):
        print("Stopped. Anything finished is saved in tests/results/.")
        return
    for alpha in ALPHAS_TO_TRY:
        print(f"\n--- tune questions: hybrid search with alpha = {alpha} ---")
        run_questions(alpha_stem(alpha), tune, hybrid_search_at(alpha), PAUSE_SECONDS)
    rows = sweep_rows(tune)
    alpha = choose_alpha(rows)
    table = sweep_table(rows, alpha)
    (RESULTS_DIR / "tune_alpha_sweep.txt").write_text(table + "\n", encoding="utf-8")
    print(f"\nALPHA SWEEP ({len(tune)} tune questions)\n{table}")
    print(f"\n   chosen alpha = {alpha} (alphas within {TIE_MARGIN} MRR of the best count as tied; "
          f"the one closest to 0.5 wins)")

    # ---------- steps 2-5: the four stages on the test questions ----------
    stages = [
        dict(title="Stage 1: pure vector search (alpha = 1.0)", stem="stage1_vector",
             search=lambda listings, q: stage1_vector_search(listings, q["question"]),
             pause=PAUSE_SECONDS, calls=1, extra=None),
        dict(title=f"Stage 2: hybrid search (alpha = {alpha})", stem=f"stage2_hybrid_alpha{alpha}",
             search=lambda listings, q: stage2_hybrid_search(listings, q["question"], alpha),
             pause=PAUSE_SECONDS, calls=1, extra=None),
        dict(title=f"Stage 3: hybrid + metadata filters (alpha = {alpha})", stem=f"stage3_filters_alpha{alpha}",
             search=lambda listings, q: stage3_hybrid_with_filters(listings, q["question"], alpha, q["filters"]),
             pause=PAUSE_SECONDS, calls=1, extra=count_passing),
        dict(title=f"Stage 4: hybrid + filters + Cohere rerank (alpha = {alpha})", stem=f"stage4_rerank_alpha{alpha}",
             search=lambda listings, q: stage4_hybrid_filters_rerank(listings, q["question"], alpha, q["filters"]),
             pause=PAUSE_RERANK_SECONDS, calls=2, extra=None),       # 1 embedding call + 1 rerank call
    ]

    previous = None                                      # (title, records) of the stage before, for comparison
    for number, stage in enumerate(stages, start=1):
        calls = remaining(stage["stem"], test) * stage["calls"]
        if not ask(f"STAGE {number} on the {len(test)} test questions (about {calls} Cohere calls). Run it?"):
            print("Stopped. Everything finished so far is saved in tests/results/.")
            return
        print(f"\n--- {stage['title']} ---")
        records = run_questions(stage["stem"], test, stage["search"], stage["pause"], stage["extra"])
        write_stage_report(stage["stem"], stage["title"], records, previous)
        write_summary(alpha, tune, test)
        previous = (stage["title"], records)

    print("\nAll stages are done. Your README table is in tests/results/summary.md")


if __name__ == "__main__":
    main()