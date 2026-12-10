"""Prints the questions each stage failed to find in its top 5 (reads saved results; no Cohere calls)."""
import json

from src import config

TESTS = config.PROJECT_ROOT / "tests"
questions = {}
for line in (TESTS / "golden_set.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        question = json.loads(line)
        questions[question["id"]] = question

for path in sorted((TESTS / "results").glob("stage*.jsonl")):
    print(f"\n{path.stem}")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record["rank"] is None:
            q = questions[record["id"]]
            print(f"   {record['id']} ({q['style']}): {q['question']}")
            print(f"        correct ad_id {record['expected_ad_id']} | top 5 returned: {record['top5']}")
