"""Hit@1, Hit@3 and Hit@5 for every saved stage. Reads tests/results/*.jsonl, so it makes NO Cohere calls."""
import json

from src import config

RESULTS_DIR = config.PROJECT_ROOT / "tests" / "results"

for path in sorted(RESULTS_DIR.glob("stage*.jsonl")):
    lines = path.read_text(encoding="utf-8").splitlines()
    ranks = [json.loads(line)["rank"] for line in lines if line.strip()]    # None = not in the top 5

    def hit(k):
        return sum(1 for rank in ranks if rank is not None and rank <= k) / len(ranks)

    print(f"{path.stem:34s} n={len(ranks)}  Hit@1={hit(1):.0%}  Hit@3={hit(3):.0%}  Hit@5={hit(5):.0%}")