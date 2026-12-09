# Evaluation results

## Choosing alpha (20 tune questions, hybrid search)

| alpha | Hit Rate@5 | MRR@5 | avg ms |           |
|-------|------------|-------|--------|-----------|
| 0.25  | 90.0%      | 0.713 | 406    |           |
| 0.5   | 90.0%      | 0.771 | 400    |           |
| 0.75  | 90.0%      | 0.804 | 393    | <- chosen |

## Results on the 30 test questions

| Stage | Setup                                         | Hit Rate@5 | MRR@5 | Avg latency (ms) |
|-------|-----------------------------------------------|------------|-------|------------------|
| 1     | Pure vector search (alpha 1.0)                | 83.3%      | 0.723 | 391              |
| 2     | Hybrid search (alpha 0.75)                    | 86.7%      | 0.723 | 391              |
| 3     | Hybrid + metadata filters (alpha 0.75)        | 96.7%      | 0.826 | 406              |
| 4     | Hybrid + filters + Cohere rerank (alpha 0.75) | 96.7%      | 0.872 | 954              |

Stages 3 and 4 use the ideal filters stored in the golden set.

## By question style (Hit Rate / MRR)

| Stage | descriptive (n=12) | filter-heavy (n=11) | vague (n=7) |
|-------|--------------------|---------------------|-------------|
| 1     | 100% / 1.00        | 73% / 0.49          | 71% / 0.62  |
| 2     | 100% / 1.00        | 73% / 0.52          | 86% / 0.58  |
| 3     | 100% / 1.00        | 100% / 0.80         | 86% / 0.58  |
| 4     | 100% / 0.96        | 100% / 0.89         | 86% / 0.69  |
