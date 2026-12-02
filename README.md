# vlm-token-efficiency: learning efficient vision-language models, step by step

Small, finishable experiments on efficiency in vision-language(-action) models. Each phase asks one question, measures it carefully, and records what went wrong.

| phase | question | status |
|---|---|---|
| [1: token pooling](phase1-token-pooling/) | How much accuracy does LLaVA-1.5-7B lose on POPE when its visual tokens are pooled 576 → 144 → 36? | done |
| 2 | Random drop and similarity merging at the same budgets; TextVQA | planned |
| 3 | Adaptive per-question token budget | planned |
