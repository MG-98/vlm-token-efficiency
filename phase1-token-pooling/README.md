# Phase 1: how much do a VLM's visual tokens matter?

**Objective.** Vision-language(-action) models spend most of their compute on visual tokens. Before touching VLAs, this quick win asks the basic efficiency question on a model and benchmark that are easy to check: if LLaVA-1.5-7B sees 4x or 16x fewer image tokens, how much accuracy does it lose, and how much time does it save?

**Experiment.** LLaVA-1.5-7B (fp16, 2x T4) on POPE (object hallucination, Yes/No). The 576 image tokens (a 24x24 grid) are average-pooled to 144 and 36 and spliced into the LLM input, so the sequence is really shorter. A "no image" run shows how much the model relies on the picture. 100 questions from each POPE subset (random, popular, adversarial), 300 in total.

![accuracy and latency](results/plot.png)

| setting | visual tokens | accuracy (95% CI) | yes-share | ms / question |
|---|---|---|---|---|
| full | 576 | 82.3% (78.0–86.7) | 0.44 | 481 |
| pool 2x2 | 144 | 83.7% (79.3–88.0) | 0.43 | 185 |
| pool 4x4 | 36 | 78.7% (74.0–83.3) | 0.42 | 106 |
| no image | 0 | 34.7% (29.3–40.3) | 0.74 | 78 |

## What we found
- **144 tokens cost nothing measurable** (paired difference +1.3 points, CI −1.7 to +4.3) and run 2.6x faster.
- **36 tokens lose about 3.7 points** (CI −8.0 to +0.7, so not established at n=300) and run 4.5x faster. The extra errors are missed objects (false "No" 39 → 48), not invented ones: no Yes-bias from pooling.
- **No image is below chance (34.7%).** Without a picture the model answers "No" to every "person" question (truth: yes 88% of the time) and "Yes" to car, chair, table and cup (truth: mostly no). POPE's construction turns that fixed text prior into wrong answers.

## What went wrong on the way (details in [LEARNING.md](LEARNING.md))
1. One shared seed sampled the same rows in all three subsets (5 distinct images in 15 rows). Caught by a sampling check, fixed with per-subset seeds.
2. A leaked second copy of the model doubled every peak-memory number. Caught by printing the GPU baseline.
3. Three handover expectations did not hold: speedups are large (prefill is compute-bound), pooling did not bias toward "Yes", and no-image is not near 50%.

## Limitations
- 300 questions: CI about ±4 points overall, about ±7 per subset. The 300 questions cover 227 distinct images, and the subsets share most of their "yes" questions, so the CIs are somewhat optimistic.
- One model, uniform pooling only. Latency is prefill only at batch size 1 on two T4s; peak memory is flat (about 13.3–13.4 GiB) because the fp16 weights dominate.
- The processor center-crops to 336x336 before pooling, so edge objects can vanish regardless of k.
- POPE has a text-only shortcut: guessing from the object name alone (with the dataset's statistics) scores 71% / 87% / 71% on the full random / popular / adversarial splits (in-sample).

## Files
| file | what it is |
|---|---|
| `phase1_pope_token_pooling.ipynb` | the notebook the results come from (cleaned; one 50 MB image output removed) |
| `results/plot.png`, `results/results_table.txt` | plot and the printed result tables, copied from the notebook |
| `quickwin.py` | the same logic as one script. **Not yet run end to end**; the notebook is the source of the numbers |
| `LEARNING.md` | decisions, problems, and how we solved them |
| `requirements.txt` | pinned libraries (torch is Kaggle's preinstalled build) |

## Next
Random token drop and similarity merging at the same budgets, TextVQA (fine detail, where pooling should hurt more), then a per-question adaptive token budget.
