# Visual-token reduction on POPE with LLaVA-1.5-7B

## Question
How does LLaVA-1.5-7B's accuracy on POPE change when its visual tokens are average-pooled from 576 to 144 to 36, compared with no image at all?

## Setup
- **Model:** `llava-hf/llava-1.5-7b-hf`, fp16, `device_map="auto"`, sdpa attention. Kaggle, 2x Tesla T4 (no bf16, no flash-attn), transformers 4.46.3.
- **Data:** `lmms-lab/POPE` (config `Full`). 100 questions from each of `random`, `popular`, `adversarial` (300 total). Each subset is sampled with seed `0 + subset index`.
- **Prompt:** `USER: <image>\n<question> Answer with Yes or No. ASSISTANT:`
- **Scoring:** next-token logits, log P(Yes) minus log P(No), over the spellings `▁Yes/Yes/▁yes/yes` and `▁No/No/▁no/no`. No text parsing.
- **Method:** we compute the 576 image tokens ourselves (CLIP layer -2, drop CLS, MLP projector), reshape them to the 24x24 grid, average-pool with kernel/stride k, and splice them between the text before and after the image placeholders in `inputs_embeds`. The LLM sequence is really shorter (602 -> 170 -> 62 tokens).
- **Correctness check:** with k=1 the spliced path gives the same predictions and the same logits (max difference 0.0) as the standard `model(**inputs)` path on 10 questions. The script asserts this and stops otherwise.
- **No image:** the same prompt without the image: `USER: <question> Answer with Yes or No. ASSISTANT:`

## Results (n = 300; per-subset n = 100)
| setting | visual tokens | accuracy | 95% CI | yes-share | ms / question | peak GPU mem |
|---|---|---|---|---|---|---|
| full | 576 | 82.3% | 78.0 – 86.7 | 0.44 | 481 | 13.4 GiB |
| avg-pool k=2 | 144 | 83.7% | 79.3 – 88.0 | 0.43 | 185 | 13.4 GiB |
| avg-pool k=4 | 36 | 78.7% | 74.0 – 83.3 | 0.42 | 106 | 13.3 GiB |
| no image | 0 | 34.7% | 29.3 – 40.3 | 0.74 | 78 | 13.3 GiB |

Per subset, see `results/results.csv`. Peak memory is summed over both GPUs and is dominated by the fp16 weights.

![accuracy and latency](results/plot.png)

Paired comparison against the full model (same questions in every setting):

| | accuracy difference | 95% CI | questions only full gets right / only other gets right |
|---|---|---|---|
| k=2 (144 tokens) | +1.3 pts | -1.7 to +4.3 | 8 / 12 |
| k=4 (36 tokens) | -3.7 pts | -8.0 to +0.7 | 27 / 16 |
| no image | -47.7 pts | -54.7 to -40.7 | 169 / 26 |

Error types out of 300 (false No = missed a present object, false Yes = invented an absent one):

| setting | false No | false Yes |
|---|---|---|
| full | 39 | 14 |
| k=2 | 38 | 11 |
| k=4 | 48 | 16 |
| no image | 65 | 131 |

## Finding
Average-pooling the visual tokens from 576 to 144 leaves POPE accuracy unchanged (+1.3 points, 95% CI -1.7 to +4.3) while cutting prefill latency about 2.6x. At 36 tokens accuracy is 3.7 points lower (CI -8.0 to +0.7, so not established at this sample size), mostly through missed objects (false No 39 -> 48), and prefill is about 4.5x faster. Without an image the model scores 34.7%, below chance, because its text prior answers "No" to "person" (0% Yes) and "Yes" to car, chair, dining table, cup, bottle and couch (100% Yes), which POPE's construction makes wrong more often than right.

## Limitations
- **Sample size:** 300 questions give a CI of about +-4 points overall and wider per subset (about +-7). The 36-token drop is suggestive, not established.
- **Not independent:** the 300 questions come from the same 500 COCO images, and the three subsets share most of their "yes" questions, so the bootstrap CIs (resampling questions) are somewhat optimistic.
- **One model, one method:** LLaVA-1.5-7B only, and only uniform average pooling. Other reduction methods are not tested.
- **Latency is prefill only:** one forward pass over the prompt at batch size 1, with the model split across two T4s. It does not cover generation. Latency varied by about 7% within a run for the full and 144-token settings (reason not identified), so read it to two digits at most.
- **Memory:** the weights dominate peak memory, so token reduction saves only about 0.15 GiB here.
- **Preprocessing:** the LLaVA processor center-crops to 336x336 before any pooling, so objects near the image edge can disappear regardless of k.
- **POPE has a text-only shortcut:** a guesser that sees only the object name scores 71% (random), 87% (popular) and 71% (adversarial) on the full splits (in-sample). The no-image number above is the model's own prior, which is a different thing.

## Reproduce
```
pip install -r requirements.txt     # on Kaggle: torch is preinstalled, do not reinstall it
python quickwin.py --n-per-subset 5          # pilot
python quickwin.py --n-per-subset 100        # full run, writes results.csv, predictions.csv, plot.png
```
Run on a Kaggle GPU T4 x2 notebook. `LEARNING.md` records the decisions and the problems we hit.
