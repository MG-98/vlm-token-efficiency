# Learning log: visual-token reduction on POPE

## Decisions taken by Claude (change any of them by telling me)
| # | Decision | Why | Status |
|---|---|---|---|
| D1 | ~~Add an object-prior line to the plot~~ **Changed:** mention the object-prior numbers (0.71 / 0.87 / 0.71 on the full splits) in one README sentence instead | The dashed no-image line already shows the model's own prior (35%); a third baseline would clutter the plot and be confused with it | changed (Claude's call, reversible) |
| D2 | Drop the handover's "no image ≈ 50%" sanity check. Report what we measure | The object-prior numbers show the baseline may be well above 50% | decided |
| D3 | Bootstrap over questions. State in the README that the 300 questions share 500 images and 6 questions per image, so the CIs are slightly optimistic | Simple and matches the handover; an image-level bootstrap can come later | decided |
| D4 | Pilot = 5 per subset (15 questions) | It is a plumbing and timing check, not an accuracy estimate | decided |
| D5 | Retired `run_vqa.py` and `pyproject.toml`; `requirements.txt` is the only dependency file | They were empty stubs that predate the handover | done |
| D6 | Keep this log | Shows the challenges and how we overcame them | done |
| D7 | Keep `transformers==4.46.3` | Verified on Kaggle: model loads, processor expands `<image>` to 576 contiguous placeholders | verified |
| D8 | Pool image tokens in fp32 and cast back to fp16 | Avoids fp16 rounding in the average | decided |
| D9 | "No image" uses a text-only chat prompt, not the image prompt with placeholders deleted | Deleting them would leave a stray `\n` | decided |
| D10 | Per-subset sampling seed `seed + i`, base seed 0 | See challenge C1 | done |

## Challenges and how we overcame them
- **C1. Same rows in all three subsets.** One shared seed over the same row range gave 5 distinct images in 15 rows and identical "yes" questions across subsets. Found by checking overlap in the sampled data. Fixed with per-subset seeds.
- **C2. A claim of mine was wrong.** I said the "yes" questions were identical across subsets. Measured: identical for random vs popular, 1457 of 1500 for adversarial. Checked before writing it into the README.
- **C3. Text-only shortcuts.** Popular's "no" questions use only 10 objects, so the object name alone is very informative. This changes how we read the no-image baseline.
- **C4. CUDA 13 torch build on a T4 (closed).** Kaggle has `torch 2.11.0+cu130`. Worry: no sm_75 kernels. Checked with the arch list plus a real fp16 matmul on both GPUs: sm_75 is included, it works.
- **C6. Equivalence check passed (k=1).** Spliced `inputs_embeds` path vs standard `model(**inputs)` on 10 questions: identical predictions, max logit diff exactly 0.0. Pooling checked against a manual block average (diff 4.7e-4, fp16 rounding). Top-5 next tokens on q0: `▁No` -0.08, `▁Yes` -2.59, so the scoring ids are right. From here on, numbers may be reported.
- **C7. The handover's "speedups look modest" was wrong for our setup (pilot, n=15 per setting).** Per-question latency: full 468 ms, pool2 167 ms (2.8×), pool4 106 ms (4.4×), no image 77 ms. We measure one forward pass (prefill), which is compute-bound at 600 tokens, so fewer tokens help a lot. The "weights dominate" argument applies to token-by-token decoding, which POPE scoring never does. Peak memory barely moves (13.6–13.7 GB) because the fp16 weights (about 13.2 GiB over two GPUs) dominate it. README limitation to reword accordingly.
- **C8. A leaked second model copy invalidated the memory column.** The first n=100 run reported ~27.1 GB peak for every setting (pilot: ~13.7 GB), even for no-image. `torch.cuda.memory_allocated` showed 13.1 + 13.3 GiB, i.e. two copies of the weights, left over from re-running the model-load cell. Fix: restart the session, and print the allocated-memory baseline at the start of every run (now in `quickwin.py`). Accuracy was unaffected; the rerun gave identical predictions. Lesson: a plausible-looking metric can still measure the wrong thing, so check the baseline.
- **C9. No-image accuracy is below chance (34.7%, yes-share 0.74), and it is not a bug.** Top-5 tokens were `▁Yes`/`▁No` (scoring fine). Per-object breakdown: "person" (50 of 300 questions) gets Yes 0% of the time but is truly present 88% of the time; car/chair/dining table/cup/bottle/couch get Yes 100% although the truth is mostly "no" for car, chair, table and cup. A fixed per-object text prior combined with POPE's construction gives below-chance accuracy. My earlier guess (50–70%) was wrong.
- **C10. Paired tests are tighter than overlapping CIs.** Full vs 36 tokens: CIs overlap, but the paired difference is -3.7 points (CI -8.0 to +0.7; 27 vs 16 flipped questions). This needed per-question predictions, which the first run did not save, so the rerun logs them.
- **C11. Handover expectations that did not hold.** (a) "Speedups look modest": prefill latency drops 2.6x at 144 tokens and 4.5x at 36, because one forward pass over ~600 tokens is compute-bound, not weight-bound (C7). (b) "Pooling biases toward Yes": yes-share stays 0.42–0.44; the extra errors at 36 tokens are missed objects. (c) "No image near 50%": see C9.
- **C5. Prompt geometry (measured).** 602 tokens = 5 text + 576 image + 21 text. Placeholders at positions 5..580. Pooling to 144 / 36 gives 170 / 62 tokens.

## Data facts (verified on Kaggle)
- 3 splits × 3000 questions, same 500 COCO val2014 images, 6 questions per image, 1500 yes / 1500 no each.
- Template is fixed text, so ungrammatical questions occur ("Is there a skis in the image?").
- Images are about 640 px wide, landscape or portrait; the LLaVA processor center-crops to 336×336.
