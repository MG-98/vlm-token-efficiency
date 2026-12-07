# AWQ for a vision-language model: 3-bit LLaVA-1.5-7B on POPE

**Question.** The AWQ experiments from MIT 6.5940 Lab 4 were run on a text-only model (OPT-1.3B).
Do the same findings hold for the language model inside a VLM, and does it matter whether AWQ is
calibrated on image tokens or on text?

**Short answer.** Partly. As in the lab, the top 1% of channels by activation matter more than a
random 1%. But the effect is much smaller on a 7B model, scaling those channels up never helped, and
AWQ closed only about 5% of the perplexity gap to FP16. 3-bit weights did not change POPE accuracy
at all, and calibrating on images instead of text made no measurable difference.

## Results

Kaggle, 2× T4, full run. POPE: 300 questions, same as phase 1. Perplexity: wikitext-2, 40 × 2048 tokens.

| Setting | POPE acc. (95% CI) | vs FP16 (paired, 95% CI) | Answers changed vs FP16 | Perplexity | Size (MiB) |
|---|---|---|---|---|---|
| FP16 | 82.3% (78.0–86.7) | — | — | 7.27 | 13,472 |
| RTN 3-bit | 82.7% (78.3–87.0) | +0.3 (−1.0, +1.7) | 5 | 9.14 | 3,557 |
| RTN + top 1% FP16 | 84.3% (80.0–88.3) | +2.0 (0.0, +4.3) | 12 | **8.94** | 3,557* |
| RTN + random 1% FP16 | 83.0% (78.7–87.0) | +0.7 (−1.0, +2.3) | 6 | 9.12 | 3,557* |
| AWQ (linear objective), image + text calibration | 83.3% (79.0–87.7) | +1.0 (−1.0, +3.0) | 9 | 9.06 | 3,557 |
| AWQ (linear objective), text-only calibration | 82.0% (77.7–86.3) | −0.3 (−2.3, +1.7) | 9 | 9.03 | 3,557 |

\* The size column counts every quantized layer at 3 bits. Keeping 1% of the channels in FP16 adds a
little on top.

FP16 gets exactly phase 1's 82.33%, so the setup matches.

![summary](results/summary.png)

### Scale sweep (lab Q6.1 / Q6.2)

| s | 1 (RTN) | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Perplexity | **9.14** | 9.25 | 9.81 | 12.54 | 16.44 | 29.95 | 63.14 |
| POPE acc. | 82.7% | 83.3% | 82.0% | 83.0% | 75.7% | 63.7% | 50.3% |
| Yes-share | 0.44 | 0.38 | 0.42 | 0.41 | 0.29 | 0.16 | 0.03 |

![scale sweep](results/scale_sweep.png)

### Dominance of the top 1% (Q5.3 experiment)

Each number is that 1% of channels' share of a layer's output and of its quantization error,
averaged over all 224 linear layers.

| Channels | Share of output | Share of quantization error |
|---|---|---|
| Top 1% | 4.5% | 4.6% |
| Random 1% | 1.0% | 1.0% |

Layer 0 is the exception: there the top 1% causes 36% of q_proj's error and 33% of k_proj's.

![dominance](results/dominance.png)

### AWQ's chosen α

The mean α is 0.25 with image calibration and 0.27 with text calibration. The values match
closely layer by layer. Layer 1 `down_proj` gets α = 0.95 in both.

![alpha](results/awq_alpha.png)

## Comparison with the lab (OPT-1.3B)

| | OPT-1.3B (lab) | LLaVA-1.5-7B LM (this run) |
|---|---|---|
| FP16 → RTN perplexity | 14.47 → 123.88 (8.6×) | 7.27 → 9.14 (1.26×) |
| Top 1% FP16 / random 1% FP16 | 17.16 / 134.21 | 8.94 / 9.12 |
| Best scale s | 2 (18.95) | 1, i.e. no scaling |
| AWQ | 17.91 | 9.06 (image) / 9.03 (text) |
| Top 1%: share of quantization error | 9.0% | 4.6% |

## What the results show

1. **POPE can't see 3-bit damage on this model.** RTN changes only 5 of 300 answers. No 3-bit
   setting with s ≤ 4 differs from FP16 significantly. The top 1% setting comes closest:
   +2.0 points, with a CI starting at 0.0, and it got there by answering "Yes" less often (6 false
   Yes vs 14). Perplexity rises 26%, so the damage is real but too small for 300 yes/no questions.
2. **Salient channels exist but matter less than in OPT-1.3B.** Keeping the top 1% closes 10% of
   the RTN gap, against 1% for a random 1%. In the lab it closed 93%. The dominance numbers agree:
   the top 1% causes 4.6% of the error here, against 9.0% in OPT-1.3B.
3. **Scaling up hurts from s = 2 onward.** Scaling the top 1% makes them the largest values in their
   group of 128 weights, which widens the quantization step for the other 127. In OPT-1.3B the
   protected channels mattered enough to outweigh that loss. Here they don't. From s = 5 on, the
   model increasingly answers "No" to everything (yes-share 0.03 at s = 7).
4. **AWQ is weak with the linear objective.** It closes 4–6% of the gap, less than simply keeping the
   top 1% in FP16, and it picks small α (about 0.25, i.e. scales close to 1). The AWQ paper reports
   larger gains for 3-bit Llama-7B models. Likely reasons: the q/k/v search measures the error at
   the q/k/v outputs instead of the attention block's output (see below), and there is no clipping
   search. A rerun with the block objective is pending.
5. **Image vs text calibration makes no difference.** Perplexity is 9.06 vs 9.03, POPE 83.3% vs
   82.0% (both within noise), and the chosen α values are nearly identical.

## Experiments

All on LLaVA-1.5-7B's language model (Vicuna-7B), 3-bit weights, group size 128. The vision tower,
projector, embeddings and `lm_head` stay FP16.

| # | Experiment | Lab question |
|---|---|---|
| E0 | FP16 baseline | — |
| E1 | 3-bit round-to-nearest (RTN) | plain quantization |
| E2 | Keep the top 1% input channels (by activation) in FP16 | Q5.1 |
| E3 | Keep a random 1% in FP16 | Q5.2 |
| E4 | Share of each layer's output and quantization error caused by the top 1% | extra (Q5.3) |
| E5 | Scale the top 1% up by s = 1…7 before quantizing | Q6.1, Q6.2 |
| E6 | AWQ scale search, calibrated on images + prompts | Q6.3 |
| E7 | AWQ scale search, calibrated on text only (as in the lab) | VLM-specific |

**Metrics:** POPE accuracy on the same 300 questions, prompt and Yes/No scoring as
[phase 1](../phase1-token-pooling/) (so FP16 should reproduce 82.3%), with bootstrap CIs and paired
tests against FP16; plus wikitext-2 perplexity, the lab's metric.

**Multimodal calibration** uses 64 POPE images that are not among the evaluated questions, with the
prompt "Describe this image in detail." No answers are used.

## Differences from the lab

- Llama layers instead of OPT: scales are folded into the RMSNorm weights (q/k/v, gate/up), into
  `v_proj` (for `o_proj`) and into `up_proj` (for `down_proj`).
- **AWQ search objective.** The first run (results above) judged every scale group at its own
  linear outputs ("linear" objective). The notebook now defaults to the objective of the original
  AWQ code for Llama ("block"): q/k/v are judged at the attention block's output on whole calibration
  sequences, and gate/up at the MLP's output. To call a Llama attention block on its own, the
  notebook records the arguments the model passes to it (rotary embeddings, mask, positions) and
  checks that replaying them reproduces the model's output. `AWQ_OBJECTIVE = "linear"` gives the
  first run's version.
- The lab also judges q/k/v at the attention block, but it feeds the block the per-sample mean
  |activation| vectors of `out_proj`'s input instead of real token activations, and judges fc1 alone.
  The notebook uses real token activations, as the AWQ code does.
- The first run used 128 Pile samples for text calibration. The notebook now uses the lab's 256.
- Every experiment restores the original weights from a CPU copy instead of reloading the model.

## Running it

1. Kaggle notebook, accelerator **GPU T4 x2**, internet **on**.
2. Upload `awq_llava_pope.ipynb` and run the first cell (install). If it changes preinstalled
   packages, restart the kernel once.
3. Pilot: set `QUICK = True` and run all cells (about 15 minutes).
4. Full run: `QUICK = False`, run all (about 1.5–2 hours). `RUN_ALL = False` reruns only E0, E1,
   E6 and E7 (about 30–40 minutes).
5. Download `/kaggle/working/awq/` (results.csv, predictions.csv, dominance.csv, awq_alpha.json and four plots).
   The outputs of the run above are in [`results/`](results/).

## Testing done before the first run

The notebook was run end to end on a tiny, randomly initialized LLaVA (CLIP + Llama, same module
structure) on a CPU, with fake data. That checked:
- applying the AWQ scales without quantization leaves the outputs unchanged (max difference 1.6e-6)
- scaling by s = 1 gives exactly the RTN weights
- restoring the snapshot gives back the original weights (checksum)
- every cell runs and writes its CSVs and plots

The real model, data and library versions are only tested by the Kaggle run.
