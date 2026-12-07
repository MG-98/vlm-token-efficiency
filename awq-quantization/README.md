# AWQ for a vision-language model: 3-bit LLaVA-1.5-7B on POPE

**Question.** The AWQ experiments from MIT 6.5940 Lab 4 were run on a text-only model (OPT-1.3B).
Do the same findings hold for the language model inside a VLM, and does it matter whether AWQ is
calibrated on image tokens or on text?

**Status:** notebook ready, not run yet. Results will be added here after the Kaggle run.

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
- The AWQ search measures the error at the outputs of the scaled linear layers. For q/k/v the lab
  measures it at the attention block's output.
- Every experiment restores the original weights from a CPU copy instead of reloading the model.

## Running it

1. Kaggle notebook, accelerator **GPU T4 x2**, internet **on**.
2. Upload `awq_llava_pope.ipynb` and run the first cell (install). If it changes preinstalled
   packages, restart the kernel once.
3. Pilot: set `QUICK = True` and run all cells (about 15 minutes).
4. Full run: `QUICK = False`, run all (about 1.5–2 hours).
5. Download `/kaggle/working/awq/` (results.csv, predictions.csv, dominance.csv, awq_alpha.json and four plots).

## Testing done before the first run

The notebook was run end to end on a tiny, randomly initialized LLaVA (CLIP + Llama, same module
structure) on a CPU, with fake data. That checked:
- applying the AWQ scales without quantization leaves the outputs unchanged (max difference 1.6e-6)
- scaling by s = 1 gives exactly the RTN weights
- restoring the snapshot gives back the original weights (checksum)
- every cell runs and writes its CSVs and plots

The real model, data and library versions are only tested by the Kaggle run.
