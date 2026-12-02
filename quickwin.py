"""Quick win: visual-token reduction (average pooling) for LLaVA-1.5-7B on POPE.

Usable as a script (`python quickwin.py --n-per-subset 5`) or pasted into one notebook cell
(argparse ignores unknown Jupyter args via parse_known_args).

Idea: LLaVA gives the LLM 576 image tokens (a 24x24 grid). We compute those tokens ourselves,
average-pool the grid (k=2 -> 144, k=4 -> 36), and build the LLM input embeddings by hand so the
sequence is genuinely shorter. Answers are scored by comparing next-token logits for Yes vs No.
"""
import argparse
import csv
import datetime as dt
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
DATASET_ID = "lmms-lab/POPE"
DATASET_CONFIG = "Full"  # splits: adversarial / popular / random (3000 questions each)
SUBSETS = ["random", "popular", "adversarial"]
SUFFIX = " Answer with Yes or No."
GRID = 24  # 336px / 14px patch = 24x24 = 576 patches

# name -> pooling kernel k (None = no image)
SETTINGS = {"full": 1, "pool2": 2, "pool4": 4, "noimage": None}

CSV_COLS = ["setting", "k", "visual_tokens", "subset", "n", "accuracy", "ci_low", "ci_high",
            "yes_share", "latency_ms", "peak_mem_mb", "device", "date"]


# --------------------------------------------------------------------------- model helpers
def load_model():
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto", attn_implementation="sdpa")
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    return model, processor


def _sub(model, name):
    """Find a sub-module across transformers versions (top-level attr, or under .model)."""
    for owner in (model, getattr(model, "model", None)):
        if owner is not None and hasattr(owner, name):
            return getattr(owner, name)
    raise AttributeError(name)


@torch.no_grad()
def image_tokens(model, pixel_values):
    """pixel_values (1,3,336,336) -> projected image tokens (1, 576, hidden).

    Mirrors what LLaVA does internally: take the CLIP hidden state of layer
    `vision_feature_layer` (-2), drop the CLS token (strategy "default"), apply the MLP projector.
    """
    cfg = model.config
    vt = _sub(model, "vision_tower")
    out = vt(pixel_values, output_hidden_states=True)
    feats = out.hidden_states[cfg.vision_feature_layer]
    if cfg.vision_feature_select_strategy == "default":
        feats = feats[:, 1:]
    return _sub(model, "multi_modal_projector")(feats)


def pool_tokens(tokens, k):
    """(1,576,H) -> (1, (24/k)^2, H) via k x k average pooling on the 24x24 grid."""
    if k == 1:
        return tokens
    b, n, h = tokens.shape
    assert n == GRID * GRID, n
    grid = tokens.float().transpose(1, 2).reshape(b, h, GRID, GRID)  # (B,H,24,24)
    grid = F.avg_pool2d(grid, kernel_size=k, stride=k)                # (B,H,24/k,24/k)
    return grid.flatten(2).transpose(1, 2).to(tokens.dtype)           # (B,N,H)


def yes_no_ids(tokenizer):
    """Collect every single-token spelling of Yes/No. Llama's sentencepiece puts a leading
    space into the piece ("▁Yes"), which is what follows "ASSISTANT:"; we also keep the bare
    and lowercase variants and combine them with logsumexp."""
    unk = tokenizer.unk_token_id

    def ids(words):
        out = {}
        for w in words:
            i = tokenizer.convert_tokens_to_ids(w)
            if i is not None and i != unk:
                out[w] = i
        return out
    yes = ids(["▁Yes", "Yes", "▁yes", "yes"])
    no = ids(["▁No", "No", "▁no", "no"])
    assert "▁Yes" in yes and "▁No" in no, (yes, no)
    print(f"Yes ids: {yes}\nNo  ids: {no}")
    return list(yes.values()), list(no.values())


def yes_minus_no(logits, yes_ids, no_ids):
    """logits (1,V) -> log P(Yes-ish) - log P(No-ish). >0 means the model answers Yes."""
    lp = torch.log_softmax(logits.float(), dim=-1)
    return (torch.logsumexp(lp[:, yes_ids], -1) - torch.logsumexp(lp[:, no_ids], -1)).item()


# --------------------------------------------------------------------------- data
def build_prompt(processor, question, with_image):
    content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": question + SUFFIX}]
    return processor.apply_chat_template([{"role": "user", "content": content}],
                                         add_generation_prompt=True, tokenize=False)


def load_pope(n_per_subset, seed=0):
    from datasets import load_dataset
    rows = []
    for i, sub in enumerate(SUBSETS):
        ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=sub)
        # Per-subset seed (seed + i): the three splits share the same row order, so one shared seed
        # would pick the same images and the same "yes" questions in every subset.
        idx = sorted(random.Random(seed + i).sample(range(len(ds)), n_per_subset))
        for r in ds.select(idx):
            ans = r["answer"].strip().lower()
            assert ans in ("yes", "no"), ans
            rows.append({"subset": sub, "question": r["question"], "gold_yes": ans == "yes",
                         "image_source": r["image_source"], "image": r["image"].convert("RGB")})
    return rows


def prepare(rows, processor):
    """Run the (CPU) processor once per question and cache everything the settings need.

    Locating the image placeholders: the processor expands the single "<image>" in the prompt into
    576 copies of the special id `<image>`. They form one contiguous block, so
    start = first index where input_ids == image id, end = start + 576. Everything before
    `start` is the text prefix ("USER: "), everything from `end` is the suffix
    ("\\n<question> Answer with Yes or No. ASSISTANT:").
    """
    img_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    for r in rows:
        p = build_prompt(processor, r["question"], True)
        inp = processor(images=r["image"], text=p, return_tensors="pt")
        ids = inp["input_ids"][0]
        pos = (ids == img_id).nonzero().flatten()
        assert len(pos) == GRID * GRID, (
            f"expected 576 placeholders, got {len(pos)}: this transformers version does not expand "
            "<image> in the processor; use the pinned version")
        start = pos[0].item()
        assert (pos == torch.arange(start, start + len(pos))).all(), "placeholders not contiguous"
        r["inputs"] = inp
        r["pre_ids"] = ids[:start]
        r["post_ids"] = ids[start + len(pos):]
        r["noimg_ids"] = processor(text=build_prompt(processor, r["question"], False),
                                   return_tensors="pt")["input_ids"][0]
    return rows


# --------------------------------------------------------------------------- forward paths
@torch.no_grad()
def forward_spliced(model, r, k, dev):
    """Build inputs_embeds = [prefix text | pooled image tokens | suffix text] and run the LLM.
    k=None -> no image: just the text-only prompt."""
    emb = model.get_input_embeddings()
    if k is None:
        e = emb(r["noimg_ids"].to(dev)[None])
    else:
        pix = r["inputs"]["pixel_values"].to(dev, torch.float16)
        vis = pool_tokens(image_tokens(model, pix), k).to(dev)
        e = torch.cat([emb(r["pre_ids"].to(dev)[None]), vis, emb(r["post_ids"].to(dev)[None])], dim=1)
    mask = torch.ones(e.shape[:2], dtype=torch.long, device=dev)  # no padding: all ones
    return model(inputs_embeds=e, attention_mask=mask, use_cache=False).logits[:, -1], e.shape[1]


@torch.no_grad()
def forward_standard(model, r, dev):
    inp = {k_: v.to(dev) for k_, v in r["inputs"].items()}
    inp["pixel_values"] = inp["pixel_values"].to(torch.float16)
    return model(**inp, use_cache=False).logits[:, -1]


def correctness_check(model, rows, yes_ids, no_ids, dev, n=10):
    print(f"\n[check] k=1 spliced path vs standard model(**inputs) on first {n} questions")
    max_diff = 0.0
    for i, r in enumerate(rows[:n]):
        a, _ = forward_spliced(model, r, 1, dev)
        b = forward_standard(model, r, dev)
        max_diff = max(max_diff, (a.float() - b.float()).abs().max().item())
        pa, pb = yes_minus_no(a, yes_ids, no_ids) > 0, yes_minus_no(b, yes_ids, no_ids) > 0
        assert pa == pb, f"MISMATCH on question {i}: spliced={pa} standard={pb}. Stop, do not report numbers."
    print(f"[check] PASSED: identical predictions, max |logit diff| = {max_diff:.4g}")


def show_top5(model, processor, rows, dev, n=3):
    print("\n[debug] prompt example:\n" + build_prompt(processor, rows[0]["question"], True))
    for r in rows[:n]:
        lg, _ = forward_spliced(model, r, 1, dev)
        top = torch.topk(torch.log_softmax(lg.float(), -1)[0], 5)
        print(f"  gold={'yes' if r['gold_yes'] else 'no'}  top5:",
              [(processor.tokenizer.convert_ids_to_tokens(i.item()), round(v.item(), 2))
               for v, i in zip(top.values, top.indices)])


# --------------------------------------------------------------------------- metrics
def bootstrap_ci(correct, n_boot=2000, seed=0):
    correct = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(correct, size=(n_boot, len(correct)), replace=True).mean(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def write_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        if new:
            w.writeheader()
        w.writerow(row)


def _sync():
    for d in range(torch.cuda.device_count()):
        torch.cuda.synchronize(d)


def run_setting(model, rows, name, k, yes_ids, no_ids, dev, csv_path, gpu_name, log):
    """`log` collects one record per question (for paired tests / error analysis)."""
    ntok = 0 if k is None else (GRID // k) ** 2
    for r in rows[:2]:  # warm-up: keep CUDA init/kernel selection out of the latency numbers
        forward_spliced(model, r, k, dev)
    stats = []  # (correct, yes, latency_ms, peak_mb) per subset
    for sub in SUBSETS:
        sub_rows = [r for r in rows if r["subset"] == sub]
        for d in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(d)
        correct, yes, lat = [], [], []
        for r in sub_rows:
            _sync()
            t0 = time.perf_counter()
            lg, _ = forward_spliced(model, r, k, dev)
            _sync()
            ms = (time.perf_counter() - t0) * 1000
            lat.append(ms)
            score = yes_minus_no(lg, yes_ids, no_ids)
            pred = score > 0
            yes.append(pred)
            correct.append(pred == r["gold_yes"])
            log.append(dict(setting=name, subset=sub, i=len(correct) - 1, image_source=r["image_source"],
                            question=r["question"], gold_yes=r["gold_yes"], score=round(score, 3),
                            pred_yes=pred, latency_ms=round(ms, 1)))
        peak = sum(torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())) / 2**20
        stats.append((correct, yes, lat, peak))
        emit(csv_path, name, k, ntok, sub, correct, yes, lat, peak, gpu_name)
    emit(csv_path, name, k, ntok, "overall",
         sum((s[0] for s in stats), []), sum((s[1] for s in stats), []),
         sum((s[2] for s in stats), []), max(s[3] for s in stats), gpu_name)


def emit(csv_path, name, k, ntok, sub, correct, yes, lat, peak, gpu_name):
    lo, hi = bootstrap_ci(correct)
    row = dict(setting=name, k=0 if k is None else k, visual_tokens=ntok, subset=sub, n=len(correct),
               accuracy=round(float(np.mean(correct)), 4), ci_low=round(float(lo), 4),
               ci_high=round(float(hi), 4), yes_share=round(float(np.mean(yes)), 4),
               latency_ms=round(float(np.mean(lat)), 1), peak_mem_mb=round(peak),
               device=gpu_name, date=dt.datetime.now().isoformat(timespec="seconds"))
    write_row(csv_path, row)
    print(f"{name:8s} {sub:12s} acc={row['accuracy']:.3f} [{lo:.3f},{hi:.3f}] "
          f"yes={row['yes_share']:.2f} lat={row['latency_ms']:.0f}ms mem={peak:.0f}MB")


# --------------------------------------------------------------------------- plot
def make_plot(csv_path, out_png):
    """Left: accuracy vs visual tokens (one line per subset, CI bars, dashed = no image).
    Right: overall latency vs visual tokens."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.read_csv(csv_path)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, sub in enumerate(SUBSETS + ["overall"]):
        c = f"C{i}"
        d = df[(df.subset == sub) & (df.k > 0)].sort_values("visual_tokens")
        if d.empty:
            continue
        ax.errorbar(d.visual_tokens, d.accuracy, yerr=[d.accuracy - d.ci_low, d.ci_high - d.accuracy],
                    marker="o", capsize=3, color=c, label=sub, lw=2.5 if sub == "overall" else 1.2)
        ni = df[(df.subset == sub) & (df.k == 0)]
        if len(ni):
            ax.axhline(ni.accuracy.iloc[-1], ls="--", color=c, alpha=.6)
    ax.axhline(0.5, ls=":", color="gray")
    ax.set_xscale("log", base=2)
    ax.set_xticks([36, 144, 576])
    ax.set_xticklabels(["36", "144", "576"])
    ax.set_xlabel("visual tokens")
    ax.set_ylabel("POPE accuracy")
    ax.set_ylim(0.2, 1.0)
    ax.set_title("Accuracy (dashed = no image; bars = 95% bootstrap CI)")
    ax.legend()
    ax.grid(alpha=.3)

    o = df[df.subset == "overall"].sort_values("visual_tokens")
    img = o[o.k > 0]
    ax2.plot(img.visual_tokens, img.latency_ms, "o-", color="C3")
    if (o.k == 0).any():
        ax2.axhline(o[o.k == 0].latency_ms.iloc[0], ls="--", color="C3", alpha=.6, label="no image")
        ax2.legend()
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([36, 144, 576])
    ax2.set_xticklabels(["36", "144", "576"])
    ax2.set_xlabel("visual tokens")
    ax2.set_ylabel("ms per question (prefill only)")
    ax2.set_title("Latency, batch size 1")
    ax2.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print("saved", out_png)


def paired_analysis(pred_csv, n_boot=5000, seed=0):
    """Paired comparison against the full-token model (same questions in every setting),
    plus error types (false No = missed object, false Yes = invented object)."""
    import pandas as pd
    pr = pd.read_csv(pred_csv)
    pr["correct"] = (pr.pred_yes == pr.gold_yes).astype(float)
    wide = pr.pivot_table(index=["subset", "i"], columns="setting", values="correct", aggfunc="mean")
    rng = np.random.default_rng(seed)
    if "full" not in wide.columns:
        print("paired analysis needs the 'full' setting; skipped")
        return
    for other in [s for s in SETTINGS if s != "full" and s in wide.columns]:
        d = (wide[other] - wide["full"]).values
        boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1)
        a = int(((wide.full == 1) & (wide[other] == 0)).sum())
        b = int(((wide.full == 0) & (wide[other] == 1)).sum())
        print(f"{other:8s} - full: {d.mean():+.3f}  95% CI [{np.percentile(boots, 2.5):+.3f}, "
              f"{np.percentile(boots, 97.5):+.3f}]  | only full right: {a}, only {other} right: {b}")
    pr["err"] = np.where(pr.correct == 1, "ok", np.where(pr.gold_yes, "false_No", "false_Yes"))
    print(pr.pivot_table(index="setting", columns="err", values="i", aggfunc="count", fill_value=0))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-subset", type=int, default=100)
    ap.add_argument("--settings", default="all", help=f"comma list from {list(SETTINGS)} or 'all'")
    ap.add_argument("--out", default="/kaggle/working")
    args, _ = ap.parse_known_args()  # tolerate notebook argv
    names = list(SETTINGS) if args.settings == "all" else args.settings.split(",")
    assert all(n in SETTINGS for n in names), names
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "results.csv")

    model, processor = load_model()
    dev = model.get_input_embeddings().weight.device
    gpu_name = torch.cuda.get_device_name(0) + f" x{torch.cuda.device_count()}"
    yes_ids, no_ids = yes_no_ids(processor.tokenizer)

    # Baseline memory should be about 13.2 GiB (fp16 weights). Much more = a leaked second model copy,
    # which silently doubles every peak_mem number (this happened once, see LEARNING.md C8).
    base = sum(torch.cuda.memory_allocated(d) for d in range(torch.cuda.device_count())) / 2**30
    print(f"GPU memory allocated before the run: {base:.1f} GiB")

    rows = prepare(load_pope(args.n_per_subset), processor)
    print(f"{len(rows)} questions; gold-yes share = {np.mean([r['gold_yes'] for r in rows]):.2f}")

    correctness_check(model, rows, yes_ids, no_ids, dev)  # raises on mismatch -> nothing reported
    show_top5(model, processor, rows, dev)

    if os.path.exists(csv_path):  # rows are appended, so start from a clean file
        os.remove(csv_path)
    log = []
    for name in names:
        run_setting(model, rows, name, SETTINGS[name], yes_ids, no_ids, dev, csv_path, gpu_name, log)
    import pandas as pd
    pred_csv = os.path.join(args.out, "predictions.csv")
    pd.DataFrame(log).to_csv(pred_csv, index=False)
    make_plot(csv_path, os.path.join(args.out, "plot.png"))
    paired_analysis(pred_csv)


if __name__ == "__main__":
    main()
