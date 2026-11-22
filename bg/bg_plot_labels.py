'''
Probability of a correct answer vs average thinking budget, read off the BudgetGuidance test labels (no new
generation): uniform budgets vs per-question budgets from the MLP, with the oracle allocation as the upper bound.
The BG pipeline's version of reasoning-scheduling's utils/eval_allocation.py plot.

For each average thinking budget B (64, 128, ..., 4096 by default):
  uniform       every question gets B tokens
  exact + MLP   exact knapsack on the MLP's predicted curves: consecutive batches of --batch-size (64) questions share
                64 x B tokens, each question gets 64..4096 in steps of 64. Same allocator, batching and question order as
                bg_allocate.py --method exact, which makes the allocations of the bg_generate.py eval runs
  oracle        the same knapsack on the true labels: the best any per-question allocation could do on these labels
  greedy + MLP  (only with --greedy) the repo's greedy allocator on the MLP's curves, as in the reference plot
The y value is always measured on the true labels: the mean over questions of the label at the question's budget. A
label is the fraction of the question's samples (bg_generate.py labels) answered correctly with that thinking budget,
i.e. its probability of a correct answer. Labels are measured at the budgets in bg_label_settings.json (64, 128, 256,
512, 768, 1024, 1536, 2048, 3072, 4096; the markers) and linearly interpolated in between.

The allocators are copies of exact_allocation and greedy_allocation in bg_allocate.py (originally
reasoning-scheduling's utils/eval_allocation.py and utils/predict_math500.py); the MLP class is mlp.MLP, as in
bg_train.py.

Run in the pred-sched env (torch, matplotlib); CPU only, about a minute (a few with --greedy).

Example (7B, MATH-500):
    python bg/bg_plot_labels.py --dataset math500 --x-dir data_bg_7b/math500_results \
        --y-dir data_bg_7b/math500_results --mlp-path models/mlp_math500_bg_7b_s4.pt \
        --out results/plots/bg_labels_7b_math500
writes results/plots/bg_labels_7b_math500.png, .pdf and .csv
'''

import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(1, REPO_ROOT)

from mlp import MLP  # noqa: E402  (the predictor class bg_train.py saves)

DATASET_NAMES = {"math500": "MATH-500", "gsm8k": "GSM8K"}

# Light-mode reference palette (same as bg_plot.py): categorical slots in fixed order, uniform slot 1 and the MLP
# allocation slot 2 in both plots; chart surface, ink, gridline and axis colors
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

# key, legend label, color slot, line style
SERIES = [("uniform", "Uniform budget", 0, "-"),
          ("exact_mlp", "Allocated (MLP + exact knapsack)", 1, "-"),
          ("greedy_mlp", "Allocated (MLP + greedy)", 3, "-."),
          ("oracle", "Oracle (exact knapsack on the true labels)", 2, ":")]


def parse_args():
    p = argparse.ArgumentParser(description="Expected accuracy vs average thinking budget from the BG labels")
    p.add_argument("--dataset", required=True, choices=sorted(DATASET_NAMES))
    p.add_argument("--x-dir", required=True, help="Folder with {dataset}_X_{split}_*.csv (bg_features.py)")
    p.add_argument("--y-dir", required=True, help="Folder with {dataset}_Y_{split}_*.csv (bg_generate.py labels)")
    p.add_argument("--mlp-path", required=True, help="bg_train.py checkpoint")
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--batch-size", type=int, default=64, help="Questions sharing one budget pool (as in the allocation)")
    p.add_argument("--budgets", default=None, help="Comma-separated average budgets (multiples of W); default W..S")
    p.add_argument("--greedy", action="store_true", help="Also plot the repo's greedy allocator on the MLP's curves")
    p.add_argument("--x-scale", default="log2", choices=["log2", "linear"],
                   help="log2 spreads out the low budgets, where the curves rise and the eval runs are")
    p.add_argument("--out", required=True, help="Output path without extension; writes .png, .pdf and .csv")
    p.add_argument("--title", default=None, help="Figure title (default: model and dataset)")
    return p.parse_args()


def load_split(x_dir, y_dir, dataset, split):
    x_files = sorted(glob.glob(os.path.join(x_dir, f"{dataset}_X_{split}_*.csv")))
    y_files = sorted(glob.glob(os.path.join(y_dir, f"{dataset}_Y_{split}_*.csv")))
    if not x_files or not y_files:
        raise SystemExit(f"No files: {len(x_files)} X files in {x_dir}, {len(y_files)} Y files in {y_dir}")
    x = pd.concat([pd.read_csv(f, usecols=["question_id", "hidden_state"]) for f in x_files], ignore_index=True)
    y = pd.concat([pd.read_csv(f, usecols=["question_id", "early_stop_correct_proportions", "budgets",
                                           "num_samples"]) for f in y_files], ignore_index=True)
    d = y.merge(x, on="question_id", how="inner")
    print(f"{split}: {len(y)} label rows, {len(x)} feature rows, {len(d)} questions with both")
    if d.budgets.nunique() != 1:
        raise SystemExit(f"{split} labels mix budget grids: {sorted(d.budgets.unique())}")
    # Question order as in bg_allocate.py, so the batches of 64 are the same questions as in the evals
    d["_n"] = d.question_id.str.rsplit("_", n=1).str[1].astype(int)
    d = d.sort_values("_n").reset_index(drop=True)
    X = np.array([json.loads(h) for h in d.hidden_state], dtype=np.float32)
    Y = np.array([json.loads(v) for v in d.early_stop_correct_proportions], dtype=float)
    return d, X, Y, json.loads(d.budgets.iloc[0])


def predict(mlp_path, X):
    ckpt = torch.load(mlp_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if X.shape[1] != cfg["input_dim"]:
        raise SystemExit(f"Features have {X.shape[1]} dims but the MLP expects {cfg['input_dim']}: features and MLP "
                         f"must come from the same LLM")
    hidden_dims = cfg["hidden_dims"]
    mlp = MLP(input_dim=cfg["input_dim"], output_dim=cfg["output_dim"],
              hidden_dim=hidden_dims[0] if isinstance(hidden_dims, (list, tuple)) else int(hidden_dims))
    mlp.load_state_dict(ckpt["model_state_dict"])
    mlp.eval()
    with torch.no_grad():
        return mlp(torch.tensor(X)).numpy().astype(float), cfg


def exact_allocation(curves, token_budget, W=16):
    '''
    Copy of bg_allocate.py's exact_allocation. Optimal allocation: maximize sum_i curves[i, k_i] subject to
    sum_i W*(k_i+1) <= token_budget * n, each question getting 1..K windows (multiple-choice knapsack, exact dynamic
    program over windows).
    '''
    curves = np.asarray(curves, dtype=float)
    n, K = curves.shape
    cap = int(token_budget * n // W)
    NEG = -1e18
    dp = np.full(cap + 1, NEG)
    dp[0] = 0.0
    choice = np.zeros((n, cap + 1), dtype=np.int16)
    for i in range(n):
        new = np.full(cap + 1, NEG)
        for k in range(min(K, cap)):
            cand = np.full(cap + 1, NEG)
            cand[k + 1:] = dp[:cap - k] + curves[i, k]
            better = cand > new
            new[better] = cand[better]
            choice[i, better] = k
        dp = new
    c = int(np.argmax(dp))
    ks = np.zeros(n, dtype=int)
    for i in range(n - 1, -1, -1):
        ks[i] = choice[i, c]
        c -= ks[i] + 1
    return (ks + 1) * W


def greedy_allocation(predictions, token_budget, W=16):
    '''
    Copy of bg_allocate.py's greedy_allocation (reasoning-scheduling's optimize_token_allocation, ported from
    Dynasor/benchmark/TokenDeprivation/run_adaptive.py).
    '''
    pred_array = np.asarray(predictions)
    num_queries, max_positions = pred_array.shape
    max_budget_per_query = max_positions * W

    allocations = np.ones(num_queries, dtype=int) * W
    remaining_budget = token_budget * num_queries - np.sum(allocations)
    while remaining_budget >= W:
        best_gain = -1
        window_increase = 1
        while best_gain < 0:
            gains = []
            for i in range(num_queries):
                current_pos = allocations[i] // W - 1
                if current_pos + window_increase >= max_positions:
                    gains.append(-1)
                else:
                    gains.append(pred_array[i][current_pos + window_increase] - pred_array[i][current_pos])
            best_query = np.argmax(gains)
            best_gain = gains[best_query]
            if gains[best_query] <= 0:
                window_increase += 1
            if all(g == -1 for g in gains):
                break
        if best_gain == -1:
            break
        allocations[best_query] += W
        remaining_budget -= W

    # Spread any leftover budget round-robin
    i = 0
    while remaining_budget >= W:
        if all(a >= max_budget_per_query for a in allocations):
            break
        if allocations[i % num_queries] + W <= max_budget_per_query:
            allocations[i % num_queries] += W
            remaining_budget -= W
        i += 1
    return allocations


def batched(fn, curves, budget, W, batch_size):
    return np.concatenate([np.asarray(fn(curves[i:i + batch_size], budget, W=W))
                           for i in range(0, len(curves), batch_size)])


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: percent_label(ax, v)))


def percent_label(ax, v):
    # Just enough decimals for the tick spacing (as in bg_plot.py)
    locs = sorted(ax.yaxis.get_majorticklocs())
    step = min((b - a for a, b in zip(locs, locs[1:])), default=0.01)
    decimals = max(0, math.ceil(-math.log10(step * 100) - 1e-9))
    return f"{v * 100:.{decimals}f}%"


def place_label(fig, ax, text, x, y_lo, y_hi, lines):
    """Put the gain label next to its connector (x, y_lo..y_hi) where it crosses no plotted line: beside the
    connector, else above or below its ends; the spot with the fewest crossings if none is clear."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = []
    for line in lines:  # the lines, densely sampled in display coordinates
        xy = ax.transData.transform(np.column_stack(line.get_data()))
        t = np.linspace(0, 1, 25)[:, None]
        pts.extend(a + t * (b - a) for a, b in zip(xy[:-1], xy[1:]))
    pts = np.concatenate(pts)
    axes_box = ax.get_window_extent(renderer)
    y_mid = (y_lo + y_hi) / 2
    spots = [(y_mid, (6, 0), "left", "center"), (y_mid, (-6, 0), "right", "center"),
             (y_hi, (0, 6), "center", "bottom"), (y_hi, (-4, 6), "right", "bottom"), (y_hi, (4, 6), "left", "bottom"),
             (y_lo, (0, -6), "center", "top"), (y_lo, (4, -6), "left", "top"), (y_lo, (-4, -6), "right", "top")]
    best = None
    for y, offset, ha, va in spots:
        ann = ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", ha=ha, va=va, fontsize=9,
                          color=INK_2, zorder=5)
        bb = ann.get_window_extent(renderer).padded(3)
        hits = int(((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)).sum())
        if bb.x0 < axes_box.x0 or bb.x1 > axes_box.x1 or bb.y0 < axes_box.y0 or bb.y1 > axes_box.y1:
            hits += 10 ** 6
        if best is None or hits < best[0]:
            if best is not None:
                best[1].remove()
            best = (hits, ann)
        else:
            ann.remove()
        if hits == 0:
            break


def main():
    args = parse_args()
    d, X, Y, measured = load_split(args.x_dir, args.y_dir, args.dataset, args.split)
    P, cfg = predict(args.mlp_path, X)
    n, K = Y.shape
    if P.shape[1] != K:
        raise SystemExit(f"MLP predicts {P.shape[1]} points but the labels have {K}")
    W = int(cfg.get("W") or measured[-1] // K)
    if W * K != measured[-1]:
        raise SystemExit(f"Label grid {W} x {K} does not end at the largest measured budget {measured[-1]}")
    budgets = [int(b) for b in args.budgets.split(",")] if args.budgets else [W * (k + 1) for k in range(K)]
    bad = [b for b in budgets if b % W or not W <= b <= W * K]
    if bad:
        raise SystemExit(f"Budgets must be multiples of {W} between {W} and {W * K}: {bad}")

    settings_path = os.path.join(args.y_dir, "bg_label_settings.json")
    settings = json.load(open(settings_path)) if os.path.exists(settings_path) else {}
    samples = sorted(d.num_samples.unique())
    model = settings.get("model", "BG model").split("/")[-1]
    print(f"{n} questions, {model}, curves of {K} points (W={W}, up to {W * K}), batches of {args.batch_size}, "
          f"{len(budgets)} budgets")

    methods = {"exact_mlp": (exact_allocation, P), "oracle": (exact_allocation, Y)}
    if args.greedy:
        methods["greedy_mlp"] = (greedy_allocation, P)
    idx = np.arange(n)
    rows = []
    for B in budgets:
        row = {"budget": B, "measured": B in measured, "uniform": Y[:, B // W - 1].mean()}
        for name, (fn, curves) in methods.items():
            alloc = batched(fn, curves, B, W, args.batch_size)
            row[name] = Y[idx, alloc // W - 1].mean()
        rows.append(row)
        print(f"  B {B:5d}: uniform {row['uniform']:.3f} | exact+MLP {row['exact_mlp']:.3f}"
              + (f" | greedy+MLP {row['greedy_mlp']:.3f}" if args.greedy else "")
              + f" | oracle {row['oracle']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    for name in methods:
        res[f"gain_{name}_pts"] = 100 * (res[name] - res.uniform)
    gap = res.oracle - res.uniform
    res["exact_mlp_gap_closed_pct"] = (100 * (res.exact_mlp - res.uniform) / gap).where(gap > 1e-6)

    best = res.loc[res.gain_exact_mlp_pts.idxmax()]
    print(f"Largest gain of exact+MLP over uniform: {best.gain_exact_mlp_pts:+.1f} pts at B = {int(best.budget)} "
          f"({100 * best.uniform:.1f}% -> {100 * best.exact_mlp:.1f}%)")

    title = args.title or f"{model} on {DATASET_NAMES[args.dataset]}: probability of a correct answer vs budget"
    k = f"{samples[0]}" if len(samples) == 1 else f"{samples[0]}-{samples[-1]}"
    cap = f"; answer cap = B + {settings['answer_tokens']:,} tokens" if "answer_tokens" in settings else ""
    sampling = (f" (T = {settings['temperature']}, top-p = {settings['top_p']})"
                if "temperature" in settings and "top_p" in settings else "")
    subtitle = [f"{n:,} {args.split} questions; a question's label at budget B = fraction of its {k} samples correct"
                f"{sampling}",
                f"Markers: measured budgets, linear in between{cap}; {args.batch_size} questions share "
                f"{args.batch_size} × B tokens"]

    fig, ax = plt.subplots(figsize=(9, 5.6))
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)
    handles = []
    mark = res.measured.values
    for key, label, slot, ls in SERIES:
        if key not in res:
            continue
        color = SERIES_COLORS[slot]
        (line,) = ax.plot(res.budget, res[key], color=color, linewidth=1.8, linestyle=ls, zorder=3, label=label,
                          marker="o", markersize=6, markevery=list(np.flatnonzero(mark)), markeredgecolor=SURFACE,
                          markeredgewidth=1.3)
        handles.append(line)

    # One direct label: the largest gain of the MLP allocation over uniform (placed once the layout is final)
    bx, bu, be = best.budget, best.uniform, best.exact_mlp
    ax.plot([bx, bx], [bu, be], color=INK_2, linewidth=1.0, zorder=4)

    if args.x_scale == "log2":
        ax.set_xscale("log", base=2)
        ticks = [b for b in measured if b & (b - 1) == 0]  # powers of two
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{int(round(v)):,}"))
    ax.set_xlabel("Average thinking budget per question, B (tokens)", color=INK_2, fontsize=10)
    ax.set_ylabel("Probability of a correct answer", color=INK_2, fontsize=10)
    ax.margins(x=0.03, y=0.06)

    fig.text(0.075, 0.965, title, fontsize=13, color=INK, ha="left", va="top")
    for i, line in enumerate(subtitle):
        fig.text(0.075, 0.915 - 0.034 * i, line, fontsize=9, color=INK_2, ha="left", va="top")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.068, 0.855), ncol=2, frameon=False,
               fontsize=9.5, labelcolor=INK, handlelength=2.6, columnspacing=1.6)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.75, bottom=0.1)
    place_label(fig, ax, f"+{best.gain_exact_mlp_pts:.1f} pts at B = {int(bx):,}", bx, bu, be, handles)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, facecolor=SURFACE)
    cols = ["budget", "measured", "uniform", "exact_mlp"] + (["greedy_mlp"] if args.greedy else []) + ["oracle"] \
        + [f"gain_{m}_pts" for m in methods] + ["exact_mlp_gap_closed_pct"]
    res[cols].round(4).to_csv(f"{args.out}.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"Saved {args.out}.png, {args.out}.pdf, {args.out}.csv")


if __name__ == "__main__":
    main()
