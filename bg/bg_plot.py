'''
Accuracy vs tokens for bg_generate.py eval runs: uniform thinking budgets vs per-question (allocated) budgets.

For one dataset in --eval-dir, reads every complete {name}.json and draws one figure with two panels that share the
accuracy axis:
  left   accuracy vs mean thinking tokens per sample (what the budget controls)
  right  accuracy vs mean output tokens per sample (thinking + answer, the full generation cost)
One line per method (uniform, and each allocation method: tokens_exact_B*, tokens_greedy_B*, ...), points in budget
order, with +-1 standard error bars. The plotted numbers are also written as a CSV next to the figure.

Allocated runs are matched to budgets through their column name (tokens_exact_B512 -> 512), as in bg_report.py.
Unfinished runs are skipped (and listed). Runs made with different generation settings are never mixed: if the
folder holds more than one settings group for the dataset, choose one with --model.

Run in the pred-sched env (matplotlib); no GPU needed.

Example:
    python bg/bg_plot.py --eval-dir results/bg_eval --dataset math500 --out results/plots/bg_7b_math500
writes results/plots/bg_7b_math500.png, .pdf and .csv
'''

import argparse
import csv
import glob
import json
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

GROUP_KEYS = ("dataset", "split", "model", "prompt_suffix", "temperature", "top_p", "answer_tokens", "num_samples",
              "limit")
DATASET_NAMES = {"math500": "MATH-500", "gsm8k": "GSM8K"}

# Light-mode reference palette: categorical slots in fixed order (uniform always slot 1, allocation methods after it;
# the first three slots are validated for all pairs), plus chart surface, ink, gridline and axis colors
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def parse_args():
    p = argparse.ArgumentParser(description="Accuracy vs tokens: uniform vs allocated thinking budgets")
    p.add_argument("--eval-dir", required=True, help="--out-dir of bg_generate.py eval")
    p.add_argument("--dataset", required=True, choices=sorted(DATASET_NAMES))
    p.add_argument("--model", default=None, help="Only runs of this model (needed if the folder mixes models)")
    p.add_argument("--out", required=True, help="Output path without extension; writes .png, .pdf and .csv")
    p.add_argument("--title", default=None, help="Figure title (default: model and dataset)")
    p.add_argument("--exclude", default=None,
                   help="Skip runs whose name matches this regex, e.g. '_zscore' for the feature-ablation runs, "
                        "which use the same allocation column (tokens_exact_B*) as the original allocation")
    return p.parse_args()


def series_label(method):
    if method == "uniform":
        return "BudgetGuidance"
    kind = method[len("tokens_"):] if method.startswith("tokens_") else method
    return {"exact": "Predictive Scheduling + BudgetGuidance", "greedy": "Allocated (MLP + greedy)"}.get(
        kind, f"Allocated ({kind})")


def load_runs(eval_dir, dataset, model, exclude=None):
    runs, skipped = [], []
    for path in sorted(glob.glob(os.path.join(eval_dir, "*.json"))):
        if exclude and re.search(exclude, os.path.basename(path)[:-len(".json")]):
            continue
        with open(path) as f:
            d = json.load(f)
        if "settings" not in d or "summary" not in d:
            continue
        s, name = d["settings"], os.path.basename(path)[:-len(".json")]
        if s.get("dataset") != dataset or (model and s.get("model") != model):
            continue
        if not d.get("complete"):
            skipped.append(f"{name} (unfinished: {d['summary'].get('questions')} questions)")
            continue
        if s.get("allocation_csv"):
            m = re.fullmatch(r"(.+)_B(\d+)", s.get("column") or "")
            if not m:
                skipped.append(f"{name} (column {s.get('column')!r} names no budget)")
                continue
            method, target = m.group(1), int(m.group(2))
        else:
            method, target = "uniform", int(s["budget"])
        runs.append({"name": name, "method": method, "target": target, "settings": s, "summary": d["summary"],
                     "group": tuple(json.dumps(s.get(k)) for k in GROUP_KEYS)})
    return runs, skipped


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


def separate_labels(fig, labels):
    """A label that overlaps (or touches) an earlier one in the same panel is nudged sideways, away from that label,
    then, if still not clear, further from its point (up above a point, down below it)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed = {}

    def clash(ann, boxes):
        # padded: labels that only touch read as one ("B=128B=256")
        bb = ann.get_window_extent(renderer).padded(3)
        return next((b for b in boxes if bb.overlaps(b)), None)

    for ann, ax, direction in labels:
        boxes = placed.setdefault(ax, [])
        other = clash(ann, boxes)
        if other is not None:
            side = 1 if ann.get_window_extent(renderer).x0 + ann.get_window_extent(renderer).x1 >= other.x0 + other.x1 \
                else -1
            for _ in range(8):  # up to 24 points sideways
                x, y = ann.xyann
                ann.xyann = (x + side * 3, y)
                if clash(ann, boxes) is None:
                    break
            for _ in range(4):  # then away from the point
                if clash(ann, boxes) is None:
                    break
                x, y = ann.xyann
                ann.xyann = (x, y + direction * 6)
        boxes.append(ann.get_window_extent(renderer))


def percent_label(ax, v):
    # Just enough decimals for the tick spacing: whole percents repeat on a narrow accuracy range (0.5% steps)
    locs = sorted(ax.yaxis.get_majorticklocs())
    step = min((b - a for a, b in zip(locs, locs[1:])), default=0.01)
    decimals = max(0, math.ceil(-math.log10(step * 100) - 1e-9))
    return f"{v * 100:.{decimals}f}%"


def main():
    args = parse_args()
    runs, skipped = load_runs(args.eval_dir, args.dataset, args.model, args.exclude)
    for s in skipped:
        print(f"skipped {s}")
    if not runs:
        raise SystemExit(f"No finished {args.dataset} eval runs in {args.eval_dir}"
                         + (f" for {args.model}" if args.model else ""))
    groups = {r["group"] for r in runs}
    if len(groups) > 1:
        models = sorted({r["settings"]["model"] for r in runs})
        raise SystemExit(f"{args.eval_dir} holds {args.dataset} runs with {len(groups)} different generation settings "
                         f"(models: {models}); pick one with --model")

    by_method = {}
    for r in runs:
        by_method.setdefault(r["method"], {})
        if r["target"] in by_method[r["method"]]:
            other = by_method[r["method"]][r["target"]]["name"]
            raise SystemExit(f"Two {r['method']} runs at budget {r['target']}: {other} and {r['name']} "
                             f"(leave one series out with --exclude)")
        by_method[r["method"]][r["target"]] = r
    methods = (["uniform"] if "uniform" in by_method else []) + sorted(m for m in by_method if m != "uniform")
    if len(methods) > len(SERIES_COLORS):
        raise SystemExit(f"{len(methods)} methods; at most {len(SERIES_COLORS)} fit one chart: {methods}")
    for m in methods:
        print(f"{series_label(m)}: budgets {sorted(by_method[m])}")
    if len(methods) == 1:
        print("Only one method has finished runs; the figure shows it alone")

    s0 = runs[0]["settings"]
    questions = sorted({r["summary"]["questions"] for r in runs})
    budgets = sorted({r["target"] for r in runs})
    title = args.title or f"{s0['model'].split('/')[-1]} on {DATASET_NAMES[args.dataset]}: accuracy vs tokens"
    q = f"{questions[0]:,}" if len(questions) == 1 else f"{questions[0]:,}-{questions[-1]:,}"
    subtitle = [f"{q} {s0['split']} questions × {s0['num_samples']} samples per run, T = {s0['temperature']}, "
                f"top-p = {s0['top_p']}, answer cap = thinking budget + {s0['answer_tokens']:,} tokens",
                f"Points labelled with the average thinking budget B ({', '.join(map(str, budgets))}); "
                f"bars are ±1 standard error"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    panels = [("mean_thinking_tokens", "Mean thinking tokens per sample"),
              ("mean_output_tokens", "Mean output tokens per sample (thinking + answer)")]
    handles, labels = [], []
    for ax, (key, xlabel) in zip(axes, panels):
        style_axes(ax)
        ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
        for i, m in enumerate(methods):
            pts = [by_method[m][b] for b in sorted(by_method[m])]
            xs = [p["summary"][key] for p in pts]
            ys = [p["summary"]["accuracy"] for p in pts]
            se = [p["summary"].get("accuracy_se") or 0.0 for p in pts]
            color = SERIES_COLORS[i]
            ax.errorbar(xs, ys, yerr=se, fmt="none", ecolor=color, alpha=0.45, elinewidth=1.2, capsize=0, zorder=2)
            (line,) = ax.plot(xs, ys, color=color, linewidth=1.5, marker="o", markersize=7,
                              markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3, label=series_label(m))
            if ax is axes[0]:
                handles.append(line)
            # Budget label on every point, centered on the point past its error bar: above for allocation methods,
            # below for uniform, so a label cannot be read as belonging to a neighbouring point
            above = m != "uniform"
            for j in range(len(pts)):
                edge = ys[j] + se[j] if above else ys[j] - se[j]
                ann = ax.annotate(f"B={pts[j]['target']}", (xs[j], edge), xytext=(0, 4 if above else -4),
                                  textcoords="offset points", ha="center", va="bottom" if above else "top",
                                  fontsize=8.5, color=MUTED)
                labels.append((ann, ax, 1 if above else -1))
    axes[0].set_ylabel("Accuracy", color=INK_2, fontsize=10)
    for ax in axes:
        ax.margins(x=0.08, y=0.16)

    fig.text(0.065, 0.96, title, fontsize=13, color=INK, ha="left", va="top")
    for k, line in enumerate(subtitle):
        fig.text(0.065, 0.905 - 0.038 * k, line, fontsize=9, color=INK_2, ha="left", va="top")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.058, 0.835), ncol=len(handles), frameon=False,
               fontsize=9.5, labelcolor=INK, handlelength=2.2)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.73, bottom=0.12, wspace=0.06)
    separate_labels(fig, labels)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, facecolor=SURFACE)
    with open(f"{args.out}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "label", "budget", "mean_budget", "accuracy", "accuracy_se", "mean_thinking_tokens",
                    "mean_output_tokens", "capped_rate", "questions", "run"])
        for m in methods:
            for b in sorted(by_method[m]):
                r, s = by_method[m][b], by_method[m][b]["summary"]
                w.writerow([m, series_label(m), b, s["mean_budget"], s["accuracy"], s.get("accuracy_se"),
                            s["mean_thinking_tokens"], s["mean_output_tokens"], s.get("capped_rate"),
                            s["questions"], r["name"]])
    print(f"Saved {args.out}.png, {args.out}.pdf, {args.out}.csv")


if __name__ == "__main__":
    main()
