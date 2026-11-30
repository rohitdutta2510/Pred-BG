'''
Feature-ablation plot for bg_generate.py eval runs: one figure in the style of bg_plot.py (accuracy vs mean thinking
tokens, and vs mean output tokens) with a line for uniform budgets, the original allocation (A) and each ablation
variant's allocation (B, C, E), so the variants can be read against both.

Series are found by run name in --eval-dir ({name}.json, complete runs only):
  uniform    {dataset}_{split}_uniform_B{B}    (bg_generate.py's default name for --budget runs)
  A          {prefix}_exact_B{B}
  variant v  {prefix}_{v}_exact_B{B}           e.g. math500_test_bg_7b_s4_zscore_exact_B512
By default every line is drawn at the budgets all variants were run at, so the lines share the same points;
--all-budgets draws uniform and A at every budget they have.

Legend names: "BudgetGuidance" (uniform), "Predictive Scheduling + BudgetGuidance" (A, raw hidden state), and for a
variant its MLP inputs, e.g. "Predictive Scheduling (Normalized HS) + BudgetGuidance" (B, z-scored hidden state) and
"Predictive Scheduling (Normalized HS) + Metadata + BudgetGuidance" (C); E (raw_meta: raw hidden state and metadata as
absolute values) is "Predictive Scheduling + Metadata + BudgetGuidance". With --mlp-prefix the inputs, metadata groups
and learning rates come from each checkpoint ({mlp_prefix}.pt for A, {mlp_prefix}_{v}.pt for v); without it the
inputs are read from the variant name. The subtitle gives the run settings; --legend-notes adds what HS means, the
learning rates and the metadata groups. The CSVs keep the ids A, B, C, E.

Also writes {name}_paired.csv: at each budget the variants were run at, the accuracy difference of each allocation
minus uniform, of each variant minus A, and of each variant minus every variant listed before it (e.g. E - C), paired
on question_id, with its standard error over questions (as in bg_report.py). The same table is printed.

At most three variants (five lines), in five hues chosen to stay apart where lines cross (blue, violet, green, yellow,
magenta: every pair, not only neighbours, passes the colour-vision checks); every line also has its own marker shape.

Run in the pred-sched env (matplotlib; torch for --mlp-prefix); no GPU needed.

Example:
    python bg/bg_plot_ablation.py --eval-dir results/bg_eval --prefix math500_test_bg_7b_s4 \\
        --mlp-prefix models/mlp_math500_bg_7b_s4 --out-dir results/plots/ablation --name bg_7b_math500
writes results/plots/ablation/bg_7b_math500.{png,pdf,csv} and bg_7b_math500_paired.csv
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

GROUP_KEYS = ("dataset", "split", "model", "prompt_suffix", "temperature", "top_p", "answer_tokens", "num_samples",
              "limit")
DATASET_NAMES = {"math500": "MATH-500", "gsm8k": "GSM8K"}
# Paper names of the feature variants ("" is the original MLP)
VARIANT_LETTERS = {"": "A", "zscore": "B", "zscore_meta": "C", "raw_meta": "E"}

# Series colours in fixed order: uniform, A, B, C, E. Five lines cross each other, so every pair must stay apart, not
# only neighbours: steps of the reference palette's blue, violet, green, yellow and magenta hues pass the validator with
# --pairs all on this surface (worst normal-vision ΔE 20.6, worst CVD ΔE 13.0). The old orange/yellow/pink set failed
# that (orange vs pink ΔE 12.9). Yellow sits below 3:1 contrast on the surface, so points carry direct budget labels
# and the numbers are written to the CSV; marker shapes are the secondary encoding.
SERIES_COLORS = ["#3987e5", "#4a3aa7", "#008300", "#eda100", "#d55181"]
SERIES_MARKERS = [("o", 7.0), ("s", 6.2), ("^", 7.6), ("D", 5.8), ("P", 7.6)]
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def parse_args():
    p = argparse.ArgumentParser(description="Feature-ablation plot: uniform vs original allocation vs the variants")
    p.add_argument("--eval-dir", required=True, help="--out-dir of bg_generate.py eval")
    p.add_argument("--dataset", default="math500", choices=sorted(DATASET_NAMES))
    p.add_argument("--split", default="test")
    p.add_argument("--model", default=None, help="Only runs of this model (needed if the folder mixes models)")
    p.add_argument("--prefix", required=True, help="Run-name prefix of the allocated runs, e.g. math500_test_bg_7b_s4")
    p.add_argument("--variants", default="zscore,zscore_meta", help="Comma-separated variant names")
    p.add_argument("--mlp-prefix", default=None, help="Checkpoint path without .pt, e.g. models/mlp_math500_bg_7b_s4, "
                                                       "to describe each allocated line from its checkpoint")
    p.add_argument("--all-budgets", action="store_true", help="Draw uniform and A at every budget they have")
    p.add_argument("--out-dir", required=True, help="Output folder")
    p.add_argument("--name", required=True, help="File stem, e.g. bg_7b_math500")
    p.add_argument("--legend-notes", action="store_true",
                   help="Also explain the legend names under the title (what HS means, the MLP learning rates, the "
                        "metadata groups); off by default, the subtitle gives only the run settings")
    return p.parse_args()


# ----------------------------------------------------------------------------------------------------------------------
# Runs


def load_series(args, variants):
    '''{series key: {budget: run}} for "uniform", "" (A) and each variant; series key of A is "".'''
    patterns = {"uniform": re.compile(rf"{re.escape(args.dataset)}_{re.escape(args.split)}_uniform_B(\d+)"),
                "": re.compile(rf"{re.escape(args.prefix)}_exact_B(\d+)")}
    for v in variants:
        patterns[v] = re.compile(rf"{re.escape(args.prefix)}_{re.escape(v)}_exact_B(\d+)")
    series, skipped = {k: {} for k in patterns}, []
    for path in sorted(glob.glob(os.path.join(args.eval_dir, "*.json"))):
        name = os.path.basename(path)[:-len(".json")]
        key = next((k for k, pat in patterns.items() if pat.fullmatch(name)), None)
        if key is None:
            continue
        with open(path) as f:
            d = json.load(f)
        s = d.get("settings", {})
        if s.get("dataset") != args.dataset or (args.model and s.get("model") != args.model):
            continue
        if not d.get("complete"):
            skipped.append(f"{name} (unfinished: {d['summary'].get('questions')} questions)")
            continue
        budget = int(patterns[key].fullmatch(name).group(1))
        series[key][budget] = {"name": name, "settings": s, "summary": d["summary"],
                               "csv": os.path.join(args.eval_dir, f"{name}.csv"),
                               "group": tuple(json.dumps(s.get(k)) for k in GROUP_KEYS)}
    return series, skipped


def lr_text(lr):
    mantissa, exponent = f"{lr:.0e}".split("e")
    return f"lr {mantissa}e{int(exponent)}"


def describe(mlp_path):
    '''A bg_train.py checkpoint's MLP inputs and learning rate: {"hidden", "meta" (metadata groups), "meta_norm",
    "lr"}.'''
    import torch
    cfg = torch.load(mlp_path, map_location="cpu", weights_only=False)["config"]
    features = cfg.get("features") or {}  # absent in checkpoints made before --hidden-features / --meta existed
    return {"hidden": features.get("hidden", "raw"), "meta": features.get("meta") or [],
            "meta_norm": features.get("meta_norm", "zscore"), "lr": cfg.get("lr")}


def guess_features(key):
    '''MLP inputs read from the variant name, for when no checkpoint is given (--mlp-prefix): "" is the original.'''
    return {"hidden": "zscore" if key.startswith("zscore") else "raw", "meta": ["metadata"] if "meta" in key else [],
            "meta_norm": "raw" if key.startswith("raw") else "zscore", "lr": None}


def inputs_name(features):
    '''Short name of an MLP's inputs, e.g. "raw HS", "Normalized HS + Metadata", "raw HS + raw Metadata" (HS = hidden
    state).'''
    hidden = {"raw": "raw HS", "zscore": "Normalized HS", "off": "no HS"}.get(features["hidden"], features["hidden"])
    if not features["meta"]:
        return hidden
    return hidden + (" + raw Metadata" if features.get("meta_norm") == "raw" else " + Metadata")


def series_label(key, features):
    '''Legend name: BudgetGuidance for uniform budgets; for an allocation, Predictive Scheduling with its MLP inputs
    when they differ from the original raw hidden state, e.g. "Predictive Scheduling (Normalized HS) + Metadata +
    BudgetGuidance".'''
    if key == "uniform":
        return "BudgetGuidance"
    f = features.get(key) or guess_features(key)
    hidden = {"raw": "", "zscore": "Normalized HS", "off": "no HS"}.get(f["hidden"], f["hidden"])
    name = "Predictive Scheduling" + (f" ({hidden})" if hidden else "")
    if f["meta"]:
        name += " + Metadata"
    return name + " + BudgetGuidance"


def per_question(run):
    return pd.read_csv(run["csv"], usecols=["question_id", "accuracy"]).set_index("question_id")["accuracy"]


def paired(run_x, run_y):
    '''Mean and standard error over questions of accuracy(x) - accuracy(y), matched on question_id.'''
    x, y = per_question(run_x), per_question(run_y)
    common = x.index.intersection(y.index)
    d = (x.loc[common] - y.loc[common]).to_numpy()
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
    return float(d.mean()), se, len(d)


# ----------------------------------------------------------------------------------------------------------------------
# Drawing (style as bg_plot.py)


def percent_label(ax, v):
    # Just enough decimals for the tick spacing: whole percents repeat on a narrow accuracy range (0.5% steps)
    locs = sorted(ax.yaxis.get_majorticklocs())
    step = min((b - a for a, b in zip(locs, locs[1:])), default=0.01)
    decimals = max(0, math.ceil(-math.log10(step * 100) - 1e-9))
    return f"{v * 100:.{decimals}f}%"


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
    """Places each budget label clear of every marker in its panel and of the labels placed before it: if the default
    spot (centered past the point's error bar) is taken, the nearest free spot is used, searching sideways up to 30
    points and away from the point (up above it, down below it) up to 24 points. A label with no free spot stays put."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed = {}
    for ax in {ax for _ann, ax, _d in labels}:
        boxes = placed.setdefault(ax, [])
        for line in ax.get_lines():  # the series lines; error bars are collections, not lines
            r = (line.get_markersize() / 2 + line.get_markeredgewidth()) * fig.dpi / 72
            xy = ax.transData.transform(np.column_stack(line.get_data()))
            boxes.extend(Bbox([[x - r, y - r], [x + r, y + r]]) for x, y in xy)
    moves = sorted(((dx, dy) for dx in range(-30, 31, 3) for dy in range(0, 25, 3)),
                   key=lambda m: (math.hypot(m[0], m[1]), m[1]))

    def clear(ann, boxes):
        # padded: labels that only touch read as one ("128256")
        bb = ann.get_window_extent(renderer).padded(3)
        return not any(bb.overlaps(b) for b in boxes)

    for ann, ax, direction in labels:
        boxes = placed[ax]
        x0, y0 = ann.xyann
        for dx, dy in moves:
            ann.xyann = (x0 + dx, y0 + direction * dy)
            if clear(ann, boxes):
                break
        else:
            ann.xyann = (x0, y0)
        boxes.append(ann.get_window_extent(renderer))


def draw(path_stem, lines, title, subtitle):
    '''lines: [(key, label, [run, ...] in budget order)], uniform first. Budget labels go below every uniform point
    and above the highest allocated point at each budget (one label per budget and side, as every line shares them).'''
    # Header height grows with the subtitle lines and legend rows; the plot area keeps bg_plot.py's size
    legend_cols = 2
    legend_rows = math.ceil(len(lines) / legend_cols)
    sub_top, sub_step = 0.456, 0.182  # inches from the top of the figure
    legend_top = sub_top + sub_step * len(subtitle) - 0.03
    plot_top = legend_top + 0.26 * legend_rows + 0.12
    height = plot_top + 2.93 + 0.58
    fig, axes = plt.subplots(1, 2, figsize=(11, height), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    panels = [("mean_thinking_tokens", "Mean thinking tokens per sample"),
              ("mean_output_tokens", "Mean output tokens per sample (thinking + answer)")]
    # The allocated point labelled above at each budget: the one whose error bar reaches highest
    top_of = {}
    for i, (key, _label, pts) in enumerate(lines):
        if key == "uniform":
            continue
        for p in pts:
            edge = p["summary"]["accuracy"] + (p["summary"].get("accuracy_se") or 0.0)
            if p["budget"] not in top_of or edge > top_of[p["budget"]][0]:
                top_of[p["budget"]] = (edge, i)
    handles, labels = [], []
    for ax, (axis_key, xlabel) in zip(axes, panels):
        style_axes(ax)
        ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
        for i, (key, label, pts) in enumerate(lines):
            color, (marker, size) = SERIES_COLORS[i], SERIES_MARKERS[i]
            xs = [p["summary"][axis_key] for p in pts]
            ys = [p["summary"]["accuracy"] for p in pts]
            se = [p["summary"].get("accuracy_se") or 0.0 for p in pts]
            ax.errorbar(xs, ys, yerr=se, fmt="none", ecolor=color, alpha=0.45, elinewidth=1.2, capsize=0, zorder=2)
            (line,) = ax.plot(xs, ys, color=color, linewidth=2.0, marker=marker, markersize=size,
                              markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3, label=label)
            if ax is axes[0]:
                handles.append(line)
            for j, p in enumerate(pts):
                if key == "uniform":
                    above = False
                elif top_of.get(p["budget"], (None, None))[1] == i:
                    above = True
                else:
                    continue
                edge = ys[j] + se[j] if above else ys[j] - se[j]
                ann = ax.annotate(str(p["budget"]), (xs[j], edge), xytext=(0, 4 if above else -4),
                                  textcoords="offset points", ha="center", va="bottom" if above else "top",
                                  fontsize=8.5, color=MUTED)
                labels.append((ann, ax, 1 if above else -1))
    axes[0].set_ylabel("Accuracy", color=INK_2, fontsize=10)
    for ax in axes:
        ax.margins(x=0.08, y=0.16)

    def from_top(inches):
        return 1 - inches / height

    fig.text(0.065, from_top(0.19), title, fontsize=13, color=INK, ha="left", va="top")
    for k, line in enumerate(subtitle):
        fig.text(0.065, from_top(sub_top + sub_step * k), line, fontsize=9, color=INK_2, ha="left", va="top")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.058, from_top(legend_top)), ncol=legend_cols,
               frameon=False, fontsize=9.5, labelcolor=INK, handlelength=2.2, columnspacing=2.0)
    fig.subplots_adjust(left=0.075, right=0.985, top=from_top(plot_top), bottom=0.58 / height, wspace=0.06)
    separate_labels(fig, labels)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------


def main():
    args = parse_args()
    variants = [v for v in args.variants.split(",") if v]
    if not 1 <= len(variants) <= len(SERIES_COLORS) - 2:
        raise SystemExit(f"--variants takes 1 to {len(SERIES_COLORS) - 2} variants (one colour each beside uniform "
                         f"and A), got {variants}")
    series, skipped = load_series(args, variants)
    for s in skipped:
        print(f"skipped {s}")
    for key, runs in series.items():
        print(f"{series_label(key, {})}: budgets {sorted(runs)}")
    missing = [k or "A" for k, runs in series.items() if not runs]
    if missing:
        raise SystemExit(f"No finished runs in {args.eval_dir} for: {missing} (prefix {args.prefix})")
    groups = {r["group"] for runs in series.values() for r in runs.values()}
    if len(groups) > 1:
        raise SystemExit(f"The runs use {len(groups)} different generation settings (model, sampling, samples, ...); "
                         f"pick one model with --model")
    for runs in series.values():
        for b, r in runs.items():
            r["budget"] = b

    features = {}
    if args.mlp_prefix:
        for key in [""] + variants:
            features[key] = describe(f"{args.mlp_prefix}{'_' + key if key else ''}.pt")

    some_run = next(iter(series["uniform"].values()))
    s0 = some_run["settings"]
    model_name = s0["model"].split("/")[-1]
    os.makedirs(args.out_dir, exist_ok=True)

    # One figure: uniform, A and every variant, at the budgets all variants were run at
    budgets = sorted(set.intersection(*(set(series[v]) for v in variants)))
    lines = []
    for key in ["uniform", ""] + variants:
        have = sorted(series[key]) if args.all_budgets and key in ("uniform", "") else \
            [b for b in budgets if b in series[key]]
        absent = [b for b in budgets if b not in series[key]]
        if absent:
            print(f"note: {series_label(key, {})} has no finished run at {absent}")
        lines.append((key, series_label(key, features), [series[key][b] for b in have]))
    questions = sorted({p["summary"]["questions"] for _k, _l, pts in lines for p in pts})
    q = f"{questions[0]:,}" if len(questions) == 1 else f"{questions[0]:,}-{questions[-1]:,}"
    title = f"{model_name} on {DATASET_NAMES[args.dataset]}: feature ablation"
    subtitle = [f"{q} {s0['split']} questions × {s0['num_samples']} samples per run, T = {s0['temperature']}, "
                f"top-p = {s0['top_p']}, answer cap = thinking budget + {s0['answer_tokens']:,} tokens",
                f"Labels give the average thinking budget ({', '.join(map(str, budgets))}), the same on every line; "
                f"bars are ±1 standard error"]
    if args.legend_notes:
        subtitle.append("HS = hidden state (the MLP's input); Normalized HS = z-scored with the train-set mean and "
                        "standard deviation")
        by_lr = {}
        for key in [""] + variants:
            if features.get(key, {}).get("lr") is not None:
                by_lr.setdefault(lr_text(features[key]["lr"])[3:], []).append(inputs_name(features[key]))
        if by_lr:
            subtitle.append("MLP learning rate: " + ", ".join(f"{lr} for {' and '.join(names)}"
                                                             for lr, names in by_lr.items()))
        meta_groups = next((f["meta"] for f in features.values() if f["meta"]), None)
        if meta_groups:
            raw = any(f["meta"] and f.get("meta_norm") == "raw" for f in features.values())
            subtitle.append(f"Metadata: {', '.join(meta_groups)}"
                            + ("; z-scored, except raw Metadata = absolute values" if raw else ""))
    stem = os.path.join(args.out_dir, args.name)
    draw(stem, lines, title, subtitle)
    with open(f"{stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "label", "budget", "mean_budget", "accuracy", "accuracy_se", "mean_thinking_tokens",
                    "mean_output_tokens", "capped_rate", "questions", "run"])
        for key, label, pts in lines:
            for p in pts:
                s = p["summary"]
                w.writerow([VARIANT_LETTERS.get(key, key) if key != "uniform" else "uniform", label, p["budget"],
                            s["mean_budget"], s["accuracy"], s.get("accuracy_se"), s["mean_thinking_tokens"],
                            s["mean_output_tokens"], s.get("capped_rate"), s["questions"], p["name"]])
    print(f"Saved {stem}.png, {stem}.pdf, {stem}.csv")

    # Paired differences at the budgets every variant was run at
    comparisons = [("", "uniform")] + [(v, "uniform") for v in variants] + [(v, "") for v in variants] + \
        [(v, w) for i, v in enumerate(variants) for w in variants[:i]]
    name_of = {"uniform": "uniform", **{k: VARIANT_LETTERS.get(k, k) for k in [""] + variants}}
    rows = []
    for b in budgets:
        for x, y in comparisons:
            if b in series[x] and b in series[y]:
                diff, se, n = paired(series[x][b], series[y][b])
                rows.append({"budget": b, "comparison": f"{name_of[x]} - {name_of[y]}", "diff": diff, "se": se,
                             "questions": n, "run_x": series[x][b]["name"], "run_y": series[y][b]["name"]})
    table = pd.DataFrame(rows)
    path = os.path.join(args.out_dir, f"{args.name}_paired.csv")
    table.to_csv(path, index=False)
    order = [f"{name_of[x]} - {name_of[y]}" for x, y in comparisons]
    shown = table.assign(cell=[f"{100 * d:+5.1f} ±{100 * s:4.1f}" for d, s in zip(table["diff"], table["se"])])
    wide = shown.pivot(index="budget", columns="comparison", values="cell")[order]
    means = table.groupby("comparison")["diff"].mean()
    print(f"\nAccuracy difference in points, paired on question_id (± standard error), {model_name}:")
    print(wide.to_string())
    print("mean   " + "  ".join(f"{c}: {100 * means[c]:+.2f}" for c in order))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
