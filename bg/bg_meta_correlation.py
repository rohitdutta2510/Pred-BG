'''
How the MATH-500 question metadata relates to token counts: for one model, a figure with one row per token count and
one column per metadata feature (feature on the x-axis, tokens on the y-axis), plus a table of the statistics.

Rows (y, log scale):
  Question length            prompt_tokens of the metadata CSV: tokens of the prompt the model sees (chat template
                             and instruction included), so it differs between tokenizers by a few tokens
  Baseline output tokens     mean_output_tokens of a uniform BudgetGuidance run (thinking + answer, mean over the run's
                             samples); by default the largest budget, the least constrained
Columns (x):
  level (1-5), subject (7 categories), and the readability scores flesch_reading_ease (higher = easier), grade_level
  (Flesch-Kincaid grade, higher = harder) and dale_chall (higher = harder)

Statistics, on every question with a known value:
  level, readability   Spearman rho (rank correlation, any monotone relation) with its p-value; also Pearson r with
                       log tokens in the CSV
  subject              no order, so no direction: eta^2 = share of the variance of log tokens explained by the subject
                       (one-way ANOVA), and the Kruskal-Wallis test (rank-based) p-value with its epsilon^2 = H / (n - 1)
Each panel also draws the medians: per category (diamond, with the interquartile range as a bar) or per bin of equal
counts along a readability score (line). Readability axes show the 1st-99th percentile; the few points beyond it are
counted in the panel and kept in the statistics.

Run in the pred-sched env (pandas, scipy, matplotlib); no GPU needed.

Example:
    python bg/bg_meta_correlation.py --meta-csv data_bg_7b/math500_results/math500_M_test.csv \\
        --baseline-csv results/bg_eval/math500_test_uniform_B4096.csv \\
        --model DeepSeek-R1-Distill-Qwen-7B-BG --out results/plots/meta_correlation/math500_7b
writes results/plots/meta_correlation/math500_7b.{png,pdf,csv}
'''

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
from scipy import stats  # noqa: E402

FEATURES = [  # (column, axis label, kind)
    ("level", "Difficulty level", "ordinal"),
    ("subject", "Subject", "category"),
    ("flesch_reading_ease", "Flesch reading ease (higher = easier)", "continuous"),
    ("grade_level", "Flesch-Kincaid grade level", "continuous"),
    ("dale_chall", "Dale-Chall score", "continuous"),
]

# Light-mode reference palette: one series per panel, so one hue (blue) for the questions and a darker step of the
# same ramp for the medians; text in ink colours, recessive grid and axes (as bg_plot.py)
POINT, SUMMARY = "#2a78d6", "#104281"
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
TICK_CANDIDATES = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]


def parse_args():
    p = argparse.ArgumentParser(description="MATH-500 metadata vs question length and baseline output tokens")
    p.add_argument("--meta-csv", required=True, help="{dataset}_M_{split}.csv of the model (bg_features.py)")
    p.add_argument("--baseline-csv", required=True, help="Per-question CSV of a uniform bg_generate.py eval run")
    p.add_argument("--model", required=True, help="Model name for the title")
    p.add_argument("--dataset-name", default="MATH-500")
    p.add_argument("--bins", type=int, default=8, help="Bins of equal counts for the readability median lines")
    p.add_argument("--out", required=True, help="Output path without extension")
    return p.parse_args()


# ----------------------------------------------------------------------------------------------------------------------
# Statistics


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def correlate(x, y, kind):
    '''Statistics of tokens y against feature x (rows with a known x only). Returns a dict for the CSV, with "text"
    for the panel.'''
    if kind == "category":
        groups = [np.log(y[x == c]) for c in sorted(set(x))]
        logy = np.log(y)
        ss_total = ((logy - logy.mean()) ** 2).sum()
        ss_between = sum(len(g) * (g.mean() - logy.mean()) ** 2 for g in groups)
        h, p_kw = stats.kruskal(*groups)
        eta2 = ss_between / ss_total
        return {"n": len(y), "statistic": "eta^2 (log tokens)", "value": eta2, "p": p_kw, "test": "Kruskal-Wallis",
                "kruskal_h": h, "epsilon2": h / (len(y) - 1), "spearman_rho": np.nan, "pearson_r_log": np.nan,
                "text": f"η² = {eta2:.2f}, Kruskal-Wallis {p_text(p_kw)}"}
    rho, p_rho = stats.spearmanr(x, y)
    r, _p_r = stats.pearsonr(x, np.log(y))
    return {"n": len(y), "statistic": "Spearman rho", "value": rho, "p": p_rho, "test": "Spearman",
            "kruskal_h": np.nan, "epsilon2": np.nan, "spearman_rho": rho, "pearson_r_log": r,
            "text": f"Spearman ρ = {rho:+.2f}, {p_text(p_rho)}"}


# ----------------------------------------------------------------------------------------------------------------------
# Drawing


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8.5)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def median_iqr(ax, pos, values):
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    ax.plot([pos, pos], [q1, q3], color=SUMMARY, linewidth=2.5, solid_capstyle="round", zorder=3)
    ax.plot([pos], [med], marker="D", markersize=6.5, color=SUMMARY, markeredgecolor=SURFACE, markeredgewidth=1.2,
            zorder=4)


def draw_categories(ax, x, y, categories, labels, rng):
    for i, c in enumerate(categories):
        v = y[x == c]
        ax.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=8, color=POINT, alpha=0.35, linewidths=0, zorder=2)
        median_iqr(ax, i, v)
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.6, len(categories) - 0.4)


def draw_continuous(ax, x, y, bins):
    lo, hi = np.percentile(x, [1, 99])
    pad = 0.04 * (hi - lo)
    ax.scatter(x, y, s=8, color=POINT, alpha=0.35, linewidths=0, zorder=2)
    # Medians per bin of equal counts (over all points, the clipped ones included)
    order = np.argsort(x)
    parts = np.array_split(order, bins)
    mx = [np.median(x[p]) for p in parts]
    my = [np.median(y[p]) for p in parts]
    ax.plot(mx, my, color=SUMMARY, linewidth=2.0, marker="o", markersize=5, markeredgecolor=SURFACE,
            markeredgewidth=1.0, zorder=4)
    ax.set_xlim(lo - pad, hi + pad)
    outside = int(((x < lo - pad) | (x > hi + pad)).sum())
    if outside:
        ax.text(0.98, 0.02, f"{outside} beyond the axis", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.5, color=MUTED)


def log_ticks(ax, values):
    lo, hi = np.min(values), np.max(values)
    ticks = [t for t in TICK_CANDIDATES if lo / 1.3 <= t <= hi * 1.3]
    ax.set_yscale("log")
    ax.set_ylim(lo / 1.15, hi * 1.15)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:,}" for t in ticks])


def main():
    args = parse_args()
    meta = pd.read_csv(args.meta_csv)
    base = pd.read_csv(args.baseline_csv, usecols=["question_id", "budget", "num_samples", "mean_output_tokens"])
    df = meta.merge(base, on="question_id", how="inner", validate="one_to_one")
    if len(df) != len(meta) or len(df) != len(base):
        raise SystemExit(f"Question ids differ: {len(meta)} in the metadata, {len(base)} in the baseline run, "
                         f"{len(df)} in both")
    df["level"] = pd.to_numeric(df["level"], errors="coerce")  # MATH level "?" -> unknown
    budgets = sorted(df["budget"].unique())
    budget = budgets[0] if len(budgets) == 1 else None
    answer_tokens = None
    run_json = os.path.splitext(args.baseline_csv)[0] + ".json"
    if os.path.exists(run_json):
        with open(run_json) as f:
            answer_tokens = json.load(f).get("settings", {}).get("answer_tokens")
    samples = int(df["num_samples"].iloc[0])
    rows = [("prompt_tokens", "Question length\n(prompt tokens)"),
            ("mean_output_tokens", f"Baseline output tokens\n(uniform budget {budget})" if budget
             else "Baseline output tokens")]

    # Subjects in order of their mean difficulty level, the same in both rows
    subjects = df.groupby("subject")["level"].mean().sort_values().index.tolist()
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(2, len(FEATURES), figsize=(18, 10.2), sharey="row",
                             gridspec_kw={"width_ratios": [1.0, 1.9, 1.0, 1.0, 1.0], "hspace": 0.62, "wspace": 0.08})
    fig.patch.set_facecolor(SURFACE)
    records = []
    for r, (ycol, ylabel) in enumerate(rows):
        for c, (xcol, xlabel, kind) in enumerate(FEATURES):
            ax = axes[r, c]
            style_axes(ax)
            sub = df[df[xcol].notna()]
            x, y = sub[xcol].to_numpy(), sub[ycol].to_numpy(dtype=float)
            if kind == "ordinal":
                levels = sorted(set(x))
                draw_categories(ax, x, y, levels, [str(int(v)) for v in levels], rng)
            elif kind == "category":
                draw_categories(ax, x, y, subjects, subjects, rng)
                for label in ax.get_xticklabels():
                    label.set_rotation(30)
                    label.set_horizontalalignment("right")
                    label.set_rotation_mode("anchor")
            else:
                draw_continuous(ax, x, y, args.bins)
            res = correlate(x, y, kind)
            ax.set_title(res["text"], fontsize=9.5, color=INK, loc="left", pad=6)
            ax.set_xlabel(xlabel, color=INK_2, fontsize=9.5)
            if c == 0:
                ax.set_ylabel(ylabel, color=INK_2, fontsize=10)
                log_ticks(ax, df[ycol].to_numpy(dtype=float))
            records.append({"tokens": ycol, "feature": xcol, **{k: v for k, v in res.items() if k != "text"}})

    title = f"{args.model} on {args.dataset_name}: question features vs tokens"
    sub1 = (f"{len(df)} questions, one dot each. Top: tokens of the prompt the model sees. Bottom: tokens generated "
            f"(thinking + answer) per sample, mean of {samples}, in the uniform BudgetGuidance run"
            + (f" at budget {budget}" if budget else ""))
    cap = f" (output stops at {budget + answer_tokens:,} tokens: budget + answer cap)" if budget and answer_tokens else ""
    sub2 = (f"Diamonds and bars: median and interquartile range per category; lines: medians of {args.bins} equal-count "
            f"bins. Log y-axis{cap}. Subjects ordered by mean difficulty level")
    fig.text(0.055, 0.975, title, fontsize=13.5, color=INK, ha="left", va="top")
    fig.text(0.055, 0.945, sub1, fontsize=9, color=INK_2, ha="left", va="top")
    fig.text(0.055, 0.925, sub2, fontsize=9, color=INK_2, ha="left", va="top")
    fig.subplots_adjust(left=0.065, right=0.99, top=0.875, bottom=0.12)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    table = pd.DataFrame(records)
    table.to_csv(f"{args.out}.csv", index=False)

    print(f"{args.model}: {len(df)} questions" + (f", baseline budget {budget}" if budget else ""))
    for ycol, _ in rows:
        print(f"  {ycol}")
        for rec in table[table["tokens"] == ycol].itertuples():
            extra = f"  (Pearson r with log tokens {rec.pearson_r_log:+.2f})" if not math.isnan(rec.pearson_r_log) \
                else f"  (Kruskal-Wallis epsilon^2 {rec.epsilon2:.3f})"
            print(f"    {rec.feature:20s} {rec.statistic:20s} {rec.value:+.3f}  {p_text(rec.p)}{extra}")
    print(f"Saved {args.out}.png, {args.out}.pdf, {args.out}.csv")


if __name__ == "__main__":
    main()
