'''
Accuracy and token use of bg_generate.py eval runs: uniform vs allocated thinking budgets.

Reads every {name}.json (and its per-question {name}.csv) in --eval-dir and prints:
  1. one row per run: average thinking budget, accuracy +- standard error, mean thinking tokens, mean output tokens
     (thinking + answer, per sample), share of capped outputs;
  2. each allocated run against the uniform run at the same average budget, paired on question_id: accuracy and
     output-token differences, with the standard error of the accuracy difference;
  3. for each allocated run, the cheapest uniform run (fewest output tokens) that is at least as accurate, i.e. the
     "same accuracy with fewer tokens" comparison.

Allocated runs are matched to budgets through their column name (tokens_exact_B512 -> 512). Runs made with different
generation settings (model, sampling, answer cap, samples, limit) are reported as separate groups, never compared.

Run in any env with pandas.

Example:
    python bg/bg_report.py --eval-dir results/bg_eval
'''

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

GROUP_KEYS = ("dataset", "split", "model", "prompt_suffix", "temperature", "top_p", "answer_tokens", "num_samples",
              "limit")


def load_runs(eval_dir):
    runs = []
    for path in sorted(glob.glob(os.path.join(eval_dir, "*.json"))):
        with open(path) as f:
            d = json.load(f)
        if "settings" not in d or "summary" not in d:
            continue
        s = d["settings"]
        if s.get("allocation_csv"):
            m = re.search(r"_B(\d+)$", s.get("column") or "")
            target = int(m.group(1)) if m else None
            kind = "allocated"
        else:
            target, kind = s.get("budget"), "uniform"
        csv = path[:-len(".json")] + ".csv"
        runs.append({"name": os.path.basename(path)[:-len(".json")], "kind": kind, "target": target,
                     "settings": s, "summary": d["summary"], "complete": d.get("complete", False),
                     "csv": csv if os.path.exists(csv) else None,
                     "group": tuple(json.dumps(s.get(k)) for k in GROUP_KEYS)})
    return runs


def per_question(run):
    return pd.read_csv(run["csv"], usecols=["question_id", "accuracy", "mean_output_tokens"]).set_index("question_id")


def report_group(runs):
    s = runs[0]["settings"]
    print(f"\n=== {s['model']}: {s['dataset']} {s['split']}, {s['num_samples']} samples per question, T={s['temperature']}, "
          f"top_p={s['top_p']}, max_tokens = budget + {s['answer_tokens']}"
          + (f", first {s['limit']} questions" if s.get("limit") else "") + " ===")
    runs = sorted(runs, key=lambda r: (r["target"] if r["target"] is not None else 1e9, r["kind"] != "uniform"))

    print(f"\n{'run':40s} {'kind':9s} {'avg budget':>10s} {'questions':>9s} {'accuracy':>15s} "
          f"{'thinking':>8s} {'output':>7s} {'capped':>7s}")
    for r in runs:
        m = r["summary"]
        acc = f"{m['accuracy']:.3f} +- {m['accuracy_se']:.3f}" if m.get("accuracy_se") is not None else \
            f"{m['accuracy']:.3f}" if m.get("accuracy") is not None else "-"
        print(f"{r['name']:40s} {r['kind']:9s} {m['mean_budget']:10.1f} {m['questions']:9d} {acc:>15s} "
              f"{m['mean_thinking_tokens']:8.0f} {m['mean_output_tokens']:7.0f} {100 * m['capped_rate']:6.1f}%"
              + ("" if r["complete"] else "  (incomplete)"))

    uniform = {r["target"]: r for r in runs if r["kind"] == "uniform"}
    allocated = [r for r in runs if r["kind"] == "allocated"]
    if not allocated:
        return

    print("\nAllocated vs uniform at the same average budget (paired on questions):")
    print(f"  {'run':40s} {'budget':>6s} {'questions':>9s} {'accuracy diff':>17s} {'output-token diff':>18s}")
    for a in allocated:
        u = uniform.get(a["target"])
        if u is None or a["csv"] is None or u["csv"] is None:
            print(f"  {a['name']:40s} no uniform run at B={a['target']}")
            continue
        j = per_question(a).join(per_question(u), how="inner", lsuffix="_a", rsuffix="_u")
        diff = j.accuracy_a - j.accuracy_u
        se = diff.std(ddof=1) / np.sqrt(len(j)) if len(j) > 1 else float("nan")
        dout = (j.mean_output_tokens_a - j.mean_output_tokens_u).mean()
        print(f"  {a['name']:40s} {a['target']:6d} {len(j):9d} {diff.mean():+8.3f} +- {se:.3f} {dout:+18.0f}")

    print("\nCheapest uniform run at least as accurate as each allocated run:")
    for a in allocated:
        acc, out = a["summary"]["accuracy"], a["summary"]["mean_output_tokens"]
        ok = [u for u in uniform.values() if u["summary"]["accuracy"] >= acc]
        if not ok:
            print(f"  {a['name']}: accuracy {acc:.3f} with {out:.0f} output tokens; no uniform run reaches it")
            continue
        u = min(ok, key=lambda r: r["summary"]["mean_output_tokens"])
        uo = u["summary"]["mean_output_tokens"]
        print(f"  {a['name']}: accuracy {acc:.3f} with {out:.0f} output tokens; {u['name']} reaches "
              f"{u['summary']['accuracy']:.3f} with {uo:.0f} ({100 * (out - uo) / uo:+.0f}% tokens for allocation)")


def main():
    parser = argparse.ArgumentParser(description="Accuracy and token use of bg_generate.py eval runs")
    parser.add_argument("--eval-dir", default="results/bg_eval", help="--out-dir of bg_generate.py eval")
    args = parser.parse_args()
    runs = load_runs(args.eval_dir)
    if not runs:
        raise FileNotFoundError(f"No bg_generate.py eval JSONs in {args.eval_dir}")
    groups = {}
    for r in runs:
        groups.setdefault(r["group"], []).append(r)
    if len(groups) > 1:
        print(f"{len(groups)} groups of runs with different generation settings; each is reported on its own")
    for g in groups.values():
        report_group(g)


if __name__ == "__main__":
    main()
