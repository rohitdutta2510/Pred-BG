'''
Pilot check for MATH-500 test labels: the mean label from bg_generate.py (sampled BudgetGuidance runs) against the
accuracy of BudgetGuidance's own uniform runs (inference_math500_vllm.py JSONs) on the same questions, at every
budget the label run measured and BudgetGuidance ran.

The BudgetGuidance runs decode greedily with a 32,768-token cap; the labels sample (T=0.6 by default) with
max_tokens = budget + answer tokens. So expect close, not equal, numbers. Large gaps point at a mismatch in prompt,
grading or settings. The per-question columns show whether the labels rank questions the way greedy runs score them.

Run in any env with pandas.

Examples:
    python bg/bg_compare.py --y-dir data_bg_7b/math500_results
    python bg/bg_compare.py --y-dir data_bg_32b/math500_results --bg-results "reference/vllm_32b/math500_test_budget*.json"
'''

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

# reference/ holds copies of BudgetGuidance's greedy uniform runs (~/BudgetGuidance/results/vllm, vllm_32b)
DEFAULT_BG_RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "reference", "vllm", "math500_test_budget*.json")


def main():
    parser = argparse.ArgumentParser(description="Compare BudgetGuidance labels with BudgetGuidance uniform runs")
    parser.add_argument("--y-dir", required=True, help="Folder with math500_Y_test_*.csv from bg_generate.py labels")
    parser.add_argument("--bg-results", default=DEFAULT_BG_RESULTS, help="Glob of BudgetGuidance result JSONs")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.y_dir, "math500_Y_test_*.csv")))
    if not files:
        raise FileNotFoundError(f"No math500_Y_test_*.csv in {args.y_dir}")
    y = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    y["index"] = y.question_id.str.rsplit("_", n=1).str[1].astype(int)  # test_{i} = row i of MATH-500
    budgets = json.loads(y.budgets.iloc[0])
    counts = np.array([json.loads(c) for c in y.correct_counts], dtype=float)
    labels = counts / y.num_samples.to_numpy()[:, None]
    think = np.array([json.loads(t) for t in y.mean_thinking_tokens])
    print(f"{len(y)} labeled test questions, {int(y.num_samples.iloc[0])} samples per budget")

    runs = {}
    for path in glob.glob(args.bg_results):
        with open(path) as f:
            d = json.load(f)
        b = d.get("config", {}).get("token_budget")
        if b in budgets and d.get("config", {}).get("allocation_csv") is None:
            runs[b] = {int(r["index"]): (r["correct"] in (True, "True"), int(r["thinking_tokens"])) for r in d["results"]}

    print("\nbudget  questions  mean label  BG greedy acc  | label where greedy right / wrong | thinking: label runs  BG")
    for k, b in enumerate(budgets):
        if b not in runs:
            continue
        idx = [i for i, n in enumerate(y["index"]) if n in runs[b]]
        if not idx:
            continue
        greedy = np.array([runs[b][y["index"][i]][0] for i in idx])
        g_think = np.array([runs[b][y["index"][i]][1] for i in idx])
        lab = labels[idx, k]
        right = lab[greedy].mean() if greedy.any() else float("nan")
        wrong = lab[~greedy].mean() if (~greedy).any() else float("nan")
        print(f"{b:6d}  {len(idx):9d}  {lab.mean():10.3f}  {greedy.mean():13.3f}  | {right:24.3f} / {wrong:5.3f} | "
              f"{np.median(think[idx, k]):19.0f}  {np.median(g_think):5.0f}")
    if not any(b in runs for b in budgets):
        print(f"No BudgetGuidance uniform run at any of {budgets} in {args.bg_results}")


if __name__ == "__main__":
    main()
