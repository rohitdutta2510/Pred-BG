'''
Allocate thinking budgets to test questions: for each average budget B, how many tokens each question gets.

The allocation uses only the MLP's predicted curves (bg_train.py checkpoint, applied to the question's hidden-state
features from bg_features.py), so labels are not needed. Questions are taken in their file order (question_id
"{split}_{n}") in consecutive batches of --batch-size (64) that share a pool of batch_size x B tokens; each question
gets a multiple of W tokens between W and W x K (64..4096 for the BG MLPs).

Allocators:
  - exact:  the optimal allocation for the predicted curves (multiple-choice knapsack, solved exactly by dynamic
            programming). This is the one the evals use.
  - greedy: reasoning-scheduling's greedy allocation (optimize_token_allocation, ported from Dynasor's
            run_adaptive.py); it only looks at the gain from the next window, so flat-then-rising curves starve.

If --y-dir is given, the true curves (test labels) score each allocation and uniform at the same budget: a free preview
of the eval runs.

Output: {out-dir}/{dataset}_{split}_allocation{_tag}.csv with one row per question: question_id, then unique_id, level
and subject (MATH) or question_text (GSM8K), and for each budget B and method m
  tokens_{m}_B{B} (allocated tokens; bg_generate.py eval --column), pred_p_{m}_B{B} (MLP-predicted P(correct) there),
  with labels also true_p_{m}_B{B} and true_p_uniform_B{B}; last, pred_curve (the predicted curve).

One script for both datasets, replacing reasoning-scheduling's utils/allocate_math500.py and utils/allocate_gsm8k.py
(with exact_allocation, batched and predict from utils/eval_allocation.py and optimize_token_allocation from
utils/predict_math500.py, copied here). It writes the same files byte for byte (checked 2026-11-22 on all 7
allocation CSVs of the 7B and Qwen3-8B runs).

Run in the pred-sched conda env (torch, pandas); CPU is enough.

Examples:
    python bg/bg_allocate.py --dataset math500 --x-dir data_bg_7b/math500_results \
        --mlp-path models/mlp_math500_bg_7b_s4.pt --budgets 128,256,384,512 \
        --y-dir data_bg_7b/math500_results --method exact --tag bg_7b_s4
    python bg/bg_allocate.py --dataset gsm8k --x-dir data_bg_7b/gsm8k_results \
        --mlp-path models/mlp_gsm8k_bg_7b_s4.pt --budgets 128,256,384,512,768,1024 \
        --y-dir data_bg_7b/gsm8k_results --method exact --tag bg_7b_s4
'''

import argparse
import ast
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(1, REPO_ROOT)

from mlp import MLP  # noqa: E402  (the predictor class bg_train.py saves)

DATA_DIR = os.path.join(REPO_ROOT, "data", "questions")
DATASET_NAMES = {"math500": "MATH", "gsm8k": "GSM8K"}
MATH_INFO = ("unique_id", "level", "subject")


def parse_args():
    parser = argparse.ArgumentParser(description="Per-question thinking-budget allocation from the MLP's curves")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_NAMES))
    parser.add_argument("--x-dir", required=True, help="Folder with {dataset}_X_{split}_*.csv (features)")
    parser.add_argument("--mlp-path", required=True, help="bg_train.py checkpoint")
    parser.add_argument("--budgets", required=True, help="Comma-separated average budgets per question, e.g. '128,256'")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--method", default="both", choices=["exact", "greedy", "both"])
    parser.add_argument("--W", type=int, default=None,
                        help="Tokens per curve point (default: the checkpoint's W, 64 for the BG MLPs)")
    parser.add_argument("--batch-size", type=int, default=64, help="Questions sharing one budget pool")
    parser.add_argument("--y-dir", default=None, help="Optional folder with {dataset}_Y_{split}_*.csv to score allocations")
    parser.add_argument("--tag", default="", help="Name used in the output file, e.g. 'bg_7b_s4'")
    parser.add_argument("--out-dir", default="results")
    return parser.parse_args()


def load_questions(dataset, split):
    # Same file, order and ids ("{split}_{i}") as bg_generate.py and bg_features.py
    with open(os.path.join(DATA_DIR, dataset, f"{split}.jsonl"), encoding="utf-8") as f:
        return [json.loads(line.strip()) for line in f]


def load_features(dataset, x_dir, split):
    files = sorted(glob.glob(os.path.join(x_dir, f"{dataset}_X_{split}_*.csv")))
    if not files:
        raise FileNotFoundError(f"No {dataset}_X_{split}_*.csv files in {x_dir}")
    cols = ["question_id", "hidden_state"] + (["question_text"] if dataset == "gsm8k" else [])
    x = pd.concat([pd.read_csv(f, usecols=cols) for f in files], ignore_index=True)
    x["_n"] = x.question_id.str.rsplit("_", n=1).str[1].astype(int)
    x = x.sort_values("_n").reset_index(drop=True)
    X = np.array([ast.literal_eval(h) for h in x.hidden_state], dtype=np.float32)
    if dataset == "gsm8k":
        return x[["question_id", "question_text"]], X
    # question_id "{split}_{n}" is the n-th problem of the question file, so unique_id/level/subject come from there
    data = load_questions(dataset, split)
    info = pd.DataFrame([{k: data[n][k] for k in MATH_INFO} for n in x._n])
    print(f"Features for {len(x)} of {len(data)} MATH {split} questions")
    return pd.concat([x[["question_id"]], info], axis=1), X


def load_labels(dataset, y_dir, split, question_ids):
    files = sorted(glob.glob(os.path.join(y_dir, f"{dataset}_Y_{split}_*.csv")))
    if not files:
        raise FileNotFoundError(f"No {dataset}_Y_{split}_*.csv files in {y_dir}")
    y = pd.concat([pd.read_csv(f, usecols=["question_id", "early_stop_correct_proportions"]) for f in files],
                  ignore_index=True)
    y = y.set_index("question_id").reindex(question_ids)
    print(f"Labels found for {y.early_stop_correct_proportions.notna().sum()} of {len(question_ids)} questions")
    return y.early_stop_correct_proportions.apply(lambda v: ast.literal_eval(v) if isinstance(v, str) else None).tolist()


def predict(mlp_path, X):
    ckpt = torch.load(mlp_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if X.shape[1] != cfg["input_dim"]:
        raise ValueError(f"Features have {X.shape[1]} dims but the MLP expects {cfg['input_dim']}: "
                         f"features and MLP must come from the same LLM (3584 = R1-7B, 4096 = Qwen3-8B, 5120 = 32B)")
    hidden_dims = cfg["hidden_dims"]
    mlp = MLP(input_dim=cfg["input_dim"], output_dim=cfg["output_dim"],
              hidden_dim=hidden_dims[0] if isinstance(hidden_dims, (list, tuple)) else int(hidden_dims))
    mlp.load_state_dict(ckpt["model_state_dict"])
    mlp.eval()
    with torch.no_grad():
        return mlp(torch.tensor(X)).numpy(), cfg


def exact_allocation(curves, token_budget, W=16):
    '''
    Optimal allocation: maximize sum_i curves[i, k_i] subject to sum_i W*(k_i+1) <= token_budget * n,
    each question getting 1..K windows (multiple-choice knapsack, exact dynamic program over windows).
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
    Greedy allocation (reasoning-scheduling's optimize_token_allocation, ported from
    Dynasor/benchmark/TokenDeprivation/run_adaptive.py; prints removed).
    predictions: [num_queries, num_windows] predicted P(correct) at budgets W, 2W, ...
    token_budget: average tokens per query.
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


ALLOCATORS = {"exact": exact_allocation, "greedy": greedy_allocation}


def batched(fn, curves, budget, W, batch_size):
    return np.concatenate([np.asarray(fn(curves[i:i + batch_size], budget, W=W))
                           for i in range(0, len(curves), batch_size)])


def main():
    args = parse_args()
    questions, X = load_features(args.dataset, args.x_dir, args.split)
    P, cfg = predict(args.mlp_path, X)
    K = P.shape[1]
    W = args.W or cfg.get("W")
    if W is None:
        raise SystemExit(f"{args.mlp_path} does not record W; pass --W")
    if cfg.get("W") is not None and W != cfg["W"]:
        raise SystemExit(f"--W {W} but the MLP was trained with W = {cfg['W']}")
    max_tokens = W * K
    budgets = [int(b) for b in args.budgets.split(",")]
    for b in budgets:
        if b % W or not W <= b <= max_tokens:
            raise ValueError(f"Budget {b} must be a multiple of {W} between {W} and {max_tokens}")
    methods = list(ALLOCATORS) if args.method == "both" else [args.method]
    print(f"{len(questions)} {DATASET_NAMES[args.dataset]} {args.split} questions, predicted curves of {K} points "
          f"(up to {max_tokens} tokens), batches of {args.batch_size}")

    true_curves = load_labels(args.dataset, args.y_dir, args.split, questions.question_id) if args.y_dir else None
    Y = (np.array([c if c is not None else [np.nan] * K for c in true_curves], dtype=float)
         if true_curves is not None else None)

    out = questions.copy()
    idx = np.arange(len(out))
    for B in budgets:
        if Y is not None:
            out[f"true_p_uniform_B{B}"] = Y[:, B // W - 1]
        for m in methods:
            alloc = batched(ALLOCATORS[m], P, B, W, args.batch_size)
            out[f"tokens_{m}_B{B}"] = alloc
            out[f"pred_p_{m}_B{B}"] = np.round(P[idx, alloc // W - 1], 4)
            if Y is not None:
                out[f"true_p_{m}_B{B}"] = Y[idx, alloc // W - 1]
    out["pred_curve"] = [np.round(p, 3).tolist() for p in P]

    tag = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, f"{args.dataset}_{args.split}_allocation{tag}.csv")
    out.to_csv(out_csv, index=False)

    print("\nAllocated tokens per question (mean = average budget, or less when exact finds no use for the rest):")
    for B in budgets:
        for m in methods:
            t = out[f"tokens_{m}_B{B}"]
            line = (f"  B={B:4d} {m:6s}: mean {t.mean():6.1f}, median {int(t.median()):4d}, min {t.min()}, max {t.max()}, "
                    f"at minimum ({W}): {(t == W).sum():5d} | predicted accuracy {out[f'pred_p_{m}_B{B}'].mean():.3f}")
            if Y is not None:
                line += (f" | true accuracy {np.nanmean(out[f'true_p_{m}_B{B}']):.3f} "
                         f"(uniform {np.nanmean(out[f'true_p_uniform_B{B}']):.3f})")
            print(line)
    if args.dataset == "math500":
        token_cols = [f"tokens_{m}_B{B}" for B in budgets for m in methods]
        print(f"\nMean allocated tokens by MATH level:")
        print(out.groupby("level")[token_cols].mean().round().astype(int).to_string())
    print(f"Saved per-question allocations to {out_csv}")


if __name__ == "__main__":
    main()
