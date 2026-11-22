'''
Train the MLP predictor on BudgetGuidance labels (bg_generate.py labels) and features (bg_features.py).

Same model as reasoning-scheduling (mlp.MLP: Linear -> ReLU -> Linear -> Sigmoid, MSE over all budget points), with
these differences from its utils/mlp_train_updated.py:
  - X and Y are merged on question_id only (no grouped-CSV cache, no wandb);
  - --val-frac of the training questions is held out to pick the epoch (early stopping, best weights kept); the test
    split is only reported, never used for any choice;
  - the report includes MSE and correlation at each measured budget.

The checkpoint has the keys bg_allocate.py and bg_plot_labels.py load (model_state_dict, config with
input_dim / hidden_dims / output_dim), plus W, S and the measured budgets.

Run in the pred-sched conda env.

Example (train labels with 4 samples in data_bg_7b_s4, test labels with 8 samples in data_bg_7b):
    python bg/bg_train.py --x-dir data_bg_7b/math500_results --y-dir data_bg_7b_s4/math500_results \
        --test-y-dir data_bg_7b/math500_results --out models/mlp_math500_bg_7b_s4.pt
'''

import argparse
import copy
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(1, REPO_ROOT)

from mlp import MLP  # the predictor class allocate_math500.py loads


def parse_args():
    parser = argparse.ArgumentParser(description="Train the accuracy-vs-thinking-budget MLP on BudgetGuidance labels")
    parser.add_argument("--x-dir", required=True, help="Folder with {dataset}_X_{split}_*.csv (bg_features.py)")
    parser.add_argument("--y-dir", required=True, help="Folder with {dataset}_Y_{split}_*.csv (bg_generate.py labels)")
    parser.add_argument("--dataset", default="math500")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--test-split", default="test", help="Reported only; skipped if it has no files ('' to skip)")
    parser.add_argument("--test-y-dir", default=None,
                        help="Folder with the test-split Y files, if not --y-dir (e.g. test labels made with more "
                             "samples than the train labels); must use the same budget grid")
    parser.add_argument("--val-frac", type=float, default=0.1, help="Share of training questions used to pick the epoch")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200, help="Upper limit; training stops after --patience epochs "
                                                                "without a better validation loss")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="Checkpoint path, e.g. models/mlp_math500_bg_7b.pt")
    return parser.parse_args()


def load_split(x_dir, y_dir, dataset, split):
    x_files = sorted(glob.glob(os.path.join(x_dir, f"{dataset}_X_{split}_*.csv")))
    y_files = sorted(glob.glob(os.path.join(y_dir, f"{dataset}_Y_{split}_*.csv")))
    if not x_files or not y_files:
        return None
    x = pd.concat([pd.read_csv(f, usecols=["question_id", "hidden_state"]) for f in x_files], ignore_index=True)
    y = pd.concat([pd.read_csv(f, usecols=["question_id", "early_stop_correct_proportions", "budgets"])
                   for f in y_files], ignore_index=True)
    d = x.merge(y, on="question_id", how="inner")
    print(f"{split}: {len(x)} feature rows, {len(y)} label rows, {len(d)} questions with both")
    if d.budgets.nunique() != 1:
        raise ValueError(f"{split} labels mix budget grids: {sorted(d.budgets.unique())}")
    X = np.array([json.loads(h) for h in d.hidden_state], dtype=np.float32)
    Y = np.array([json.loads(v) for v in d.early_stop_correct_proportions], dtype=np.float32)
    return {"ids": d.question_id.tolist(), "X": X, "Y": Y, "budgets": json.loads(d.budgets.iloc[0])}


def mse(pred, Y):
    return float(np.mean((pred - Y) ** 2))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train = load_split(args.x_dir, args.y_dir, args.dataset, args.train_split)
    if train is None:
        raise FileNotFoundError(f"No {args.train_split} X/Y files in {args.x_dir} / {args.y_dir}")
    test_y_dir = args.test_y_dir or args.y_dir
    test = load_split(args.x_dir, test_y_dir, args.dataset, args.test_split) if args.test_split else None
    budgets = train["budgets"]
    K = train["Y"].shape[1]
    S = budgets[-1]
    W = S // K
    if W * K != S:
        raise ValueError(f"Label grid of {K} points does not divide the largest budget {S}")
    if test is not None and (test["budgets"] != budgets or test["Y"].shape[1] != K):
        raise ValueError("Train and test labels use different budget grids")
    print(f"Labels: {K} points W={W}..S={S}, measured at {budgets}")

    perm = rng.permutation(len(train["X"]))
    n_val = int(round(args.val_frac * len(perm)))
    if n_val == 0 or n_val == len(perm):
        raise ValueError(f"--val-frac {args.val_frac} leaves no training or validation questions")
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    Xtr, Ytr = torch.tensor(train["X"][tr_idx], device=device), torch.tensor(train["Y"][tr_idx], device=device)
    Xval, Yval = torch.tensor(train["X"][val_idx], device=device), torch.tensor(train["Y"][val_idx], device=device)
    print(f"Training on {len(tr_idx)} questions, picking the epoch on {len(val_idx)} held-out training questions")

    model = MLP(input_dim=Xtr.shape[1], hidden_dim=args.hidden_dim, output_dim=K).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    best = (float("inf"), 0, None)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(Xtr), device=device)
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xval), Yval).item()
        if val_loss < best[0]:
            best = (val_loss, epoch, copy.deepcopy(model.state_dict()))
        print(f"Epoch {epoch:3d}: train {total / len(Xtr):.4f}  val {val_loss:.4f}"
              + ("  *" if best[1] == epoch else ""))
        if epoch - best[1] >= args.patience:
            break
    model.load_state_dict(best[2])
    model.eval()
    print(f"Best validation MSE {best[0]:.4f} at epoch {best[1]}")

    # Report: model vs predicting the mean training curve, overall and at each measured budget
    train_means = train["Y"][tr_idx].mean(0)
    sets = {"train": (train["X"][tr_idx], train["Y"][tr_idx]), "val": (train["X"][val_idx], train["Y"][val_idx])}
    if test is not None:
        sets["test"] = (test["X"], test["Y"])
    preds = {}
    print("\nMSE        model   mean-curve baseline")
    for name, (X, Y) in sets.items():
        with torch.no_grad():
            preds[name] = model(torch.tensor(X, device=device)).cpu().numpy()
        print(f"{name:6s}  {mse(preds[name], Y):9.4f}   {mse(np.tile(train_means, (len(Y), 1)), Y):9.4f}")
    name = "test" if test is not None else "val"
    X, Y = sets[name]
    print(f"\nAt the measured budgets ({name}): budget, mean label, mean prediction, MSE, baseline MSE, Pearson r")
    for b in budgets:
        k = b // W - 1
        p, y = preds[name][:, k], Y[:, k]
        r = np.corrcoef(p, y)[0, 1] if y.std() > 0 and p.std() > 0 else float("nan")
        print(f"  {b:5d}  {y.mean():.3f}  {p.mean():.3f}  {mse(p, y):.4f}  {mse(np.full_like(y, train_means[k]), y):.4f}  {r:.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "train_means": train_means,
        "config": {
            "input_dim": int(Xtr.shape[1]), "hidden_dims": [args.hidden_dim], "output_dim": K, "activation": "relu",
            "dropout": 0.0, "W": W, "S": S, "budgets": budgets, "x_dir": args.x_dir, "y_dir": args.y_dir,
            "test_y_dir": test_y_dir if test is not None else None,
            "dataset": args.dataset, "train_questions": int(len(tr_idx)), "val_questions": int(len(val_idx)),
            "best_epoch": best[1], "best_val_mse": best[0], "lr": args.lr, "weight_decay": args.weight_decay,
            "batch_size": args.batch_size, "seed": args.seed,
        },
    }, args.out)
    print(f"\nSaved {args.out} (use bg/bg_allocate.py --dataset {args.dataset} --mlp-path {args.out})")


if __name__ == "__main__":
    main()
