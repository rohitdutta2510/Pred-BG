'''
Train the MLP predictor on BudgetGuidance labels (bg_generate.py labels) and features (bg_features.py).

Same model as reasoning-scheduling (mlp.MLP: Linear -> ReLU -> Linear -> Sigmoid, MSE over all budget points), with
these differences from its utils/mlp_train_updated.py:
  - X and Y are merged on question_id only (no grouped-CSV cache, no wandb);
  - --val-frac of the training questions is held out to pick the epoch (early stopping, best weights kept); the test
    split is only reported, never used for any choice;
  - the report includes MSE and correlation at each measured budget.

Input features (defaults = the hidden state as is, which is how all earlier checkpoints were trained):
  --hidden-features raw|zscore|off   the hidden state as is, z-scored per dimension, or left out
  --meta level,subject,readability,length (or all)   metadata from bg_meta.py's {dataset}_M_{split}.csv in
      --meta-dir (default --x-dir): MATH level (1 number), MATH subject (7 one-hot columns), readability (Flesch
      reading ease, Flesch-Kincaid grade, Dale-Chall; clipped at the training 1st/99th percentiles) and log prompt
      tokens; filled (median), clipped and z-scored with training statistics
  --meta-norm zscore|raw   metadata normalized as above (default) or as absolute values: level 1-5, subject 0/1,
      readability scores as computed, prompt length in tokens; only unknown values are filled (training median)
All statistics come from the training questions (not the validation or test ones) and are saved in the checkpoint's
config["features"]; bg_allocate.py and bg_plot_labels.py rebuild the same input from it (they need --meta-dir only
if the M files are not next to the X files).

The checkpoint has the keys bg_allocate.py and bg_plot_labels.py load (model_state_dict, config with
input_dim / hidden_dims / output_dim and features), plus W, S, the measured budgets and the train/val/test MSE.

Run in the pred-sched conda env.

Example (train labels with 4 samples in data_bg_7b_s4, test labels with 8 samples in data_bg_7b):
    python bg/bg_train.py --x-dir data_bg_7b/math500_results --y-dir data_bg_7b_s4/math500_results \
        --test-y-dir data_bg_7b/math500_results --out models/mlp_math500_bg_7b_s4.pt
    # with z-scored hidden state and all metadata (bg_meta.py first)
    python bg/bg_train.py --x-dir data_bg_7b/math500_results --y-dir data_bg_7b_s4/math500_results \
        --test-y-dir data_bg_7b/math500_results --hidden-features zscore --meta all \
        --out models/mlp_math500_bg_7b_s4_meta.pt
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

# ---- MLP input features. Identical copies in bg_train.py, bg_allocate.py, bg_plot_labels.py and
# bg_feature_ablation.py. The hidden state is used raw (as before), z-scored per dimension, or left out ("off");
# metadata groups (bg_meta.py's {dataset}_M_{split}.csv) are appended after it, normalized (meta_norm "zscore", the
# default: filled, clipped, z-scored, length as log tokens) or as absolute values (meta_norm "raw": only unknown values
# filled, length as a token count). All statistics come from the training questions and are stored in the
# checkpoint's config["features"], so the same input is rebuilt later.
META_GROUPS = {
    "level": ["level"],
    "subject": ["subject=" + s for s in ("Algebra", "Counting & Probability", "Geometry", "Intermediate Algebra",
                                         "Number Theory", "Prealgebra", "Precalculus")],
    "readability": ["flesch_reading_ease", "grade_level", "dale_chall"],
    "length": ["log_prompt_tokens"],
}
CLIPPED = ("flesch_reading_ease", "grade_level", "dale_chall")  # heavy tails: clipped at the training 1st/99th pct
# Columns that replace their normalized counterparts in raw metadata: the prompt length as a token count, not its log
RAW_COLUMNS = {"log_prompt_tokens": "prompt_tokens"}


def parse_meta(spec):
    groups = list(META_GROUPS) if spec == "all" else [g for g in spec.split(",") if g]
    bad = [g for g in groups if g not in META_GROUPS]
    if bad:
        raise ValueError(f"Unknown metadata groups {bad}; choose from {list(META_GROUPS)} or 'all'")
    return groups


def load_meta(meta_dir, dataset, split, question_ids):
    path = os.path.join(meta_dir, f"{dataset}_M_{split}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No {path}: run bg/bg_meta.py (bg env) for this feature folder")
    m = pd.read_csv(path).set_index("question_id")
    missing = [q for q in question_ids if q not in m.index]
    if missing:
        raise ValueError(f"{path} has no row for {len(missing)} questions, e.g. {missing[:3]}")
    return m.loc[list(question_ids)]


def meta_columns(m, groups, raw=False):
    """Metadata matrix (NaN where unknown; before filling, clipping and scaling) and its column names. raw: the
    columns of absolute-value metadata (meta_norm "raw"), with RAW_COLUMNS in place of their normalized ones."""
    cols, names = [], []
    for g in groups:
        if g == "subject":
            unknown = sorted(set(m["subject"]) - {n.split("=", 1)[1] for n in META_GROUPS["subject"]})
            if unknown:
                raise ValueError(f"Unknown subjects {unknown}")
        for name in META_GROUPS[g]:
            if raw:
                name = RAW_COLUMNS.get(name, name)
            if name.startswith("subject="):
                v = (m["subject"] == name.split("=", 1)[1]).astype(float)
            elif name == "log_prompt_tokens":
                v = np.log(m["prompt_tokens"].astype(float))
            else:
                v = m[name].astype(float)
            cols.append(np.asarray(v, dtype=float))
            names.append(name)
    return (np.stack(cols, axis=1) if cols else np.zeros((len(m), 0))), names


def fit_features(X, M, names, hidden, meta_norm="zscore"):
    """Normalization spec from the training questions only (X: hidden states, M: meta_columns of the same rows, made
    with raw=True for meta_norm "raw")."""
    if hidden not in ("raw", "zscore", "off"):
        raise ValueError(f"hidden must be raw, zscore or off, not {hidden!r}")
    if meta_norm not in ("zscore", "raw"):
        raise ValueError(f"meta_norm must be zscore or raw, not {meta_norm!r}")
    if hidden == "off" and not names:
        raise ValueError("No input left: the hidden state is off and no metadata is used")
    groups = [g for g in META_GROUPS if any(n in names or RAW_COLUMNS.get(n) in names for n in META_GROUPS[g])]
    spec = {"hidden": hidden, "meta": groups, "meta_columns": list(names), "meta_stats": []}
    if meta_norm == "raw":
        spec["meta_norm"] = "raw"  # no key = "zscore", as in every checkpoint made before raw metadata existed
    if hidden == "zscore":
        spec["hidden_mean"] = X.mean(0).astype(float).tolist()
        spec["hidden_std"] = np.maximum(X.std(0), 1e-6).astype(float).tolist()
    for j, name in enumerate(names):
        if name.startswith("subject="):  # one-hot, kept as 0/1
            spec["meta_stats"].append({"fill": 0.0, "lo": None, "hi": None, "mean": 0.0, "std": 1.0})
            continue
        v = M[:, j]
        fill = float(np.nanmedian(v))  # e.g. the MATH level "?"
        if meta_norm == "raw":  # absolute values: only the unknown ones are filled
            spec["meta_stats"].append({"fill": fill, "lo": None, "hi": None, "mean": 0.0, "std": 1.0})
            continue
        v = np.where(np.isnan(v), fill, v)
        lo, hi = (float(np.percentile(v, 1)), float(np.percentile(v, 99))) if name in CLIPPED else (None, None)
        if lo is not None:
            v = np.clip(v, lo, hi)
        spec["meta_stats"].append({"fill": fill, "lo": lo, "hi": hi, "mean": float(v.mean()),
                                   "std": float(max(v.std(), 1e-6))})
    return spec


def apply_features(X, M, spec):
    """MLP input [hidden state (raw, z-scored or left out), metadata (normalized, or absolute values)], float32."""
    parts = []
    if spec["hidden"] == "raw":
        parts.append(X)
    elif spec["hidden"] == "zscore":
        parts.append((X - np.asarray(spec["hidden_mean"], dtype=np.float32))
                     / np.asarray(spec["hidden_std"], dtype=np.float32))
    for j, st in enumerate(spec["meta_stats"]):
        v = np.where(np.isnan(M[:, j]), st["fill"], M[:, j])
        if st["lo"] is not None:
            v = np.clip(v, st["lo"], st["hi"])
        parts.append(((v - st["mean"]) / st["std"]).astype(np.float32)[:, None])
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1).astype(np.float32)


def features_for(X, spec, meta_dir, dataset, split, question_ids):
    """Rebuild a checkpoint's MLP input for these questions (spec None = old checkpoint: raw hidden state)."""
    if spec is None:
        return X
    M = np.zeros((len(X), 0))
    if spec["meta"]:
        M, names = meta_columns(load_meta(meta_dir, dataset, split, question_ids), spec["meta"],
                                raw=spec.get("meta_norm") == "raw")
        if names != spec["meta_columns"]:
            raise ValueError(f"Metadata columns {names} differ from the checkpoint's {spec['meta_columns']}")
    return apply_features(X, M, spec)
# ---- end of MLP input features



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
    parser.add_argument("--hidden-features", default="raw", choices=["raw", "zscore", "off"],
                        help="The hidden state as is (default, as all earlier checkpoints), z-scored per dimension "
                             "with training statistics, or left out (metadata only)")
    parser.add_argument("--meta", default="", help="Metadata groups to append: comma-separated from level, subject, "
                                                   "readability, length, or 'all' (default: none)")
    parser.add_argument("--meta-dir", default=None, help="Folder with {dataset}_M_{split}.csv (default: --x-dir)")
    parser.add_argument("--meta-norm", default="zscore", choices=["zscore", "raw"],
                        help="Metadata normalized (default: unknown values filled with the training median, "
                             "readability clipped at the training 1st/99th percentiles, z-scored, length as log "
                             "tokens) or as absolute values (raw: only unknown values filled, length as tokens)")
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


def train_mlp(Xtr, Ytr, Xval, Yval, hidden_dim, lr, weight_decay, batch_size, epochs, patience, device, log=print):
    """Adam on MSE; keeps the weights of the epoch with the best validation MSE (copied in bg_feature_ablation.py)."""
    model = MLP(input_dim=Xtr.shape[1], hidden_dim=hidden_dim, output_dim=Ytr.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    best = (float("inf"), 0, None)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(Xtr), device=device)
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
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
        log(f"Epoch {epoch:3d}: train {total / len(Xtr):.4f}  val {val_loss:.4f}" + ("  *" if best[1] == epoch else ""))
        if epoch - best[1] >= patience:
            break
    model.load_state_dict(best[2])
    model.eval()
    return model, best[0], best[1]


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

    # Input features; normalization statistics from the training questions only
    groups = parse_meta(args.meta)
    meta_dir = args.meta_dir or args.x_dir
    names, M = [], {}
    for name, d, split in (("train", train, args.train_split), ("test", test, args.test_split)):
        if d is None:
            continue
        if groups:
            M[name], names = meta_columns(load_meta(meta_dir, args.dataset, split, d["ids"]), groups,
                                          raw=args.meta_norm == "raw")
        else:
            M[name] = np.zeros((len(d["X"]), 0))
    spec =fit_features(train["X"][tr_idx], M["train"][tr_idx], names, args.hidden_features, args.meta_norm)
    train["X"] = apply_features(train["X"], M["train"], spec)
    if test is not None:
        test["X"] = apply_features(test["X"], M["test"], spec)
    if args.hidden_features != "raw" or groups:
        print(f"Input: hidden state {args.hidden_features}"
              + (f" + metadata ({'absolute values' if args.meta_norm == 'raw' else 'normalized'}) {', '.join(names)}"
                 if names else "") + f" ({train['X'].shape[1]} dims)")

    Xtr, Ytr = torch.tensor(train["X"][tr_idx], device=device), torch.tensor(train["Y"][tr_idx], device=device)
    Xval, Yval = torch.tensor(train["X"][val_idx], device=device), torch.tensor(train["Y"][val_idx], device=device)
    print(f"Training on {len(tr_idx)} questions, picking the epoch on {len(val_idx)} held-out training questions")

    model, best_val, best_epoch = train_mlp(Xtr, Ytr, Xval, Yval, args.hidden_dim, args.lr, args.weight_decay,
                                            args.batch_size, args.epochs, args.patience, device)
    print(f"Best validation MSE {best_val:.4f} at epoch {best_epoch}")

    # Report: model vs predicting the mean training curve, overall and at each measured budget
    train_means = train["Y"][tr_idx].mean(0)
    sets = {"train": (train["X"][tr_idx], train["Y"][tr_idx]), "val": (train["X"][val_idx], train["Y"][val_idx])}
    if test is not None:
        sets["test"] = (test["X"], test["Y"])
    preds, report = {}, {}
    print("\nMSE        model   mean-curve baseline")
    for name, (X, Y) in sets.items():
        with torch.no_grad():
            preds[name] = model(torch.tensor(X, device=device)).cpu().numpy()
        report[f"{name}_mse"] = mse(preds[name], Y)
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
            "best_epoch": best_epoch, "best_val_mse": best_val, "lr": args.lr, "weight_decay": args.weight_decay,
            "batch_size": args.batch_size, "seed": args.seed, "features": spec, "meta_dir": meta_dir if groups else None,
            "report": report,
        },
    }, args.out)
    print(f"\nSaved {args.out} (use bg/bg_allocate.py --dataset {args.dataset} --mlp-path {args.out})")


if __name__ == "__main__":
    main()
