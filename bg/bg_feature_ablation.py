'''
Which MLP input predicts the accuracy-vs-thinking-budget curves best? Trains each input variant with several learning
rates and seeds on the CPU and scores it without any generation, so a better predictor can be found before GPU runs.

Variants (A is the input of all earlier checkpoints; groups a dataset lacks are skipped, e.g. GSM8K has no level or
subject):
  A              hidden state as is
  B              hidden state z-scored per dimension
  C              B + all metadata (level, subject, readability, length; bg_meta.py)
  C-<group>      C without one metadata group (what that group adds given the others)
  D              metadata only (no hidden state)
  E              A + all metadata as absolute values (nothing normalized: level 1-5, subject 0/1, readability
                 scores as computed, prompt length in tokens; only the unknown MATH level is filled)

Each run is bg_train.py's training (same data loading, 10% validation split, Adam on MSE, early stopping on the
validation MSE, same seeding; the functions are copies) with the input built by the same feature code as bg_train.py.
Scores on the test questions:
  test MSE, and Pearson r at each measured budget (averaged)
  label preview of the allocation: exact knapsack on the predicted curves in batches of 64 questions in file order (as
    bg_allocate.py --method exact and bg_plot_labels.py), scored on the true test labels; gain = allocated - uniform
    accuracy at the same average budget, in points; the primary score is the mean gain over --primary budgets

Choices are made without the test set: each variant's learning rate is the one with the lowest mean validation MSE over
the seeds. Contrasts between variants use the per-question allocated accuracy (mean over seeds and primary budgets),
with a paired bootstrap over test questions for the 95% interval, and count the seeds where the difference has the
same sign (each seed has the same validation split and initial seed in every variant).

Output in --out-dir: {tag}_runs.csv (one row per variant, learning rate and seed), {tag}_summary.txt (also printed)
and {tag}_per_question.npz (the per-question scores behind the contrasts).

Run in the pred-sched env; CPU (about 15-30 s per run).

Example (Qwen3-8B, MATH-500; bg_meta.py first):
    python bg/bg_feature_ablation.py --dataset math500 --x-dir data_bg_qwen3_8b/math500_results \
        --y-dir data_bg_qwen3_8b_s4/math500_results --test-y-dir data_bg_qwen3_8b/math500_results \
        --tag qwen3_8b_math500
'''

import argparse
import contextlib
import copy
import glob
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(1, REPO_ROOT)

from mlp import MLP  # noqa: E402  (the predictor class bg_train.py saves)

DATASET_NAMES = {"math500": "MATH-500", "gsm8k": "GSM8K"}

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


def variants_for(dataset):
    '''{variant: (hidden-state input, metadata groups, metadata normalization)}.'''
    groups = ["level", "subject", "readability", "length"] if dataset == "math500" else ["readability", "length"]
    v = {"A": ("raw", [], "zscore"), "B": ("zscore", [], "zscore"), "C": ("zscore", groups, "zscore")}
    for g in groups:
        v[f"C-{g}"] = ("zscore", [h for h in groups if h != g], "zscore")
    v["D"] = ("off", groups, "zscore")
    v["E"] = ("raw", groups, "raw")
    return v


# Planned contrasts: (variant, reference, what the difference measures)
def contrasts_for(variants):
    c = [("B", "A", "z-scoring the hidden state"), ("C", "B", "adding all metadata"), ("C", "A", "both"),
         ("D", "A", "metadata alone vs hidden state alone"),
         ("E", "A", "adding absolute-value metadata to the raw hidden state"),
         ("E", "C", "nothing normalized vs hidden state and metadata normalized")]
    c += [("C", v, f"{v[2:]} given the other metadata") for v in variants if v.startswith("C-")]
    return [x for x in c if x[0] in variants and x[1] in variants]


def parse_args():
    p = argparse.ArgumentParser(description="Compare MLP input variants on the labels (CPU, no generation)")
    p.add_argument("--dataset", required=True, choices=sorted(DATASET_NAMES))
    p.add_argument("--x-dir", required=True)
    p.add_argument("--y-dir", required=True, help="Training labels")
    p.add_argument("--test-y-dir", required=True, help="Test labels")
    p.add_argument("--meta-dir", default=None, help="Folder with {dataset}_M_{split}.csv (default: --x-dir)")
    p.add_argument("--variants", default=None, help="Comma-separated subset (default: all for the dataset)")
    p.add_argument("--lrs", default="1e-3,3e-4,1e-4")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--budgets", default="128,256,384,512,768,1024,1536,2048", help="Label-preview budgets")
    p.add_argument("--primary", default="256,384,512,768,1024,1536", help="Budgets averaged in the primary score")
    p.add_argument("--alloc-batch-size", type=int, default=64)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--tag", required=True, help="Output name, e.g. qwen3_8b_math500")
    p.add_argument("--out-dir", default="results/feature_ablation")
    return p.parse_args()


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


def batched(fn, curves, budget, W, batch_size):
    return np.concatenate([np.asarray(fn(curves[i:i + batch_size], budget, W=W))
                           for i in range(0, len(curves), batch_size)])


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    device = "cpu"
    t0 = time.time()
    variants = variants_for(args.dataset)
    if args.variants:
        keep = args.variants.split(",")
        bad = [v for v in keep if v not in variants]
        if bad:
            raise SystemExit(f"Unknown variants {bad}; choose from {list(variants)}")
        variants = {v: variants[v] for v in keep}
    lrs = [float(x) for x in args.lrs.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    budgets = [int(b) for b in args.budgets.split(",")]
    primary = [int(b) for b in args.primary.split(",")]
    if not set(primary) <= set(budgets):
        raise SystemExit("--primary budgets must be among --budgets")
    meta_dir = args.meta_dir or args.x_dir

    with contextlib.redirect_stdout(io.StringIO()):
        train = load_split(args.x_dir, args.y_dir, args.dataset, "train")
        test = load_split(args.x_dir, args.test_y_dir, args.dataset, "test")
    if train is None or test is None:
        raise SystemExit("Missing X or Y files")
    # Test questions in file order, so the allocation batches of 64 are the eval's batches
    order = np.argsort([int(q.rsplit("_", 1)[1]) for q in test["ids"]], kind="stable")
    test = {"ids": [test["ids"][i] for i in order], "X": test["X"][order], "Y": test["Y"][order],
            "budgets": test["budgets"]}
    measured = train["budgets"]
    K = train["Y"].shape[1]
    W = measured[-1] // K
    if test["budgets"] != measured:
        raise SystemExit("Train and test labels use different budget grids")
    all_groups = sorted({g for _, gs, _ in variants.values() for g in gs}, key=list(META_GROUPS).index)
    m_train = load_meta(meta_dir, args.dataset, "train", train["ids"])
    m_test = load_meta(meta_dir, args.dataset, "test", test["ids"])
    names_all = meta_columns(m_train, all_groups)[1]  # group membership is read from these (normalized) names
    # Metadata columns of every group used, for each normalization a variant uses: (train, test, column names), the
    # columns in the same order in both (RAW_COLUMNS swap one column for another)
    meta = {norm: (*(meta_columns(m, all_groups, raw=norm == "raw")[0] for m in (m_train, m_test)),
                   meta_columns(m_train, all_groups, raw=norm == "raw")[1])
            for norm in {mn for _, _, mn in variants.values()}}
    Ytest = test["Y"].astype(float)
    n = len(Ytest)
    uniform = {B: float(Ytest[:, B // W - 1].mean()) for B in budgets}
    oracle = {B: float(Ytest[np.arange(n), batched(exact_allocation, Ytest, B, W, args.alloc_batch_size) // W - 1]
                       .mean()) for B in budgets}
    print(f"{DATASET_NAMES[args.dataset]}: {len(train['Y'])} train questions, {n} test questions; "
          f"{len(variants)} variants x {len(lrs)} learning rates x {len(seeds)} seeds "
          f"({time.time() - t0:.0f}s loading)")

    rows, scores = [], {}
    for v, (hidden, groups, meta_norm) in variants.items():
        cols = [j for j, name in enumerate(names_all) if any(name in META_GROUPS[g] for g in groups)]
        Mtr, Mte, names_norm = meta[meta_norm]
        names = [names_norm[j] for j in cols]
        for lr in lrs:
            for seed in seeds:
                t1 = time.time()
                rng = np.random.default_rng(seed)  # as bg_train.py: the validation split depends on the seed only
                perm = rng.permutation(len(train["X"]))
                n_val = int(round(args.val_frac * len(perm)))
                val_idx, tr_idx = perm[:n_val], perm[n_val:]
                spec = fit_features(train["X"][tr_idx], Mtr[tr_idx][:, cols], names, hidden, meta_norm)
                Ftr = apply_features(train["X"], Mtr[:, cols], spec)
                Fte = apply_features(test["X"], Mte[:, cols], spec)
                torch.manual_seed(seed)
                with contextlib.redirect_stdout(io.StringIO()):
                    model, best_val, best_epoch = train_mlp(
                        torch.tensor(Ftr[tr_idx]), torch.tensor(train["Y"][tr_idx]),
                        torch.tensor(Ftr[val_idx]), torch.tensor(train["Y"][val_idx]), args.hidden_dim, lr,
                        args.weight_decay, args.batch_size, args.epochs, args.patience, device, log=lambda *a: None)
                with torch.no_grad():
                    P = model(torch.tensor(Fte)).numpy().astype(float)
                rs = []
                for b in measured:
                    p, y = P[:, b // W - 1], Ytest[:, b // W - 1]
                    rs.append(np.corrcoef(p, y)[0, 1] if p.std() > 0 and y.std() > 0 else np.nan)
                row = {"variant": v, "hidden": hidden, "meta": "+".join(groups),
                       "meta_norm": meta_norm if groups else "", "input_dim": Ftr.shape[1], "lr": lr,
                       "seed": seed, "best_epoch": best_epoch, "val_mse": best_val, "test_mse": mse(P, Ytest),
                       "mean_r": float(np.nanmean(rs)), "collapsed": bool(np.isnan(rs).any())}
                per_q = []
                for B in budgets:
                    alloc = batched(exact_allocation, P, B, W, args.alloc_batch_size)
                    got = Ytest[np.arange(n), alloc // W - 1]
                    row[f"gain_B{B}"] = 100 * (got.mean() - uniform[B])
                    if B in primary:
                        per_q.append(got - Ytest[:, B // W - 1])
                row["primary_gain"] = float(np.mean([row[f"gain_B{B}"] for B in primary]))
                scores[(v, lr, seed)] = 100 * np.mean(per_q, axis=0)  # per question, points over uniform
                rows.append(row)
                print(f"  {v:14s} lr {lr:g} seed {seed}: epoch {best_epoch:3d}, val {best_val:.4f}, "
                      f"test {row['test_mse']:.4f}, r {row['mean_r']:.3f}, primary gain {row['primary_gain']:+.2f} pts"
                      f"{'  COLLAPSED' if row['collapsed'] else ''} ({time.time() - t1:.0f}s)", flush=True)

    runs = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.join(args.out_dir, args.tag)
    runs.to_csv(f"{base}_runs.csv", index=False)

    # Learning rate per variant: lowest mean validation MSE over the seeds
    chosen = {v: runs[runs.variant == v].groupby("lr").val_mse.mean().idxmin() for v in variants}
    sel = {v: runs[(runs.variant == v) & (runs.lr == chosen[v])].sort_values("seed") for v in variants}
    q = {v: np.mean([scores[(v, chosen[v], s)] for s in seeds], axis=0) for v in variants}
    np.savez(f"{base}_per_question.npz", question_ids=np.array(test["ids"]),
             **{f"{v}_lr{chosen[v]:g}_seed{s}": scores[(v, chosen[v], s)] for v in variants for s in seeds})

    out = []
    out.append(f"Feature ablation, {DATASET_NAMES[args.dataset]}: features {args.x_dir}, train labels {args.y_dir}, "
               f"test labels {args.test_y_dir}, metadata {meta_dir}")
    out.append(f"{len(train['Y'])} training questions ({len(train['Y']) - int(round(args.val_frac * len(train['Y'])))}"
               f" fit + {int(round(args.val_frac * len(train['Y'])))} validation), {n} test questions; seeds "
               f"{seeds}; learning rates {lrs}, one per variant chosen by mean validation MSE")
    out.append(f"Gains: exact-knapsack allocation on the predicted curves minus uniform, on the true test labels, in "
               f"points; primary = mean over B = {', '.join(map(str, primary))}")
    out.append("")
    out.append("Test labels:  " + "  ".join(f"B{B}: uniform {100 * uniform[B]:.1f}, oracle {100 * oracle[B]:.1f}"
                                            for B in budgets[:4]))
    out.append("              " + "  ".join(f"B{B}: uniform {100 * uniform[B]:.1f}, oracle {100 * oracle[B]:.1f}"
                                            for B in budgets[4:]))
    out.append("")
    hdr = (f"{'variant':14s} {'input':>5s} {'lr':>6s} {'epoch':>5s} {'val MSE':>15s} {'test MSE':>15s} {'mean r':>6s}  "
           + " ".join(f"{'B' + str(B):>6s}" for B in budgets) + f"  {'primary gain':>14s}")
    out.append(hdr)
    for v in variants:
        s = sel[v]
        out.append(f"{v:14s} {int(s.input_dim.iloc[0]):5d} {chosen[v]:6g} {s.best_epoch.mean():5.0f} "
                   f"{s.val_mse.mean():.4f}+-{s.val_mse.std():.4f} {s.test_mse.mean():.4f}+-{s.test_mse.std():.4f} "
                   f"{s.mean_r.mean():6.3f}  " + " ".join(f"{s[f'gain_B{B}'].mean():+6.2f}" for B in budgets)
                   + f"  {s.primary_gain.mean():+6.2f}+-{s.primary_gain.std():.2f}"
                   + ("  (a seed collapsed)" if s.collapsed.any() else ""))
    out.append("(mean+-sd over the seeds at the chosen learning rate)")
    out.append("")
    out.append("Contrasts (primary gain difference, points; 95% paired bootstrap interval over test questions; seeds "
               "with the same sign; test MSE difference)")
    brng = np.random.default_rng(12345)
    boot_idx = brng.integers(0, n, size=(args.bootstrap, n))
    for a, b, what in contrasts_for(variants):
        d = q[a] - q[b]
        lo, hi = np.percentile(d[boot_idx].mean(1), [2.5, 97.5])
        per_seed = [scores[(a, chosen[a], s)].mean() - scores[(b, chosen[b], s)].mean() for s in seeds]
        same = sum(np.sign(x) == np.sign(d.mean()) for x in per_seed)
        dmse = sel[a].test_mse.mean() - sel[b].test_mse.mean()
        verdict = "better" if lo > 0 else ("worse" if hi < 0 else "no clear difference")
        out.append(f"  {a:>14s} - {b:<14s} {d.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]  {same}/{len(seeds)} seeds  "
                   f"test MSE {dmse:+.4f}  {verdict:20s} ({what})")
    out.append(f"\n{len(runs)} runs in {(time.time() - t0) / 60:.0f} min; per-run rows in {base}_runs.csv")
    text = "\n".join(out)
    print("\n" + text)
    with open(f"{base}_summary.txt", "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
