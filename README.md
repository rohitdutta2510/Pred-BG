# Pred-BG: predictive thinking-budget allocation for BudgetGuidance

Step 1 is predictive scheduling: an MLP predicts each question's accuracy-vs-thinking-budget curve from the LLM's
hidden state, and an exact knapsack splits a batch's token pool across its questions. Step 2 is BudgetGuidance: every
question runs with the thinking budget it was given.

The labels are BudgetGuidance's own outcomes. For each training question, BudgetGuidance runs at a grid of thinking
budgets with a few samples each, and the label at a budget is the fraction graded correct. The MLP therefore learns
exactly what the allocator needs: P(correct | question, BudgetGuidance budget b). (reasoning-scheduling's older labels
cut an unguided trace and probe it; on MATH-500 test they give 0.41 at 512 thinking tokens, while BudgetGuidance scores
0.84 at that budget.)

Split out of `~/reasoning-scheduling` (its `bg/` folder plus the files it used) on 2026-11-22; see
[Provenance](#provenance).

## Layout

```
Pred-BG/
  README.md
  mlp.py                 the MLP class (Linear -> ReLU -> Linear -> Sigmoid), shared by bg_train / bg_allocate / plots
  bg/                    all pipeline scripts (table below), including vllm_bg.py, the BudgetGuidance vLLM port
  data/questions/        {math500,gsm8k}/{train,test}.jsonl: the question files (ids "{split}_{i}" = line i)
  data_bg_7b/            R1-Distill-Qwen-7B: features (train+test) and 8-sample test labels, per dataset
  data_bg_7b_s4/         R1-Distill-Qwen-7B: 4-sample train labels
  data_bg_qwen3_8b/      Qwen3-8B: features and 8-sample test labels
  data_bg_qwen3_8b_s4/   Qwen3-8B: 4-sample train labels
  data_bg_32b/           R1-Distill-Qwen-32B: features, 4-sample test and train labels (one folder)
  models/                MLP checkpoints, models/mlp_{dataset}_bg_{model}_s4.pt
  results/               allocation CSVs, eval runs (bg_eval = 7B, bg_eval_qwen3_8b, bg_eval_32b), plots/,
                         feature_ablation/ (MLP input variants compared on the labels)
  logs/                  logs of every label / train / allocation / eval run
  reference/             BudgetGuidance's own greedy uniform runs (vllm = 7B, vllm_32b = 32B), its Qwen3 GPU check
                         and logs, copied from ~/BudgetGuidance/results; bg_compare.py reads them
  verification/          evidence from building the pipeline: vLLM port checks (vllm_bg_verify), Qwen3 port tests and
                         pre-change backups (qwen3_port), smoke test, profiling, speed tests, high-budget simulation,
                         meta_features (tests of the metadata inputs)
  run_scripts/           the run_*.sh files used for the runs so far, copied unchanged. They cd into
                         ~/reasoning-scheduling, so do not rerun them from here; use the commands below
```

Each `data_bg_*/{dataset}_results/` holds `{dataset}_X_{split}_{batch}.csv` (features, 100 questions per file),
`{dataset}_Y_{split}_{batch}.csv` (labels) and `bg_label_settings.json` (the label settings; the folder refuses labels
made with others), and for the metadata inputs `{dataset}_M_{split}.csv` (`bg_meta.py`).

## Scripts

| File | Env | What it does |
|---|---|---|
| `bg/bg_generate.py labels` | bg | BudgetGuidance at each budget of `--budgets` × `--num-samples` → Y files |
| `bg/bg_generate.py eval` | bg | BudgetGuidance with a uniform budget or an allocation CSV → accuracy, tokens |
| `bg/bg_features.py` | bg or pred-sched | last-token hidden state of the BudgetGuidance prompt → X files |
| `bg/bg_meta.py` | bg | question metadata (MATH level and subject, readability, prompt tokens) → M files |
| `bg/bg_train.py` | pred-sched | MLP on X/Y (optionally z-scored hidden state + metadata), epoch picked on held-out train questions → checkpoint |
| `bg/bg_feature_ablation.py` | pred-sched | MLP input variants × learning rates × seeds, scored on the test labels (no generation) |
| `bg/bg_allocate.py` | pred-sched | MLP curves → per-question budgets (exact knapsack, batches of 64) → allocation CSV |
| `bg/bg_report.py` | any | eval runs: accuracy and output tokens, allocated vs uniform |
| `bg/bg_compare.py` | any | pilot check: labels vs BudgetGuidance's greedy uniform runs in `reference/` |
| `bg/bg_plot.py` | pred-sched | eval runs: accuracy vs thinking / output tokens, uniform vs allocated → PNG, PDF, CSV |
| `bg/bg_plot_labels.py` | pred-sched | test labels + MLP: P(correct) vs average budget, uniform vs MLP allocation vs oracle (no generation) |
| `bg/make_plots.sh` | (sets its own) | both plots for 7B MATH-500 + GSM8K and Qwen3-8B MATH-500 → `results/plots/` |
| `bg/vllm_bg.py` | bg | BudgetGuidance for vLLM 0.7.2: Qwen2 (R1-Distill) and Qwen3 BG checkpoints; imported by `bg_generate.py` |

Every script is self-contained apart from `mlp.MLP` and, for `bg_generate.py`, `vllm_bg.py`.

## Environment

Two conda envs and the Hugging Face cache are shared with the other projects; nothing in them is copied here:

- **bg** (`~/miniconda3/envs/bg`): vLLM 0.7.2 (V0 engine) for `bg_generate.py` and `bg_features.py`. Its
  `transformers` is an editable install of BudgetGuidance's patched copy, `~/BudgetGuidance/3rdparty/transformers`,
  so **`~/BudgetGuidance` must stay where it is**. Nothing else in Pred-BG imports from it.
- **pred-sched** (`~/miniconda3/envs/pred-sched`): torch, pandas, matplotlib for `bg_train.py`, `bg_allocate.py` and
  the plots.
- Models load from the HF cache with `HF_HUB_OFFLINE=1`: `senfu/DeepSeek-R1-Distill-Qwen-7B-BG`,
  `senfu/DeepSeek-R1-Distill-Qwen-32B-BG`, `senfu/Qwen3-8B-BG`, and the base models/tokenizers.

Inside a GPU job:
```bash
E=~/miniconda3/envs/bg
export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"   # else python is /usr/bin/python / vLLM's zmq breaks
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton   # node-local, off NFS
mkdir -p "$TRITON_CACHE_DIR"
cd ~/Pred-BG
PS=~/miniconda3/envs/pred-sched/bin/python                                 # for bg_train.py, bg_allocate.py, plots
```

## Settings that must match between labels and eval

Both modes of `bg_generate.py` share one code path. Keep these flags the same in both: `--model`, `--tokenizer`,
`--prompt-suffix`, `--temperature` (0.6), `--top-p` (0.95), `--answer-tokens` (4096; `max_tokens = budget + 4096`).

- **Prompt:** the tokenizer's chat template with problem + BudgetGuidance's suffix ("Please reason step by step, and
  put your final answer within \boxed{}."), ending in `<think>\n` (appended when the template lacks it, as Qwen3's
  does). `bg_features.py` builds the same token ids.
- **Thinking tokens:** the generated tokens before the first `</think>` (all of them if it never appears). Output
  tokens: everything generated. The budget is soft (BudgetGuidance steers towards it); the answer cap is hard.
- **Grading:** BudgetGuidance's `grade()`, i.e. the last `\boxed{}` after `</think>`, checked with math_verify. On
  BudgetGuidance's stored MATH-500 runs (B512, B1024) it reproduces the stored grades for 1000/1000 answers. The
  MATH-500 test file is HuggingFaceH4/MATH-500, same order and answers.
- **Length cap:** a capped output is graded as it stands, as BudgetGuidance's script does.

Each label folder keeps a `bg_label_settings.json` and refuses labels made with other settings. Each eval run records
its settings in `{name}.json`.

Two differences from BudgetGuidance's own runs (`reference/`):
- Those decode greedily with a 32,768-token cap. Compare allocations only with uniform runs from `bg_generate.py eval`.
- With temperature > 0, the vLLM port also applies temperature/top-p on guided steps; HF BudgetGuidance does not.
  Labels and eval both go through vLLM, so they agree with each other.

## Status (2026-11-22)

| Model, dataset | Labels (test / train) | MLP | Eval runs (thinking budget B) |
|---|---|---|---|
| R1-7B, MATH-500 | 500 × 8 / 6,000 × 4 | `mlp_math500_bg_7b_s4.pt` | uniform 128–4096, allocated 128–3072 (`results/bg_eval`) |
| R1-7B, GSM8K | 1,319 × 8 / 6,000 × 4 | `mlp_gsm8k_bg_7b_s4.pt` | uniform 128–4096, allocated 128–3072 (`results/bg_eval`) |
| Qwen3-8B, MATH-500 | 500 × 8 / 6,000 × 4 | `mlp_math500_bg_qwen3_8b_s4.pt` | uniform 128–4096, allocated 128–2560 (`results/bg_eval_qwen3_8b`) |
| Qwen3-8B, GSM8K | 1,319 × 8 / 6,000 × 4 | `mlp_gsm8k_bg_qwen3_8b_s4.pt` (`--lr 1e-4`) | uniform and allocated 128–1536 (`results/bg_eval_qwen3_8b`) |
| R1-32B, MATH-500 | 500 × 4 / 951 of 2,000 × 4 (features done) | – | – |
| R1-32B, GSM8K | not started | – | – |

Budgets in the eval runs: 128, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072 (and uniform 4096).

## Pipeline (worked example: R1-Distill-Qwen-7B on MATH-500)

**0. Pilot: test batch 0 (100 questions), part of step 2 anyway**
```bash
python bg/bg_generate.py labels --split test --batch_idx 0 --y-stem data_bg_7b 2>&1 | tee logs/bg_labels_test_0.log
python bg/bg_compare.py --y-dir data_bg_7b/math500_results
```
Check the throughput (progress lines: tok/s, questions per minute), the capped share per budget (closing table), and
that the mean label is close to BudgetGuidance's greedy accuracy at 512/768/1024 on the same questions (close, not
equal: sampling vs greedy).

Pilot result (2026-11-17): 51 min per 100 questions on one H100 (4.5K tok/s, 138K tokens per question). Labels match
BudgetGuidance greedy at 512 (0.844 vs 0.850, median thinking 515 vs 514) and sit 3–5 points lower at 768/1024,
because the answer cap cuts the 8–11% of answers that run past budget + 4,096 tokens. Curves are flat (0.79 at 64
thinking tokens, 0.89 at 4,096): BudgetGuidance bounds only the thinking section, and the model keeps reasoning after
`</think>`.

Train labels use 4 samples on 6,000 questions (same cost as 8 samples on 3,000; sampling noise is only ~7% of the
label variance at 8 samples); test labels use 8 samples.

**1. Features (minutes)**
```bash
python bg/bg_features.py --split train --batch_idx 0-59 --x-stem data_bg_7b
python bg/bg_features.py --split test  --batch_idx 0-4  --x-stem data_bg_7b
```
The last-layer hidden state at the last prompt token (the `\n` after `<think>`), from the base model in fp32 (the
BudgetGuidance checkpoint holds the same weights). The bg and pred-sched envs give bit-identical features. The bg env's
transformers prints "Some weights ... newly initialized: alpha_head, encoder...": that is BudgetGuidance's predictor
head, which plain forward passes don't use.

**2. Labels (about 15 h on two GPUs)**
```bash
# GPU 0: test 1-4, then train 34-59
(CUDA_VISIBLE_DEVICES=0 python bg/bg_generate.py labels --split test --batch_idx 1-4 --y-stem data_bg_7b \
   && CUDA_VISIBLE_DEVICES=0 python bg/bg_generate.py labels --split train --batch_idx 34-59 --num-samples 4 \
        --y-stem data_bg_7b_s4) > logs/bg_labels_gpu0.log 2>&1 &
# GPU 1: train 0-33
CUDA_VISIBLE_DEVICES=1 python bg/bg_generate.py labels --split train --batch_idx 0-33 --num-samples 4 \
    --y-stem data_bg_7b_s4 > logs/bg_labels_gpu1.log 2>&1 &
wait
```
A killed run resumes with the same command: finished questions are skipped, unfinished ones rerun whole. Two processes
may share a label folder as long as their `--batch_idx` ranges don't overlap. Defaults: budgets
64,128,256,512,768,1024,1536,2048,3072,4096; labels interpolated onto 64, 128, …, 4096 (`--W 64`, 64 points).

**3. Train the MLP (train labels from `data_bg_7b_s4`, test labels from `data_bg_7b`)**
```bash
$PS bg/bg_train.py --x-dir data_bg_7b/math500_results --y-dir data_bg_7b_s4/math500_results \
    --test-y-dir data_bg_7b/math500_results --out models/mlp_math500_bg_7b_s4.pt 2>&1 | tee logs/bg_train_s4.log
```
10% of the training questions pick the epoch; the test split is only reported. Test MSE has a floor of about 0.006
from sampling noise in the 8-sample test labels.

*Metadata inputs (optional, MATH so far).* `bg_meta.py` writes the raw metadata next to the features; `bg_train.py
--hidden-features zscore --meta all` (or a subset of `level,subject,readability,length`) z-scores the hidden state and
appends the metadata: MATH level (1 number), subject (7 one-hot columns), Flesch reading ease, Flesch-Kincaid grade and
Dale-Chall (clipped at the training 1st/99th percentiles), log prompt tokens. Every statistic comes from the training
questions and is saved in the checkpoint, so `bg_allocate.py` and `bg_plot_labels.py` rebuild the same input. Compare
variants first with `bg_feature_ablation.py` (CPU, label preview only):
```bash
python bg/bg_meta.py --dataset math500 --x-stem data_bg_7b          # bg env
$PS bg/bg_feature_ablation.py --dataset math500 --x-dir data_bg_7b/math500_results \
    --y-dir data_bg_7b_s4/math500_results --test-y-dir data_bg_7b/math500_results --tag r1_7b_math500
```
It trains A (hidden state as is), B (z-scored), C (B + all metadata), C minus each group, and D (metadata only) with 3
learning rates × 3 seeds, picks each variant's learning rate on the validation MSE, and reports test MSE, correlation,
the allocation gain over uniform on the test labels, and paired contrasts with bootstrap intervals
(`results/feature_ablation/{tag}_summary.txt`). Tests: `verification/meta_features/`.

**4. Allocate (batches of 64 questions sharing 64 × B tokens; each question 64–4096)**
```bash
$PS bg/bg_allocate.py --dataset math500 --x-dir data_bg_7b/math500_results --mlp-path models/mlp_math500_bg_7b_s4.pt \
    --budgets 128,256,384,512 --y-dir data_bg_7b/math500_results --method exact --tag bg_7b_s4
```
This writes `results/math500_test_allocation_bg_7b_s4.csv` (column `tokens_exact_B{B}` per budget). W comes from the
checkpoint. With `--y-dir`, it also prints the accuracy simulated from the test labels, a free preview of step 5;
`bg/bg_plot_labels.py` draws that preview for every budget.

**5. Run BudgetGuidance: uniform vs allocated (15–25 min per run on one GPU)**
```bash
for B in 128 256 384 512 768 1024; do
  python bg/bg_generate.py eval --budget $B
done
for B in 128 256 384 512; do
  python bg/bg_generate.py eval --allocation-csv results/math500_test_allocation_bg_7b_s4.csv \
      --column tokens_exact_B$B --name math500_test_bg_7b_s4_exact_B$B
done
```
Outputs go to `results/bg_eval/{name}.csv` (per question) and `{name}.json` (settings + summary). Each question gets 4
samples (`--num-samples`). Uniform runs without an allocated partner are the reference for "same accuracy with fewer
tokens". Eval runs never resume: the questions still running at a kill are the long ones, and rerunning only those
biases accuracy upward. An existing `{name}.json` (finished or not) makes the run refuse to start; rerun a cut-off run
with `--overwrite`, never a finished one. The two loops can run on separate GPUs at once.

Higher budgets use a separate allocation CSV, e.g. `--budgets 1536,2048,2560,3072 --tag bg_7b_s4_xhi` and evals named
`math500_test_bg_7b_s4_exact_B$B` as above (allocation is capped at 4096 per question, so the average must stay
below 4096).

**6. Report and plots**
```bash
python bg/bg_report.py --eval-dir results/bg_eval | tee results/bg_eval/report.txt
bash bg/make_plots.sh
```
The report gives, for every run, accuracy ± SE, mean thinking tokens, mean output tokens and capped share; then each
allocated run vs uniform at the same budget, paired on questions; then the cheapest uniform run at least as accurate
as each allocated run.

## Other models and datasets

Same experiment, label budgets, sampling and answer cap. Every command for a model other than R1-7B must carry its
model flags; without them it silently runs the 7B model (`bg_report.py` prints the model in each section header).
```bash
MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"
M32="--model senfu/DeepSeek-R1-Distill-Qwen-32B-BG --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
V32="--gpu-memory-utilization 0.95 --max-num-seqs 64"   # 32B: more KV cache, fewer preemptions (0.90 if startup OOMs)
```

| | Test labels | Train labels | Features | Eval folder |
|---|---|---|---|---|
| R1-7B GSM8K | 1,319 (batches 0–13), 8 samples, `data_bg_7b` | 6,000 (0–59), 4 samples, `data_bg_7b_s4` | fp32, base 7B | `results/bg_eval` |
| Qwen3-8B MATH / GSM8K | 500 (0–4) / 1,319 (0–13), 8 samples, `data_bg_qwen3_8b` | 6,000 (0–59), 4 samples, `data_bg_qwen3_8b_s4` | fp32, `Qwen/Qwen3-8B` | `results/bg_eval_qwen3_8b` |
| R1-32B MATH | 500 (0–4), 4 samples, `data_bg_32b` | 2,000 (0–19), 4 samples, `data_bg_32b` | bf16, the 32B BG checkpoint | `results/bg_eval_32b` |
| R1-32B GSM8K | 500 of 1,319 (0–4), 4 samples, `data_bg_32b` | 2,000 (0–19), 4 samples, `data_bg_32b` | same | `results/bg_eval_32b` |

All GSM8K commands need `--dataset gsm8k` (bg_generate, bg_features, bg_train, bg_allocate); without it they run
MATH-500.

**R1-7B on GSM8K**
```bash
python bg/bg_features.py --dataset gsm8k --split test  --batch_idx 0-13 --x-stem data_bg_7b
python bg/bg_features.py --dataset gsm8k --split train --batch_idx 0-59 --x-stem data_bg_7b
python bg/bg_generate.py labels --dataset gsm8k --split test --batch_idx 0-13 --y-stem data_bg_7b \
    2>&1 | tee -a logs/bg_labels_gsm8k_7b_test.log
python bg/bg_generate.py labels --dataset gsm8k --split train --batch_idx 0-59 --num-samples 4 --y-stem data_bg_7b_s4 \
    2>&1 | tee -a logs/bg_labels_gsm8k_7b_train.log
$PS bg/bg_train.py --dataset gsm8k --x-dir data_bg_7b/gsm8k_results --y-dir data_bg_7b_s4/gsm8k_results \
    --test-y-dir data_bg_7b/gsm8k_results --out models/mlp_gsm8k_bg_7b_s4.pt 2>&1 | tee logs/bg_train_gsm8k_7b.log
$PS bg/bg_allocate.py --dataset gsm8k --x-dir data_bg_7b/gsm8k_results --mlp-path models/mlp_gsm8k_bg_7b_s4.pt \
    --budgets 128,256,384,512,768,1024 --y-dir data_bg_7b/gsm8k_results --method exact --tag bg_7b_s4 \
    2>&1 | tee logs/bg_allocate_gsm8k_7b.log
for B in 128 256 384 512 768 1024; do
  python bg/bg_generate.py eval --dataset gsm8k --allocation-csv results/gsm8k_test_allocation_bg_7b_s4.csv \
      --column tokens_exact_B$B --name gsm8k_test_bg_7b_s4_exact_B$B
  python bg/bg_generate.py eval --dataset gsm8k --budget $B
done 2>&1 | tee logs/bg_eval_gsm8k_7b.log
python bg/bg_report.py --eval-dir results/bg_eval | tee results/bg_eval/report.txt
```

**Qwen3-8B on MATH-500** (for GSM8K add `--dataset gsm8k`, use test batches 0–13 and the `gsm8k_` names)
```bash
python bg/bg_features.py --split test  --batch_idx 0-4  --x-stem data_bg_qwen3_8b --model Qwen/Qwen3-8B
python bg/bg_features.py --split train --batch_idx 0-59 --x-stem data_bg_qwen3_8b --model Qwen/Qwen3-8B
python bg/bg_generate.py labels $MQ3 --split test --batch_idx 0-4 --y-stem data_bg_qwen3_8b \
    2>&1 | tee -a logs/bg_labels_math_qwen3_test.log
python bg/bg_generate.py labels $MQ3 --split train --batch_idx 0-59 --num-samples 4 --y-stem data_bg_qwen3_8b_s4 \
    2>&1 | tee -a logs/bg_labels_math_qwen3_train.log
$PS bg/bg_train.py --x-dir data_bg_qwen3_8b/math500_results --y-dir data_bg_qwen3_8b_s4/math500_results \
    --test-y-dir data_bg_qwen3_8b/math500_results --out models/mlp_math500_bg_qwen3_8b_s4.pt \
    2>&1 | tee logs/bg_train_math_qwen3.log
$PS bg/bg_allocate.py --dataset math500 --x-dir data_bg_qwen3_8b/math500_results \
    --mlp-path models/mlp_math500_bg_qwen3_8b_s4.pt --budgets 128,256,384,512,768,1024 \
    --y-dir data_bg_qwen3_8b/math500_results --method exact --tag bg_qwen3_8b_s4 2>&1 | tee logs/bg_allocate_math_qwen3.log
for B in 128 256 384 512 768 1024; do
  python bg/bg_generate.py eval $MQ3 --allocation-csv results/math500_test_allocation_bg_qwen3_8b_s4.csv \
      --column tokens_exact_B$B --name math500_test_bg_qwen3_8b_s4_exact_B$B --out-dir results/bg_eval_qwen3_8b
  python bg/bg_generate.py eval $MQ3 --budget $B --out-dir results/bg_eval_qwen3_8b
done 2>&1 | tee logs/bg_eval_math_qwen3.log
python bg/bg_report.py --eval-dir results/bg_eval_qwen3_8b | tee results/bg_eval_qwen3_8b/report.txt
```

**R1-32B on MATH-500** (`$M32 $V32` on every vLLM command; GSM8K: add `--dataset gsm8k`, features for test 0–13)
```bash
python bg/bg_features.py --split test  --batch_idx 0-4  --x-stem data_bg_32b $M32 --dtype bfloat16
python bg/bg_features.py --split train --batch_idx 0-19 --x-stem data_bg_32b $M32 --dtype bfloat16
python bg/bg_generate.py labels $M32 $V32 --split test --batch_idx 0-4 --num-samples 4 --y-stem data_bg_32b \
    2>&1 | tee -a logs/bg_labels_math_32b_test.log
python bg/bg_compare.py --y-dir data_bg_32b/math500_results --bg-results "reference/vllm_32b/math500_test_budget*.json"
python bg/bg_generate.py labels $M32 $V32 --split train --batch_idx 0-19 --num-samples 4 --y-stem data_bg_32b \
    2>&1 | tee -a logs/bg_labels_math_32b_train.log
$PS bg/bg_train.py --x-dir data_bg_32b/math500_results --y-dir data_bg_32b/math500_results \
    --out models/mlp_math500_bg_32b_s4.pt 2>&1 | tee logs/bg_train_math_32b.log
$PS bg/bg_allocate.py --dataset math500 --x-dir data_bg_32b/math500_results --mlp-path models/mlp_math500_bg_32b_s4.pt \
    --budgets 128,256,384,512,768,1024 --y-dir data_bg_32b/math500_results --method exact --tag bg_32b_s4 \
    2>&1 | tee logs/bg_allocate_math_32b.log
for B in 128 256 384 512 768 1024; do
  python bg/bg_generate.py eval $M32 $V32 --allocation-csv results/math500_test_allocation_bg_32b_s4.csv \
      --column tokens_exact_B$B --name math500_test_bg_32b_s4_exact_B$B --out-dir results/bg_eval_32b
  python bg/bg_generate.py eval $M32 $V32 --budget $B --out-dir results/bg_eval_32b
done 2>&1 | tee logs/bg_eval_math_32b.log
python bg/bg_report.py --eval-dir results/bg_eval_32b | tee results/bg_eval_32b/report.txt
```
The 32B features come from the BG checkpoint in bf16 (fp32 does not fit one H100 and the base 32B weights are not
cached). The 32B model has room for only ~60–80K tokens of KV cache on one H100, so it runs far fewer sequences at
once than 7B (~900–950 tok/s): hence fewer training questions and 4-sample test labels. For 32B GSM8K the test labels
cover 500 of the 1,319 test questions; they feed only the test MSE and the simulated allocation, while the allocation
and evals cover all 1,319.

## Model notes

- **Qwen3-8B port.** vLLM 0.7.2 has no Qwen3 model, so `bg/vllm_bg.py` has `Qwen3BGForCausalLM`: Qwen3's decoder
  differs from Qwen2's only in attention (no q/k/v bias; RMSNorm over each head of q and k before RoPE). `make_llm`
  picks the class from the checkpoint's `model_type`, so the R1-Distill checkpoints run as before. GPU check
  (2026-11-20): HF thinking 1,036 tokens at budget 1000; vLLM vs HF same top token 32/32 (median |Δlogp| 0.29).
- **Qwen3 prompt.** Guidance starts at the first generated token. Qwen3's template ends with
  `<|im_start|>assistant\n`, and the guided model then emits `</think>` at once, so the prompt builders append
  `<think>\n` (as in BudgetGuidance's training data). R1 prompt ids are unchanged.
- **Qwen3 tokenizer.** The checkpoint's own tokenizer does not load (`NoTruncationTokenizer`); use `Qwen/Qwen3-8B`.
- **Qwen3 features** come from `Qwen/Qwen3-8B` in fp32 (its weights match the BG checkpoint's base weights). Hidden
  size 4096 (R1-7B 3584, R1-32B 5120); the MLP input follows the features.
- **KV cache.** Qwen3-8B needs ~147 KB per token vs ~57 KB for R1-7B, so long budgets cause KV-cache preemptions
  (warnings in the logs). They cost speed only: the guidance state is recomputed from the generated tokens
  (bookkeeping checked exact under preemption, `verification/vllm_bg_verify`).
- **Qwen3 GSM8K MLP: train with `--lr 1e-4`.** 81% of its training questions are correct at every budget, and at the
  default `--lr 1e-3` the sigmoid output saturates at 1.0 in the first epoch (two seeds tried): every prediction is
  1.000, Pearson r is nan, the MSE is worse than the mean-curve baseline, and the knapsack ties and gives every
  question 64 tokens. At `1e-4` (best epoch 17) the test MSE is 0.0370 vs 0.0406 for the baseline, r ≈ 0.33 at
  512–1024. A collapsed run shows it in the log (`mean prediction 1.000`, r `nan`), so check any new run for this.

**Checking a new BudgetGuidance checkpoint.** The HF reference implementation and the vLLM-vs-HF checker live in
`~/BudgetGuidance` (they need its patched transformers), e.g. for Qwen3:
```bash
cd ~/BudgetGuidance
python utils/infer/inference_math500.py $MQ3 --token_budget 1000 --limit 8 --batch_size 8 --max_new_tokens 4096 \
    --output results/qwen3_check/math500_hf_budget1000_limit8.json
python utils/infer/check_vllm_bg.py --hf_results results/qwen3_check/math500_hf_budget1000_limit8.json $MQ3
cd ~/Pred-BG
for B in 256 1024; do   # speed and budget tracking: mean thinking tokens should follow the budget
  python bg/bg_generate.py eval $MQ3 --budget $B --limit 64 --save-every-s 60 --out-dir verification/speed --name speed_B$B
done
```
`~/BudgetGuidance/utils/infer/vllm_bg.py` is the original of `bg/vllm_bg.py` (identical on 2026-11-22); `check_vllm_bg.py`
imports the BudgetGuidance copy, so keep the two in sync if the port changes.

## Cost

Each label question is 10 budgets × the number of samples. R1-7B: 138K generated tokens per MATH question at 8
samples, ~4.5K tok/s (MATH) and ~6.4K tok/s (GSM8K) on one H100. Qwen3-8B: ~1.2× the tokens at ~0.85× the speed.
Eval runs (500 MATH questions or 1,319 GSM8K questions × 4 samples) take 5–40 min depending on the budget, plus 1–3
min of model loading. To cut label cost: fewer budgets, or a shorter `--answer-tokens` (it must then match in eval,
and the label folder must be new).

## Provenance

Copied from `~/reasoning-scheduling` on 2026-11-22. `reasoning-scheduling` was left unchanged.

| Here | Came from | Change |
|---|---|---|
| `bg/*.py`, `bg/make_plots.sh` | `reasoning-scheduling/bg/` | question path → `data/questions`; `vllm_bg.py` imported from `bg/`; `bg_compare.py` default → `reference/vllm`; docstrings |
| `bg/bg_allocate.py` | `reasoning-scheduling/utils/allocate_{math500,gsm8k}.py` (+ helpers from `utils/eval_allocation.py`, `utils/predict_math500.py`) | one self-contained script, `--dataset`; W read from the checkpoint |
| `bg/vllm_bg.py` | `~/BudgetGuidance/utils/infer/vllm_bg.py` | none |
| `mlp.py` | `reasoning-scheduling/mlp.py` | none |
| `data/questions/` | `reasoning-scheduling/Dynasor/benchmark/TokenDeprivation/data/{math500,gsm8k}/` | none |
| `data_bg_*`, `models/mlp_*_bg_*.pt`, `results/`, `logs/bg_*.log` | `reasoning-scheduling/` | none |
| `reference/` | `~/BudgetGuidance/results/{vllm,vllm_32b,qwen3_check,logs}` + two logs | none |
| `verification/` | `~/claude_scratch/{vllm_bg_verify,qwen3_port,bg_smoke,bg_prof,bg_alloc_hi,bg32_speed,bgq3_speed}` | none |

Checked after the copy (CPU): question files, data, models, results and logs identical; `bg_allocate.py` reproduces
all 7 allocation CSVs byte for byte; prompt token ids identical for all 16,788 questions with the R1-7B, R1-32B and
Qwen3-8B tokenizers (bg_generate and bg_features); `bg_report.py`, `bg_compare.py` (7B and 32B), `bg_plot.py` and
`bg_plot_labels.py` give identical output in both trees; `bg_train.py` (5 epochs, CPU) gives identical metrics and
weights; `vllm_bg` resolves to `bg/vllm_bg.py`.
