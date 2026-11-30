#!/bin/bash
# Plots of uniform vs allocated thinking budgets for:
#   senfu/DeepSeek-R1-Distill-Qwen-7B-BG on MATH-500 and GSM8K   (results/bg_eval)
#   senfu/Qwen3-8B-BG on MATH-500 and GSM8K                      (results/bg_eval_qwen3_8b)
# Two kinds:
#   bg_labels_*: probability of a correct answer vs average budget from the test labels and the MLP (bg_plot_labels.py)
#   bg_*:        measured accuracy of the eval runs vs thinking / output tokens (bg_plot.py)
# Unfinished eval runs are skipped, so rerun this after new eval runs finish.
#
# Run from anywhere (CPU only, no GPU job needed):
#     bash bg/make_plots.sh
# Output: results/plots/{bg_labels_7b_math500, bg_labels_7b_gsm8k, bg_labels_qwen3_8b_math500, bg_labels_qwen3_8b_gsm8k,
#                        bg_7b_math500, bg_7b_gsm8k, bg_qwen3_8b_math500, bg_qwen3_8b_gsm8k}.{png,pdf,csv}
#         results/plots/ablation/{bg_7b_math500, bg_qwen3_8b_math500}.{png,pdf,csv} and
#                                 {bg_7b_math500, bg_qwen3_8b_math500}_paired.csv   (feature ablation, bg_plot_ablation.py)

set -eo pipefail
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/pred-sched/bin/python   # has matplotlib (the bg env does not)
mkdir -p results/plots

# From the labels (about a minute each, GSM8K two)
$PY bg/bg_plot_labels.py --dataset math500 --x-dir data_bg_7b/math500_results --y-dir data_bg_7b/math500_results \
    --mlp-path models/mlp_math500_bg_7b_s4.pt --out results/plots/bg_labels_7b_math500
$PY bg/bg_plot_labels.py --dataset gsm8k --x-dir data_bg_7b/gsm8k_results --y-dir data_bg_7b/gsm8k_results \
    --mlp-path models/mlp_gsm8k_bg_7b_s4.pt --out results/plots/bg_labels_7b_gsm8k
$PY bg/bg_plot_labels.py --dataset math500 --x-dir data_bg_qwen3_8b/math500_results \
    --y-dir data_bg_qwen3_8b/math500_results --mlp-path models/mlp_math500_bg_qwen3_8b_s4.pt \
    --out results/plots/bg_labels_qwen3_8b_math500
$PY bg/bg_plot_labels.py --dataset gsm8k --x-dir data_bg_qwen3_8b/gsm8k_results \
    --y-dir data_bg_qwen3_8b/gsm8k_results --mlp-path models/mlp_gsm8k_bg_qwen3_8b_s4.pt \
    --out results/plots/bg_labels_qwen3_8b_gsm8k

# From the eval runs (--exclude: the MATH-500 feature-ablation runs have their own plots below)
$PY bg/bg_plot.py --eval-dir results/bg_eval --dataset math500 --model senfu/DeepSeek-R1-Distill-Qwen-7B-BG \
    --exclude '_zscore|_raw_meta' --out results/plots/bg_7b_math500
$PY bg/bg_plot.py --eval-dir results/bg_eval --dataset gsm8k --model senfu/DeepSeek-R1-Distill-Qwen-7B-BG \
    --out results/plots/bg_7b_gsm8k
$PY bg/bg_plot.py --eval-dir results/bg_eval_qwen3_8b --dataset math500 --model senfu/Qwen3-8B-BG \
    --exclude '_zscore|_raw_meta' --out results/plots/bg_qwen3_8b_math500
$PY bg/bg_plot.py --eval-dir results/bg_eval_qwen3_8b --dataset gsm8k --model senfu/Qwen3-8B-BG \
    --out results/plots/bg_qwen3_8b_gsm8k

# Feature ablation on MATH-500: one figure per model with uniform, the original allocation A and both variants
# (B = zscore, C = zscore_meta), plus paired accuracy differences
mkdir -p results/plots/ablation
$PY bg/bg_plot_ablation.py --eval-dir results/bg_eval --model senfu/DeepSeek-R1-Distill-Qwen-7B-BG \
    --prefix math500_test_bg_7b_s4 --mlp-prefix models/mlp_math500_bg_7b_s4 \
    --out-dir results/plots/ablation --name bg_7b_math500
$PY bg/bg_plot_ablation.py --eval-dir results/bg_eval_qwen3_8b --model senfu/Qwen3-8B-BG \
    --prefix math500_test_bg_qwen3_8b_s4 --mlp-prefix models/mlp_math500_bg_qwen3_8b_s4 \
    --out-dir results/plots/ablation --name bg_qwen3_8b_math500
# The same with E (raw_meta: raw hidden state + metadata as absolute values) as a fifth line
$PY bg/bg_plot_ablation.py --eval-dir results/bg_eval --model senfu/DeepSeek-R1-Distill-Qwen-7B-BG \
    --prefix math500_test_bg_7b_s4 --mlp-prefix models/mlp_math500_bg_7b_s4 --variants zscore,zscore_meta,raw_meta \
    --out-dir results/plots/ablation --name bg_7b_math500_with_E
$PY bg/bg_plot_ablation.py --eval-dir results/bg_eval_qwen3_8b --model senfu/Qwen3-8B-BG \
    --prefix math500_test_bg_qwen3_8b_s4 --mlp-prefix models/mlp_math500_bg_qwen3_8b_s4 \
    --variants zscore,zscore_meta,raw_meta --out-dir results/plots/ablation --name bg_qwen3_8b_math500_with_E
