# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/Pred-BG

# # R1-7B allocated evals (GPU, bg env) -> results/bg_eval. Needs the allocation CSVs from step 1 of run_ab_1.sh.
# for V in zscore zscore_meta; do
#   [ -f results/math500_test_allocation_bg_7b_s4_$V.csv ] || {
#     echo "Missing results/math500_test_allocation_bg_7b_s4_$V.csv: let run_ab_1.sh finish step 1 first"; exit 1; }
# done
# for B in 128 256 384 512 768 1024 1536; do
#   for V in zscore zscore_meta; do
#     python bg/bg_generate.py eval --allocation-csv results/math500_test_allocation_bg_7b_s4_$V.csv \
#         --column tokens_exact_B$B --name math500_test_bg_7b_s4_${V}_exact_B$B
#   done
# done 2>&1 | tee -a logs/bg_eval_math_7b_featabl.log

# Set per job.  Job 1: D=math500 BC=qwen3_8b    Job 2: D=gsm8k BC=7b
# D=gsm8k BC=7b

# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/Pred-BG
# M7="--model senfu/DeepSeek-R1-Distill-Qwen-7B-BG --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
# MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"

# # 1. Uniform (11 budgets) and allocated (10 budgets), both models
# for T in 7b qwen3_8b; do
#   if [ $T = 7b ]; then MF=$M7; else MF=$MQ3; fi
#   for B in 128 256 384 512 768 1024 1536 2048 2560 3072 4096; do
#     python bg/bg_generate.py eval $MF --dataset $D --budget $B --out-dir results/bg_eval_${T}_resp --save-responses
#   done
#   for B in 128 256 384 512 768 1024 1536 2048 2560 3072; do
#     python bg/bg_generate.py eval $MF --dataset $D --allocation-csv results/${D}_test_allocation_bg_${T}_s4_all.csv \
#         --column tokens_exact_B$B --name ${D}_test_bg_${T}_s4_exact_B$B --out-dir results/bg_eval_${T}_resp --save-responses
#   done
# done 2>&1 | tee -a logs/bg_resp_eval_$D.log

# # 2. B/C feature ablation on MATH-500, one model per job
# if [ $BC = 7b ]; then MF=$M7; else MF=$MQ3; fi
# for B in 128 256 384 512 768 1024 1536; do
#   for V in zscore zscore_meta; do
#     python bg/bg_generate.py eval $MF --dataset math500 --allocation-csv results/math500_test_allocation_bg_${BC}_s4_$V.csv \
#         --column tokens_exact_B$B --name math500_test_bg_${BC}_s4_${V}_exact_B$B --out-dir results/bg_eval_${BC}_resp \
#         --save-responses
#   done
# done 2>&1 | tee -a logs/bg_resp_featabl_$BC.log

# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/Pred-BG
# M7="--model senfu/DeepSeek-R1-Distill-Qwen-7B-BG --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
# MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"
# ALL="128 256 384 512 768 1024 1536 2048 2560 3072 4096"

# # Train-set responses at uniform budgets: train_run <dataset> <7b|qwen3_8b> "<budgets>"
# train_run() {
#   local D=$1 T=$2 B MF OUT=results/bg_eval_$2_train_resp
#   if [ $T = 7b ]; then MF=$M7; else MF=$MQ3; fi
#   for B in $3; do
#     if grep -qs '"complete": true' $OUT/${D}_train_uniform_B$B.json; then echo "Already done: $OUT/${D}_train_uniform_B$B"; continue; fi
#     python bg/bg_generate.py eval $MF --dataset $D --split train --limit 6000 --budget $B \
#         --out-dir $OUT --save-responses --overwrite
#   done 2>&1 | tee -a logs/bg_train_resp_${D}_${T}_${SLURM_JOB_ID:-local}.log
# }

# # train_run gsm8k qwen3_8b "$ALL"     # ~20 h
# # train_run math500 qwen3_8b "128 256 384"     # ~1.6 + 2.0 + 2.2 h
# train_run math500 qwen3_8b "$ALL"     # skips budgets already finished


M=qwen3_8b        
(
set -eo pipefail
cd ~/Pred-BG
PS=~/miniconda3/envs/pred-sched/bin/python
if [ $M = 7b ]; then LR=3e-4; OUT=results/bg_eval
     MF="--model senfu/DeepSeek-R1-Distill-Qwen-7B-BG --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
else LR=1e-4; OUT=results/bg_eval_qwen3_8b
     MF="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"; fi
$PS bg/bg_train.py --x-dir data_bg_$M/math500_results --y-dir data_bg_${M}_s4/math500_results \
    --test-y-dir data_bg_$M/math500_results --meta all --meta-norm raw --lr $LR \
    --out models/mlp_math500_bg_${M}_s4_raw_meta.pt 2>&1 | tee logs/bg_train_math_${M}_raw_meta.log
$PS bg/bg_allocate.py --dataset math500 --x-dir data_bg_$M/math500_results \
    --mlp-path models/mlp_math500_bg_${M}_s4_raw_meta.pt --budgets 128,256,384,512,768,1024,1536 \
    --y-dir data_bg_$M/math500_results --method exact --tag bg_${M}_s4_raw_meta \
    2>&1 | tee logs/bg_allocate_math_${M}_raw_meta.log
E=~/miniconda3/envs/bg
export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
mkdir -p "$TRITON_CACHE_DIR"
for B in 128 256 384 512 768 1024 1536; do
  python bg/bg_generate.py eval $MF --dataset math500 \
      --allocation-csv results/math500_test_allocation_bg_${M}_s4_raw_meta.csv --column tokens_exact_B$B \
      --name math500_test_bg_${M}_s4_raw_meta_exact_B$B --out-dir $OUT --save-responses
done 2>&1 | tee -a logs/bg_eval_math_${M}_raw_meta.log
)