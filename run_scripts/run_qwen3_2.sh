# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling
# PS=~/miniconda3/envs/pred-sched/bin/python
# MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"

# $PS utils/allocate_math500.py --x-dir data_bg_qwen3_8b/math500_results --mlp-path models/mlp_math500_bg_qwen3_8b_s4.pt \
#     --W 64 --budgets 1536,2048,2560 --y-dir data_bg_qwen3_8b/math500_results --method exact --tag bg_qwen3_8b_s4_xhi

# for B in 1536 2048 2560; do
#   python bg/bg_generate.py eval $MQ3 --allocation-csv results/math500_test_allocation_bg_qwen3_8b_s4_xhi.csv \
#       --column tokens_exact_B$B --name math500_test_bg_qwen3_8b_s4_exact_B$B --out-dir results/bg_eval_qwen3_8b
#   python bg/bg_generate.py eval $MQ3 --budget $B --out-dir results/bg_eval_qwen3_8b
# done 2>&1 | tee logs/bg_eval_math_qwen3_xhi.log
# for B in 3072 4096; do
#   python bg/bg_generate.py eval $MQ3 --budget $B --out-dir results/bg_eval_qwen3_8b
# done 2>&1 | tee -a logs/bg_eval_math_qwen3_xhi.log

# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling
# MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"
# A=results/math500_test_allocation_bg_qwen3_8b_s4_xhi.csv
# O=results/bg_eval_qwen3_8b

# {
# python bg/bg_generate.py eval $MQ3 --allocation-csv $A --column tokens_exact_B2048 \
#     --name math500_test_bg_qwen3_8b_s4_exact_B2048 --out-dir $O --overwrite
# python bg/bg_generate.py eval $MQ3 --budget 2048 --out-dir $O
# python bg/bg_generate.py eval $MQ3 --allocation-csv $A --column tokens_exact_B2560 \
#     --name math500_test_bg_qwen3_8b_s4_exact_B2560 --out-dir $O
# for B in 2560 3072 4096; do
#   python bg/bg_generate.py eval $MQ3 --budget $B --out-dir $O
# done
# } 2>&1 | tee -a logs/bg_eval_math_qwen3_xhi.log



# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling
# MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"

# python bg/bg_features.py --dataset gsm8k --split train --batch_idx 0-59 --x-stem data_bg_qwen3_8b --model Qwen/Qwen3-8B \
#     2>&1 | tee logs/bg_features_gsm8k_qwen3_train.log
# python bg/bg_generate.py labels $MQ3 --dataset gsm8k --split train --batch_idx 0-42 --num-samples 4 \
#     --y-stem data_bg_qwen3_8b_s4 2>&1 | tee -a logs/bg_labels_gsm8k_qwen3_train_A.log

# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/Pred-BG
# MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"

# # GPU 1: uniform
# for B in 128 256 384 512 768 1024 1536; do
#   CUDA_VISIBLE_DEVICES=0 python bg/bg_generate.py eval $MQ3 --dataset gsm8k --budget $B --out-dir results/bg_eval_qwen3_8b
# done 2>&1 | tee -a logs/bg_eval_gsm8k_qwen3_uniform.log

# Job B (e.g. 9227): B = 2048, 3072
E=~/miniconda3/envs/bg
export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
mkdir -p "$TRITON_CACHE_DIR"; cd ~/Pred-BG
MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"
for B in 2048 3072; do
  python bg/bg_generate.py eval $MQ3 --dataset gsm8k --budget $B --out-dir results/bg_eval_qwen3_8b
done 2>&1 | tee -a logs/bg_eval_gsm8k_qwen3_uniform_hi_B.log