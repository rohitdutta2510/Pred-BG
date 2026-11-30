# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling
# PS=~/miniconda3/envs/pred-sched/bin/python

# $PS utils/allocate_math500.py --x-dir data_bg_7b/math500_results --mlp-path models/mlp_math500_bg_7b_s4.pt \
#     --W 64 --budgets 1536,2048,2560,3072 --y-dir data_bg_7b/math500_results --method exact --tag bg_7b_s4_xhi

# for B in 1536 2048 2560 3072; do
#   python bg/bg_generate.py eval --allocation-csv results/math500_test_allocation_bg_7b_s4_xhi.csv \
#       --column tokens_exact_B$B --name math500_test_bg_7b_s4_exact_B$B
#   python bg/bg_generate.py eval --budget $B
# done 2>&1 | tee logs/bg_eval_math_7b_xhi.log
# python bg/bg_generate.py eval --budget 4096 2>&1 | tee -a logs/bg_eval_math_7b_xhi.log


# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling

# {
# python bg/bg_generate.py eval --budget 2048 --overwrite
# for B in 2560 3072; do
#   python bg/bg_generate.py eval --allocation-csv results/math500_test_allocation_bg_7b_s4_xhi.csv \
#       --column tokens_exact_B$B --name math500_test_bg_7b_s4_exact_B$B
#   python bg/bg_generate.py eval --budget $B
# done
# python bg/bg_generate.py eval --budget 4096
# } 2>&1 | tee -a logs/bg_eval_math_7b_xhi.log

# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling
# MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"

# python bg/bg_features.py --dataset gsm8k --split test --batch_idx 0-13 --x-stem data_bg_qwen3_8b --model Qwen/Qwen3-8B \
#     2>&1 | tee logs/bg_features_gsm8k_qwen3_test.log
# python bg/bg_generate.py labels $MQ3 --dataset gsm8k --split test --batch_idx 0-13 --y-stem data_bg_qwen3_8b \
#     2>&1 | tee -a logs/bg_labels_gsm8k_qwen3_test.log
# python bg/bg_generate.py labels $MQ3 --dataset gsm8k --split train --batch_idx 43-59 --num-samples 4 \
#     --y-stem data_bg_qwen3_8b_s4 2>&1 | tee -a logs/bg_labels_gsm8k_qwen3_train_B.log

# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/Pred-BG
# MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"

# # GPU 0: allocated
# for B in 128 256 384 512 768 1024 1536; do
#   CUDA_VISIBLE_DEVICES=0 python bg/bg_generate.py eval $MQ3 --dataset gsm8k \
#       --allocation-csv results/gsm8k_test_allocation_bg_qwen3_8b_s4.csv --column tokens_exact_B$B \
#       --name gsm8k_test_bg_qwen3_8b_s4_exact_B$B --out-dir results/bg_eval_qwen3_8b
# done 2>&1 | tee -a logs/bg_eval_gsm8k_qwen3_alloc.log

# Job A (e.g. 9226): B = 4096
E=~/miniconda3/envs/bg
export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
mkdir -p "$TRITON_CACHE_DIR"; cd ~/Pred-BG
MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"
python bg/bg_generate.py eval $MQ3 --dataset gsm8k --budget 4096 --out-dir results/bg_eval_qwen3_8b \
    2>&1 | tee -a logs/bg_eval_gsm8k_qwen3_uniform_hi_A.log