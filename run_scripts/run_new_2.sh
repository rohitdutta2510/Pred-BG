E=~/miniconda3/envs/bg
export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling
PS=~/miniconda3/envs/pred-sched/bin/python

# python bg/bg_features.py --dataset gsm8k --split train --batch_idx 0-59 --x-stem data_bg_7b
# for B in 128 256 384 512 768 1024; do
#   python bg/bg_generate.py eval --dataset gsm8k --budget $B
# done 2>&1 | tee logs/bg_eval_gsm8k_7b_uniform.log
# python bg/bg_generate.py labels --dataset gsm8k --split train --batch_idx 20-59 --num-samples 4 --y-stem data_bg_7b_s4 \
#     2>&1 | tee -a logs/bg_labels_gsm8k_7b_train_B.log

# python bg/bg_generate.py eval --dataset gsm8k --budget 1024 2>&1 | tee -a logs/bg_eval_gsm8k_7b_uniform.log
# python bg/bg_generate.py labels --dataset gsm8k --split train --batch_idx 20-59 --num-samples 4 --y-stem data_bg_7b_s4 \
#     2>&1 | tee -a logs/bg_labels_gsm8k_7b_train_B.log


# M32="--model senfu/DeepSeek-R1-Distill-Qwen-32B-BG --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
# V32="--gpu-memory-utilization 0.95 --max-num-seqs 64"
# python bg/bg_features.py --split test  --batch_idx 0-4  --x-stem data_bg_32b $M32 --dtype bfloat16
# python bg/bg_features.py --split train --batch_idx 0-19 --x-stem data_bg_32b $M32 --dtype bfloat16
# python bg/bg_generate.py labels $M32 $V32 --split test --batch_idx 0-4 --num-samples 4 --y-stem data_bg_32b \
#     2>&1 | tee -a logs/bg_labels_math_32b_test.log

# python bg/bg_generate.py labels $M32 $V32 --split train --batch_idx 0-19 --num-samples 4 --y-stem data_bg_32b \
#     2>&1 | tee -a logs/bg_labels_math_32b_train.log

# for B in 2560 3072 4096; do
#   python bg/bg_generate.py eval --dataset gsm8k --budget $B
# done 2>&1 | tee -a logs/bg_eval_gsm8k_7b_uniform_xhi.log

# for B in 4096 3072 2560; do
#   python bg/bg_generate.py eval --dataset gsm8k --budget $B
# done 2>&1 | tee -a logs/bg_eval_gsm8k_7b_uniform_xhi.log

E=~/miniconda3/envs/bg
export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling

{
python bg/bg_generate.py eval --dataset gsm8k --budget 1536 --overwrite
for B in 2048 3072 2560; do
  python bg/bg_generate.py eval --dataset gsm8k --budget $B
done
} 2>&1 | tee -a logs/bg_eval_gsm8k_7b_uniform_xhi.log

python bg/bg_generate.py eval --model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B --budget 4096 \
    --out-dir results/bg_eval_qwen3_8b 2>&1 | tee -a logs/bg_eval_math_qwen3_xhi.log