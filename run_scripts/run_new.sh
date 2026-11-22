# for B in 128 256 384 512; do
#   python bg/bg_generate.py eval --allocation-csv results/math500_test_allocation_bg_7b_s4.csv \
#       --column tokens_exact_B$B --name math500_test_bg_7b_s4_exact_B$B
# done 2>&1 | tee logs/bg_eval_alloc.log
# for B in 128 256 384 512 768 1024; do
#   python bg/bg_generate.py eval --budget $B
# done 2>&1 | tee logs/bg_eval_uniform.log

# ~/miniconda3/envs/pred-sched/bin/python utils/allocate_math500.py --x-dir data_bg_7b/math500_results \
#     --mlp-path models/mlp_math500_bg_7b_s4.pt --W 64 --budgets 768,1024 \
#     --y-dir data_bg_7b/math500_results --method exact --tag bg_7b_s4_hi

# for B in 768 1024; do
#   python bg/bg_generate.py eval --allocation-csv results/math500_test_allocation_bg_7b_s4_hi.csv \
#       --column tokens_exact_B$B --name math500_test_bg_7b_s4_exact_B$B
# done 2>&1 | tee logs/bg_eval_alloc_hi.log

# python bg/bg_report.py --eval-dir results/bg_eval | tee results/bg_eval/report.txt

# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling
# PS=~/miniconda3/envs/pred-sched/bin/python
# M32="--model senfu/DeepSeek-R1-Distill-Qwen-32B-BG --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
# V32="--gpu-memory-utilization 0.95 --max-num-seqs 64"   # use 0.90 if startup runs out of memory

# #speed test
# python bg/bg_generate.py eval $M32 $V32 --budget 1024 --limit 64 --save-every-s 60 \
#     --out-dir ~/claude_scratch/bg32_speed --name speed_B1024 2>&1 | tee ~/claude_scratch/bg32_speed.log
# grep -c "preempted" ~/claude_scratch/bg32_speed.log

# python bg/bg_features.py --dataset gsm8k --split test  --batch_idx 0-13 --x-stem data_bg_7b
# python bg/bg_features.py --dataset gsm8k --split train --batch_idx 0-59 --x-stem data_bg_7b
# python bg/bg_generate.py labels --dataset gsm8k --split test --batch_idx 0-13 --y-stem data_bg_7b \
#     2>&1 | tee -a logs/bg_labels_gsm8k_7b_test.log



# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling
# PS=~/miniconda3/envs/pred-sched/bin/python

# python bg/bg_features.py --dataset gsm8k --split test --batch_idx 0-13 --x-stem data_bg_7b
# python bg/bg_generate.py labels --dataset gsm8k --split test --batch_idx 0-13 --y-stem data_bg_7b \
#     2>&1 | tee -a logs/bg_labels_gsm8k_7b_test.log
# python bg/bg_generate.py labels --dataset gsm8k --split train --batch_idx 0-19 --num-samples 4 --y-stem data_bg_7b_s4 \
#     2>&1 | tee -a logs/bg_labels_gsm8k_7b_train_A.log

# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling
# PS=~/miniconda3/envs/pred-sched/bin/python

# # Allocation (CPU, about 2 min) -> results/gsm8k_test_allocation_bg_7b_s4_xhi.csv
# $PS utils/allocate_gsm8k.py --x-dir data_bg_7b/gsm8k_results --mlp-path models/mlp_gsm8k_bg_7b_s4.pt --W 64 \
#     --budgets 1536,2048,2560,3072 --y-dir data_bg_7b/gsm8k_results --method exact --tag bg_7b_s4_xhi \
#     2>&1 | tee logs/bg_allocate_gsm8k_7b_xhi.log

# # Allocated and uniform at each budget, then uniform 4096
# {
# for B in 2048 2560 3072; do
#   python bg/bg_generate.py eval --dataset gsm8k --allocation-csv results/gsm8k_test_allocation_bg_7b_s4_xhi.csv \
#       --column tokens_exact_B$B --name gsm8k_test_bg_7b_s4_exact_B$B
#   python bg/bg_generate.py eval --dataset gsm8k --budget $B
# done
# python bg/bg_generate.py eval --dataset gsm8k --budget 4096
# } 2>&1 | tee -a logs/bg_eval_gsm8k_7b_xhi.log

# python bg/bg_report.py --eval-dir results/bg_eval | tee results/bg_eval/report.txt

E=~/miniconda3/envs/bg
export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling

{
for B in 2048 2560 3072; do
  python bg/bg_generate.py eval --dataset gsm8k --allocation-csv results/gsm8k_test_allocation_bg_7b_s4_xhi.csv \
      --column tokens_exact_B$B --name gsm8k_test_bg_7b_s4_exact_B$B
done
python bg/bg_generate.py eval --dataset gsm8k --budget 4096
} 2>&1 | tee -a logs/bg_eval_gsm8k_7b_xhi.log