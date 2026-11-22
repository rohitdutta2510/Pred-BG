# E=~/miniconda3/envs/bg
# export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
# export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
# mkdir -p "$TRITON_CACHE_DIR"

# # 0. Move the invalid (no-thinking) HF run aside so nothing resumes from it
# mv ~/BudgetGuidance/results/hf_qwen3_8b ~/BudgetGuidance/results/hf_qwen3_8b_INVALID_nothink

# # 1a. HF reference run: 8 MATH-500 questions at budget 1000 (~10 min)
# cd ~/BudgetGuidance
# mkdir -p results/qwen3_check
# python utils/infer/inference_math500.py --model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B --token_budget 1000 \
#     --limit 8 --batch_size 8 --max_new_tokens 4096 --output results/qwen3_check/math500_hf_budget1000_limit8.json \
#     2>&1 | tee results/qwen3_check/hf_limit8.log

# # 1b. vLLM port vs HF on those traces (~10 min)
# python utils/infer/check_vllm_bg.py --hf_results results/qwen3_check/math500_hf_budget1000_limit8.json \
#     --model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B 2>&1 | tee results/qwen3_check/check_vllm_bg.log

# # 1c. Speed and budget tracking: 64 questions x 4 samples at budgets 256 and 1024 (~20 min)
# cd ~/reasoning-scheduling
# MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"
# for B in 256 1024; do
#   python bg/bg_generate.py eval $MQ3 --budget $B --limit 64 --save-every-s 60 \
#       --out-dir ~/claude_scratch/bgq3_speed --name speed_B$B
# done 2>&1 | tee ~/claude_scratch/bgq3_speed.log


# inside the job
E=~/miniconda3/envs/bg
export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
mkdir -p "$TRITON_CACHE_DIR"; cd ~/reasoning-scheduling
PS=~/miniconda3/envs/pred-sched/bin/python
MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"

cd ~/BudgetGuidance
mkdir -p results/qwen3_check
python utils/infer/inference_math500.py $MQ3 --token_budget 1000 --limit 8 --batch_size 8 --max_new_tokens 4096 \
    --output results/qwen3_check/math500_hf_budget1000_limit8.json 2>&1 | tee results/qwen3_check/hf_limit8.log
python utils/infer/check_vllm_bg.py --hf_results results/qwen3_check/math500_hf_budget1000_limit8.json $MQ3 \
    2>&1 | tee results/qwen3_check/check_vllm_bg.log
cd ~/reasoning-scheduling
for B in 256 1024; do
  python bg/bg_generate.py eval $MQ3 --budget $B --limit 64 --save-every-s 60 \
      --out-dir ~/claude_scratch/bgq3_speed --name speed_B$B
done 2>&1 | tee ~/claude_scratch/bgq3_speed.log


# 2a. features (base model, fp32)
python bg/bg_features.py --split test  --batch_idx 0-4  --x-stem data_bg_qwen3_8b --model Qwen/Qwen3-8B
python bg/bg_features.py --split train --batch_idx 0-59 --x-stem data_bg_qwen3_8b --model Qwen/Qwen3-8B
# 2b. test labels: 500 questions x 8 samples
python bg/bg_generate.py labels $MQ3 --split test --batch_idx 0-4 --y-stem data_bg_qwen3_8b \
    2>&1 | tee -a logs/bg_labels_math_qwen3_test.log
# 2c. train labels: 6,000 questions x 4 samples (the longest step)
python bg/bg_generate.py labels $MQ3 --split train --batch_idx 0-59 --num-samples 4 --y-stem data_bg_qwen3_8b_s4 \
    2>&1 | tee -a logs/bg_labels_math_qwen3_train.log
# 2d. MLP
$PS bg/bg_train.py --x-dir data_bg_qwen3_8b/math500_results --y-dir data_bg_qwen3_8b_s4/math500_results \
    --test-y-dir data_bg_qwen3_8b/math500_results --out models/mlp_math500_bg_qwen3_8b_s4.pt \
    2>&1 | tee logs/bg_train_math_qwen3.log
# 2e. allocation
$PS utils/allocate_math500.py --x-dir data_bg_qwen3_8b/math500_results --mlp-path models/mlp_math500_bg_qwen3_8b_s4.pt \
    --W 64 --budgets 128,256,384,512,768,1024 --y-dir data_bg_qwen3_8b/math500_results --method exact \
    --tag bg_qwen3_8b_s4 2>&1 | tee logs/bg_allocate_math_qwen3.log
# 2f. evals: allocated and uniform at each budget
for B in 128 256 384 512 768 1024; do
  python bg/bg_generate.py eval $MQ3 --allocation-csv results/math500_test_allocation_bg_qwen3_8b_s4.csv \
      --column tokens_exact_B$B --name math500_test_bg_qwen3_8b_s4_exact_B$B --out-dir results/bg_eval_qwen3_8b
  python bg/bg_generate.py eval $MQ3 --budget $B --out-dir results/bg_eval_qwen3_8b
done 2>&1 | tee logs/bg_eval_math_qwen3.log
# 2g. report
python bg/bg_report.py --eval-dir results/bg_eval_qwen3_8b | tee results/bg_eval_qwen3_8b/report.txt
