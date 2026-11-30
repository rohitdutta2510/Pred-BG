# Feature ablation B (zscore) and C (zscore_meta). Works from any folder: every path below is relative to ~/Pred-BG.
cd ~/Pred-BG

# 1. Train and allocate, both models (CPU, pred-sched, ~2 min). run_ab_2.sh needs the R1-7B allocation CSVs from here.
PS=~/miniconda3/envs/pred-sched/bin/python
for M in qwen3_8b 7b; do
  for V in zscore zscore_meta; do
    F="--hidden-features zscore"; [ $V = zscore_meta ] && F="$F --meta all"
    $PS bg/bg_train.py --x-dir data_bg_$M/math500_results --y-dir data_bg_${M}_s4/math500_results \
        --test-y-dir data_bg_$M/math500_results $F --lr 1e-4 \
        --out models/mlp_math500_bg_${M}_s4_$V.pt 2>&1 | tee logs/bg_train_math_${M}_$V.log
    $PS bg/bg_allocate.py --dataset math500 --x-dir data_bg_$M/math500_results \
        --mlp-path models/mlp_math500_bg_${M}_s4_$V.pt --budgets 128,256,384,512,768,1024,1536 \
        --y-dir data_bg_$M/math500_results --method exact --tag bg_${M}_s4_$V \
        2>&1 | tee logs/bg_allocate_math_${M}_$V.log
  done
done

# 2. Qwen3-8B allocated evals (GPU, bg env) -> results/bg_eval_qwen3_8b
E=~/miniconda3/envs/bg
export PATH="$E/bin:$PATH" LD_LIBRARY_PATH="$E/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 TRITON_CACHE_DIR=/tmp/$USER/triton
mkdir -p "$TRITON_CACHE_DIR"; cd ~/Pred-BG
MQ3="--model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B"
for B in 128 256 384 512 768 1024 1536; do
  for V in zscore zscore_meta; do
    python bg/bg_generate.py eval $MQ3 --allocation-csv results/math500_test_allocation_bg_qwen3_8b_s4_$V.csv \
        --column tokens_exact_B$B --name math500_test_bg_qwen3_8b_s4_${V}_exact_B$B --out-dir results/bg_eval_qwen3_8b
  done
done 2>&1 | tee -a logs/bg_eval_math_qwen3_featabl.log