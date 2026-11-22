'''
X features for the BudgetGuidance pipeline: the last-layer hidden state of the last prompt token, for exactly the
prompt bg_generate.py sends to BudgetGuidance (chat template with problem + suffix, ending in "<think>\n").

The base model is used: the BudgetGuidance checkpoint holds the base weights bit-for-bit plus its predictor, so the
hidden states are the same, and the base model loads with plain transformers. Features are computed in fp32, one
prompt at a time (no padding), like reasoning-scheduling's utils/gen_features_X.py.

Output: {x_stem}/{dataset}_results/{dataset}_X_{split}_{batch_idx}.csv with columns dataset, question_id,
question_text (the problem), split, hidden_state. bg_train.py and bg_allocate.py read this format.
Batches whose file is already complete are skipped.

Run in the bg conda env (any recent transformers works).

Examples:
    python bg/bg_features.py --split train --batch_idx 0-29 --x-stem data_bg_7b
    # 32B: fp32 (128 GB) does not fit one H100, and only the BudgetGuidance checkpoint is cached. Its base weights are
    # what generates the labels; plain transformers ignores (bg env: loads) the predictor weights.
    python bg/bg_features.py --split test --batch_idx 0-4 --x-stem data_bg_32b \
        --model senfu/DeepSeek-R1-Distill-Qwen-32B-BG --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-32B --dtype bfloat16
    # Qwen3-8B: the base model is cached, and its weights match senfu/Qwen3-8B-BG's base weights (sampled tensors
    # bit-identical, 2026-11-20); fp32 (33 GB) fits one H100
    python bg/bg_features.py --split test --batch_idx 0-4 --x-stem data_bg_qwen3_8b --model Qwen/Qwen3-8B
'''

import argparse
import json
import os

import pandas as pd
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data", "questions")
PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."  # BudgetGuidance's default


def parse_args():
    parser = argparse.ArgumentParser(description="Last-token hidden-state features for the BudgetGuidance prompt")
    parser.add_argument("--dataset", default="math500", choices=["math500", "gsm8k"])
    parser.add_argument("--split", required=True, choices=["train", "test"])
    parser.add_argument("--batch_idx", required=True, help="Batch index or list/range, e.g. '0', '0-29', '0,2,5-7'")
    parser.add_argument("--batch-size", type=int, default=100, help="Questions per batch file (as in bg_generate.py)")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
                        help="Base model of the BudgetGuidance checkpoint")
    parser.add_argument("--tokenizer", default=None, help="Defaults to --model; must match bg_generate.py --tokenizer")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                        help="float32 as for the 7B features; bfloat16 for models too large for fp32 on one GPU")
    parser.add_argument("--prompt-suffix", default=PROMPT_SUFFIX, help="Must match bg_generate.py --prompt-suffix")
    parser.add_argument("--x-stem", required=True, help="Output root, e.g. data_bg_7b (files go in {dataset}_results/)")
    return parser.parse_args()


def parse_batch_indices(spec):
    indices = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            indices.extend(range(int(lo), int(hi) + 1))
        else:
            indices.append(int(part))
    return indices


def load_questions(dataset, split):
    # Same file, order and ids ("{split}_{i}") as bg_generate.py (data/questions holds copies of Dynasor's files)
    with open(os.path.join(DATA_DIR, dataset, f"{split}.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line.strip()) for line in f]
    return [{"id": f"{split}_{i}", "problem": r["problem"]} for i, r in enumerate(rows)]


def prompt_token_ids(tokenizer, problem, suffix):
    # Same as bg_generate.py (and BudgetGuidance's inference_math500_vllm.py): the chat template, ending in "<think>\n"
    # (the R1 distills' template already ends that way; Qwen3's ends with "<|im_start|>assistant\n")
    text = tokenizer.apply_chat_template([{"role": "user", "content": problem + suffix}], tokenize=False,
                                         add_generation_prompt=True)
    if not text.endswith("<think>\n"):
        text += "<think>\n"
    return tokenizer(text, add_special_tokens=False).input_ids


def main():
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    # transformers 5 renamed torch_dtype to dtype
    dtype_kw = {"dtype": dtype} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="cuda" if torch.cuda.is_available() else "cpu",
                                                 **dtype_kw)
    model.eval()
    print(f"{args.model}: dtype {model.dtype}, device {model.device}")

    questions = load_questions(args.dataset, args.split)
    out_dir = os.path.join(args.x_stem, f"{args.dataset}_results")
    os.makedirs(out_dir, exist_ok=True)
    for b in parse_batch_indices(args.batch_idx):
        batch = questions[b * args.batch_size:(b + 1) * args.batch_size]
        if not batch:
            raise ValueError(f"Batch {b} is past the end of {args.dataset} {args.split} ({len(questions)} questions)")
        out_csv = os.path.join(out_dir, f"{args.dataset}_X_{args.split}_{b}.csv")
        if os.path.exists(out_csv) and len(pd.read_csv(out_csv, usecols=["question_id"])) == len(batch):
            print(f"Batch {b}: already complete in {out_csv}, skipping")
            continue

        feats = []
        for q in batch:
            ids = torch.tensor([prompt_token_ids(tokenizer, q["problem"], args.prompt_suffix)], device=model.device)
            with torch.inference_mode():
                hidden_states = model(input_ids=ids, output_hidden_states=True).hidden_states
            feats.append(hidden_states[-1][0, -1].float().cpu().tolist())
        pd.DataFrame({
            "dataset": args.dataset,
            "question_id": [q["id"] for q in batch],
            "question_text": [q["problem"] for q in batch],
            "split": args.split,
            "hidden_state": feats,
        }).to_csv(out_csv, index=False)
        print(f"Batch {b}: saved {len(batch)} feature vectors ({len(feats[0])} dims) to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
