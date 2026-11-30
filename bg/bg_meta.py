'''
Question metadata for the MLP input, next to the hidden-state features: one CSV per split with the raw values.
bg_train.py --meta picks which groups to use and normalizes them (statistics from the training questions only).

Columns of {x_stem}/{dataset}_results/{dataset}_M_{split}.csv (one row per question of the question file):
  question_id          "{split}_{n}", as in the X and Y files
  level                MATH difficulty 1-5 (empty where the dataset says "?")          MATH only
  subject              MATH subject, spelled as in the test file ("Intermediate Algebra"; the train file's
                       "intermediate_algebra" is mapped to it)                           MATH only
  flesch_reading_ease  textstat readability of the problem text, as in readability.py (same rounding)
  grade_level          Flesch-Kincaid grade
  dale_chall           Dale-Chall score
  prompt_tokens        tokens of the full prompt the model sees (chat template + problem + suffix, ending in
                       "<think>\n"), in the model's tokenizer: the same ids as bg_generate.py and bg_features.py

The tokenizer defaults to the one in {x_stem}/{dataset}_results/bg_label_settings.json, so prompt_tokens matches the
model whose features are in that folder.

Run in the bg conda env (textstat, transformers); CPU only, about a minute per dataset.

Examples:
    python bg/bg_meta.py --dataset math500 --x-stem data_bg_qwen3_8b
    python bg/bg_meta.py --dataset math500 --x-stem data_bg_7b
'''

import argparse
import json
import os

import pandas as pd
import textstat
from transformers import AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data", "questions")
PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."  # BudgetGuidance's default

# MATH subjects as the test file spells them; the train file uses the snake_case names
SUBJECTS = {"algebra": "Algebra", "counting_and_probability": "Counting & Probability", "geometry": "Geometry",
            "intermediate_algebra": "Intermediate Algebra", "number_theory": "Number Theory",
            "prealgebra": "Prealgebra", "precalculus": "Precalculus"}


def parse_args():
    p = argparse.ArgumentParser(description="Question metadata (MATH level/subject, readability, prompt length)")
    p.add_argument("--dataset", required=True, choices=["math500", "gsm8k"])
    p.add_argument("--x-stem", required=True, help="Feature folder stem, e.g. data_bg_qwen3_8b (as bg_features.py)")
    p.add_argument("--splits", default="train,test")
    p.add_argument("--tokenizer", default=None,
                   help="Default: the tokenizer in {x-stem}/{dataset}_results/bg_label_settings.json")
    p.add_argument("--prompt-suffix", default=PROMPT_SUFFIX, help="Must match bg_generate.py --prompt-suffix")
    return p.parse_args()


def load_questions(dataset, split):
    # Same file, order and ids ("{split}_{i}") as bg_generate.py and bg_features.py
    with open(os.path.join(DATA_DIR, dataset, f"{split}.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line.strip()) for line in f]
    return [dict(r, id=f"{split}_{i}") for i, r in enumerate(rows)]


def prompt_token_ids(tokenizer, problem, suffix):
    # Copy of bg_features.py's (same as bg_generate.py): the chat template, ending in "<think>\n"
    text = tokenizer.apply_chat_template([{"role": "user", "content": problem + suffix}], tokenize=False,
                                         add_generation_prompt=True)
    if not text.endswith("<think>\n"):
        text += "<think>\n"
    return tokenizer(text, add_special_tokens=False).input_ids


def readability(question):
    # The three scores of readability.py's readability(), with its rounding
    question = question.strip()
    return {"flesch_reading_ease": round(textstat.flesch_reading_ease(question), 1),
            "grade_level": round(textstat.flesch_kincaid_grade(question), 1),
            "dale_chall": round(textstat.dale_chall_readability_score(question), 2)}


def subject_name(s):
    if s in SUBJECTS.values():
        return s
    if s in SUBJECTS:
        return SUBJECTS[s]
    raise ValueError(f"Unknown MATH subject {s!r}")


def main():
    args = parse_args()
    out_dir = os.path.join(args.x_stem, f"{args.dataset}_results")
    tokenizer_name = args.tokenizer
    if tokenizer_name is None:
        settings = os.path.join(out_dir, "bg_label_settings.json")
        if not os.path.exists(settings):
            raise SystemExit(f"No {settings}; pass --tokenizer")
        tokenizer_name = json.load(open(settings))["tokenizer"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    print(f"Tokenizer {tokenizer_name}")

    for split in args.splits.split(","):
        rows = []
        for q in load_questions(args.dataset, split):
            row = {"question_id": q["id"]}
            if args.dataset == "math500":
                row["level"] = int(q["level"]) if str(q["level"]).isdigit() else None
                row["subject"] = subject_name(q["subject"])
            row.update(readability(q["problem"]))
            row["prompt_tokens"] = len(prompt_token_ids(tokenizer, q["problem"], args.prompt_suffix))
            rows.append(row)
        m = pd.DataFrame(rows)
        if "level" in m:
            m["level"] = m["level"].astype("Int64")
        out_csv = os.path.join(out_dir, f"{args.dataset}_M_{split}.csv")
        m.to_csv(out_csv, index=False)
        print(f"{split}: {len(m)} questions -> {out_csv}")
        if "level" in m:
            print(f"  level: {m.level.value_counts(dropna=False).sort_index().to_dict()}")
            print(f"  subject: {m.subject.value_counts().sort_index().to_dict()}")
        print(m.drop(columns=["question_id"]).describe().loc[["mean", "std", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
