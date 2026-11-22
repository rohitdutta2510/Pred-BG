'''
Run BudgetGuidance (the vLLM port, vllm_bg.py) on MATH / GSM8K questions at given thinking budgets and grade the
answers the way BudgetGuidance does. Two modes share one generation and grading path, so the labels the MLP learns
from and the BudgetGuidance runs that use its allocations measure the same thing:

  labels  For every question, run BudgetGuidance at each budget of a grid (--budgets) with --num-samples samples.
          The label at a budget is the fraction of samples graded correct. Output is the Y format (from
          reasoning-scheduling): early_stop_correct_proportions is the curve interpolated linearly onto W, 2W, ..., S
          (S = largest budget), which bg_train.py and bg_allocate.py read. The measured points are kept in extra columns.
  eval    Run BudgetGuidance with one uniform --budget, or per-question budgets from an allocation CSV
          (bg_allocate.py output, matched on question_id), --num-samples samples per question, and report
          accuracy and token use.

What defines the measurement (shared by both modes; use the same values for labels and eval):
  prompt      the tokenizer's chat template with problem + --prompt-suffix (BudgetGuidance's), ending in "<think>\n"
              (added when the template lacks it, as Qwen3's does)
  decoding    --temperature / --top-p (vLLM also applies them on guided steps, HF BudgetGuidance does not)
  length cap  max_tokens = budget + --answer-tokens; a capped output is graded as it stands, as BudgetGuidance's
              inference script does
  grading     last \\boxed{} of the text after </think>, checked with math_verify (BudgetGuidance's grade())

Questions come from data/questions/{dataset}/{split}.jsonl (copies of Dynasor's files; ids "{split}_{i}"). For
MATH-500 test these hold the same problems and answers, in the same order, as HuggingFaceH4/MATH-500.

Run in the bg conda env (vllm 0.7.2, V0 engine). vllm_bg.py (the BudgetGuidance vLLM port) is imported from this
folder (--bg-infer-dir). See README.md for the environment variables.

Examples:
    python bg/bg_generate.py labels --split train --batch_idx 0-29 --y-stem data_bg_7b
    python bg/bg_generate.py eval --budget 512
    python bg/bg_generate.py eval --allocation-csv results/math500_test_allocation_bg_7b.csv --column tokens_exact_B512
    # Qwen3-8B (the BG checkpoint's own tokenizer does not load; use the base model's)
    python bg/bg_generate.py labels --split test --batch_idx 0-4 --y-stem data_bg_qwen3_8b \\
        --model senfu/Qwen3-8B-BG --tokenizer Qwen/Qwen3-8B
'''

import argparse
import contextlib
import io
import json
import os
import re
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data", "questions")
DEFAULT_BG_INFER_DIR = os.path.dirname(os.path.abspath(__file__))  # bg/, which holds vllm_bg.py
PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."  # BudgetGuidance's default
DEFAULT_BUDGETS = "64,128,256,512,768,1024,1536,2048,3072,4096"
# Settings that define a label; a label folder only ever holds labels made with one set of them
LABEL_SETTINGS = ("model", "tokenizer", "prompt_suffix", "budgets", "W", "num_samples", "temperature", "top_p",
                  "answer_tokens")


# ----------------------------------------------------------------------------------------------------------------------
# Arguments


def parse_batch_indices(spec):
    indices = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            indices.extend(range(int(lo), int(hi) + 1))
        else:
            indices.append(int(part))
    return indices


def add_common_args(p):
    p.add_argument("--dataset", default="math500", choices=["math500", "gsm8k"])
    p.add_argument("--model", default="senfu/DeepSeek-R1-Distill-Qwen-7B-BG", help="BudgetGuidance checkpoint")
    p.add_argument("--tokenizer", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    p.add_argument("--prompt-suffix", default=PROMPT_SUFFIX, help="Appended to the problem ('' for none)")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--answer-tokens", type=int, default=4096,
                   help="Tokens allowed beyond the thinking budget: max_tokens = budget + this")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--max-num-seqs", type=int, default=256, help="Most sequences vLLM decodes at once")
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--num-workers", type=int, default=8, help="Processes grading answers (0 = in the main process)")
    p.add_argument("--save-every-s", type=float, default=120, help="Seconds between saves and progress lines")
    p.add_argument("--bg-infer-dir", default=DEFAULT_BG_INFER_DIR, help="Folder holding vllm_bg.py (default: bg/)")


def parse_args():
    parser = argparse.ArgumentParser(description="BudgetGuidance runs for labels (budget grid) or evaluation")
    sub = parser.add_subparsers(dest="mode", required=True)

    lab = sub.add_parser("labels", help="Accuracy-vs-thinking-budget labels for the MLP")
    add_common_args(lab)
    lab.add_argument("--split", required=True, choices=["train", "test"])
    lab.add_argument("--batch_idx", required=True, help="Batch index or list/range, e.g. '0', '0-29', '0,2,5-7'")
    lab.add_argument("--batch-size", type=int, default=100, help="Questions per batch file")
    lab.add_argument("--budgets", default=DEFAULT_BUDGETS, help="Thinking budgets to run, comma-separated")
    lab.add_argument("--W", type=int, default=64,
                     help="Output grid step: labels are given at W, 2W, ..., max budget (allocate_math500.py --W)")
    lab.add_argument("--num-samples", type=int, default=8, help="Samples per question and budget")
    lab.add_argument("--y-stem", required=True, help="Output root, e.g. data_bg_7b (files go in {dataset}_results/)")

    ev = sub.add_parser("eval", help="Run BudgetGuidance with uniform or allocated budgets")
    add_common_args(ev)
    ev.add_argument("--split", default="test", choices=["train", "test"])
    budget = ev.add_mutually_exclusive_group(required=True)
    budget.add_argument("--budget", type=int, help="One thinking budget for every question")
    budget.add_argument("--allocation-csv", help="CSV with question_id and a per-question budget column")
    ev.add_argument("--column", help="Budget column of --allocation-csv, e.g. tokens_exact_B512")
    ev.add_argument("--num-samples", type=int, default=4, help="Samples per question")
    ev.add_argument("--limit", type=int, default=None, help="Only the first N questions of the split")
    ev.add_argument("--out-dir", default="results/bg_eval")
    ev.add_argument("--name", default=None, help="Output file stem (default from the budget or column)")
    ev.add_argument("--save-responses", action="store_true", help="Also write every response to {name}.jsonl")
    ev.add_argument("--overwrite", action="store_true", help="Replace existing outputs with the same name")

    args = parser.parse_args()
    if args.temperature == 0 and args.num_samples > 1:
        parser.error("--temperature 0 is greedy decoding, so use --num-samples 1")
    if args.mode == "labels":
        args.budgets = sorted({int(b) for b in args.budgets.split(",")})
        if args.budgets[0] != args.W or any(b % args.W for b in args.budgets):
            parser.error(f"--budgets must all be multiples of --W {args.W} and start at {args.W}, "
                         f"so the label grid W..S lies inside the measured range")
    if args.mode == "eval":
        if (args.allocation_csv is None) != (args.column is None):
            parser.error("--allocation-csv and --column go together")
        if args.budget is not None and args.budget <= 0:
            parser.error("--budget must be positive")
    return args


# ----------------------------------------------------------------------------------------------------------------------
# Questions, prompts, grading


def load_questions(dataset, split):
    # Same file, order and ids ("{split}_{i}") as Dynasor's load_dataset (data/questions holds copies of its files)
    with open(os.path.join(DATA_DIR, dataset, f"{split}.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line.strip()) for line in f]
    return [{"id": f"{split}_{i}", "problem": r["problem"], "answer": str(r["answer"]).strip(),
             "unique_id": r.get("unique_id"), "level": r.get("level"), "subject": r.get("subject")}
            for i, r in enumerate(rows)]


def prompt_token_ids(tokenizer, problem, suffix):
    # As in BudgetGuidance's inference_math500_vllm.py; for the R1 distills the text starts with BOS and ends with
    # "<｜Assistant｜><think>\n". Qwen3's template ends with "<|im_start|>assistant\n": budget guidance starts at the
    # first generated token, so the thinking must already be open ("<think>\n", as in BG's training data), or the
    # guided model closes it at once
    text = tokenizer.apply_chat_template([{"role": "user", "content": problem + suffix}], tokenize=False,
                                         add_generation_prompt=True)
    if not text.endswith("<think>\n"):
        text += "<think>\n"
    return tokenizer(text, add_special_tokens=False).input_ids


def last_boxed(text):
    """Content of the last \\boxed{...} in `text` (with nested braces), or None. Copy of BudgetGuidance's."""
    starts = [m.end() for m in re.finditer(r"\\boxed\{", text)]
    if not starts:
        return None
    i, depth = starts[-1], 1
    j = i
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i:j - 1]


def grade(task):
    """BudgetGuidance's grade(): the last boxed answer of the text after </think>, checked with math_verify."""
    from math_verify import parse, verify
    answer_text, gold = task
    prediction = last_boxed(answer_text)
    try:
        # latex2sympy prints an ANTLR version warning on every parse; keep it out of the log
        with contextlib.redirect_stdout(io.StringIO()):
            gold_parsed = parse(f"${gold}$")
            pred_parsed = parse(f"$\\boxed{{{prediction}}}$" if prediction is not None else answer_text)
            return bool(gold_parsed) and bool(pred_parsed) and bool(verify(gold_parsed, pred_parsed))
    except Exception:  # BudgetGuidance's script would stop here; a label run counts it as wrong instead
        return False


# ----------------------------------------------------------------------------------------------------------------------
# Generation


def run_jobs(args, llm, tokenizer, pool, jobs, on_job_done, on_tick, keep_responses=False):
    '''
    Generate and grade every job, keeping the engine full: requests are added question by question while fewer than
    2 x max_num_seqs are unfinished, and answers are graded in `pool` while generation goes on.
    jobs: list of {"question": q, "prompt_ids": ids, "budgets": [b, ...]}; each budget gets args.num_samples requests.
    on_job_done(job, samples) runs when all of a job's requests are generated and graded; samples is a list of
    {"budget", "sample", "correct", "thinking_tokens", "output_tokens", "capped"} (+ "response" if keep_responses).
    on_tick(progress) runs about every args.save_every_s seconds.
    '''
    import vllm_bg
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    engine = llm.llm_engine
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    max_in_flight = 2 * args.max_num_seqs
    open_jobs = {}  # job index -> {"left": requests not yet finished, "samples": [...]}
    next_job, jobs_done, requests_done, tokens_out = 0, 0, 0, 0
    t0 = last_tick = time.time()

    def progress():
        elapsed = time.time() - t0
        return {"elapsed_s": elapsed, "jobs_done": jobs_done, "jobs": len(jobs), "requests_done": requests_done,
                "tokens_out": tokens_out, "tokens_per_s": tokens_out / max(elapsed, 1e-9)}

    while next_job < len(jobs) or engine.has_unfinished_requests():
        while next_job < len(jobs) and engine.get_num_unfinished_requests() < max_in_flight:
            job = jobs[next_job]
            open_jobs[next_job] = {"left": len(job["budgets"]) * args.num_samples, "samples": []}
            for budget in job["budgets"]:
                params = vllm_bg.BudgetSamplingParams(n=1, temperature=args.temperature, top_p=args.top_p,
                                                      max_tokens=budget + args.answer_tokens, detokenize=False,
                                                      token_budget=budget,
                                                      # outputs only when finished: building them for every
                                                      # running request each step costs ~20% of the loop
                                                      output_kind=RequestOutputKind.FINAL_ONLY)
                for s in range(args.num_samples):
                    engine.add_request(f"{next_job}:{budget}:{s}", TokensPrompt(prompt_token_ids=job["prompt_ids"]),
                                       params)
            next_job += 1

        for out in engine.step():
            if not out.finished:
                continue
            j, budget, s = (int(v) for v in out.request_id.split(":"))
            completion = out.outputs[0]
            ids = list(completion.token_ids)
            response = tokenizer.decode(ids, skip_special_tokens=True)
            gold = jobs[j]["question"]["answer"]
            task = (response.split("</think>")[-1], gold)
            sample = {"budget": budget, "sample": s,
                      "correct": pool.apply_async(grade, (task,)) if pool is not None else grade(task),
                      "thinking_tokens": ids.index(think_end_id) if think_end_id in ids else len(ids),
                      "output_tokens": len(ids), "capped": completion.finish_reason == "length"}
            if keep_responses:
                sample["response"] = response
            state = open_jobs[j]
            state["samples"].append(sample)
            state["left"] -= 1
            requests_done += 1
            tokens_out += len(ids)
            if state["left"] == 0:
                samples = state.pop("samples")
                for x in samples:
                    if pool is not None:
                        x["correct"] = x["correct"].get()
                samples.sort(key=lambda x: (x["budget"], x["sample"]))
                del open_jobs[j]
                jobs_done += 1
                on_job_done(jobs[j], samples)

        if time.time() - last_tick >= args.save_every_s:
            on_tick(progress())
            last_tick = time.time()
    on_tick(progress())


def make_llm(args, max_prompt_len, max_budget):
    os.environ.setdefault("VLLM_USE_V1", "0")  # vllm_bg needs the V0 engine
    if args.bg_infer_dir not in sys.path:
        sys.path.insert(0, args.bg_infer_dir)
    import vllm_bg
    max_model_len = max_prompt_len + max_budget + args.answer_tokens + 8
    print(f"vLLM max_model_len {max_model_len} (longest prompt {max_prompt_len} + budget {max_budget} + "
          f"answer {args.answer_tokens})")
    return vllm_bg.make_llm(args.model, args.tokenizer, dtype="bfloat16", max_model_len=max_model_len,
                            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs,
                            enable_chunked_prefill=True, max_num_batched_tokens=args.max_num_batched_tokens,
                            seed=args.seed)


def print_progress(p, what):
    print(f"[{p['elapsed_s'] / 60:7.1f} min] {p['jobs_done']}/{p['jobs']} {what}, {p['requests_done']} requests, "
          f"{p['tokens_out'] / 1e6:.2f}M tokens generated ({p['tokens_per_s']:.0f} tok/s)", flush=True)


def per_budget_stats(samples, budgets):
    stats = []
    for b in budgets:
        xs = [x for x in samples if x["budget"] == b]
        stats.append({"n": len(xs), "correct": sum(x["correct"] for x in xs),
                      "thinking": float(np.mean([x["thinking_tokens"] for x in xs])),
                      "output": float(np.mean([x["output_tokens"] for x in xs])),
                      "capped": sum(x["capped"] for x in xs)})
    return stats


# ----------------------------------------------------------------------------------------------------------------------
# labels mode


def label_settings(args):
    return {k: getattr(args, k) for k in LABEL_SETTINGS}


def check_label_settings(out_dir, args):
    path = os.path.join(out_dir, "bg_label_settings.json")
    settings = label_settings(args)
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        diff = {k: (saved.get(k), v) for k, v in settings.items() if saved.get(k) != v}
        if diff:
            raise ValueError(f"{out_dir} holds labels made with other settings (saved, now): {diff}. "
                             f"Use another --y-stem.")
    else:
        os.makedirs(out_dir, exist_ok=True)
        with open(path, "w") as f:
            json.dump(settings, f, indent=2)


def save_rows(path, rows):
    df = pd.DataFrame(rows)
    df["_n"] = df.question_id.str.rsplit("_", n=1).str[1].astype(int)
    df.sort_values("_n").drop(columns="_n").to_csv(path, index=False)


def run_labels(args, tokenizer, pool):
    out_dir = os.path.join(args.y_stem, f"{args.dataset}_results")
    check_label_settings(out_dir, args)
    grid = np.arange(args.W, args.budgets[-1] + 1, args.W)
    all_questions = load_questions(args.dataset, args.split)

    # Pending questions of every requested batch; finished ones in a batch file are skipped
    batches, jobs = {}, []
    for b in parse_batch_indices(args.batch_idx):
        start, end = b * args.batch_size, min((b + 1) * args.batch_size, len(all_questions))
        if start >= len(all_questions):
            raise ValueError(f"Batch {b} is past the end of {args.dataset} {args.split} ({len(all_questions)} questions)")
        path = os.path.join(out_dir, f"{args.dataset}_Y_{args.split}_{b}.csv")
        rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
        done = {r["question_id"] for r in rows}
        batches[b] = {"path": path, "rows": rows, "size": end - start, "dirty": False}
        pending = [q for q in all_questions[start:end] if q["id"] not in done]
        print(f"Batch {b}: {len(done)} questions already labeled, {len(pending)} to run")
        jobs += [{"question": q, "batch": b, "budgets": args.budgets} for q in pending]
    if not jobs:
        print("Nothing to do")
        return
    for job in jobs:
        job["prompt_ids"] = prompt_token_ids(tokenizer, job["question"]["problem"], args.prompt_suffix)

    llm = make_llm(args, max(len(j["prompt_ids"]) for j in jobs), args.budgets[-1])
    print(f"{len(jobs)} questions x {len(args.budgets)} budgets {args.budgets} x {args.num_samples} samples "
          f"(T={args.temperature}, top_p={args.top_p}, max_tokens = budget + {args.answer_tokens})")

    def on_job_done(job, samples):
        q = job["question"]
        stats = per_budget_stats(samples, args.budgets)
        acc = np.array([s["correct"] / s["n"] for s in stats])
        batch = batches[job["batch"]]
        batch["rows"].append({
            "dataset": args.dataset,
            "question_id": q["id"],
            "question_text": q["problem"],
            "split": args.split,
            # Plain floats so the CSV holds "[0.25, ...]" (read with json.loads / ast.literal_eval)
            "early_stop_correct_proportions": [round(float(v), 4) for v in np.interp(grid, args.budgets, acc)],
            "budgets": list(args.budgets),
            "correct_counts": [s["correct"] for s in stats],
            "num_samples": args.num_samples,
            "mean_thinking_tokens": [round(s["thinking"], 1) for s in stats],
            "mean_output_tokens": [round(s["output"], 1) for s in stats],
            "capped_counts": [s["capped"] for s in stats],
        })
        batch["dirty"] = True
        print(f"  {q['id']}: " + " ".join(f"{b}:{a:.2f}" for b, a in zip(args.budgets, acc)), flush=True)

    def save(final=False):
        for b, batch in batches.items():
            if batch["dirty"]:
                save_rows(batch["path"], batch["rows"])
                batch["dirty"] = False
                if final or len(batch["rows"]) == batch["size"]:
                    print(f"Batch {b}: {len(batch['rows'])}/{batch['size']} questions in {batch['path']}")

    def on_tick(p):
        save()
        print_progress(p, "questions")

    run_jobs(args, llm, tokenizer, pool, jobs, on_job_done, on_tick)
    save(final=True)

    # Summary over the questions labeled in this run
    rows = [r for batch in batches.values() for r in batch["rows"] if isinstance(r["correct_counts"], list)]
    if rows:
        acc = np.array([np.array(r["correct_counts"]) / r["num_samples"] for r in rows])
        think = np.array([r["mean_thinking_tokens"] for r in rows])
        capped = np.array([r["capped_counts"] for r in rows]).sum(0) / (len(rows) * args.num_samples)
        print("\nbudget  mean label  mean thinking tokens  capped")
        for i, b in enumerate(args.budgets):
            print(f"{b:6d}  {acc[:, i].mean():10.3f}  {think[:, i].mean():20.0f}  {capped[i]:6.1%}")


# ----------------------------------------------------------------------------------------------------------------------
# eval mode


def run_eval(args, tokenizer, pool):
    questions = load_questions(args.dataset, args.split)
    if args.limit is not None:
        questions = questions[:args.limit]
    if args.allocation_csv is not None:
        alloc = pd.read_csv(args.allocation_csv, usecols=["question_id", args.column])
        by_id = dict(zip(alloc.question_id, alloc[args.column]))
        missing = [q["id"] for q in questions if q["id"] not in by_id]
        if missing:
            raise ValueError(f"{args.allocation_csv} has no {args.column} for {len(missing)} questions, e.g. {missing[:3]}")
        budgets = [int(by_id[q["id"]]) for q in questions]
        if min(budgets) <= 0:
            raise ValueError(f"{args.column} must hold positive budgets")
        name = args.name or f"{args.dataset}_{args.split}_{args.column}"
    else:
        budgets = [args.budget] * len(questions)
        name = args.name or f"{args.dataset}_{args.split}_uniform_B{args.budget}"
    os.makedirs(args.out_dir, exist_ok=True)
    out_csv, out_json = os.path.join(args.out_dir, f"{name}.csv"), os.path.join(args.out_dir, f"{name}.json")
    out_jsonl = os.path.join(args.out_dir, f"{name}.jsonl")
    if os.path.exists(out_json) and not args.overwrite:
        # No resume: questions still running at a kill are the long ones, and rerunning only those biases accuracy
        raise FileExistsError(f"{out_json} exists; pass --overwrite or another --name")

    jobs = [{"question": q, "budgets": [b], "prompt_ids": prompt_token_ids(tokenizer, q["problem"], args.prompt_suffix)}
            for q, b in zip(questions, budgets)]
    llm = make_llm(args, max(len(j["prompt_ids"]) for j in jobs), max(budgets))
    print(f"{len(jobs)} {args.dataset} {args.split} questions, mean budget {np.mean(budgets):.1f}, "
          f"{args.num_samples} samples each (T={args.temperature}, top_p={args.top_p}, "
          f"max_tokens = budget + {args.answer_tokens})")

    rows, responses = [], []
    settings = {k: getattr(args, k) for k in ("dataset", "split", "budget", "allocation_csv", "column", "limit",
                                              "num_samples", "model", "tokenizer", "prompt_suffix", "temperature",
                                              "top_p", "answer_tokens", "seed")}

    def on_job_done(job, samples):
        q = job["question"]
        (st,) = per_budget_stats(samples, job["budgets"])
        rows.append({"question_id": q["id"], "unique_id": q["unique_id"], "level": q["level"], "subject": q["subject"],
                     "budget": job["budgets"][0], "num_samples": st["n"], "num_correct": st["correct"],
                     "accuracy": st["correct"] / st["n"], "mean_thinking_tokens": round(st["thinking"], 1),
                     "mean_output_tokens": round(st["output"], 1), "capped": st["capped"]})
        if args.save_responses:
            responses.extend({"question_id": q["id"], **x} for x in samples)

    def summary():
        df = pd.DataFrame(rows)
        n = max(len(df), 1)
        return {"questions": len(df), "accuracy": float(df.accuracy.mean()) if len(df) else None,
                "accuracy_se": float(df.accuracy.std(ddof=1) / np.sqrt(n)) if len(df) > 1 else None,
                "mean_budget": float(df.budget.mean()) if len(df) else None,
                "mean_thinking_tokens": float(df.mean_thinking_tokens.mean()) if len(df) else None,
                "mean_output_tokens": float(df.mean_output_tokens.mean()) if len(df) else None,
                "capped_rate": float(df.capped.sum() / (df.num_samples.sum() or 1)) if len(df) else None}

    def save(final):
        if rows:
            save_rows(out_csv, rows)
        with open(out_json, "w") as f:
            json.dump({"settings": settings, "complete": final, "summary": summary()}, f, indent=2)
        if final and args.save_responses:
            with open(out_jsonl, "w") as f:
                for r in responses:
                    f.write(json.dumps(r) + "\n")

    def on_tick(p):
        save(final=False)
        print_progress(p, "questions")

    run_jobs(args, llm, tokenizer, pool, jobs, on_job_done, on_tick, keep_responses=args.save_responses)
    save(final=True)
    print(json.dumps(summary(), indent=2))
    print(f"Saved per-question results to {out_csv} and the summary to {out_json}")


def main():
    args = parse_args()
    # Start the grading pool before vLLM initializes CUDA ("spawn" keeps the workers free of CUDA state)
    pool = get_context("spawn").Pool(args.num_workers) if args.num_workers > 0 else None
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    try:
        if args.mode == "labels":
            run_labels(args, tokenizer, pool)
        else:
            run_eval(args, tokenizer, pool)
    finally:
        if pool is not None:
            pool.close()


if __name__ == "__main__":
    main()
