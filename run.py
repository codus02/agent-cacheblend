"""CLI 진입점.

python run.py --model qwen3.5-0.8b --benchmark humaneval --num_samples 5
python run.py --model gemma3-1b --benchmark longbench --context_length 8k --num_samples 3 --max_output_length 256
"""
import argparse
import json
import logging
import os
import random
import sys
import time
import traceback
from collections import Counter
from importlib.metadata import version

import numpy as np
import torch
from dotenv import load_dotenv

from benchmark import BENCHMARKS
from benchmark.longbench import DEFAULT_TASKS
from execution.agent import Actor, Critic, Planner
from execution.llm import LocalLLM
from execution.pipeline import run_sample
from execution.prompt import PROMPT_SETS
from execution.tool import enabled_tools, tool_desc, tool_usage

logger = logging.getLogger("run")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="qwen3.5-0.8b, gemma3-1b 또는 HF id")
    p.add_argument("--benchmark", required=True, choices=list(BENCHMARKS))
    p.add_argument("--context_length", default="4k", help="longbench 전용. 4k/8k/16k 또는 정수")
    p.add_argument("--num_samples", type=int, default=None, help="돌릴 case 수. 생략하면 전체")
    p.add_argument("--max_output_length", type=int, default=512, help="LLM 호출 1회당 최대 생성 token 수")
    p.add_argument("--longbench_tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--tools", default="calculator,search")
    p.add_argument("--dtype", default=None, choices=["float32", "bfloat16"])
    p.add_argument("--num_threads", type=int, default=None)
    p.add_argument("--output_dir", default="result")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(args, bench, rows):
    calls = [c for row in rows for c in row.get("calls", [])]
    per_role = {}
    for role in ("planner", "actor", "critic"):
        role_calls = [c for c in calls if c["role"] == role]
        per_role[role] = {
            "calls": len(role_calls),
            **{f"mean_{k}": mean([c[k] for c in role_calls])
               for k in ("prompt_tokens", "ttft_s", "total_s", "cache_bytes_final")},
        }
    return {
        "args": vars(args),
        "versions": {pkg: version(pkg) for pkg in ("torch", "transformers", "numpy", "psutil")},
        "metric": bench.METRIC,
        "score": (mean([row["score"] for row in rows]) or 0) * bench.SCALE,
        "num_samples": len(rows),
        "num_errors": sum("error" in row for row in rows),
        "mean_rounds_executed": mean([row.get("rounds_executed") for row in rows]),
        "termination": Counter(row["termination"] for row in rows if "termination" in row),
        "plan_parse_failed": sum(bool(row.get("plan_parse_failed")) for row in rows),
        "per_role": per_role,
        "peak_rss_mb": max((c["peak_rss_mb"] for c in calls), default=None),
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    load_dotenv()

    out_dir = os.path.join(args.output_dir, args.benchmark,
                           f"{args.model.replace('/', '_')}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out_dir)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(os.path.join(out_dir, "log.txt"), encoding="utf-8")],
    )
    logger.info("args: %s", vars(args))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.num_threads:
        torch.set_num_threads(args.num_threads)

    # 시작 단계(모델 로드, 데이터 로드) 오류는 잡지 않고 그대로 중단한다
    bench = BENCHMARKS[args.benchmark]
    tools = enabled_tools([t for t in args.tools.split(",") if t])
    logger.info("enabled tools: %s", tools)
    t0 = time.perf_counter()
    llm = LocalLLM(args.model, args.dtype)
    logger.info("loaded %s (%s) in %.1fs", llm.model_id, llm.dtype, time.perf_counter() - t0)
    samples = bench.load(args, llm.tokenizer)
    logger.info("%d samples", len(samples))

    prompt_set = PROMPT_SETS[args.benchmark](tool_desc(tools), tool_usage(tools))
    planner, actor, critic = (cls(llm, prompt_set, args.max_output_length) for cls in (Planner, Actor, Critic))

    rows = []
    results_path = os.path.join(out_dir, "results.jsonl")
    for i, sample in enumerate(samples, 1):
        row = {"id": sample["id"], "task_name": sample["task_name"]}
        t0 = time.perf_counter()
        try:
            row.update(run_sample(sample, bench, planner, actor, critic, tools, llm.tokenizer))
            row["score"] = bench.score(row["final_answer"], sample)
        except Exception as e:
            logger.error("sample %s failed:\n%s", sample["id"], traceback.format_exc())
            row.update(score=0.0, error=f"{type(e).__name__}: {e}")
        row["wall_s"] = time.perf_counter() - t0
        rows.append(row)
        with open(results_path, "a", encoding="utf-8") as f:  # sample 마다 바로 남긴다
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        logger.info("[%d/%d] %s score=%.3f rounds=%s/%s termination=%s wall=%.1fs", i, len(samples),
                    row["id"], row["score"], row.get("rounds_executed"), row.get("rounds_planned"),
                    row.get("termination", "error"), row["wall_s"])

    summary = summarize(args, bench, rows)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("%s = %.2f over %d samples -> %s", summary["metric"], summary["score"], len(rows), out_dir)


if __name__ == "__main__":
    main()
