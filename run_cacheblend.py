"""Run the baseline pipeline (run.py) with cross-agent document-cache sharing.

python run_cacheblend.py --mode final --model qwen3.5-0.8b --benchmark longbench --context_length 4k --tools calculator --num_samples 12

Options handled here (everything else is passed to run.py unchanged):
  --mode             original | share (1) | correct (2) | final (3, default)
  --recompute_ratio  share of document tokens recomputed per reused call (default 0.1)
  --pool_ratio       final only: share of document tokens that keep recomputation material (default 0.3)
  --pin_mb           Windows only: pin this many MB of working set and lock the weights (measurement aid)

Besides run.py's outputs, calls_ids.jsonl stores the generated token ids of every call,
so two runs can be compared token by token (see compare_runs.py).
"""
import argparse
import json
import logging
import os
import sys

import run
from cacheblend.llm import MODES, BlendLLM
from execution import pipeline


def parse_args():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--mode", choices=MODES, default="final")
    p.add_argument("--recompute_ratio", type=float, default=0.1)
    p.add_argument("--pool_ratio", type=float, default=0.3)
    p.add_argument("--pin_mb", type=int, default=None)
    opts, rest = p.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return opts


def out_dir():
    for h in logging.getLogger().handlers:
        if isinstance(h, logging.FileHandler):
            return os.path.dirname(h.baseFilename)
    return None


def main():
    opts = parse_args()
    state = {}

    def make_llm(model, dtype=None):
        state["llm"] = BlendLLM(model, dtype, mode=opts.mode, pin_mb=opts.pin_mb,
                                recompute_ratio=opts.recompute_ratio, pool_ratio=opts.pool_ratio)
        logging.getLogger("cacheblend").info("options: %s", vars(opts))
        return state["llm"]

    def run_sample(sample, bench, *a, **k):
        llm = state["llm"]
        llm.start_sample(bench.task_text(sample))
        result = pipeline.run_sample(sample, bench, *a, **k)
        if llm.records:
            with open(os.path.join(out_dir(), "calls_ids.jsonl"), "a", encoding="utf-8") as f:
                for call, rec in zip(result["calls"], llm.records):
                    f.write(json.dumps({"id": sample["id"], "role": call["role"], "round": call["round"], **rec}) + "\n")
        return result

    run.LocalLLM = make_llm
    run.run_sample = run_sample
    run.main()


if __name__ == "__main__":
    main()
