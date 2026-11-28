"""Compare two result folders written by run.py / run_cacheblend.py.

python compare_runs.py <reference_dir> <candidate_dir>

- score  : per-sample score from results.jsonl (same score = same final answer quality)
- TTFT   : mean TTFT per role from results.jsonl
- tokens : generated token ids per call from calls_ids.jsonl, when both folders have it
"""
import json
import os
import sys
from collections import defaultdict


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main(ref_dir, cand_dir):
    ref = {r["id"]: r for r in load_jsonl(os.path.join(ref_dir, "results.jsonl"))}
    cand = {r["id"]: r for r in load_jsonl(os.path.join(cand_dir, "results.jsonl"))}
    ids = [i for i in cand if i in ref]
    same = sum(ref[i]["score"] == cand[i]["score"] for i in ids)
    print(f"samples: {len(ids)}  same score: {same}/{len(ids)}")
    for name, rows in (("ref ", ref), ("cand", cand)):
        f1 = 100 * mean([rows[i]["score"] for i in ids])
        ttft = defaultdict(list)
        for i in ids:
            for c in rows[i].get("calls", []):
                ttft[c["role"]].append(c["ttft_s"])
        print(f"{name}: score {f1:.1f}  " + "  ".join(f"{k} TTFT {mean(v):.1f}s" for k, v in ttft.items()))

    key = lambda r: (r["id"], r["role"], r["round"])  # noqa: E731
    ref_ids = {key(r): r["new_ids"] for r in load_jsonl(os.path.join(ref_dir, "calls_ids.jsonl"))}
    cand_ids = {key(r): r["new_ids"] for r in load_jsonl(os.path.join(cand_dir, "calls_ids.jsonl"))}
    common = [k for k in cand_ids if k in ref_ids and k[0] in ids]
    if common:
        exact = [k for k in common if ref_ids[k] == cand_ids[k]]
        print(f"calls: {len(common)}  token-identical: {len(exact)}/{len(common)}")
        for k in common:
            if ref_ids[k] != cand_ids[k]:
                print("  differs:", k)


if __name__ == "__main__":
    main(*sys.argv[1:3])
