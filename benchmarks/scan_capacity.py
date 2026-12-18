"""扫描 max_num_batched_tokens 对 KV cache 容量的影响。

每个配置在独立子进程里启动一次 LLM（只到 allocate_kv_cache 为止），
记录真实 num_kvcache_blocks，再换算成各上下文长度下的最大并发。

背景（见 docs/capacity_baseline.md）：
  nano-vllm 的 warmup 用 max_num_batched_tokens 跑一次 prefill，
  激活峰值 peak-current 会从显存预算里扣除，因此 prefill batch 上限越小，
  留给 KV cache 的 block 越多。本脚本量化这条曲线。

用法：
  CUDA_VISIBLE_DEVICES=6 python benchmarks/scan_capacity.py \
      --model ./models/Qwen3-14B --mbt 1024 2048 4096 8192 16384
"""

import argparse
import json
import os
import subprocess
import sys

_CHILD = r"""
import json, sys, torch
from nanovllm import LLM
mbt, util, maxlen, model = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
try:
    llm = LLM(model, enforce_eager=True, gpu_memory_utilization=util,
              max_num_batched_tokens=mbt, max_model_len=maxlen)
    n = llm.model_runner.config.num_kvcache_blocks
    free, total = torch.cuda.mem_get_info()
    llm.exit()
    print("RESULT" + json.dumps({"mbt": mbt, "util": util, "max_model_len": maxlen,
                                 "blocks": n, "free_gb": free/1024**3,
                                 "total_gb": total/1024**3}))
except Exception as e:
    print("RESULT" + json.dumps({"mbt": mbt, "util": util, "max_model_len": maxlen,
                                 "error": f"{type(e).__name__}: {e}"}))
"""


def run_child(model, mbt, util, maxlen):
    code = _CHILD
    args = [sys.executable, "-c", code, str(mbt), str(util), str(maxlen), model]
    out = subprocess.run(args, capture_output=True, text=True,
                         env={**os.environ}, timeout=600)
    for line in out.stdout.splitlines():
        if line.startswith("RESULT"):
            return json.loads(line[len("RESULT"):])
    return {"mbt": mbt, "error": (out.stderr or out.stdout)[-500:]}


def max_concurrency(blocks, block_size, ctx):
    bpr = (ctx + block_size - 1) // block_size
    return blocks // bpr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Qwen3-14B")
    ap.add_argument("--mbt", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--util", type=float, default=0.9)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--output", default="benchmarks/capacity_scan.csv")
    args = ap.parse_args()

    rows = []
    print(f"{'max_batched_tokens':>20} | {'blocks':>6} | {'kv_gb':>6} | "
          f"{'ctx1k':>6} {'ctx2k':>6} {'ctx4k':>6} {'ctx8k':>6}")
    for mbt in args.mbt:
        r = run_child(args.model, mbt, args.util, args.max_model_len)
        if "error" in r:
            print(f"{mbt:>20} | ERROR: {r['error'][:80]}")
            continue
        n = r["blocks"]
        kv_gb = n * 40 / 1024  # Qwen3-14B FP16 block_bytes=40MB; 记录用
        c = {ctx: max_concurrency(n, args.block_size, ctx) for ctx in [1024, 2048, 4096, 8192]}
        rows.append({"mbt": mbt, "blocks": n, "free_gb": round(r["free_gb"], 2), **c})
        print(f"{mbt:>20} | {n:>6} | {kv_gb:>6.2f} | "
              f"{c[1024]:>6} {c[2048]:>6} {c[4096]:>6} {c[8192]:>6}")

    if rows:
        keys = list(rows[0].keys())
        with open(args.output, "w") as f:
            f.write(",".join(str(k) for k in keys) + "\n")
            for row in rows:
                f.write(",".join(str(row[k]) for k in keys) + "\n")
        print(f"\nsaved -> {args.output}")


if __name__ == "__main__":
    main()