"""淘汰策略的 trace 驱动模拟器（无需 GPU，确定性可复现）。

为什么用模拟器而不是端到端 GPU benchmark：
  1. 共享 GPU 显存/负载波动大，端到端数字不可复现；
  2. 淘汰策略的差异体现在"前缀命中率"上，模拟器能精确隔离并统计；
  3. 同一 trace 下 FIFO/LRU/LRU-K 的唯一变量是策略，公平。

它直接复用生产用的 CppBlockManager（C++ runtime + 缓存保留语义），
所以测的是真实实现，不是另写一份模型。

workload：模拟多轮/RAG 场景——
  - 若干"文档前缀"（各 >= 1 个完整 block，256 token）；
  - 每个请求 = 某个文档前缀 + 不同的尾部问题；
  - 随机交错访问，制造重复前缀 + 显存压力（block 数受限 -> 触发淘汰）。

用法：
  PYTHONPATH=build:python python benchmarks/sim_eviction.py --policy fifo lru lruk
"""

import argparse
import random
import statistics
import sys

from nanovllm.engine.cpp_block_manager import (
    CppBlockManager, POLICY_FIFO, POLICY_LRU, POLICY_LRU_K,
)
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

POLICY_MAP = {"fifo": POLICY_FIFO, "lru": POLICY_LRU, "lruk": POLICY_LRU_K}


def make_doc_prefix(rng, doc_id, block_size, num_blocks):
    """构造一个文档前缀：num_blocks 个完整 block 的 token。"""
    # 用 doc_id 做种子，保证同一文档每次前缀完全相同
    r = random.Random(1000 + doc_id)
    return [r.randrange(1, 50000) for _ in range(block_size * num_blocks)]


def build_trace(num_docs, num_blocks_per_doc, block_size, num_requests, tail_len,
                seed=0, zipf=1.0):
    """返回 [(doc_id, full_token_list), ...] 的请求 trace。

    doc 访问用 Zipf 偏斜（zipf>0 越大越偏斜），模拟真实 RAG/多轮里
    "少数热门文档被反复检索"的分布。
    """
    rng = random.Random(seed)
    docs = [make_doc_prefix(rng, d, block_size, num_blocks_per_doc) for d in range(num_docs)]
    # 预生成 Zipf 权重
    if zipf > 0:
        weights = [1.0 / (r + 1) ** zipf for r in range(num_docs)]
        total = sum(weights)
        cum = []
        acc = 0.0
        for w in weights:
            acc += w / total
            cum.append(acc)
    trace = []
    for _ in range(num_requests):
        if zipf > 0:
            u = rng.random()
            doc_id = 0
            for i, c in enumerate(cum):
                if u <= c:
                    doc_id = i
                    break
        else:
            doc_id = rng.randrange(num_docs)
        tail = [rng.randrange(1, 50000) for _ in range(tail_len)]
        trace.append((doc_id, docs[doc_id] + tail))
    return trace


def simulate(policy_code, args):
    """用给定策略回放 trace，返回统计。"""
    Sequence.block_size = args.block_size
    bm = CppBlockManager(
        num_blocks=args.capacity_blocks,
        block_size=args.block_size,
        lru_k=args.lru_k,
        policy=policy_code,
    )

    trace = build_trace(args.num_docs, args.doc_blocks, args.block_size,
                        args.num_requests, args.tail_len, args.seed, args.zipf)

    total_prompt_blocks = 0
    hit_blocks_total = 0
    per_req_hit = []

    for doc_id, toks in trace:
        seq = Sequence(toks, SamplingParams())
        seq.num_tokens = len(toks)

        cached = bm.can_allocate(seq)
        if cached == -1:
            # 空间不够（连淘汰都无法满足），跳过该请求（记录为 miss）
            per_req_hit.append(0.0)
            total_prompt_blocks += seq.num_blocks
            continue
        bm.allocate(seq, cached)

        # 模拟 prefill 完成：hash 所有完整 block
        seq.num_cached_tokens = 0
        seq.num_scheduled_tokens = len(toks)
        bm.hash_blocks(seq)

        prompt_blocks = seq.num_blocks
        hit_blocks_total += cached
        total_prompt_blocks += prompt_blocks
        per_req_hit.append(cached / prompt_blocks if prompt_blocks else 0.0)

        # 请求结束，释放（块留作缓存候选，触发后续淘汰）
        bm.deallocate(seq)

    stats = bm.stats()
    return {
        "policy": {POLICY_FIFO: "fifo", POLICY_LRU: "lru", POLICY_LRU_K: "lruk"}[policy_code],
        "block_hit_rate": hit_blocks_total / total_prompt_blocks if total_prompt_blocks else 0.0,
        "req_hit_rate": statistics.mean(per_req_hit) if per_req_hit else 0.0,
        "evictions": stats["evictions"],
        "final_evictable": stats["num_evictable"],
        "final_used": stats["num_used"],
        "total_prompt_blocks": total_prompt_blocks,
        "hit_blocks": hit_blocks_total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="+", default=["fifo", "lru", "lruk"],
                    choices=list(POLICY_MAP))
    ap.add_argument("--capacity-blocks", type=int, default=64,
                    help="KV 容量（block 数），限制到会触发淘汰")
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--num-docs", type=int, default=8, help="不同文档前缀数量")
    ap.add_argument("--doc-blocks", type=int, default=2, help="每个文档前缀的 block 数")
    ap.add_argument("--num-requests", type=int, default=400)
    ap.add_argument("--tail-len", type=int, default=64, help="每个请求尾部 token 数")
    ap.add_argument("--lru-k", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zipf", type=float, default=1.2, help="文档访问偏斜，0=均匀")
    ap.add_argument("--output", default="benchmarks/sim_eviction.csv")
    args = ap.parse_args()

    print(f"capacity={args.capacity_blocks} blocks, {args.num_docs} docs x "
          f"{args.doc_blocks} blocks (block_size={args.block_size}), "
          f"{args.num_requests} reqs, tail={args.tail_len}")
    print(f"{'policy':>8} | {'block_hit':>9} | {'req_hit':>8} | "
          f"{'evictions':>9} | {'hit_blocks':>10}")

    rows = []
    for p in args.policy:
        r = simulate(POLICY_MAP[p], args)
        rows.append(r)
        print(f"{r['policy']:>8} | {r['block_hit_rate']:>9.3f} | "
              f"{r['req_hit_rate']:>8.3f} | {r['evictions']:>9} | {r['hit_blocks']:>10}")

    keys = ["policy", "block_hit_rate", "req_hit_rate", "evictions",
            "final_evictable", "final_used", "total_prompt_blocks", "hit_blocks"]
    with open(args.output, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) if not isinstance(r[k], float) else f"{r[k]:.4f}"
                             for k in keys) + "\n")
    print(f"\nsaved -> {args.output}")


if __name__ == "__main__":
    main()