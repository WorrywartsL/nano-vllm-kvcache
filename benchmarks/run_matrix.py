"""实验矩阵：baseline vs C++ block manager，多轮/RAG workload。

workload：固定 system prompt + 共享检索文档前缀 + 不同问题。
通过 repeat 共享前缀，制造 prefix cache 命中机会。

用法：
  PYTHONPATH=build python benchmarks/run_matrix.py --repeats 3
"""

import argparse
import statistics
import time

import torch
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams


SYSTEM = (
    "你是一个严谨的技术助理。请基于给定的检索文档回答用户问题，"
    "回答要简洁准确，必要时引用文档中的关键结论，不要编造未提供的信息。"
)

DOC = (
    "KV Cache 是自回归推理中的关键优化：在 prefill 阶段为每个 token 计算并缓存 "
    "Key/Value，decode 阶段复用这些缓存，避免重复计算。PagedAttention 把 KV Cache "
    "切分成固定大小的 block，用 block table 做逻辑到物理的间接映射，从而支持共享、"
    "减少碎片。Prefix caching 通过复用相同前缀的 block 降低重复 prefill 开销。"
    "LRU-K 是一种缓存淘汰策略，记录每个 block 最近 K 次访问时间，淘汰第 K 近访问最旧的块。"
)

QUESTIONS = [
    "KV Cache 在什么阶段被写入？",
    "PagedAttention 如何减少显存碎片？",
    "prefix caching 的命中率怎么定义？",
    "LRU-K 和 LRU 的区别是什么？",
    "为什么 decode 阶段受显存带宽限制？",
    "如何估算一段对话的 KV Cache 占用？",
    "block table 的作用是什么？",
    "copy-on-write 什么时候触发？",
]


def build_prompts(tokenizer, repeat: int):
    prompts = []
    for r in range(repeat):
        for q in QUESTIONS:
            sys_prompt = f"{SYSTEM}\n\n[检索文档 {r}]\n{DOC}\n"
            prompts.append(tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_prompt},
                 {"role": "user", "content": q}],
                tokenize=False, add_generation_prompt=True,
            ))
    return prompts


def measure(llm, prompts, max_tokens):
    start = time.perf_counter()
    first, finish, ntok = {}, {}, {}
    last = {}

    def on_token(seqs, now, _is_prefill):
        for seq in seqs:
            sid = seq.seq_id
            comp = seq.num_completion_tokens
            if comp > last.get(sid, 0):
                if sid not in first:
                    first[sid] = now
                ntok[sid] = comp
                last[sid] = comp
                if seq.is_finished:
                    finish[sid] = now

    llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_tokens),
                 use_tqdm=False, on_token=on_token)
    ttfts = [first[s] - start for s in first]
    tpots = [(finish[s] - first[s]) / (ntok[s] - 1) for s in first if ntok[s] > 1]
    wall = max(finish.values()) - start
    total = sum(ntok.values())
    return {
        "ttft_p50": statistics.median(ttfts) * 1e3,
        "ttft_p99": sorted(ttfts)[int(0.99 * (len(ttfts) - 1))] * 1e3,
        "tpot_p50": statistics.median(tpots) * 1e3,
        "wall": wall,
        "req_per_s": len(ttfts) / wall,
        "tok_per_s": total / wall,
    }


def run_config(model, cpp, lru_k, prompts, max_tokens, repeats):
    llm = LLM(model, enforce_eager=True, cpp_block_manager=cpp, lru_k=lru_k)
    llm.generate(prompts[:1], SamplingParams(temperature=0.0, max_tokens=8), use_tqdm=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    res = [measure(llm, prompts, max_tokens) for _ in range(repeats)]
    peak = torch.cuda.max_memory_allocated() / 1024**3
    agg = {k: statistics.median([r[k] for r in res]) for k in res[0]}
    agg["peak_mem_gb"] = peak
    llm.exit()
    import torch.distributed as dist
    if dist.is_initialized():
        dist.destroy_process_group()
    import gc
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--output", default="benchmarks/results_matrix.csv")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = build_prompts(tok, args.repeat)
    print(f"num requests: {len(prompts)}, prefix tokens per req: ~{len(tok.encode(DOC))}")

    configs = [
        ("baseline", False, 1),
        ("cpp_lru", True, 1),
        ("cpp_lru2", True, 2),
    ]

    rows = []
    header = ["config", "ttft_p50_ms", "ttft_p99_ms", "tpot_p50_ms",
              "req_per_s", "tok_per_s", "peak_mem_gb"]
    for name, cpp, k in configs:
        agg = run_config(args.model, cpp, k, prompts, args.max_tokens, args.repeats)
        row = [name, agg["ttft_p50"], agg["ttft_p99"], agg["tpot_p50"],
               agg["req_per_s"], agg["tok_per_s"], agg["peak_mem_gb"]]
        rows.append(row)
        print(f"{name:10s} TTFT p50/p99={row[1]:.1f}/{row[2]:.1f}ms  "
              f"TPOT={row[3]:.1f}ms  req/s={row[4]:.2f}  tok/s={row[5]:.1f}  "
              f"peak={row[6]:.2f}GB")

    with open(args.output, "w") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + "\n")
    print(f"\nsaved -> {args.output}")


if __name__ == "__main__":
    main()
