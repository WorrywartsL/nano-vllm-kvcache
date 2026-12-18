import time
import argparse
import statistics

import torch
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams


PROMPTS = [
    "请用一句话解释什么是 KV Cache。",
    "解释 prefill 和 decode 阶段的区别。",
    "什么是 PagedAttention？它解决了什么问题？",
    "简述 continuous batching 的工作原理。",
    "如何估算一段对话的 KV Cache 显存占用？",
    "给出一个使用 LRU 的缓存淘汰策略伪代码。",
    "解释 TTFT 和 TPOT 分别衡量什么。",
    "谈谈大模型推理中显存瓶颈的来源。",
    "什么是 prefix caching，能带来什么收益？",
    "解释 copy-on-write 在 KV Cache 中的作用。",
    "请详细说明 vLLM 中 block table 的作用，以及它如何把逻辑块映射到物理块，并解释为什么这种间接寻址可以让不同请求安全地共享同一份物理 KV 数据，同时避免显存碎片。",
    "结合操作系统中的虚拟内存分页机制，类比说明 PagedAttention 的设计思想，重点比较页表、缺页、换出（swap）在 GPU 显存管理中的对应概念，并讨论与 CPU 分页相比有哪些额外的约束。",
    "从吞吐和延迟两个角度分析：为什么在长上下文场景下，prefill 阶段通常受算力限制，而 decode 阶段通常受显存带宽限制？给出你的推理过程。",
    "假设你需要为一个支持多轮对话的在线服务设计 KV Cache 管理方案，请描述你会如何平衡前缀复用的收益与显存占用，并说明你会选择哪种淘汰策略以及理由。",
    "解释量化（quantization）对 KV Cache 的影响，说明 INT8 KV Cache 相比 FP16 能节省多少显存，并讨论精度损失可能来自哪些方面。",
    "设计一个实验来验证 prefix caching 是否有效：你需要控制哪些变量？如何定义命中率？如何避免测量误差？请给出一条可复现的实验命令思路。",
]

DEFAULT_BS = 16


def build_prompts(batch):
    if batch <= len(PROMPTS):
        return PROMPTS[:batch]
    out = []
    i = 0
    while len(out) < batch:
        out.append(PROMPTS[i % len(PROMPTS)])
        i += 1
    return out


def quantile(data, q):
    if not data:
        return float("nan")
    data = sorted(data)
    idx = min(len(data) - 1, int(round((len(data) - 1) * q)))
    return data[idx]


def run_once(llm, tokenizer, prompts, max_tokens, temperature):
    start = time.perf_counter()
    first_token = {}
    finish = {}
    num_tokens = {}
    last = {}

    def on_token(seqs, now, _is_prefill):
        for seq in seqs:
            sid = seq.seq_id
            comp = seq.num_completion_tokens
            if comp > last.get(sid, 0):
                if sid not in first_token:
                    first_token[sid] = now
                num_tokens[sid] = comp
                last[sid] = comp
                if seq.is_finished:
                    finish[sid] = now

    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    llm.generate(prompts, sp, use_tqdm=False, on_token=on_token)

    ttfts, tpots, e2es = [], [], []
    total = 0
    for sid in first_token:
        ttft = first_token[sid] - start
        ttfts.append(ttft)
        e2e = finish[sid] - start
        e2es.append(e2e)
        if num_tokens[sid] > 1:
            tpots.append((finish[sid] - first_token[sid]) / (num_tokens[sid] - 1))
        total += num_tokens[sid]
    wall = (max(finish.values()) if finish else start) - start
    return {
        "num_reqs": len(ttfts),
        "ttft_p50": statistics.median(ttfts) if ttfts else float("nan"),
        "ttft_p99": quantile(ttfts, 0.99),
        "tpot_p50": statistics.median(tpots) if tpots else float("nan"),
        "tpot_p99": quantile(tpots, 0.99),
        "e2e_p50": statistics.median(e2es) if e2es else float("nan"),
        "wall_time": wall,
        "req_per_s": len(ttfts) / wall if wall > 0 else float("nan"),
        "tok_per_s": total / wall if wall > 0 else float("nan"),
        "total_tokens": total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--output", default="benchmarks/results_baseline_metrics.csv")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"loading model: {args.model}")
    llm = LLM(args.model, enforce_eager=True)

    rows = []
    header = ["batch", "ttft_p50_ms", "ttft_p99_ms", "tpot_p50_ms", "tpot_p99_ms",
              "e2e_p50_ms", "req_per_s", "tok_per_s", "peak_mem_gb", "total_tokens"]

    for batch in args.batches:
        prompts = build_prompts(batch)
        llm.generate(prompts, SamplingParams(temperature=args.temperature, max_tokens=8), use_tqdm=False)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        results = []
        for _ in range(args.repeats):
            results.append(run_once(llm, tokenizer, prompts, args.max_tokens, args.temperature))
            torch.cuda.synchronize()

        peak = torch.cuda.max_memory_allocated() / 1024**3
        agg = {k: statistics.median([r[k] for r in results]) for k in results[0]}
        row = [
            batch,
            agg["ttft_p50"] * 1e3, agg["ttft_p99"] * 1e3,
            agg["tpot_p50"] * 1e3, agg["tpot_p99"] * 1e3,
            agg["e2e_p50"] * 1e3,
            agg["req_per_s"], agg["tok_per_s"],
            peak, agg["total_tokens"],
        ]
        rows.append(row)
        print(f"batch={batch:2d}  TTFT p50/p99={row[1]:.1f}/{row[2]:.1f}ms  "
              f"TPOT p50/p99={row[3]:.1f}/{row[4]:.1f}ms  "
              f"req/s={row[6]:.2f}  tok/s={row[7]:.1f}  peak={peak:.2f}GB")

    with open(args.output, "w") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + "\n")
    print(f"\nsaved -> {args.output}")


if __name__ == "__main__":
    main()
