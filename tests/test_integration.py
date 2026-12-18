import argparse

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
    "请详细说明 vLLM 中 block table 的作用。",
    "结合操作系统分页机制，类比说明 PagedAttention 的设计思想。",
    "从吞吐和延迟两个角度分析 prefill 与 decode 的瓶颈。",
    "设计一个 KV Cache 管理方案并说明淘汰策略。",
    "解释量化对 KV Cache 的影响。",
    "设计一个实验来验证 prefix caching 是否有效。",
    "分享一个 KV Cache 的典型调优案例。",
    "解释 block size 对显存碎片的影响。",
    "为什么要区分 prefill 和 decode 的 attention kernel？",
    "如何避免 prefix cache 污染？",
]


def run(model, cpp, prompts, max_tokens=64):
    llm = LLM(model, enforce_eager=True, cpp_block_manager=cpp, lru_k=1)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_tokens), use_tqdm=False)
    return [o["token_ids"] for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in PROMPTS
    ]

    base = run(args.model, False, prompts, args.max_tokens)
    cpp = run(args.model, True, prompts, args.max_tokens)

    mismatches = 0
    for i, (b, c) in enumerate(zip(base, cpp)):
        if b != c:
            mismatches += 1
            print(f"[MISMATCH] prompt {i}")
            print("  baseline:", b[:16])
            print("  cpp     :", c[:16])
    print(f"\n{len(prompts) - mismatches}/{len(prompts)} prompts identical")
    assert mismatches == 0, "correctness check failed"


if __name__ == "__main__":
    main()
