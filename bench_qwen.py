import time
import statistics
import torch
from transformers import AutoTokenizer
from nanovllm import LLM, SamplingParams

MODEL_PATH = "./models/Qwen2.5-1.5B-Instruct"

PROMPTS = [
    "你好，用一句话介绍自己",
    "解释一下Kv Cache",
    "什么是 continuous batching?",
    "请解释 prefill 和 decode 的区别?",
    "介绍一下 pagedAttention",
    "如何测量TTFT",
    "解释一下GPU的显存层次。",
] * 4

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    llm = LLM(MODEL_PATH, enforce_eager=True)

    for batch_size in [1,4,8,16]:
        prompts = PROMPTS[:batch_size]

        llm.generate(
            prompts=prompts,
            sampling_params=SamplingParams(temperature=0.7,max_tokens=16),
        )

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        times = []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            llm.generate(
                prompts,
                SamplingParams(temperature=0.7, max_tokens=128),
            )
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

        total = statistics.median(times)
        peak_mem = torch.cuda.max_memory_allocated() / 1024**3

        print(
            f"batch = {batch_size:2d} "
            f"latency={total:.3f}s "
            f"throughout={batch_size / total:.2f}req/s "
            f"peak_mem={peak_mem:.2f}GB"
        )

if __name__ == "__main__":
    main()
