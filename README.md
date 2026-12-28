# nano-vllm-kvcache · Work in progress

This project studies prefix reuse and block eviction in [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8). The baseline preserves the upstream MIT license and history. The question is whether eviction policy changes the **usable prefix length** enough to justify its CPU cost.

## What changed

- **Eviction.** LRU-K prioritizes blocks with fewer than K accesses. Among these, the earliest first access wins. New allocations record one access across Python and C++.
- **Admission.** Reusing an idle prefix consumes a reclaimable slot. The manager protects live blocks and clears stale hash entries when recycling storage.
- **Scheduling.** `prefix_window=1` preserves FCFS. Larger windows prefer admissible requests with more cached blocks, breaking ties by queue order. Ranking stops at partial or preempted requests. Only the first request in a batch can start a chunk that exceeds the remaining token budget.

The active index uses chained hashes. The C++ block trie is experimental. Window size alone does not bound waiting time. The legacy FIFO policy uses release time.

## CPU checks and replay

Run from the repository root on Linux with Bash, g++ (C++17), Python 3.10 with headers, NumPy, pybind11 headers (standalone or bundled with PyTorch), and either Python xxhash or system libxxhash.so.0. Set `PYTHON` to select the interpreter for the binding checks.

```bash
bash scripts/check-lab11.sh
bash scripts/check-lab12.sh --budget --lifecycle
python3 -B tests/test_request_replay.py
bash scripts/check-lab12.sh --serial
bash scripts/check-prefix.sh --lpm
```

[Request replay](docs/request_replay.md) tracks active references. The separate serial benchmark runs the C++ manager with 6, 7 and 8 blocks. Each of 16 requests contains two complete prefix blocks and one unique tail token. On the synthetic `AABBCDEFGHIJABAB` trace, LRU and LRU-2 both reused 2,048 prefix tokens at capacity 6. At capacity 7, LRU reused 2,048 and LRU-2 reused 3,072 of 8,192 eligible tokens. These counts do not measure GPU throughput or first-token latency.

## Upstream README

The install command, benchmarks and badges below refer to the original project, not results from this extension.

<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)