"""受限显存场景分析：给定模型和 GPU，能放多少 KV block、支持多大并发。

用途：说明"为什么小模型 + 大显存测不出显存优化收益"，
以及 Qwen3-14B 在单卡 49GB 上是真正的显存受限场景。

用法：
  python benchmarks/analyze_capacity.py --model ./models/Qwen3-14B
"""

import argparse

from transformers import AutoConfig


def block_bytes(hf, block_size, itemsize, tp=1):
    kv_heads = hf.num_key_value_heads // tp
    head_dim = getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads)
    return 2 * hf.num_hidden_layers * block_size * kv_heads * head_dim * itemsize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Qwen3-14B")
    ap.add_argument("--kv-budget-gb", type=float, default=None,
                    help="留给 KV cache 的显存；不给则按 blocks 打印")
    ap.add_argument("--blocks", type=int, default=None,
                    help="已测得的 num_kvcache_blocks")
    ap.add_argument("--block-size", type=int, default=256)
    args = ap.parse_args()

    hf = AutoConfig.from_pretrained(args.model)
    hf.dtype = getattr(hf, "dtype", None) or "bfloat16"

    b16 = block_bytes(hf, args.block_size, 2)
    b8 = block_bytes(hf, args.block_size, 1)

    print(f"model: {args.model}")
    print(f"  layers={hf.num_hidden_layers} kv_heads={hf.num_key_value_heads} "
          f"head_dim={getattr(hf,'head_dim',hf.hidden_size//hf.num_attention_heads)} "
          f"block_size={args.block_size}")
    print(f"  block_bytes: FP16={b16/1024**2:.1f}MB  INT8={b8/1024**2:.1f}MB")

    if args.blocks is not None:
        n16 = args.blocks
        n8 = (n16 * b16) // b8
        print(f"\n实测 num_kvcache_blocks (FP16) = {n16}  ({n16*b16/1024**3:.2f}GB)")
        print(f"INT8 同等显存可得 blocks      = {n8}")
    elif args.kv_budget_gb is not None:
        budget = args.kv_budget_gb * 1024**3
        n16 = int(budget) // b16
        n8 = int(budget) // b8
        print(f"\nKV budget = {args.kv_budget_gb}GB")
        print(f"FP16: {n16} blocks | INT8: {n8} blocks")
    else:
        raise SystemExit("需要 --blocks 或 --kv-budget-gb")

    print("\n最大并发（每请求占用 ctx token）：")
    print(f"{'ctx':>6} | {'blocks/req':>10} | {'FP16 req':>9} | {'INT8 req':>9}")
    for ctx in [512, 1024, 2048, 4096, 8192]:
        bpr = (ctx + args.block_size - 1) // args.block_size
        print(f"{ctx:>6} | {bpr:>10} | {n16//bpr:>9} | {n8//bpr:>9}")


if __name__ == "__main__":
    main()
