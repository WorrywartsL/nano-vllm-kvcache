"""画 max_num_batched_tokens -> blocks / 并发 的曲线。"""

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="benchmarks/capacity_scan.csv")
    ap.add_argument("--output", default="benchmarks/capacity_scan.png")
    args = ap.parse_args()

    with open(args.input) as f:
        rows = list(csv.DictReader(f))

    mbt = [int(r["max_batched_tokens"]) for r in rows]
    blocks = [int(r["blocks"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(mbt, blocks, "o-", color="#4C72B0", linewidth=2, markersize=8)
    for x, y in zip(mbt, blocks):
        ax1.annotate(f"{y}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("max_num_batched_tokens")
    ax1.set_ylabel("num_kvcache_blocks (FP16)")
    ax1.set_title("Smaller prefill batch -> more KV blocks")
    ax1.grid(True, alpha=0.3)

    for ctx in ["ctx_1024", "ctx_2048", "ctx_4096", "ctx_8192"]:
        vals = [int(r[ctx]) for r in rows]
        ax2.plot(mbt, vals, "o-", label=ctx.replace("ctx_", "ctx="), linewidth=2)
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("max_num_batched_tokens")
    ax2.set_ylabel("max concurrent requests")
    ax2.set_title("Max concurrency at same memory (Qwen3-14B, 49GB)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("KV capacity vs prefill batch size (activation peak eats KV budget)")
    fig.tight_layout()
    fig.savefig(args.output, dpi=130)
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()