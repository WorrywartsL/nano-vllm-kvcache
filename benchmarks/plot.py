"""把 results_matrix.csv 画成对比图。"""

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="benchmarks/results_matrix.csv")
    ap.add_argument("--output", default="benchmarks/results_matrix.png")
    args = ap.parse_args()

    with open(args.input) as f:
        rows = list(csv.DictReader(f))

    configs = [r["config"] for r in rows]
    metrics = [
        ("ttft_p50_ms", "TTFT p50 (ms)"),
        ("ttft_p99_ms", "TTFT p99 (ms)"),
        ("tpot_p50_ms", "TPOT p50 (ms)"),
        ("req_per_s", "Throughput (req/s)"),
        ("tok_per_s", "Throughput (tok/s)"),
        ("peak_mem_gb", "Peak mem (GB)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (key, title) in zip(axes.flat, metrics):
        vals = [float(r[key]) for r in rows]
        bars = ax.bar(configs, vals, color=["#888", "#4C72B0", "#55A868"][:len(configs)])
        ax.set_title(title)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=8)
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("KV Cache Runtime: baseline vs C++ block manager (Qwen2.5-1.5B)")
    fig.tight_layout()
    fig.savefig(args.output, dpi=130)
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
