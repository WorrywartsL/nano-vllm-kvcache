"""Triton INT8 paged decode attention kernel（独立验证用）。

背景：flash-attn 的 `flash_attn_with_kvcache` 要求 q 与 k 同 dtype，
不接受 int8/fp8 的 KV cache（实测报 "query and key must have the same dtype"）。
所以要让 INT8 KV cache 成立，必须自己在 kernel 内读 int8 并反量化。

本文件是一个最小可用的 paged decode attention：
  - decode 阶段每序列只有 1 个 query token；
  - K/V cache 以 int8 存储，配 per-tensor scale；
  - 支持 paged（block_table 间接寻址）与 GQA（num_heads > kv_heads）；
  - 在线 softmax（flash decode 标准做法）。

正确性用纯 PyTorch 参考实现对拍；性能只做粗测。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _int8_paged_decode_kernel(
    q_ptr,            # (num_seqs, num_heads, D) fp16
    k_ptr,            # (num_blocks, block_size, kv_heads, D) int8
    v_ptr,            # (num_blocks, block_size, kv_heads, D) int8
    bt_ptr,           # (num_seqs, max_blocks) int32
    cl_ptr,           # (num_seqs,) int32
    out_ptr,          # (num_seqs, num_heads, D) fp16
    k_scale,          # fp32 scalar
    v_scale,          # fp32 scalar
    stride_qs, stride_qh, stride_qd,
    stride_kb, stride_kt, stride_kh, stride_kd,
    stride_vb, stride_vt, stride_vh, stride_vd,
    stride_bts, stride_btt,
    stride_os, stride_oh, stride_od,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    block_size: tl.constexpr,
    D: tl.constexpr,
    scale: tl.constexpr,
):
    pid = tl.program_id(0)
    seq = pid // num_heads
    head = pid % num_heads
    kv_head = head // (num_heads // num_kv_heads)

    ctx_len = tl.load(cl_ptr + seq)

    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + seq * stride_qs + head * stride_qh + offs_d * stride_qd)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    offs_t = tl.arange(0, block_size)

    num_blocks_used = tl.cdiv(ctx_len, block_size)
    for b in range(0, num_blocks_used):
        phys = tl.load(bt_ptr + seq * stride_bts + b * stride_btt)
        # 该 block 内有效 token 数
        start = b * block_size
        valid = tl.minimum(ctx_len - start, block_size)

        # 载入整块 K: (block_size, D)
        k_offs = (phys * stride_kb
                  + offs_t[:, None] * stride_kt
                  + kv_head * stride_kh
                  + offs_d[None, :] * stride_kd)
        k_blk = tl.load(k_ptr + k_offs, mask=(offs_t[:, None] < valid), other=0)
        k_blk = k_blk.to(tl.float32) * k_scale

        # qk: (block_size,)
        qk = tl.sum(k_blk * q[None, :], axis=1) * scale
        qk = tl.where(offs_t < valid, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)

        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha

        v_offs = (phys * stride_vb
                  + offs_t[:, None] * stride_vt
                  + kv_head * stride_vh
                  + offs_d[None, :] * stride_vd)
        v_blk = tl.load(v_ptr + v_offs, mask=(offs_t[:, None] < valid), other=0)
        v_blk = v_blk.to(tl.float32) * v_scale

        acc += tl.sum(p[:, None] * v_blk, axis=0)
        m_i = m_new

    out = (acc / l_i).to(tl.float16)
    tl.store(out_ptr + seq * stride_os + head * stride_oh + offs_d * stride_od, out)


def int8_paged_decode_attention(q, k_cache, v_cache, block_tables, context_lens,
                                k_scale, v_scale, softmax_scale):
    """q: (num_seqs, num_heads, D) fp16
    k_cache/v_cache: (num_blocks, block_size, kv_heads, D) int8
    block_tables: (num_seqs, max_blocks) int32
    context_lens: (num_seqs,) int32
    """
    num_seqs, num_heads, D = q.shape
    num_blocks, block_size, num_kv_heads, _ = k_cache.shape

    q = q.contiguous()
    out = torch.empty_like(q)
    grid = (num_seqs * num_heads,)
    _int8_paged_decode_kernel[grid](
        q, k_cache, v_cache, block_tables, context_lens, out,
        k_scale, v_scale,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        block_tables.stride(0), block_tables.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        num_heads=num_heads, num_kv_heads=num_kv_heads,
        block_size=block_size, D=D, scale=softmax_scale,
    )
    return out


def ref_paged_decode_attention(q, k_cache, v_cache, block_tables, context_lens,
                               k_scale, v_scale, softmax_scale):
    """纯 PyTorch 参考：按 block_table 重建每个 seq 的 K/V 后算标准 attention。"""
    num_seqs, num_heads, D = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    outs = []
    for s in range(num_seqs):
        cl = int(context_lens[s])
        nblk = (cl + block_size - 1) // block_size
        ks, vs = [], []
        for b in range(nblk):
            phys = int(block_tables[s, b])
            ks.append(k_cache[phys].float() * k_scale)   # (block_size, kvh, D)
            vs.append(v_cache[phys].float() * v_scale)
        K = torch.cat(ks, 0)[:cl]                          # (cl, kvh, D)
        V = torch.cat(vs, 0)[:cl]
        # GQA: repeat kv heads
        rep = num_heads // num_kv_heads
        K = K.repeat_interleave(rep, dim=1)                # (cl, num_heads, D)
        V = V.repeat_interleave(rep, dim=1)
        for h in range(num_heads):
            qk = torch.einsum("d,ld->l", q[s, h].float(), K[:, h]) * softmax_scale
            p = torch.softmax(qk, dim=0)
            outs.append(torch.einsum("l,ld->d", p, V[:, h]))
    return torch.stack(outs).reshape(num_seqs, num_heads, D).to(torch.float16)


def main():
    torch.manual_seed(0)
    dev = "cuda"
    num_seqs = 4
    num_heads = 12
    num_kv_heads = 2
    D = 128
    block_size = 256
    num_blocks = 16

    context_lens = torch.tensor([300, 512, 700, 1000], dtype=torch.int32, device=dev)
    max_blocks = (int(context_lens.max()) + block_size - 1) // block_size
    block_tables = torch.zeros(num_seqs, max_blocks, dtype=torch.int32, device=dev)
    for s in range(num_seqs):
        nblk = (int(context_lens[s]) + block_size - 1) // block_size
        block_tables[s, :nblk] = torch.randperm(num_blocks, device=dev)[:nblk]

    q = torch.randn(num_seqs, num_heads, D, dtype=torch.float16, device=dev)
    k_fp = torch.randn(num_blocks, block_size, num_kv_heads, D, dtype=torch.float16, device=dev)
    v_fp = torch.randn(num_blocks, block_size, num_kv_heads, D, dtype=torch.float16, device=dev)

    k_scale = k_fp.abs().max() / 127.0
    v_scale = v_fp.abs().max() / 127.0
    k_cache = torch.clamp(torch.round(k_fp / k_scale), -127, 127).to(torch.int8)
    v_cache = torch.clamp(torch.round(v_fp / v_scale), -127, 127).to(torch.int8)

    softmax_scale = D ** -0.5

    out = int8_paged_decode_attention(q, k_cache, v_cache, block_tables,
                                      context_lens, k_scale.item(), v_scale.item(),
                                      softmax_scale)
    ref = ref_paged_decode_attention(q, k_cache, v_cache, block_tables,
                                     context_lens, k_scale.item(), v_scale.item(),
                                     softmax_scale)

    diff = (out.float() - ref.float()).abs()
    rel = diff.max().item()
    print(f"fp16 vs int8-kernel attention max abs diff = {rel:.5f}")
    print(f"out range [{out.min().item():.3f}, {out.max().item():.3f}]")
    assert rel < 1e-2, "kernel output deviates too much from reference"
    print("PASS: int8 paged decode kernel matches reference")


if __name__ == "__main__":
    main()