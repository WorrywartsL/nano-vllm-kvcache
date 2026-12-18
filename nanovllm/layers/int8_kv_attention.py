"""INT8 KV cache 的 Attention 路径（feature flag: config.int8_kv）。

设计取舍（重要）：
  - prefill 仍用 fp16 的 k/v（在寄存器里），**关闭前缀复用**：
    因为 flash_attn_varlen_func 读不了 int8 cache。所以 int8 模式下
    block_tables 恒为 None，prefill 永远全量重算。
  - decode 从 int8 cache 读，走自研 Triton kernel（int8_attention.py）。
  - 量化：per-(layer) per-tensor scale，用 prefill 期间观测到的 absmax 估计，
    scale = absmax / 127；写入时 clamp 到 [-127,127]。

这是一份自包含的 Attention 实现，避免改动原 attention.py 的 fp16 路径。
"""

import torch
import triton
import triton.language as tl
from torch import nn

from flash_attn import flash_attn_varlen_func
from nanovllm.utils.context import get_context
from nanovllm.layers.int8_attention import _int8_paged_decode_kernel


@triton.jit
def _store_kvcache_int8_kernel(
    key_ptr, key_stride,
    value_ptr, value_stride,
    k_cache_ptr, v_cache_ptr,
    slot_mapping_ptr,
    k_scale, v_scale,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    k = tl.load(key_ptr + key_offsets).to(tl.float32)
    v = tl.load(value_ptr + value_offsets).to(tl.float32)
    kq = tl.maximum(-127.0, tl.minimum(127.0, tl.floor(k / k_scale + 0.5))).to(tl.int8)
    vq = tl.maximum(-127.0, tl.minimum(127.0, tl.floor(v / v_scale + 0.5))).to(tl.int8)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, kq)
    tl.store(v_cache_ptr + cache_offsets, vq)


def store_kvcache_int8(key, value, k_cache, v_cache, slot_mapping, k_scale, v_scale):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    _store_kvcache_int8_kernel[(N,)](
        key, key.stride(0), value, value.stride(0),
        k_cache, v_cache, slot_mapping, k_scale, v_scale, D,
    )


class Int8Attention(nn.Module):
    """与 layers/attention.py::Attention 接口相同，但 KV cache 存 int8。"""

    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])
        # per-layer 量化 scale（lazy 初始化）
        self.k_scale = 1.0
        self.v_scale = 1.0
        self._calib_k = 0.0
        self._calib_v = 0.0
        self._calibrated = False

    def _update_calib(self, k, v):
        # 在 prefill 期间累积 absmax，用于估计 scale
        self._calib_k = max(self._calib_k, float(k.abs().max()))
        self._calib_v = max(self._calib_v, float(v.abs().max()))

    def finalize_scale(self):
        # 保底防止 0
        self.k_scale = max(self._calib_k / 127.0, 1e-6)
        self.v_scale = max(self._calib_v / 127.0, 1e-6)
        self._calibrated = True

    def forward(self, q, k, v):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        have_cache = k_cache.numel() and v_cache.numel()

        # 校准阶段（首次 prefill）：先观测 absmax，用当前估值量化
        if not self._calibrated and context.is_prefill:
            self._update_calib(k, v)
            self.finalize_scale()

        if have_cache:
            store_kvcache_int8(k, v, k_cache, v_cache, context.slot_mapping,
                               self.k_scale, self.v_scale)

        if context.is_prefill:
            # int8 模式不支持前缀复用：直接用寄存器里的 fp16 k/v 全量算
            o = flash_attn_varlen_func(
                q, k, v,
                max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                softmax_scale=self.scale, causal=True)
        else:
            o = self._decode_int8(q, k_cache, v_cache, context)
        return o

    def _decode_int8(self, q, k_cache, v_cache, context):
        num_seqs = q.shape[0]
        out_dtype = q.dtype
        q = q.view(num_seqs, self.num_heads, self.head_dim).contiguous()
        out = torch.empty_like(q, dtype=torch.float16)
        block_size = k_cache.shape[1]
        grid = (num_seqs * self.num_heads,)
        _int8_paged_decode_kernel[grid](
            q, k_cache, v_cache, context.block_tables, context.context_lens, out,
            self.k_scale, self.v_scale,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            context.block_tables.stride(0), context.block_tables.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            num_heads=self.num_heads, num_kv_heads=self.num_kv_heads,
            block_size=block_size, D=self.head_dim, scale=self.scale,
        )
        return out.view(num_seqs, self.num_heads * self.head_dim).to(out_dtype)