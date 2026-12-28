"""nano-vllm 集成层：用 C++ KV Cache Runtime 替换 BlockManager 的物理块管理。

通过 feature flag 切换（Config.cpp_block_manager）：
  - 默认：原始 Python BlockManager（baseline）
  - 开启：CppBlockManager，物理块分配 / 引用计数 / 淘汰交给 C++ runtime

淘汰策略：FIFO / LRU / LRU-K（Config.evict_policy），见 C++ LRUKPolicy。

设计原则：
  - 保持 BlockManager 的 public 接口不变，调度器无需改动。
  - 前缀匹配、hash、block 内容记录留在 Python。
  - C++ runtime 负责：free list、ref count、淘汰、可分配量统计。

缓存语义（关键）：
  - deallocate 只减 ref_count，块留在 used 集合作为"缓存块"，其前缀 hash
    仍然有效，可被后续请求命中复用。
  - 只有当空间不足、需要新块时才触发淘汰（按策略选一个 ref==0 的块回收），
    并同步删除 Python 侧指向它的 hash。

簿记守恒（D2 重点）：
  - Python 视图 free_block_ids（真正空闲）+ used_block_ids（在用 + ref==0 缓存）
    之和恒等于 num_blocks，且与 C++ runtime 的 num_free / num_used 一致。
  - 任何会回收缓存块的入口（_alloc_one / evict_blocks）都必须经由
    _apply_evicted 同步：删除失效 hash、清空块内容、移出 used、加入 free。
    不要在别处直接调用 self.rt.evict，否则 Python 簿记会与 C++ 脱节。
"""

from __future__ import annotations

import xxhash
import numpy as np

from nanovllm.engine.block_manager import Block, BlockManager
from nanovllm.engine.sequence import Sequence

POLICY_FIFO = 0
POLICY_LRU = 1
POLICY_LRU_K = 2


class _CppRuntime:
    """惰性加载 C++ 扩展，避免没有编译扩展时导入失败。"""

    _mod = None

    @classmethod
    def get(cls):
        if cls._mod is None:
            try:
                import kv_cache_runtime_py as m
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "C++ KV cache runtime not built. Run: "
                    "cmake -S . -B build -DBUILD_TESTS=ON -DBUILD_PYTHON_BINDINGS=ON "
                    "&& cmake --build build"
                ) from e
            cls._mod = m
        return cls._mod


class CppBlockManager(BlockManager):
    def __init__(self, num_blocks: int, block_size: int, lru_k: int = 1,
                 policy: int = POLICY_LRU_K):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.num_blocks = num_blocks
        self.rt = _CppRuntime.get().KVCacheRuntime(num_blocks, block_size, lru_k, policy)
        # 本地视图与 C++ 同步：
        #   free_block_ids 只含真正空闲（已 recycle）的块；
        #   used_block_ids 含在用块 + ref==0 的缓存块。
        self.free_block_ids = set(range(num_blocks))
        self.used_block_ids: set[int] = set()
        self.seq_blocks: dict[int, list[int]] = {}
        self.evictions = 0

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _apply_evicted(self, freed: list[int]) -> None:
        """把 C++ 已回收的块同步回 Python 视图。

        C++ Evict 已经把块 recycle 到 free list（ref==0、hash 清空）。这里补上
        Python 侧：删除指向该块的旧前缀 hash、清空本地块内容、从 used 移入 free。
        只有经管层入口（_alloc_one / evict_blocks）可调用，保证 free+used 守恒且
        hash_to_block_id 不残留失效映射（新块复用同一物理 id 时不会错误命中旧前缀）。
        """
        for bid in freed:
            blk = self.blocks[bid]
            if blk.hash != -1 and self.hash_to_block_id.get(blk.hash) == bid:
                del self.hash_to_block_id[blk.hash]
            blk.hash = -1
            blk.token_ids = []
            self.used_block_ids.discard(bid)
            self.free_block_ids.add(bid)
            self.evictions += 1

    def evict_blocks(self, need: int) -> list[int]:
        """淘汰 need 个 ref==0 缓存块并同步 Python 簿记，返回实际回收的块 id。

        供测试 / 基准复用。注意：会改变状态，禁止在 can_allocate 只读探测里调用。
        """
        freed = self.rt.evict(need)
        self._apply_evicted(freed)
        return freed

    def _alloc_one(self) -> int:
        # 优先用真正空闲块；不够则触发 C++ 淘汰（策略选择 ref==0 的缓存块）。
        if not self.free_block_ids:
            freed = self.rt.evict(1)
            self._apply_evicted(freed)
            if not self.free_block_ids:
                # 失败路径：没有可淘汰的缓存块（全部 ref>0）。理论上 can_allocate /
                # can_append 已挡住，这里给出明确报错而不是让 C++ 抛模糊异常。
                raise RuntimeError(
                    "KV cache full: no evictable block; caller should have "
                    "checked can_allocate / can_append first"
                )
        ids = self.rt.allocate_blocks(1)
        block_id = ids[0]
        block = self.blocks[block_id]
        block.reset()
        # AllocateBlocks already records one access per new block.
        self.free_block_ids.discard(block_id)
        self.used_block_ids.add(block_id)
        return block_id

    def can_allocate(self, seq: Sequence) -> int:
        h = -1
        num_cached_blocks = 0
        required_capacity = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            # Idle hits consume an evictable slot when retained. Only live hits
            # are already excluded from the allocator's available capacity.
            if self.blocks[block_id].ref_count > 0:
                required_capacity -= 1
        # 可分配量 = 真正空闲 + 可淘汰缓存块
        if self.rt.num_allocatable() < required_capacity:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            self.rt.retain(block_id)
            self.rt.touch(block_id)   # 命中前缀算一次访问（供 LRU/LRU-K 排序）
            block.ref_count += 1
            if block_id not in self.used_block_ids:
                self.free_block_ids.discard(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._alloc_one())
        seq.num_cached_tokens = num_cached_blocks * self.block_size
        self.seq_blocks[seq.seq_id] = list(seq.block_table)

    def deallocate(self, seq: Sequence):
        # 仅释放引用；块保留为缓存候选（ref_count 可能归零但仍在 used）。
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            self.rt.release([block_id])
            block.ref_count -= 1
        seq.num_cached_tokens = 0
        seq.block_table.clear()
        self.seq_blocks.pop(seq.seq_id, None)

    def can_append(self, seq: Sequence) -> bool:
        need = 1 if len(seq) % self.block_size == 1 else 0
        return self.rt.num_allocatable() >= need

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._alloc_one())
            self.seq_blocks[seq.seq_id] = list(seq.block_table)

    def hash_blocks(self, seq: Sequence):
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end:
            return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id

    def stats(self) -> dict:
        d = dict(self.rt.stats())
        d["evictions"] = self.evictions
        return d