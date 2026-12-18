"""Python 原型：KV Cache Runtime 统一入口。

把 allocator + radix tree + eviction + block table 组装起来，
对上层暴露 match / allocate / free / stats。
"""

from __future__ import annotations

from .allocator import BlockAllocator
from .block_table import BlockTable
from .eviction import LRUKPolicy
from .block_prefix_trie import BlockPrefixTrie


class KVCacheRuntime:
    def __init__(self, num_blocks: int, block_size: int, lru_k: int = 2):
        self.allocator = BlockAllocator(num_blocks, block_size)
        self.radix = BlockPrefixTrie(self.allocator)
        self.eviction = LRUKPolicy(self.allocator, k=lru_k)
        self.block_size = block_size
        self.hits = 0
        self.misses = 0

    def match(self, token_ids: list[int]) -> list[int]:
        ids = self.radix.match(token_ids)
        if ids:
            self.hits += 1
        else:
            self.misses += 1
        for bid in ids:
            self.eviction.touch(bid)
        return ids

    def allocate_blocks(self, num_blocks: int) -> list[int]:
        if not self.allocator.can_allocate(num_blocks):
            need = num_blocks - self.allocator.num_free_blocks
            self.eviction.evict(need)
            if not self.allocator.can_allocate(num_blocks):
                raise MemoryError("KV cache full, cannot evict enough blocks")
        ids = [self.allocator.allocate() for _ in range(num_blocks)]
        for bid in ids:
            self.eviction.touch(bid)
        return ids

    def release(self, block_ids: list[int]):
        for bid in reversed(block_ids):
            self.allocator.free(bid)

    def insert_prefix(self, token_ids: list[int], block_ids: list[int]):
        self.radix.insert(token_ids, block_ids)

    def stats(self) -> dict:
        total = self.hits + self.misses
        s = self.allocator.stats()
        s.update({
            "hit_rate": self.hits / total if total else 0.0,
            "hits": self.hits,
            "misses": self.misses,
        })
        return s
