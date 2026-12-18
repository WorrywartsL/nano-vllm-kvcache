"""Python 原型：LRU-K 淘汰策略。

只淘汰 ref_count == 0 的 block（由调用方保证，见 BlockManager）。
每个 block 记录最近 K 次访问的时间戳；淘汰时按第 K 近访问时间排序，
取最旧的 block。K=1 退化为 LRU。
"""

from __future__ import annotations

import heapq
from collections import defaultdict, deque

from .allocator import BlockAllocator


class LRUKPolicy:
    def __init__(self, allocator: BlockAllocator, k: int = 2):
        assert k >= 1
        self.allocator = allocator
        self.k = k
        self.access: dict[int, deque[int]] = defaultdict(lambda: deque(maxlen=k))
        self.clock = 0

    def _tick(self) -> int:
        self.clock += 1
        return self.clock

    def touch(self, block_id: int):
        self.access[block_id].append(self._tick())

    def _kth_access(self, block_id: int) -> int:
        hist = self.access.get(block_id)
        if not hist:
            return 0
        if len(hist) >= self.k:
            return hist[0]
        return hist[0]

    def evict(self, need: int = 1) -> list[int]:
        """淘汰最久未达到 K 次访问的 block，返回被释放的 block id。

        跳过 ref_count > 0 的 block。
        """
        candidates = [
            (self._kth_access(bid), bid)
            for bid in self.allocator.used_block_ids
            if self.allocator.blocks[bid].ref_count == 0
        ]
        heapq.heapify(candidates)
        evicted = []
        while candidates and len(evicted) < need:
            _, block_id = heapq.heappop(candidates)
            block = self.allocator.blocks[block_id]
            if block.ref_count != 0:
                continue
            if block_id not in self.allocator.used_block_ids:
                continue
            self.allocator.evict_block(block_id)
            self.access.pop(block_id, None)
            evicted.append(block_id)
        return evicted
