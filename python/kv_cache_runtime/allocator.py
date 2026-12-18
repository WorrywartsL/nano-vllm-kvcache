"""Python 原型：block allocator + block table + 引用计数。

对应计划 2.2 节的 BlockAllocator。此原型只做逻辑正确性验证，
后续会翻成 C++（csrc/block_allocator.*），并用相同的单元测试对拍。
"""

from collections import deque
from dataclasses import dataclass, field


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    token_ids: list[int] = field(default_factory=list)
    hash: int = -1

    def reset(self):
        self.ref_count = 1
        self.token_ids = []
        self.hash = -1


class BlockAllocator:
    """固定容量、固定 block size 的物理块分配器。

    不变量：
      1. ref_count == 引用该 block 的 block_table 数量
      2. 空闲 block 不在任何 block table 中
      3. 已分配 block 总数 <= num_blocks
    """

    def __init__(self, num_blocks: int, block_size: int):
        assert num_blocks > 0 and block_size > 0
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    @property
    def num_used_blocks(self) -> int:
        return len(self.used_block_ids)

    def allocate(self) -> int:
        if not self.free_block_ids:
            raise MemoryError("no free block available")
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0, f"freeing block {block_id} still referenced"
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def free(self, block_id: int):
        """释放一次引用。ref_count 归零后 block 留在 used 集合中，
        成为可淘汰的缓存块（内容仍有效，可被 prefix cache 复用），
        直到 eviction 或 ensure_free 才真正回到 free list。"""
        block = self.blocks[block_id]
        assert block.ref_count > 0, f"double free of block {block_id}"
        block.ref_count -= 1

    def recycle(self, block_id: int):
        """无条件把一个 ref_count == 0 的 block 归还 free list。"""
        block = self.blocks[block_id]
        assert block.ref_count == 0, f"recycle referenced block {block_id}"
        assert block_id in self.used_block_ids, f"block {block_id} not used"
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)
        block.hash = -1
        block.token_ids = []

    def retain(self, block_id: int):
        block = self.blocks[block_id]
        assert block_id in self.used_block_ids, f"retain unused block {block_id}"
        block.ref_count += 1
        return block.ref_count

    def release(self, block_id: int):
        self.free(block_id)

    def can_allocate(self, num_blocks: int) -> bool:
        return num_blocks <= self.num_free_blocks

    def evict_block(self, block_id: int):
        """回收一个 ref_count == 0 的 block（供淘汰策略调用）。"""
        self.recycle(block_id)

    def stats(self) -> dict:
        return {
            "num_blocks": self.num_blocks,
            "num_free": self.num_free_blocks,
            "num_used": self.num_used_blocks,
            "block_size": self.block_size,
            "utilization": self.num_used_blocks / self.num_blocks,
        }
