"""Python 原型：block table + copy-on-write。

对应计划 2.2 节的 block table 与 2.3 节的 COW 不变量：
  - 共享 block（ref_count > 1）在被修改前必须复制。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .allocator import BlockAllocator


@dataclass
class BlockTable:
    """一个序列的逻辑块 -> 物理块映射。"""

    allocator: BlockAllocator
    block_ids: list[int] = field(default_factory=list)
    num_tokens: int = 0

    @property
    def num_blocks(self) -> int:
        return len(self.block_ids)

    def append_block(self, block_id: int):
        self.block_ids.append(block_id)

    def share_block(self, block_id: int):
        self.allocator.retain(block_id)
        self.block_ids.append(block_id)

    def last_block_id(self) -> int:
        return self.block_ids[-1]

    def ensure_writable_last(self) -> tuple[int, bool]:
        """保证最后一个 block 可写。

        返回 (block_id, did_copy)。当最后一个 block 中的 token 数
        （num_tokens % block_size）恰好为 0 时，说明下一个 token 需要
        新 block，调用方应先 append 新块。
        """
        if not self.block_ids:
            raise RuntimeError("empty block table")
        block_id = self.block_ids[-1]
        block = self.allocator.blocks[block_id]
        if block.ref_count > 1:
            new_id = self.allocator.allocate()
            dst = self.allocator.blocks[new_id]
            dst.token_ids = list(block.token_ids)
            dst.hash = block.hash
            self.allocator.free(block_id)
            self.block_ids[-1] = new_id
            return new_id, True
        return block_id, False

    def release_all(self, recycle: bool = True):
        for block_id in reversed(self.block_ids):
            self.allocator.free(block_id)
            if recycle and self.allocator.blocks[block_id].ref_count == 0:
                self.allocator.recycle(block_id)
        self.block_ids.clear()
        self.num_tokens = 0
