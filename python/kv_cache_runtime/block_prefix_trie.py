"""Python 原型：radix tree prefix cache。

只共享完整 block（block_size 个 token）。每个节点代表一个完整 block，
边由 block 的 token_ids 标识，节点存 block_id。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .allocator import BlockAllocator


@dataclass
class BlockTrieNode:
    token_ids: tuple[int, ...]
    block_id: int
    children: dict[tuple[int, ...], "BlockTrieNode"] = field(default_factory=dict)
    parent: "BlockTrieNode | None" = None


class BlockPrefixTrie:
    def __init__(self, allocator: BlockAllocator):
        self.allocator = allocator
        self.block_size = allocator.block_size
        self.root = BlockTrieNode((), -1)

    def match(self, token_ids: list[int]) -> list[int]:
        """返回可复用的完整 block id 列表（最长前缀匹配）。"""
        matched: list[int] = []
        node = self.root
        pos = 0
        bs = self.block_size
        while pos + bs <= len(token_ids):
            edge = tuple(token_ids[pos:pos + bs])
            child = node.children.get(edge)
            if child is None:
                break
            matched.append(child.block_id)
            node = child
            pos += bs
        return matched

    def insert(self, token_ids: list[int], block_ids: list[int]) -> int:
        """把一段完整 block 序列挂到树上；返回新建的节点数。"""
        assert len(token_ids) % self.block_size == 0
        assert len(token_ids) // self.block_size == len(block_ids)
        node = self.root
        pos = 0
        bs = self.block_size
        created = 0
        for block_id in block_ids:
            edge = tuple(token_ids[pos:pos + bs])
            child = node.children.get(edge)
            if child is None:
                child = BlockTrieNode(edge, block_id, parent=node)
                node.children[edge] = child
                created += 1
            node = child
            pos += bs
        return created

    def remove(self, token_ids: list[int]):
        """移除一段前缀对应的节点（从叶子向上回收无子节点的节点）。"""
        node = self.root
        pos = 0
        bs = self.block_size
        path = []
        while pos + bs <= len(token_ids):
            edge = tuple(token_ids[pos:pos + bs])
            child = node.children.get(edge)
            if child is None:
                return
            path.append((node, edge))
            node = child
            pos += bs
        for parent, edge in reversed(path):
            child = parent.children.get(edge)
            if child is None or child.children:
                break
            del parent.children[edge]
