"""Python 原型单元测试（pytest）。

覆盖 allocator / block table / radix tree / LRU-K 的边界情况。
语义说明：allocate 后 ref_count==1（被所有者引用）；free 后 ref_count 归零，
block 留在 used 集合作为可淘汰缓存；recycle/evict 才真正回到 free list。
"""

import pytest

from kv_cache_runtime.allocator import BlockAllocator
from kv_cache_runtime.block_table import BlockTable
from kv_cache_runtime.block_prefix_trie import BlockPrefixTrie
from kv_cache_runtime.eviction import LRUKPolicy
from kv_cache_runtime.runtime import KVCacheRuntime


def test_allocate_free_basic():
    a = BlockAllocator(4, 4)
    ids = [a.allocate() for _ in range(4)]
    assert a.num_free_blocks == 0
    assert a.num_used_blocks == 4
    for bid in ids:
        a.free(bid)
        assert a.blocks[bid].ref_count == 0
    assert a.blocks[ids[0]].ref_count == 0
    for bid in ids:
        a.recycle(bid)
    assert a.num_free_blocks == 4
    assert a.num_used_blocks == 0


def test_double_free_raises():
    a = BlockAllocator(2, 4)
    bid = a.allocate()
    a.free(bid)
    with pytest.raises(AssertionError):
        a.free(bid)


def test_allocate_exhausted_raises():
    a = BlockAllocator(1, 4)
    a.allocate()
    with pytest.raises(MemoryError):
        a.allocate()


def test_refcount_shared_block():
    a = BlockAllocator(4, 4)
    bid = a.allocate()
    a.retain(bid)
    assert a.blocks[bid].ref_count == 2
    a.free(bid)
    assert a.blocks[bid].ref_count == 1
    assert a.num_used_blocks == 1
    a.free(bid)
    assert a.blocks[bid].ref_count == 0


def test_block_table_cow():
    a = BlockAllocator(4, 4)
    bid = a.allocate()
    a.blocks[bid].token_ids = [1, 2, 3, 4]
    t1 = BlockTable(a)
    t1.append_block(bid)
    t2 = BlockTable(a)
    t2.share_block(bid)
    assert a.blocks[bid].ref_count == 2

    new_id, did_copy = t2.ensure_writable_last()
    assert did_copy
    assert t2.last_block_id() == new_id
    assert a.blocks[bid].ref_count == 1
    assert a.blocks[new_id].token_ids == [1, 2, 3, 4]


def test_block_table_no_cow_when_unshared():
    a = BlockAllocator(4, 4)
    bid = a.allocate()
    t = BlockTable(a)
    t.append_block(bid)
    new_id, did_copy = t.ensure_writable_last()
    assert not did_copy
    assert new_id == bid


def test_radix_match():
    a = BlockAllocator(8, 2)
    tree = BlockPrefixTrie(a)
    toks = [1, 2, 3, 4]
    bids = [a.allocate(), a.allocate()]
    tree.insert(toks, bids)
    assert tree.match([1, 2, 3, 4, 5, 6]) == bids
    assert tree.match([1, 2, 9, 9]) == [bids[0]]
    assert tree.match([9, 9]) == []


def test_radix_remove():
    a = BlockAllocator(8, 2)
    tree = BlockPrefixTrie(a)
    toks = [1, 2, 3, 4]
    bids = [a.allocate(), a.allocate()]
    tree.insert(toks, bids)
    tree.remove(toks)
    assert tree.match(toks) == []


def _make_cached_blocks(a, n):
    ids = [a.allocate() for _ in range(n)]
    for bid in ids:
        a.free(bid)
    return ids


def test_lruk_evicts_coldest():
    a = BlockAllocator(4, 2)
    p = LRUKPolicy(a, k=1)
    ids = _make_cached_blocks(a, 3)
    p.touch(ids[0])
    p.touch(ids[1])
    p.touch(ids[1])
    p.touch(ids[2])
    evicted = p.evict(1)
    assert evicted == [ids[0]]


def test_lruk_skips_referenced():
    a = BlockAllocator(4, 2)
    p = LRUKPolicy(a, k=1)
    ids = _make_cached_blocks(a, 2)
    p.touch(ids[0])
    p.touch(ids[1])
    a.retain(ids[0])
    evicted = p.evict(1)
    assert evicted == [ids[1]]
    assert ids[0] in a.used_block_ids


def test_runtime_prefix_reuse():
    rt = KVCacheRuntime(num_blocks=16, block_size=2, lru_k=1)
    toks = [1, 2, 3, 4]
    bids = rt.allocate_blocks(2)
    rt.insert_prefix(toks, bids)
    matched = rt.match([1, 2, 3, 4, 5, 6])
    assert matched == bids
    assert rt.stats()["hits"] == 1


def test_runtime_evict_on_pressure():
    rt = KVCacheRuntime(num_blocks=2, block_size=2, lru_k=1)
    a = rt.allocate_blocks(2)
    for bid in a:
        rt.allocator.free(bid)
    rt.eviction.evict(1)
    assert rt.allocator.num_free_blocks == 1
    rt.allocate_blocks(1)
