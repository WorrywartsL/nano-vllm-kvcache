"""D2 lifecycle CPU regression: ref counting, cancel, id reuse, stale hash.

Run with scripts/check-lab12.sh --lifecycle (fresh C++ build, no GPU engine).
"""
import importlib.util
from pathlib import Path
import sys
import types


def _bootstrap(build):
    build = Path(build).resolve()
    sys.path.insert(0, str(build))
    import kv_cache_runtime_py as ext
    assert Path(ext.__file__).resolve().parent == build
    print("Fresh extension:", ext.__file__)
    root = Path(__file__).resolve().parents[1]
    pkg = types.ModuleType("nanovllm")
    pkg.__path__ = [str(root / "nanovllm")]
    sys.modules["nanovllm"] = pkg
    if importlib.util.find_spec("xxhash") is None:
        import ctypes as ct
        digest = ct.CDLL("libxxhash.so.0").XXH64
        digest.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_uint64]
        digest.restype = ct.c_uint64
        class XXH64(bytearray):
            update = bytearray.extend
            def intdigest(self):
                return digest(bytes(self), len(self), 0)
        mod = types.ModuleType("xxhash")
        mod.xxh64 = XXH64
        sys.modules["xxhash"] = mod
        print("Hash backend: system libxxhash")
    from nanovllm.engine.cpp_block_manager import CppBlockManager
    from nanovllm.engine.sequence import Sequence
    return CppBlockManager, Sequence


def _invariants(m, where):
    """Capacity conservation + Python/C++ bookkeeping must agree."""
    free = m.free_block_ids
    used = m.used_block_ids
    assert free.isdisjoint(used), f"{where}: free/used overlap {free & used}"
    assert len(free) + len(used) == m.num_blocks, \
        f"{where}: free+used={len(free)}+{len(used)} != {m.num_blocks}"
    s = m.rt.stats()
    assert s["num_free"] == len(free), \
        f"{where}: cpp free {s['num_free']} != py {len(free)}"
    assert s["num_used"] == len(used), \
        f"{where}: cpp used {s['num_used']} != py {len(used)}"
    assert s["num_allocatable"] == s["num_free"] + s["num_evictable"], \
        f"{where}: allocatable {s['num_allocatable']} != free+evictable"
    for bid in free:
        assert m.blocks[bid].ref_count == 0, f"{where}: free block {bid} ref={m.blocks[bid].ref_count}"
    for bid in used:
        assert m.blocks[bid].ref_count >= 0, f"{where}: used block {bid} ref<0"


def main():
    build = sys.argv[1]
    CppBlockManager, Sequence = _bootstrap(build)
    bs = Sequence.block_size
    tokens = [7] * bs

    # Two live requests share A and B. Releasing both leaves a reusable prefix.
    m = CppBlockManager(4, bs, lru_k=2)
    prefix = [1] * bs + [2] * bs
    first, second = Sequence(prefix + [3]), Sequence(prefix + [4])
    m.allocate(first, 0)
    first.num_scheduled_tokens = len(prefix) + 1
    m.hash_blocks(first)
    assert m.can_allocate(second) == 2
    m.allocate(second, 2)
    a_id, b_id, c_id = first.block_table
    assert second.block_table[:2] == [a_id, b_id]
    m.deallocate(first)
    refs = [m.blocks[i].ref_count for i in (a_id, b_id, c_id)]
    assert refs == [1, 1, 0] and m.rt.num_evictable() == 1
    assert m.evict_blocks(1) == [c_id]
    m.deallocate(second)
    assert m.blocks[a_id].ref_count == m.blocks[b_id].ref_count == 0
    assert m.can_allocate(Sequence(prefix + [5])) == 2
    _invariants(m, 'two-block prefix after both releases')
    print('PASS: refs', refs, 'evicted C only; A+B hit after final release')

    # ---- Case 1: shared block reference counting across two requests ----
    m = CppBlockManager(3, bs, lru_k=2)
    _invariants(m, "c1.init")
    a = Sequence(tokens)
    m.allocate(a, 0)
    aid = a.block_table[0]
    a.num_scheduled_tokens = len(tokens)
    m.hash_blocks(a)
    m.deallocate(a)
    _invariants(m, "c1.after_release_a")
    b = Sequence(tokens + [9])
    assert m.can_allocate(b) == 1, "c1: b should hit cached prefix"
    m.allocate(b, 1)
    assert b.block_table[0] == aid
    c = Sequence(tokens + [8])
    assert m.can_allocate(c) == 1, "c1: c should hit same live prefix"
    m.allocate(c, 1)
    assert c.block_table[0] == aid
    assert m.blocks[aid].ref_count == 2, f"c1: shared ref {m.blocks[aid].ref_count} != 2"
    assert m.rt.num_evictable() == 0, "c1: tails are live, nothing evictable"
    _invariants(m, "c1.both_hold")
    m.deallocate(b)
    assert m.blocks[aid].ref_count == 1, "c1: one holder left"
    assert m.rt.num_evictable() == 1, "c1: only b's tail is evictable"
    _invariants(m, "c1.release_b")
    m.deallocate(c)
    assert m.blocks[aid].ref_count == 0, "c1: no holders left"
    assert m.rt.num_evictable() == 3, "c1: whole pool now evictable"
    assert m.rt.num_allocatable() == 3
    _invariants(m, "c1.release_c")
    print("PASS case1: shared ref counting 2->1->0, evictability follows refs")

    # ---- Case 2: cancellation (release before hashing) returns blocks ----
    m = CppBlockManager(3, bs, lru_k=1)
    s = Sequence([1] * bs)          # one fresh block, never hashed
    m.allocate(s, 0)
    sid = s.block_table[0]
    assert m.rt.num_allocatable() == 2
    m.deallocate(s)                  # cancel path
    assert m.rt.num_allocatable() == 3, "c2: cancelled blocks must be reusable"
    assert m.blocks[sid].ref_count == 0
    assert len(m.hash_to_block_id) == 0, "c2: cancel before hash leaves no stale hash"
    _invariants(m, "c2.cancel")
    for k in (2, 3, 4):
        m.allocate(Sequence([k] * bs), 0)
    _invariants(m, "c2.refill")
    print("PASS case2: cancel before hash reclaims capacity, no stale hash")

    # ---- Case 3: id reuse clears the old hash mapping ----
    m = CppBlockManager(3, bs, lru_k=1)
    a = Sequence(tokens)
    m.allocate(a, 0)
    aid = a.block_table[0]
    a.num_scheduled_tokens = len(tokens)
    m.hash_blocks(a)
    old_hash = m.blocks[aid].hash
    assert old_hash != -1 and m.hash_to_block_id.get(old_hash) == aid
    m.deallocate(a)
    # positive control: the retained prefix is findable right now
    assert m.can_allocate(Sequence(tokens + [99])) == 1, "c3: live cached prefix should hit"
    _invariants(m, "c3.after_release")
    # fill the other two blocks so the next allocation must evict the idle prefix
    b = Sequence([5] * bs); m.allocate(b, 0)
    d = Sequence([4] * bs); m.allocate(d, 0)
    _invariants(m, "c3.pool_full")
    assert m.rt.num_allocatable() == 1, "c3: only the idle cached prefix is reclaimable"
    c = Sequence([6] * bs)
    cid = m._alloc_one()
    c.block_table.append(cid)
    assert cid == aid, f"c3: expected id reuse {aid}, got {cid}"
    assert old_hash not in m.hash_to_block_id, "c3: stale hash must be deleted on eviction"
    assert m.blocks[aid].hash == -1 and m.blocks[aid].token_ids == [], "c3: reused block reset"
    _invariants(m, "c3.reuse")
    # release b and d so a two-block query fits; the old prefix must now miss (0, not -1)
    m.deallocate(b); m.deallocate(d)
    _invariants(m, "c3.after_release_bd")
    got = m.can_allocate(Sequence(tokens + [99]))
    assert got == 0, f"c3: evicted prefix must report 0 cached blocks, got {got}"
    print("PASS case3: evict+reuse clears stale hash and old prefix stops matching")

    # ---- Case 4: eviction never touches a referenced block ----
    m = CppBlockManager(2, bs, lru_k=2)
    a = Sequence(tokens)
    m.allocate(a, 0)
    aid = a.block_table[0]
    a.num_scheduled_tokens = len(tokens)
    m.hash_blocks(a)
    # a stays LIVE; b is allocated then released, becoming the only candidate
    b = Sequence([5] * bs)
    m.allocate(b, 0)
    bid = b.block_table[0]
    m.deallocate(b)
    _invariants(m, "c4.live_prefix_idle_tail")
    assert m.rt.num_evictable() == 1
    evicted = m.evict_blocks(1)
    assert aid not in evicted, "c4: referenced prefix must never be evicted"
    assert evicted == [bid], f"c4: expected to evict the idle tail {bid}, got {evicted}"
    _invariants(m, "c4.evict")
    print("PASS case4: eviction skips referenced blocks")

    print("PASS: lifecycle (ref/cancel/reuse/stale-hash/conservation)")


if __name__ == "__main__":
    main()
