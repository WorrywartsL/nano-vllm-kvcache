"""CPU regression: run with scripts/check-lab12.sh, without importing the GPU engine."""
import importlib.util
from pathlib import Path
import sys
import types


def main():
    root = Path(__file__).resolve().parents[1]
    build = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(build))
    import kv_cache_runtime_py as ext
    assert Path(ext.__file__).resolve().parent == build
    print("Fresh extension:", ext.__file__)
    pkg = types.ModuleType("nanovllm")
    pkg.__path__ = [str(root / "nanovllm")]
    sys.modules["nanovllm"] = pkg
    if importlib.util.find_spec("xxhash") is None:
        # Use the same native XXH64 on Linux when Python bindings are absent.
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
    tokens = [7] * Sequence.block_size
    def cached():
        m = CppBlockManager(2, Sequence.block_size, lru_k=2)
        a = Sequence(tokens)
        m.allocate(a, 0)
        a.num_scheduled_tokens = len(tokens)
        m.hash_blocks(a)
        aid = a.block_table[0]
        m.deallocate(a)
        return m, aid
    m, aid = cached()
    ab = Sequence(tokens + [9])
    assert m.can_allocate(ab) == 1
    m.allocate(ab, 1)
    first, tail = ab.block_table
    assert first == aid and first != tail
    m.deallocate(ab)
    victim = m.rt.evict(1)
    print('reused', aid, 'fresh', tail, 'victim', victim)
    assert victim == [tail], 'fresh block should still be cold'
    m, aid = cached()
    b = Sequence([8])
    m.allocate(b, 0)
    m.deallocate(b)
    assert m.can_allocate(ab) == 1
    assert m.rt.evict(1) == [aid], 'probe must not heat the older block'
    print('PASS: allocation, prefix reuse and read-only lookup')

    if "--budget" in sys.argv:
        # One cached prefix plus two new blocks cannot fit in a two-block pool.
        m, aid = cached()
        req = Sequence(tokens + [9] * (len(tokens) + 1))
        result = m.can_allocate(req)
        print("budget: expected -1, got", result)
        assert result == -1, "a reusable idle block cannot also fund a new allocation"
        assert not req.block_table and m.rt.num_allocatable() == 2
        # A partial tail plus one cached block is an exact fit.
        exact = Sequence(tokens + [9])
        assert m.can_allocate(exact) == 1
        m.allocate(exact, 1)
        assert exact.block_table[0] == aid and m.rt.num_allocatable() == 0
        m.deallocate(exact)
        assert m.rt.num_allocatable() == 2
        # The request fits the pool in isolation, but one unrelated block is live.
        m, aid = cached()
        other = Sequence([11])
        m.allocate(other, 0)
        assert m.can_allocate(exact) == -1
        m.deallocate(other)
        assert m.can_allocate(exact) == 1
        # A live shared prefix is already excluded from allocatable capacity.
        m.rt.retain(aid)
        m.blocks[aid].ref_count += 1
        assert m.can_allocate(Sequence(tokens + [9])) == 1
        print("PASS: idle and referenced prefix budgets")

if __name__ == '__main__':
    main()
