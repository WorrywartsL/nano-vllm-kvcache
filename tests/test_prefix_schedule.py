"""CPU scheduler checks. Pass a fresh binding directory and optionally --lpm."""
import sys
from types import ModuleType, SimpleNamespace


def main():
    from test_lifecycle import _bootstrap
    _, Sequence = _bootstrap(sys.argv[1])
    # Avoid loading transformers or a model for a scheduler-only test.
    sys.modules['nanovllm.config'] = ModuleType('nanovllm.config')
    sys.modules['nanovllm.config'].Config = SimpleNamespace
    from nanovllm.engine.scheduler import Scheduler
    bs = Sequence.block_size
    a = [7] * bs

    def fixture(window=1, budget=1024):
        s = Scheduler(SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=budget,
            eos=-1, kvcache_block_size=bs, cpp_block_manager=True,
            num_kvcache_blocks=6, lru_k=2, prefix_window=window))
        m = s.block_manager
        seed = Sequence(a)
        m.allocate(seed, 0)
        seed.num_scheduled_tokens = bs
        m.hash_blocks(seed)
        aid = seed.block_table[0]
        m.deallocate(seed)
        cold, hot = Sequence([8]), Sequence(a + [9])
        s.add(cold)
        s.add(hot)
        return s, cold, hot, aid

    s, cold, hot, aid = fixture()
    m = s.block_manager
    b = Sequence([4])
    m.allocate(b, 0)
    m.deallocate(b)

    def state():
        return (tuple(x.ref_count for x in m.blocks), m.rt.stats().copy(),
                dict(m.hash_to_block_id), tuple(hot.block_table), hot.num_cached_tokens,
                tuple(s.waiting), set(m.used_block_ids), set(m.free_block_ids))

    before = state()
    assert [s.probe_prefix(q) for q in (cold, hot, hot)] == [0, 1, 1]
    assert s.probe_prefix(Sequence([1] * (7 * bs))) == -1
    assert state() == before and m.evict_blocks(1) == [aid]
    print('PASS probe: scores, capacity, refs, queue, LRU-2 victim')

    def forbidden(*args):
        raise AssertionError('must bypass ranking')

    s, cold, hot, _ = fixture()
    s._prefill_index = forbidden
    assert s.schedule() == ([cold], True) and list(s.waiting) == [hot]
    s.postprocess([cold], [3], True)
    s.running.remove(cold)
    s.preempt(cold)
    s.prefix_window = 2
    assert s.schedule() == ([cold], True) and list(s.waiting) == [hot]
    print('PASS window=1 FCFS and preempted head')

    s, cold, hot, _ = fixture(2)
    s._prefill_index = lambda remaining, first: 1
    assert s.schedule() == ([hot], True) and list(s.waiting) == [cold]
    assert hot.num_cached_tokens == bs and hot.num_scheduled_tokens == 1
    s, cold, hot, _ = fixture(2, 1)
    long = Sequence([5, 6])
    s.waiting[1] = long
    s._prefill_index = lambda remaining, first: 1
    assert s.schedule() == ([long], True) and list(s.waiting) == [long, cold]
    s.postprocess([long], [0], True)
    s._prefill_index = forbidden
    assert s.schedule() == ([long], True) and list(s.waiting) == [cold]
    print('PASS injected index=1: exact removal and chunk resume')

    if '--lpm' in sys.argv:
        s, cold, hot, _ = fixture(2)
        assert s.schedule() == ([hot], True), 'D6: expected hot at index 1'
        assert list(s.waiting) == [cold]
        print('PASS real window=2 ranking')
        s, cold, hot, _ = fixture(2)
        other = Sequence(a + [10])
        s.add(other)
        before = tuple(s.waiting)
        assert s._prefill_index(1, False) == 1
        assert tuple(s.waiting) == before and not hot.block_table
        s.prefix_window = 3
        assert s._prefill_index(1, False) == 1, 'tie: earlier hot request wins'
        s.waiting[1] = Sequence([5])
        s.prefix_window = 2
        assert s._prefill_index(1, True) == 0, 'ignore hot request outside window'
        s.prefix_window = 3
        s.waiting[1] = Sequence(a + [11, 12])
        assert s._prefill_index(1, False) == 2, 'later batch member must fit'
        assert s._prefill_index(1, True) == 1, 'first may chunk'
        s.waiting[1] = Sequence([5])
        s.waiting[1].append_token(6)
        assert s._prefill_index(1, True) == 0, 'do not cross preempted waiter'
        s.waiting[1] = Sequence([5])
        s.waiting[1].block_table.append(0)  # marker only, no allocation
        assert s._prefill_index(1, True) == 0, 'do not cross partial waiter'
        s.waiting[0] = Sequence([1] * (7 * bs))
        s.waiting[1] = cold
        s.prefix_window = 2
        assert s._prefill_index(1, True) == 1, 'skip inadmissible head'
        print('PASS ties, window, budget, barriers and capacity')

        s, cold, hot, _ = fixture(8)
        assert s._prefill_index(1, True) == 1, 'window may exceed queue length'
        s.waiting.pop()
        assert s._prefill_index(1, True) == 0, 'single remaining request'
        s, cold, hot, _ = fixture(3)
        barrier = Sequence([1] * (7 * bs))
        barrier.append_token(2)
        s.waiting.insert(1, barrier)
        original = s.probe_prefix
        def guarded_probe(seq):
            assert seq is cold, 'stop before probing a preempted request'
            return original(seq)
        s.probe_prefix = guarded_probe
        assert s._prefill_index(1, True) == 0
        print('PASS short queue and barrier before capacity probe')


if __name__ == '__main__':
    main()
