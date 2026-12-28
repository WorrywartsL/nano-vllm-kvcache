"""Serial CPU baseline. Run from server project root, passing fresh extension dir."""
import sys
from statistics import median
from time import process_time_ns
sys.path.insert(0, 'tests')
from test_lifecycle import _bootstrap, _invariants
Manager, Sequence = _bootstrap(sys.argv[1])
bs = Sequence.block_size
capacity = int(sys.argv[2]) if len(sys.argv)>2 else 6
traces = {'unique': 'ABCDEFGHIJKLMNOP', 'scan': 'AABB'+'CDEFGHIJ'+'ABAB', 'switch': 'AABB'+'C'*12}
print('workload,policy,trace,hits_by_request,block_size,reused_tokens,prefix_tokens,evictions,cpu_us_per_req')
for name, trace in traces.items():
    prompts = [[ord(c)]*(2*bs)+[1000+i] for i,c in enumerate(trace)]
    times = {1: [], 2: []}
    results = {}
    for trial in range(22):
        for policy in ((1,2) if trial%2 else (2,1)):
            m = Manager(capacity,bs,lru_k=2,policy=policy)
            hits = []
            requests = [Sequence(tokens) for tokens in prompts]
            start = process_time_ns()
            for seq in requests:
                count = m.can_allocate(seq)
                assert 0 <= count <= 2
                m.allocate(seq,count)
                hits.append(seq.num_cached_tokens//bs)
                seq.num_scheduled_tokens = len(seq)-seq.num_cached_tokens
                m.hash_blocks(seq)
                m.deallocate(seq)
            elapsed = process_time_ns()-start
            _invariants(m,name)
            assert not m.seq_blocks and m.rt.num_allocatable()==capacity
            assert name!='unique' or sum(hits)==0
            assert results.setdefault(policy,(hits,m.evictions))==(hits,m.evictions)
            if trial>=2:
                times[policy].append(elapsed/1000/len(trace))
    for policy in times:
        hits, evictions = results[policy]
        print(name,('LRU' if policy==1 else 'LRU-2'),trace,''.join(map(str,hits)),bs,sum(hits)*bs,2*bs*len(trace),evictions,round(median(times[policy]),2),sep=',')
