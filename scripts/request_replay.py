"""Synthetic block-level workload. No model, GPU or eviction policy."""
import argparse
import csv
import random
import sys
from collections import Counter
from typing import NamedTuple


class Request(NamedTuple):
    rid: int
    arrival: int
    duration: int
    blocks: tuple


def workload(seed=7, count=4):
    if count < 1:
        raise ValueError('count must be positive')
    rng = random.Random(seed)
    for i in range(count):
        # D4 TODO: choose hot/scan/switch prefixes here. Preserve arrival,
        # duration and unique tail across policies. Blocks denote full paths.
        prefix = ('A', 'A/B') if i % 4 != 2 else (f'S{i}', f'S{i}/B')
        yield Request(i, i, 3 if i % 2 == 0 else 2,
                      prefix + (f'{prefix[-1]}/T{i}-{rng.randrange(1000)}',))


def replay(requests):
    """Yield post-event snapshots. A release precedes arrivals at equal time."""
    events = []
    seen = set()
    for r in requests:
        if r.rid in seen or r.arrival < 0 or r.duration <= 0 or not r.blocks:
            raise ValueError('invalid request or duplicate id')
        seen.add(r.rid)
        events.extend([(r.arrival, 1, r), (r.arrival + r.duration, 0, r)])
    refs = Counter()
    active = 0
    for tick, start, r in sorted(events, key=lambda e: (e[0], e[1], e[2].rid)):
        active += 1 if start else -1
        for block in r.blocks:
            refs[block] += 1 if start else -1
            if refs[block] == 0:
                del refs[block]
        yield (tick, 'arrive' if start else 'release', r.rid,
               ' '.join(r.blocks), active, len(refs), refs['A'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--count', type=int, default=4)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('tick', 'event', 'rid', 'blocks', 'active', 'live_blocks', 'ref_A'))
    writer.writerows(replay(workload(args.seed, args.count)))


if __name__ == '__main__':
    main()
