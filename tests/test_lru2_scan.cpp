// Compare against the project's own allocator and eviction implementation.
#include "block_allocator.h"
#include "eviction.h"
#include <cstdio>
int main() {
  kvrt::BlockAllocator pool(2, 256);
  kvrt::LRUKPolicy policy(pool, 2, kvrt::EvictPolicy::LRU_K);
  const auto hot = pool.Allocate();
  policy.Touch(hot); pool.Free(hot); policy.MarkReleased(hot);
  pool.Retain(hot); policy.Touch(hot); pool.Free(hot); policy.MarkReleased(hot);
  const auto scan = pool.Allocate();
  policy.Touch(scan); pool.Free(scan); policy.MarkReleased(scan);
  bool ok = false;
  auto victims = policy.Evict(1, ok);
  if (!ok || victims.size() != 1) return 2;
  std::printf("A,A,B: hot A=%d, single-use B=%d, expected victim B=%d, actual=%d\n", hot, scan, scan, victims.front());
  return victims.front() == scan ? 0 : 1;
}
