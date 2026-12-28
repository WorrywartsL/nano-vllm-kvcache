#include "block_allocator.h"
#include "eviction.h"

#include <cassert>
#include <cstdio>
#include <vector>

using kvrt::BlockAllocator;
using kvrt::EvictPolicy;
using kvrt::LRUKPolicy;

// 造一个已分配、随后释放（ref=0 但在 used）的块。
static int32_t MakeCached(BlockAllocator& a) {
  int32_t id = a.Allocate();
  a.Free(id);  // ref -> 0, stays in used as eviction candidate
  return id;
}

static void TestFIFO() {
  BlockAllocator a(4, 2);
  LRUKPolicy p(a, 1, EvictPolicy::FIFO);
  int32_t x = MakeCached(a);
  p.MarkReleased(x);            // released earliest
  int32_t y = MakeCached(a);
  p.MarkReleased(y);            // released later
  int32_t z = MakeCached(a);
  p.MarkReleased(z);            // released latest
  bool ok = false;
  auto ev = p.Evict(1, ok);
  assert(ok);
  // FIFO evicts the earliest released -> x
  assert(ev.size() == 1 && ev[0] == x);
}

static void TestLRU() {
  BlockAllocator a(4, 2);
  LRUKPolicy p(a, 1, EvictPolicy::LRU);
  int32_t x = MakeCached(a);
  int32_t y = MakeCached(a);
  int32_t z = MakeCached(a);
  // 访问顺序：x, z, y(再次) -> y 最近，x 最久
  p.Touch(x);
  p.Touch(z);
  p.Touch(y);
  bool ok = false;
  auto ev = p.Evict(1, ok);
  assert(ok);
  assert(ev.size() == 1 && ev[0] == x);  // LRU evicts least recently used
}

static void TestLRUK() {
  BlockAllocator a(4, 2);
  LRUKPolicy p(a, 2, EvictPolicy::LRU_K);
  int32_t x = MakeCached(a);  // 访问 1 次（早期）
  int32_t y = MakeCached(a);  // 访问 2 次
  int32_t z = MakeCached(a);  // 访问 1 次（后期）

  p.Touch(x);                 // x hist: [t1]
  p.Touch(y);                 // y hist: [t2]
  p.Touch(z);                 // z hist: [t3]
  p.Touch(y);                 // y hist: [t2,t4]

  // K=2: x 第2近=只有1次->取最旧 t1；y 第2近=t2；z 第2近=t3(仅1次->t3)
  // 最小是 x(t1) -> 淘汰 x
  bool ok = false;
  auto ev = p.Evict(1, ok);
  assert(ok);
  assert(ev.size() == 1 && ev[0] == x);
}

static void TestSkipReferenced() {
  BlockAllocator a(4, 2);
  LRUKPolicy p(a, 1, EvictPolicy::LRU);
  int32_t x = MakeCached(a);
  p.Touch(x);
  int32_t y = MakeCached(a);
  p.Touch(y);
  a.Retain(x);  // x 重新被引用，不可淘汰
  bool ok = false;
  auto ev = p.Evict(1, ok);
  assert(ok);
  assert(ev.size() == 1 && ev[0] == y);
  assert(a.used_block_ids().count(x));
}

static void TestEvictMultiple() {
  BlockAllocator a(4, 2);
  LRUKPolicy p(a, 1, EvictPolicy::FIFO);
  std::vector<int32_t> ids;
  for (int i = 0; i < 4; ++i) {
    int32_t id = MakeCached(a);
    p.MarkReleased(id);
    ids.push_back(id);
  }
  bool ok = false;
  auto ev = p.Evict(3, ok);
  assert(ok && ev.size() == 3);
  assert(ev[0] == ids[0] && ev[1] == ids[1] && ev[2] == ids[2]);
}

static void TestEvictLRU3() {
  BlockAllocator a(4,2);
  LRUKPolicy p(a, 3, EvictPolicy::LRU_K);
  int32_t x = MakeCached(a);  // 3 times.
  int32_t y = MakeCached(a);  // 2 times.
  int32_t z = MakeCached(a);  // 1 times.
  // A : [1,2,3]  HOT
  // B : [4,6]    COOL
  // C : [5]      COOL
  // evict :  B C A
  p.Touch(x);
  p.Touch(x);
  p.Touch(x);
  p.Touch(y);
  p.Touch(z);
  p.Touch(y);

  bool ok = false;
  auto ev = p.Evict(3, ok);
  assert(ok && ev.size() == 3);
  assert(ev[0] == y &&
       ev[1] ==  z &&
       ev[2] == x);
}
int main() {
  TestFIFO();
  TestLRU();
  TestLRUK();
  TestSkipReferenced();
  TestEvictMultiple();
  TestEvictLRU3();
  std::printf("all eviction tests passed\n");
  return 0;
}
