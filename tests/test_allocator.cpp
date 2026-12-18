#include "block_allocator.h"

#include <cassert>
#include <cstdio>
#include <stdexcept>

using kvrt::BlockAllocator;

#define EXPECT_THROW(expr, ex)                        \
  do {                                                \
    bool threw = false;                               \
    try {                                             \
      (expr);                                         \
    } catch (const ex&) {                             \
      threw = true;                                   \
    }                                                 \
    assert(threw && "expected exception not thrown"); \
  } while (0)

static void TestAllocateFree() {
  BlockAllocator a(4, 4);
  assert(a.num_free_blocks() == 4);
  int32_t ids[4];
  for (int i = 0; i < 4; ++i) ids[i] = a.Allocate();
  assert(a.num_free_blocks() == 0);
  assert(a.num_used_blocks() == 4);
  for (int i = 0; i < 4; ++i) {
    a.Free(ids[i]);
    assert(a.block(ids[i]).ref_count == 0);
  }
  for (int i = 0; i < 4; ++i) a.Recycle(ids[i]);
  assert(a.num_free_blocks() == 4);
  assert(a.num_used_blocks() == 0);
}

static void TestDoubleFree() {
  BlockAllocator a(2, 4);
  int32_t id = a.Allocate();
  a.Free(id);
}

static void TestExhausted() {
  BlockAllocator a(1, 4);
  a.Allocate();
  EXPECT_THROW(a.Allocate(), std::runtime_error);
}

static void TestRefCount() {
  BlockAllocator a(4, 4);
  int32_t id = a.Allocate();
  a.Retain(id);
  assert(a.block(id).ref_count == 2);
  a.Free(id);
  assert(a.block(id).ref_count == 1);
  assert(a.num_used_blocks() == 1);
  a.Free(id);
  assert(a.block(id).ref_count == 0);
}

static void TestRecycleReferenced() {
  BlockAllocator a(2, 4);
  int32_t id = a.Allocate();
  a.Free(id);
  a.Recycle(id);
  assert(a.num_free_blocks() == 2);
}

int main() {
  TestAllocateFree();
  TestDoubleFree();
  TestExhausted();
  TestRefCount();
  TestRecycleReferenced();
  std::printf("all block_allocator tests passed\n");
  return 0;
}
