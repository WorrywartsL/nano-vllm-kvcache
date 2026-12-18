#pragma once

#include <cstdint>
#include <deque>
#include <set>
#include <stdexcept>
#include <vector>

namespace kvrt {

struct Block {
  int32_t block_id = -1;
  int32_t ref_count = 0;
  int64_t hash = -1;
  std::vector<int32_t> token_ids;

  void Reset() {
    ref_count = 1;
    hash = -1;
    token_ids.clear();
  }
};

// Fixed-capacity, fixed-block-size physical block allocator.
//
// Invariants:
//   1. ref_count == number of block tables referencing the block.
//   2. Blocks with ref_count == 0 may remain in the used set as eviction
//      candidates (their KV content is still valid for prefix reuse).
//   3. allocated blocks <= num_blocks.
class BlockAllocator {
 public:
  BlockAllocator(int32_t num_blocks, int32_t block_size);

  // Pull a fresh block from the free list; sets ref_count = 1.
  int32_t Allocate();

  // Decrement ref count. Block stays in the used set when it reaches zero,
  // becoming an eviction candidate.
  void Free(int32_t block_id);

  // Increment ref count of an in-use block.
  void Retain(int32_t block_id);

  // Return a ref_count == 0 block to the free list.
  void Recycle(int32_t block_id);

  // Eviction helper: alias of Recycle with a precondition check.
  void EvictBlock(int32_t block_id);

  bool CanAllocate(int32_t num_blocks) const {
    return static_cast<int32_t>(free_block_ids_.size()) >= num_blocks;
  }

  // Blocks currently used but unreferenced (ref_count == 0): candidates that
  // an eviction policy may reclaim to serve new allocations.
  int32_t num_evictable_blocks() const {
    int32_t n = 0;
    for (int32_t bid : used_block_ids_) {
      if (blocks_[bid].ref_count == 0) ++n;
    }
    return n;
  }

  // Total blocks that can be made available without touching live data.
  int32_t num_allocatable_blocks() const {
    return static_cast<int32_t>(free_block_ids_.size()) + num_evictable_blocks();
  }

  int32_t num_blocks() const { return num_blocks_; }
  int32_t block_size() const { return block_size_; }
  int32_t num_free_blocks() const {
    return static_cast<int32_t>(free_block_ids_.size());
  }
  int32_t num_used_blocks() const {
    return static_cast<int32_t>(used_block_ids_.size());
  }
  double utilization() const {
    return static_cast<double>(used_block_ids_.size()) / num_blocks_;
  }

  Block& block(int32_t block_id) { return blocks_[block_id]; }
  const Block& block(int32_t block_id) const { return blocks_[block_id]; }

  const std::deque<int32_t>& free_block_ids() const { return free_block_ids_; }
  const std::set<int32_t>& used_block_ids() const { return used_block_ids_; }

 private:
  int32_t num_blocks_;
  int32_t block_size_;
  std::vector<Block> blocks_;
  std::deque<int32_t> free_block_ids_;
  std::set<int32_t> used_block_ids_;
};

}  // namespace kvrt
