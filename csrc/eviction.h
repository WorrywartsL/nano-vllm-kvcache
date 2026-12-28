#pragma once

#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>
#include <utility>
#include "block_allocator.h"

namespace kvrt {

enum class EvictPolicy { FIFO = 0, LRU = 1, LRU_K = 2 };

// Eviction policies over blocks that are candidates (ref_count == 0).
//
//   FIFO  : evict the block that was released longest ago (insertion order).
//   LRU   : evict the block whose most recent access is oldest.
//   LRU_K : evict the block whose K-th most recent access is oldest
//           (falls back to the oldest known access when fewer than K exist).
//           Evict blocks with fewer than K accesses first. K=1 is LRU.
//
// Only unreferenced (ref_count == 0) blocks are ever evicted.
class LRUKPolicy {
  using EvictionKey = std::pair<int32_t, int64_t>;
 public:
  // history_capacity: number of timestamps to keep per block. For LRU_K,
  // history_capacity should be >= k.
  LRUKPolicy(BlockAllocator& allocator, int k, EvictPolicy policy = EvictPolicy::LRU_K);

  void SetPolicy(EvictPolicy policy) { policy_ = policy; }
  EvictPolicy policy() const { return policy_; }

  // Record an access (prefix hit or allocation) to a block.
  void Touch(int32_t block_id);

  // Record the moment a block became unreferenced (ref_count dropped to 0),
  // used by FIFO ordering.
  void MarkReleased(int32_t block_id);

  // Evict up to `need` unreferenced blocks, oldest-per-policy first.
  std::vector<int32_t> Evict(int32_t need, bool& ok);

  int k() const { return k_; }

 private:
  EvictionKey OrderKey(int32_t block_id) const;
  void Forget(int32_t block_id);

  BlockAllocator& allocator_;
  int k_;
  EvictPolicy policy_;
  int64_t clock_ = 0;
  int history_capacity_;
  // block_id -> recent access timestamps (most recent last)
  std::unordered_map<int32_t, std::deque<int64_t>> history_;
  // block_id -> release timestamp (for FIFO)
  std::unordered_map<int32_t, int64_t> released_at_;
};

}  // namespace kvrt
