#include "eviction.h"

#include <algorithm>
#include <cassert>
#include <limits>

namespace kvrt {

LRUKPolicy::LRUKPolicy(BlockAllocator& allocator, int k, EvictPolicy policy)
    : allocator_(allocator), k_(k), policy_(policy) {
  assert(k >= 1);
  history_capacity_ = std::max(k, 2);
}

void LRUKPolicy::Touch(int32_t block_id) {
  auto& dq = history_[block_id];
  dq.push_back(++clock_);
  while (static_cast<int>(dq.size()) > history_capacity_) dq.pop_front();
  // A block that gets accessed again is no longer "pending release".
  released_at_.erase(block_id);
}

void LRUKPolicy::MarkReleased(int32_t block_id) {
  released_at_[block_id] = ++clock_;
}

void LRUKPolicy::Forget(int32_t block_id) {
  history_.erase(block_id);
  released_at_.erase(block_id);
}

LRUKPolicy::EvictionKey LRUKPolicy::OrderKey(int32_t block_id) const {
  switch (policy_) {
    case EvictPolicy::FIFO: {
      auto it = released_at_.find(block_id);
      return {1,it == released_at_.end() ? 0 : it->second};
    }
    case EvictPolicy::LRU: {
      auto it = history_.find(block_id);
      return {1,(it == history_.end() || it->second.empty()) ? 0
                                                          : it->second.back()};
    }
    case EvictPolicy::LRU_K: {
      auto it = history_.find(block_id);
      if (it == history_.end() || it->second.empty()) return {0,0};
      const auto& dq = it->second;
      // K-th most recent: if we have >= k samples, it's dq[size-k];
      // otherwise the oldest available (front).
      bool has_k = dq.size() >= static_cast<size_t>(k_);
      size_t idx = has_k ? dq.size() - static_cast<size_t>(k_) : 0;
      return {static_cast<int32_t>(has_k),dq[idx]};
    }
  }
  return {0,0};
}

std::vector<int32_t> LRUKPolicy::Evict(int32_t need, bool& ok) {
  std::vector<int32_t> evicted;
  if (need <= 0) {
    ok = true;
    return evicted;
  }

  std::vector<std::pair<EvictionKey,int32_t>> cands;
  cands.reserve(allocator_.used_block_ids().size());
  for (int32_t bid : allocator_.used_block_ids()) {
    if (allocator_.block(bid).ref_count != 0) continue;
    cands.emplace_back(OrderKey(bid), bid);
  }
  std::sort(cands.begin(), cands.end());

  for (const auto& c : cands) {
    if (static_cast<int32_t>(evicted.size()) >= need) break;
    int32_t bid = c.second;
    if (allocator_.block(bid).ref_count != 0) continue;
    if (!allocator_.used_block_ids().count(bid)) continue;
    allocator_.EvictBlock(bid);
    Forget(bid);
    evicted.push_back(bid);
  }
  ok = static_cast<int32_t>(evicted.size()) >= need;
  return evicted;
}

}  // namespace kvrt
