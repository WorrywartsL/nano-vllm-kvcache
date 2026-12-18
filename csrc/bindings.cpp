#include "block_allocator.h"
#include "eviction.h"
#include "block_prefix_trie.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>

namespace py = pybind11;

class KVCacheRuntime {
 public:
  KVCacheRuntime(int32_t num_blocks, int32_t block_size, int lru_k,
                 int policy = 2)
      : allocator_(num_blocks, block_size),
        radix_(allocator_),
        eviction_(allocator_, lru_k, static_cast<kvrt::EvictPolicy>(policy)) {}

  void SetPolicy(int policy) {
    eviction_.SetPolicy(static_cast<kvrt::EvictPolicy>(policy));
  }

  std::vector<int32_t> Match(const std::vector<int32_t>& token_ids) {
    auto ids = radix_.Match(token_ids);
    if (!ids.empty()) hits_++; else misses_++;
    for (int32_t id : ids) eviction_.Touch(id);
    return ids;
  }

  std::vector<int32_t> AllocateBlocks(int32_t num_blocks) {
    if (!allocator_.CanAllocate(num_blocks)) {
      int32_t need = num_blocks - allocator_.num_free_blocks();
      bool ok = false;
      eviction_.Evict(need, ok);
      if (!allocator_.CanAllocate(num_blocks)) {
        throw std::runtime_error("KV cache full, cannot evict enough blocks");
      }
    }
    std::vector<int32_t> ids;
    ids.reserve(num_blocks);
    for (int32_t i = 0; i < num_blocks; ++i) {
      int32_t id = allocator_.Allocate();
      ids.push_back(id);
    }
    for (int32_t id : ids) eviction_.Touch(id);
    return ids;
  }

  void Retain(int32_t block_id) { allocator_.Retain(block_id); }

  // Record an access for eviction ordering (prefix hit / reuse).
  void Touch(int32_t block_id) { eviction_.Touch(block_id); }

  void Release(const std::vector<int32_t>& block_ids) {
    for (auto it = block_ids.rbegin(); it != block_ids.rend(); ++it) {
      allocator_.Free(*it);
      // Mark the moment the block became unreferenced so FIFO has a key.
      if (allocator_.block(*it).ref_count == 0) {
        eviction_.MarkReleased(*it);
      }
    }
  }

  void InsertPrefix(const std::vector<int32_t>& token_ids,
                    const std::vector<int32_t>& block_ids) {
    radix_.Insert(token_ids, block_ids);
  }

  py::dict Stats() const {
    py::dict d;
    d["num_blocks"] = allocator_.num_blocks();
    d["num_free"] = allocator_.num_free_blocks();
    d["num_used"] = allocator_.num_used_blocks();
    d["num_evictable"] = allocator_.num_evictable_blocks();
    d["num_allocatable"] = allocator_.num_allocatable_blocks();
    d["utilization"] = allocator_.utilization();
    int64_t total = hits_ + misses_;
    d["hits"] = hits_;
    d["misses"] = misses_;
    d["hit_rate"] = total ? static_cast<double>(hits_) / total : 0.0;
    return d;
  }

  // Explicitly reclaim up to `need` unreferenced cached blocks (eviction).
  // Returns the block ids actually reclaimed so the caller can drop stale
  // prefix hashes pointing at them.
  std::vector<int32_t> Evict(int32_t need) {
    bool ok = false;
    return eviction_.Evict(need, ok);
  }

  // Number of blocks reclaimable without touching live (ref_count > 0) data.
  int32_t NumAllocatable() const {
    return allocator_.num_allocatable_blocks();
  }

  int32_t NumEvictable() const {
    return allocator_.num_evictable_blocks();
  }

 private:
  kvrt::BlockAllocator allocator_;
  kvrt::BlockPrefixTrie radix_;
  kvrt::LRUKPolicy eviction_;
  int64_t hits_ = 0;
  int64_t misses_ = 0;
};

PYBIND11_MODULE(kv_cache_runtime_py, m) {
  m.doc() = "C++ KV cache runtime (block allocator + block-level prefix trie + LRU-K)";

  py::enum_<kvrt::EvictPolicy>(m, "EvictPolicy")
      .value("FIFO", kvrt::EvictPolicy::FIFO)
      .value("LRU", kvrt::EvictPolicy::LRU)
      .value("LRU_K", kvrt::EvictPolicy::LRU_K);

  py::class_<KVCacheRuntime>(m, "KVCacheRuntime")
      .def(py::init<int32_t, int32_t, int, int>(), py::arg("num_blocks"),
           py::arg("block_size"), py::arg("lru_k") = 2,
           py::arg("policy") = 2)
      .def("match", &KVCacheRuntime::Match, py::arg("token_ids"))
      .def("allocate_blocks", &KVCacheRuntime::AllocateBlocks,
           py::arg("num_blocks"))
      .def("retain", &KVCacheRuntime::Retain, py::arg("block_id"))
      .def("touch", &KVCacheRuntime::Touch, py::arg("block_id"))
      .def("release", &KVCacheRuntime::Release, py::arg("block_ids"))
      .def("insert_prefix", &KVCacheRuntime::InsertPrefix,
           py::arg("token_ids"), py::arg("block_ids"))
      .def("evict", &KVCacheRuntime::Evict, py::arg("need"))
      .def("num_allocatable", &KVCacheRuntime::NumAllocatable)
      .def("num_evictable", &KVCacheRuntime::NumEvictable)
      .def("set_policy", &KVCacheRuntime::SetPolicy, py::arg("policy"))
      .def("stats", &KVCacheRuntime::Stats);
}
