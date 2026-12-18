#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "block_allocator.h"

namespace kvrt {

// Only shares complete blocks (block_size tokens each). Each node represents
// one complete block; edges are keyed by the block's token_ids.
struct BlockTrieNode {
  std::vector<int32_t> token_ids;
  int32_t block_id = -1;
  std::map<std::vector<int32_t>, std::unique_ptr<BlockTrieNode>> children;
  BlockTrieNode* parent = nullptr;
};

class BlockPrefixTrie {
 public:
  explicit BlockPrefixTrie(const BlockAllocator& allocator);

  // Longest-prefix match over complete blocks; returns matched block ids.
  std::vector<int32_t> Match(const std::vector<int32_t>& token_ids) const;

  // Insert a run of complete blocks; returns number of nodes created.
  int Insert(const std::vector<int32_t>& token_ids,
             const std::vector<int32_t>& block_ids);

  // Remove a prefix path, pruning now-childless nodes.
  void Remove(const std::vector<int32_t>& token_ids);

  const BlockTrieNode& root() const { return root_; }
  int32_t block_size() const { return block_size_; }

 private:
  int32_t block_size_;
  BlockTrieNode root_;
};

}  // namespace kvrt
