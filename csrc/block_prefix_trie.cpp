#include "block_prefix_trie.h"

#include <cassert>

namespace kvrt {

BlockPrefixTrie::BlockPrefixTrie(const BlockAllocator& allocator)
    : block_size_(allocator.block_size()) {}

std::vector<int32_t> BlockPrefixTrie::Match(
    const std::vector<int32_t>& token_ids) const {
  std::vector<int32_t> matched;
  const BlockTrieNode* node = &root_;
  size_t pos = 0;
  const size_t bs = static_cast<size_t>(block_size_);
  while (pos + bs <= token_ids.size()) {
    std::vector<int32_t> edge(token_ids.begin() + pos,
                              token_ids.begin() + pos + bs);
    auto it = node->children.find(edge);
    if (it == node->children.end()) break;
    matched.push_back(it->second->block_id);
    node = it->second.get();
    pos += bs;
  }
  return matched;
}

int BlockPrefixTrie::Insert(const std::vector<int32_t>& token_ids,
                      const std::vector<int32_t>& block_ids) {
  const size_t bs = static_cast<size_t>(block_size_);
  assert(token_ids.size() % bs == 0);
  assert(token_ids.size() / bs == block_ids.size());

  BlockTrieNode* node = &root_;
  size_t pos = 0;
  int created = 0;
  for (int32_t block_id : block_ids) {
    std::vector<int32_t> edge(token_ids.begin() + pos,
                              token_ids.begin() + pos + bs);
    auto it = node->children.find(edge);
    if (it == node->children.end()) {
      auto child = std::make_unique<BlockTrieNode>();
      child->token_ids = edge;
      child->block_id = block_id;
      child->parent = node;
      BlockTrieNode* raw = child.get();
      node->children.emplace(std::move(edge), std::move(child));
      node = raw;
      created += 1;
    } else {
      node = it->second.get();
    }
    pos += bs;
  }
  return created;
}

void BlockPrefixTrie::Remove(const std::vector<int32_t>& token_ids) {
  const size_t bs = static_cast<size_t>(block_size_);
  BlockTrieNode* node = &root_;
  std::vector<std::pair<BlockTrieNode*, std::vector<int32_t>>> path;
  size_t pos = 0;
  while (pos + bs <= token_ids.size()) {
    std::vector<int32_t> edge(token_ids.begin() + pos,
                              token_ids.begin() + pos + bs);
    auto it = node->children.find(edge);
    if (it == node->children.end()) return;
    path.emplace_back(node, edge);
    node = it->second.get();
    pos += bs;
  }
  for (auto rit = path.rbegin(); rit != path.rend(); ++rit) {
    BlockTrieNode* parent = rit->first;
    const std::vector<int32_t>& edge = rit->second;
    auto it = parent->children.find(edge);
    if (it == parent->children.end()) break;
    if (!it->second->children.empty()) break;
    parent->children.erase(it);
  }
}

}  // namespace kvrt
