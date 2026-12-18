#include "block_allocator.h"
#include "block_prefix_trie.h"

#include <cassert>
#include <cstdio>
#include <vector>

using kvrt::BlockAllocator;
using kvrt::BlockPrefixTrie;

static void TestMatch() {
  BlockAllocator a(8, 2);
  BlockPrefixTrie tree(a);
  std::vector<int32_t> toks = {1, 2, 3, 4};
  std::vector<int32_t> bids = {a.Allocate(), a.Allocate()};
  tree.Insert(toks, bids);

  assert(tree.Match({1, 2, 3, 4, 5, 6}) == bids);
  assert((tree.Match({1, 2, 9, 9}) == std::vector<int32_t>{bids[0]}));
  assert(tree.Match({9, 9}).empty());
}

static void TestRemove() {
  BlockAllocator a(8, 2);
  BlockPrefixTrie tree(a);
  std::vector<int32_t> toks = {1, 2, 3, 4};
  std::vector<int32_t> bids = {a.Allocate(), a.Allocate()};
  tree.Insert(toks, bids);
  tree.Remove(toks);
  assert(tree.Match(toks).empty());
}

static void TestSharedPrefix() {
  BlockAllocator a(8, 2);
  BlockPrefixTrie tree(a);
  std::vector<int32_t> s1 = {1, 2, 3, 4};
  std::vector<int32_t> s2 = {1, 2, 5, 6};
  auto b1 = std::vector<int32_t>{a.Allocate(), a.Allocate()};
  auto b2 = std::vector<int32_t>{a.Allocate(), a.Allocate()};
  int c1 = tree.Insert(s1, b1);
  int c2 = tree.Insert(s2, b2);
  assert(c1 == 2);
  assert(c2 == 1);  // first block {1,2} shared
  assert(tree.Match({1, 2}).size() == 1);
}

int main() {
  TestMatch();
  TestRemove();
  TestSharedPrefix();
  std::printf("all block_prefix_trie tests passed\n");
  return 0;
}
