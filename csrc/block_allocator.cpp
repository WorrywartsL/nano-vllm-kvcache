#include "block_allocator.h"

namespace kvrt {

BlockAllocator::BlockAllocator(int32_t num_blocks, int32_t block_size)
    : num_blocks_(num_blocks), block_size_(block_size) {
  if (num_blocks <= 0 || block_size <= 0) {
    throw std::invalid_argument("num_blocks and block_size must be positive");
  }
  blocks_.resize(num_blocks);
  for (int32_t i = 0; i < num_blocks; ++i) {
    blocks_[i].block_id = i;
    blocks_[i].ref_count = 0;
    free_block_ids_.push_back(i);
  }
}

int32_t BlockAllocator::Allocate() {
  if (free_block_ids_.empty()) {
    throw std::runtime_error("no free block available");
  }
  int32_t block_id = free_block_ids_.front();
  free_block_ids_.pop_front();
  Block& b = blocks_[block_id];
  if (b.ref_count != 0) {
    throw std::logic_error("allocating a referenced block");
  }
  b.Reset();
  used_block_ids_.insert(block_id);
  return block_id;
}

void BlockAllocator::Free(int32_t block_id) {
  Block& b = blocks_[block_id];
  if (b.ref_count <= 0) {
    throw std::logic_error("double free of block");
  }
  b.ref_count -= 1;
}

void BlockAllocator::Retain(int32_t block_id) {
  Block& b = blocks_[block_id];
  if (!used_block_ids_.count(block_id)) {
    throw std::logic_error("retain unused block");
  }
  b.ref_count += 1;
}

void BlockAllocator::Recycle(int32_t block_id) {
  Block& b = blocks_[block_id];
  if (b.ref_count != 0) {
    throw std::logic_error("recycle referenced block");
  }
  if (!used_block_ids_.count(block_id)) {
    throw std::logic_error("recycle unused block");
  }
  used_block_ids_.erase(block_id);
  free_block_ids_.push_back(block_id);
  b.hash = -1;
  b.token_ids.clear();
}

void BlockAllocator::EvictBlock(int32_t block_id) { Recycle(block_id); }

}  // namespace kvrt
