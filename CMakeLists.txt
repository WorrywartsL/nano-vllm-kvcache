cmake_minimum_required(VERSION 3.18)
project(kv_cache_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -g -O2")

add_library(kvrt STATIC
  csrc/block_allocator.cpp
  csrc/block_prefix_trie.cpp
  csrc/eviction.cpp
)
target_include_directories(kvrt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/csrc)

if(BUILD_TESTS)
  add_executable(test_allocator tests/test_allocator.cpp)
  target_link_libraries(test_allocator PRIVATE kvrt)

  add_executable(test_block_prefix_trie tests/test_block_prefix_trie.cpp)
  target_link_libraries(test_block_prefix_trie PRIVATE kvrt)

  add_executable(test_eviction tests/test_eviction.cpp)
  target_link_libraries(test_eviction PRIVATE kvrt)
endif()

if(BUILD_PYTHON_BINDINGS)
  find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(kv_cache_runtime_py csrc/bindings.cpp)
  target_link_libraries(kv_cache_runtime_py PRIVATE kvrt)
endif()
