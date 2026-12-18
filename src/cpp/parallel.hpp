// A small persistent thread pool for the tensor kernels.
//
// Kernels split their work into independent ranges with parallel_for; each output entry is
// computed by one thread in the same order as the serial code, so results do not depend on the
// number of threads.
#pragma once

#include <cstddef>
#include <functional>

namespace sw {

// The number of threads kernels may use, the calling thread included. Defaults to the number of
// hardware threads, at most 8; 1 runs everything on the calling thread.
int num_threads();
void set_num_threads(int threads);

// Runs body(begin, end) over consecutive chunks covering [0, count), in parallel when there are
// at least two chunks of min_chunk units. Blocks until all chunks are done and rethrows the first
// exception a chunk threw. Calls made while the pool is busy (from another thread, or nested)
// run serially on the calling thread.
void parallel_for(size_t count, size_t min_chunk, const std::function<void(size_t, size_t)>& body);

}  // namespace sw
