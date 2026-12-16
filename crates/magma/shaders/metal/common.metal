// The Metal kernels are compiled when the backend starts, from these files put together in
// the order that `src/backend/metal/device.rs` lists them, after the matmul shapes as macros.
//
// Every kernel has the name, buffers, parameters and division into threadgroups of the GLSL
// kernel in the directory above, which also describes what it computes; the parameters come
// after the last buffer. Threadgroups may have another number of threads: kernels that do
// not get it from the host declare it.
//
// Simdgroups have 32 threads on every GPU that the backend accepts (the host checks).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#define THREADS(n) [[max_total_threads_per_threadgroup(n)]]

#define EACH_THREAD \
    uint3 group [[threadgroup_position_in_grid]], \
    uint i [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint n_sg [[simdgroups_per_threadgroup]]

// Sum of `v` over the threadgroup. `parts` has an element for each simdgroup and may be used
// again after a barrier.
template <typename T>
T group_sum(T v, threadgroup T *parts, uint sg, uint n_sg) {
    const T s = simd_sum(v);
    if (simd_is_first()) {
        parts[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    T total = T(0);
    for (uint k = 0; k < n_sg; k++) {
        total += parts[k];
    }
    return total;
}

float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}
