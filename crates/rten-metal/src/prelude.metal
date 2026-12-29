// Definitions used by all kernels.

#include <metal_stdlib>
using namespace metal;

typedef device const float* Floats;
typedef device const int* Ints;
typedef device float* OutFloats;
typedef device int* OutInts;

// Store an element that other threads can store to at the same time.
inline void store_atomic(OutInts element, int value) {
    atomic_store_explicit((device atomic_int*)element, value, memory_order_relaxed);
}
inline void store_atomic(OutFloats element, float value) {
    store_atomic((OutInts)element, as_type<int>(value));
}

// Number of threads in each threadgroup.
constant uint WORKGROUP_SIZE [[function_constant(0)]];
