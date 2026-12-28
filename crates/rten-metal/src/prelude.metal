// Definitions used by all kernels.

#include <metal_stdlib>
using namespace metal;

typedef device const float* Floats;
typedef device const int* Ints;
typedef device float* OutFloats;
typedef device int* OutInts;

// Number of threads in each threadgroup.
constant uint WORKGROUP_SIZE [[function_constant(0)]];
