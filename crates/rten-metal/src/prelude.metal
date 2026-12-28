// Definitions used by all kernels.
//
// The `#include "params.h"` line is replaced in `device.rs`.

#include <metal_stdlib>
using namespace metal;

#define FUNCTION static
typedef device const float* Floats;
typedef device const int* Ints;
typedef device float* OutFloats;

// Version of the kernel, and number of threads in each threadgroup.
constant int VARIANT [[function_constant(0)]];
constant uint WORKGROUP_SIZE [[function_constant(1)]];

#include "params.h"
