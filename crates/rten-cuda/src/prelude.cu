// Definitions used by all kernels.

struct Grid {
    unsigned x;
    unsigned y;
    unsigned z;
};

typedef unsigned uint;
typedef const float* Floats;
typedef const int* Ints;
typedef float* OutFloats;
typedef int* OutInts;

// Get the position in the grid of the element to compute.
//
// Returns false if this thread is not needed, because the size of the grid is
// not a multiple of the block size.
__device__ bool grid_position(Grid grid, Grid& pos) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    pos.x = index % grid.x;
    index /= grid.x;
    pos.y = index % grid.y;
    pos.z = index / grid.y;
    return pos.z < grid.z;
}

// Store an element that other threads can store to at the same time.
//
// Volatile stores are relaxed atomic operations in PTX.
__device__ void store_atomic(volatile float* element, float value) {
    *element = value;
}
__device__ void store_atomic(volatile int* element, int value) {
    *element = value;
}

// Combine a value from each thread in a warp, and return the result to all threads.
__device__ float subgroup_add(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}
__device__ float subgroup_mul(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value *= __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}
__device__ float subgroup_max(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}
__device__ uint subgroup_min(uint value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = min(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}
