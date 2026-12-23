// Definitions which are used by all kernels.
//
// Each kernel has push constants that contain the index of the first element to
// use in each buffer, followed by a parameter struct and the grid size.

#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_spirv_intrinsics : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require

// Preserve infinities and NaNs in 32-bit floats. Infinities are commonly used in
// attention masks. This is `SignedZeroInfNanPreserve`.
spirv_execution_mode(capabilities = [4466], 4461, 32);

layout(constant_id = 0) const int VARIANT = 0;
layout(local_size_x_id = 1) in;

// Declare a buffer with one of the types below. The push constants must have a
// field called `START_<name>`.
#define BUFFER(index, type, name) \
    layout(binding = index, scalar) restrict type(name)
#define Floats(name) readonly buffer Buffer_##name { float data[]; } name
#define Ints(name) readonly buffer Buffer_##name { int data[]; } name
#define OutFloats(name) writeonly buffer Buffer_##name { float data[]; } name

#define load(buf, index) buf.data[START_##buf + (index)]
#define store(buf, index, value) buf.data[START_##buf + (index)] = (value)

// Return the index of this workgroup.
//
// The number of workgroups in one dimension is limited, so large grids use two.
uint workgroup_index() {
    return gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
}

// Get the position in the grid of the element to compute.
//
// Returns false if this invocation is not needed, because the size of the grid is
// not a multiple of the number of invocations.
bool grid_position(uvec3 grid, out uvec3 pos) {
    uint index = workgroup_index() * gl_WorkGroupSize.x + gl_LocalInvocationIndex;
    pos.x = index % grid.x;
    index /= grid.x;
    pos.y = index % grid.y;
    pos.z = index / grid.y;
    return pos.z < grid.z;
}

#define FUNCTION

#include "params.glsl"
