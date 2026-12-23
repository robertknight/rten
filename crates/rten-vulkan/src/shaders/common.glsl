// Definitions which are used by all kernels.
//
// Each kernel has push constants that contain the addresses of its buffers,
// followed by a parameter struct and the grid size.

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_spirv_intrinsics : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require

// Preserve infinities and NaNs in 32-bit floats. Infinities are commonly used in
// attention masks. This is `SignedZeroInfNanPreserve`.
spirv_execution_mode(capabilities = [4466], 4461, 32);

layout(constant_id = 0) const int VARIANT = 0;
layout(local_size_x_id = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 4) restrict readonly buffer Floats {
    float data;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict readonly buffer Ints {
    int data;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict writeonly buffer OutFloats {
    float data;
};

// Buffers are accessed using their addresses because arrays only support 32-bit
// indices.
float load(Floats buf, uint64_t index) {
    return Floats(uint64_t(buf) + index * 4).data;
}
int load(Ints buf, uint64_t index) {
    return Ints(uint64_t(buf) + index * 4).data;
}
void store(OutFloats buf, uint64_t index, float value) {
    OutFloats(uint64_t(buf) + index * 4).data = value;
}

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
