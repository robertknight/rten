#!/bin/sh
# Compile the shaders to SPIR-V. This must be run after changing them.
#
# Requires glslang (https://github.com/KhronosGroup/glslang). Set `GLSLANG` to
# use a version that is not on the path.
set -e
cd "$(dirname "$0")"

# Update the generated source files.
RTEN_UPDATE_KERNELS=1 cargo test --quiet -p rten-wgsl --test kernels test_translated_kernels

compile() {
    "${GLSLANG:-glslang}" --quiet --target-env vulkan1.3 "$@"
}

compile -o spv/attention.spv attention.comp
compile -o spv/matmul.spv matmul.comp
for kernel in $(sed -n 's/^#ifdef KERNEL_//p' wgsl_kernels.comp); do
    compile "-DKERNEL_$kernel" -o "spv/$kernel.spv" wgsl_kernels.comp
done

# Record which sources were compiled. A test checks that these are up to date.
RTEN_UPDATE_SPIRV_HASHES=1 cargo test --quiet -p rten-wgsl --test kernels test_compiled_vulkan_kernels
