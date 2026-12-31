//! Tests that kernels can be compiled.

use std::io::Write;
use std::process::{Command, Stdio};

use super::for_each_parallel;
use crate::kernels::matmul::TileMatMul;
use crate::kernels::variants::kernel_variants;

/// Test that all variants of kernels that the device supports compile.
///
/// This is not run for CUDA because it takes too long.
#[test]
#[cfg(any(feature = "test-metal", feature = "test-vulkan"))]
fn test_compile_kernels() {
    use super::{device, tile_matmuls};
    use crate::algorithms::matmul::MatMulOptions;

    let options = MatMulOptions::for_format(device().kernel_format());
    let kernels = kernel_variants(tile_matmuls(), options.method.attention_tiles());
    for_each_parallel(kernels, |kernel| {
        (device().compile(&kernel)).unwrap_or_else(|err| panic!("{kernel:?}: {err}"));
    });
}

/// Test that all variants of kernels are valid SPIR-V.
///
/// This doesn't need a GPU. It requires `spirv-val` from
/// [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools).
#[test]
#[ignore = "requires spirv-val"]
fn test_validate_spirv() {
    let small = TileMatMul::SmallShared;
    let kernels = kernel_variants(&[small], small);
    for_each_parallel(kernels, |kernel| {
        let code = kernel.to_spirv().unwrap();
        let mut validator = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let bytes: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
        let mut stdin = validator.stdin.take().unwrap();
        stdin.write_all(&bytes).unwrap();
        drop(stdin);
        let output = validator.wait_with_output().unwrap();
        let errors = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{kernel:?}: {errors}");
    });
}
