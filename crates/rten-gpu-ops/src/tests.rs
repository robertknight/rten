//! Tests and benchmarks of operations, and the functions that they share.
//!
//! These run on the CPU by default, or on a GPU if the feature for a backend is enabled,
//! such as `test-cuda`.

use std::sync::{LazyLock, Mutex};

use rten_gpu::backend::{KernelFormat, Language};
use rten_gpu::{BufferPool, Device, Element, GpuError, Tensor};

use crate::algorithms::matmul::MatMulMethod;
use crate::kernels::matmul::TileMatMul;
use crate::{OpEncoder, Window};

mod arguments;
mod bench;
mod conv;
mod elementwise;
mod fusion;
mod generate;
mod images;
mod indexing;
mod kernels;
mod matmul;
mod normalize;
mod op_encoder;
mod recurrent;
mod reduce;
mod rotary_embedding;
mod sort;

/// Connect to the device to test.
#[allow(unreachable_code)] // If a GPU is used
fn connect() -> Box<dyn Device> {
    #[cfg(feature = "test-cuda")]
    return Box::new(rten_cuda::CudaDevice::new().unwrap());
    #[cfg(all(feature = "test-metal", target_os = "macos"))]
    return Box::new(rten_metal::MetalDevice::new().unwrap());
    #[cfg(feature = "test-vulkan")]
    return Box::new(rten_vulkan::VulkanDevice::new().unwrap());

    Box::new(rten_gpu::testing::CpuDevice)
}

fn device() -> &'static dyn Device {
    static DEVICE: LazyLock<Box<dyn Device>> = LazyLock::new(connect);
    DEVICE.as_ref()
}

/// Return the tile matmuls that the device supports.
fn tile_matmuls() -> &'static [TileMatMul] {
    match device().kernel_format() {
        KernelFormat::Recorded => &[
            TileMatMul::Blocks,
            TileMatMul::Shared,
            TileMatMul::SmallShared,
        ],
        KernelFormat::Source(Language::Metal) => &[TileMatMul::Blocks, TileMatMul::Shared],
        KernelFormat::Source(Language::Cuda) => &[TileMatMul::Shared],
        KernelFormat::SpirV => &[TileMatMul::SmallShared],
    }
}

/// Return the default for the device, which is `None`, and the methods that use tiles.
fn matmul_methods() -> impl Iterator<Item = Option<MatMulMethod>> {
    let tiles = tile_matmuls().iter().copied().map(MatMulMethod::Tiles);
    [None].into_iter().chain(tiles.map(Some))
}

/// Return all combinations of items from two lists.
fn pairs<A: Clone, B: Clone>(a: &[A], b: &[B]) -> Vec<(A, B)> {
    a.iter()
        .flat_map(|a| b.iter().map(|b| (a.clone(), b.clone())))
        .collect()
}

/// Call a function with each item, using several threads.
///
/// This reduces the time for tests which use many kernels, on devices where compiling them is slow.
fn for_each_parallel<T: Send>(
    items: impl IntoIterator<Item = T, IntoIter: Send>,
    check: impl Fn(T) + Sync,
) {
    const N_THREADS: usize = 8;

    let items = Mutex::new(items.into_iter());
    let next = || items.lock().unwrap().next();
    std::thread::scope(|scope| {
        for _ in 0..N_THREADS {
            scope.spawn(|| {
                while let Some(item) = next() {
                    check(item);
                }
            });
        }
    });
}

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 7919 + seed * 104_729) % 2003) as f32 / 1001. - 1.)
        .collect()
}

fn test_tensor(device: &dyn Device, shape: &[usize], seed: usize) -> Tensor {
    device
        .tensor(&values(shape.iter().product(), seed), shape)
        .unwrap()
}

/// Check that results are close to the expected values.
fn check_values(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-5,
            "{name} index {i}: {actual} vs {expected}"
        );
    }
}

fn eval(
    device: &dyn Device,
    op: impl FnOnce(&mut OpEncoder) -> Result<Tensor, GpuError>,
) -> Result<Vec<f32>, GpuError> {
    eval_with_type(device, op)
}

/// Compute a tensor which contains elements of type `T`.
fn eval_with_type<T: Element>(
    device: &dyn Device,
    op: impl FnOnce(&mut OpEncoder) -> Result<Tensor, GpuError>,
) -> Result<Vec<T>, GpuError> {
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    let out = op(&mut encoder)?;
    let out = encoder.contiguous(&out)?;
    encoder.finish()?;
    let mut data = Vec::new();
    encoder.read(&out, &mut data)?;
    Ok(data)
}

/// Compute a tensor which can be used by other encoders.
fn eval_tensor(
    device: &dyn Device,
    op: impl FnOnce(&mut OpEncoder) -> Result<Tensor, GpuError>,
) -> Tensor {
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    let out = op(&mut encoder).unwrap();
    encoder.finish().unwrap();
    out
}

/// Return the largest difference between two lists of values, or NaN if any difference is NaN.
fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        // `f32::max` ignores NaNs.
        .fold(0., |max, diff| {
            if diff.is_nan() || diff > max {
                diff
            } else {
                max
            }
        })
}

/// Compute a convolution. The number of groups is determined by the shapes.
fn conv_reference(
    x: &[f32],
    [batch, channels, in_h, in_w]: [usize; 4],
    weights: &[f32],
    [out_channels, group_in, kernel_h, kernel_w]: [usize; 4],
    bias: Option<&[f32]>,
    window: &Window,
) -> Vec<f32> {
    let group_out = out_channels / (channels / group_in);
    let kernel_len = group_in * kernel_h * kernel_w;
    let [out_h, out_w] = window.out_size;
    let mut out = Vec::new();
    for i in 0..batch * out_channels * out_h * out_w {
        let (out_x, out_y) = (i % out_w, i / out_w % out_h);
        let image = i / (out_h * out_w);
        let (out_c, n) = (image % out_channels, image / out_channels);
        let mut sum = bias.map_or(0., |bias| bias[out_c]);
        for k in 0..kernel_len {
            let in_c = out_c / group_out * group_in + k / (kernel_h * kernel_w);
            let (kernel_x, kernel_y) = (k % kernel_w, k / kernel_w % kernel_h);
            let y = out_y * window.strides[0] + kernel_y * window.dilations[0];
            let x_pos = out_x * window.strides[1] + kernel_x * window.dilations[1];
            let y = y.wrapping_sub(window.pad_start[0]);
            let x_pos = x_pos.wrapping_sub(window.pad_start[1]);
            if y < in_h && x_pos < in_w {
                let index = ((n * channels + in_c) * in_h + y) * in_w + x_pos;
                sum += weights[out_c * kernel_len + k] * x[index];
            }
        }
        out.push(sum);
    }
    out
}

/// Use an implementation of matmuls instead of the default for the device, if it is set.
fn set_matmul_method(encoder: &mut OpEncoder, method: Option<MatMulMethod>) {
    let options = &mut encoder.matmul_options;
    options.method = method.unwrap_or(options.method);
}
