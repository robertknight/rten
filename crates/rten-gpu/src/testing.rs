//! Tests which each backend should pass, and a [`CpuDevice`] for testing without a GPU.
//!
//! The tests are for the parts of [`Device`] and [`Commands`](crate::backend::Commands) which run
//! kernels that are written using rten-gpu-kernel. The results of operations are tested by rten-gpu-ops.

use std::mem::MaybeUninit;
use std::sync::Arc;

use rten_gpu_kernel::{Fields, KernelBuilder, KernelTemplate, Size, Slots, Stored, inputs, params};

use crate::backend::{BufferSlice, CachedKernel};
use crate::{BufferPool, DataType, Device, Encoder, GpuError, Grid, KernelCall, Tensor, kernel};

/// Define a test for each function in this module.
///
/// `$run` is a function that takes a `fn(&dyn Device)` and calls it with each
/// device to test.
#[macro_export]
macro_rules! device_tests {
    ($run:path) => {
        $crate::device_tests!(
            $run:
            test_dispatch
            test_dispatch_in_place
            test_many_rows
            test_empty_grids
            test_invalid_launches
            test_layout
            test_read
            test_incomplete_kernels
            test_drop_inputs
            test_concurrent_encoders
            test_timings
            test_ng_kernels
            test_ng_invalid_launches
        );
    };
    ($run:path: $($test:ident)*) => {
        $(
            #[test]
            fn $test() {
                $run($crate::testing::$test);
            }
        )*
    };
}

mod cpu;
mod ng;
pub use cpu::CpuDevice;
pub use ng::{test_ng_invalid_launches, test_ng_kernels};

/// Return the recorded kernel for a template, after recording it if this is the first use.
pub fn cached_kernel<K: KernelTemplate>(template: &K) -> Arc<CachedKernel> {
    kernel::cached_kernel(&kernel::TemplateRef::new(template))
}

/// Return the recorded kernel for a template that is written using rten-gpu-kernel-ng. See
/// [`cached_kernel`].
pub fn cached_ng_kernel<K: rten_gpu_kernel_ng::KernelTemplate>(template: &K) -> Arc<CachedKernel> {
    kernel::cached_kernel(&kernel::TemplateRef::from_ng(template))
}

inputs! {
    struct UnaryInputs<T> {
        a: T,
    }

    struct BinaryInputs<T> {
        a: T,
        b: T,
    }
}

params! {
    struct ScaleParams {
        scale: f32,
    }

    struct SumParams {
        row_len: u32,
    }
}

/// Multiplies elements by a value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Scale;

impl KernelTemplate for Scale {
    const NAME: &'static str = "scale";
    type Inputs = UnaryInputs;
    type Params = ScaleParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
        let a = grid.input(inputs.a, [1, 0, 0]);
        let out = grid.output([1, 0, 0]);
        let scale = r.param(p.scale);
        out.store(|c| a.load(c) * scale)
    }
}

/// Computes `a * scale + b`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ScaleAdd;

impl KernelTemplate for ScaleAdd {
    const NAME: &'static str = "scale_add";
    type Inputs = BinaryInputs;
    type Params = ScaleParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
        let a = grid.input(inputs.a, [1, 0, 0]);
        let b = grid.input(inputs.b, [1, 0, 0]);
        let out = grid.output([1, 0, 0]);
        let scale = r.param(p.scale);
        out.store(|c| a.load(c) * scale + b.load(c))
    }
}

/// Computes the sum of each row.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Sum;

impl KernelTemplate for Sum {
    const NAME: &'static str = "sum_rows";
    type Inputs = UnaryInputs;
    type Params = SumParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let rows = k.rows(p.row_len);
        let a = rows.input(inputs.a);
        let out = rows.output_value();
        out.store(rows.sum(|c| a.load(c)))
    }
}

fn encoder(device: &dyn Device) -> Encoder<'_> {
    Encoder::new(device, BufferPool::new()).unwrap()
}

fn scale(encoder: &mut Encoder, x: &Tensor, scale: f32) -> Result<Tensor, GpuError> {
    let out = encoder.alloc(x.shape())?;
    let grid = Grid::Elements([x.len(), 1, 1]);
    encoder.dispatch(
        &KernelCall::new(&Scale, UnaryInputs { a: x }, &ScaleParams { scale }),
        &out,
        grid,
    )?;
    Ok(out)
}

fn sum_rows(encoder: &mut Encoder, x: &Tensor, out: &Tensor) -> Result<(), GpuError> {
    let &[count, row_len] = x.shape() else {
        panic!("expected a matrix");
    };
    let params = SumParams {
        row_len: row_len as u32,
    };
    encoder.dispatch(
        &KernelCall::new(&Sum, UnaryInputs { a: x }, &params),
        out,
        Grid::Rows { count, row_len },
    )
}

fn read(encoder: &mut Encoder, x: &Tensor) -> Vec<f32> {
    let mut data = Vec::new();
    encoder.read(x, &mut data).unwrap();
    data
}

/// Return `len` different values.
fn values(len: usize) -> Vec<f32> {
    (0..len).map(|i| i as f32 - 10.).collect()
}

fn is_invalid<T>(result: Result<T, GpuError>) -> bool {
    matches!(result, Err(GpuError::InvalidArgument(_)))
}

/// Test kernels which process elements and rows.
pub fn test_dispatch(device: &dyn Device) {
    let (rows, cols) = (3, 100);
    let data = values(rows * cols);
    let mut encoder = encoder(device);
    let x = device.tensor(&data, &[rows, cols]).unwrap();
    let y = scale(&mut encoder, &x, 2.).unwrap();
    let sums = encoder.alloc(&[rows]).unwrap();
    sum_rows(&mut encoder, &y, &sums).unwrap();

    // Use tensors that don't start at the beginning of a buffer.
    let part = scale(&mut encoder, &x.slice(0, 1, 2).unwrap(), -1.).unwrap();

    let expected: Vec<f32> = (data.chunks(cols))
        .map(|row| row.iter().sum::<f32>() * 2.)
        .collect();
    assert_eq!(read(&mut encoder, &sums), expected);
    let expected: Vec<f32> = data[cols..2 * cols].iter().map(|x| -x).collect();
    assert_eq!(read(&mut encoder, &part), expected);
}

/// Test a kernel which processes more rows than the number of workgroups that some devices support
/// in each dimension.
pub fn test_many_rows(device: &dyn Device) {
    let rows = 70_000;
    let data = values(rows);
    let mut encoder = encoder(device);
    let x = device.tensor(&data, &[rows, 1]).unwrap();
    let sums = encoder.alloc(&[rows]).unwrap();
    sum_rows(&mut encoder, &x, &sums).unwrap();
    assert!(read(&mut encoder, &sums) == data);
}

/// Test a kernel which overwrites its input.
pub fn test_dispatch_in_place(device: &dyn Device) {
    let mut encoder = encoder(device);
    let x = encoder.tensor(&[1f32, 2., 3.], &[3]).unwrap();
    let y = scale(&mut encoder, &x, 2.).unwrap();
    let params = ScaleParams { scale: 10. };
    let grid = Grid::Elements([3, 1, 1]);
    assert!(is_invalid(encoder.dispatch(
        &KernelCall::new(&ScaleAdd, BinaryInputs { a: &y, b: &x }, &params),
        &y,
        grid
    )));
    // Safety: Each thread reads and then writes one element.
    unsafe {
        encoder.dispatch_in_place(
            &KernelCall::new(&ScaleAdd, BinaryInputs { a: &y, b: &x }, &params),
            &y,
            grid,
        )
    }
    .unwrap();
    assert_eq!(read(&mut encoder, &y), [21., 42., 63.]);
}

/// Test that kernels do nothing if the grid is empty.
pub fn test_empty_grids(device: &dyn Device) {
    let mut encoder = encoder(device);
    let x = encoder.tensor(&[1f32, 2.], &[2]).unwrap();
    let out = scale(&mut encoder, &x, 1.).unwrap();
    for size in [[0, 1, 1], [2, 0, 1], [2, 1, 0], [0, 0, 0]] {
        let params = ScaleParams { scale: 5. };
        let grid = Grid::Elements(size);
        (encoder.dispatch(
            &KernelCall::new(&Scale, UnaryInputs { a: &x }, &params),
            &out,
            grid,
        ))
        .unwrap();
    }
    let no_rows = encoder.tensor::<f32>(&[], &[0, 2]).unwrap();
    sum_rows(&mut encoder, &no_rows, &out).unwrap();
    assert_eq!(read(&mut encoder, &out), [1., 2.]);
    assert!(read(&mut encoder, &no_rows).is_empty());

    // The sum of an empty row is zero.
    let empty_rows = encoder.tensor::<f32>(&[], &[2, 0]).unwrap();
    let out = encoder.alloc(&[2]).unwrap();
    sum_rows(&mut encoder, &empty_rows, &out).unwrap();
    assert_eq!(read(&mut encoder, &out), [0., 0.]);
}

/// Test that an encoder rejects kernels which would access memory that they shouldn't.
pub fn test_invalid_launches(device: &dyn Device) {
    let mut encoder = encoder(device);
    let input = device.tensor(&[1f32; 8], &[8]).unwrap();
    let out = encoder.alloc(&[8]).unwrap();
    let slice = |tensor: &Tensor, start, end| tensor.slice(0, start, end).unwrap();
    let mut sum = |input: &Tensor, out: &Tensor| {
        let grid = Grid::Rows {
            count: 2,
            row_len: 4,
        };
        encoder.dispatch(
            &KernelCall::new(&Sum, UnaryInputs { a: input }, &SumParams { row_len: 4 }),
            out,
            grid,
        )
    };
    sum(&input, &slice(&out, 0, 2)).unwrap();

    // The tensors are too small, although their buffers aren't.
    assert!(sum(&slice(&input, 0, 7), &slice(&out, 0, 2)).is_err());
    assert!(sum(&input, &slice(&out, 0, 1)).is_err());

    // The output overlaps the input.
    assert!(is_invalid(sum(&out, &slice(&out, 6, 8))));

    // The output could be in use by another encoder.
    assert!(is_invalid(sum(&input, &slice(&input, 0, 2))));
    let other = device.tensor(&[1f32; 2], &[2]).unwrap();
    assert!(is_invalid(sum(&input, &other)));

    // The input has the wrong type.
    let ints = device.tensor(&[1i32; 8], &[8]).unwrap();
    let result = sum(&ints, &slice(&out, 0, 2));
    assert!(matches!(result, Err(GpuError::Unsupported(_))));

    // The output can't be used after its content is available.
    encoder.finish().unwrap();
    let grid = Grid::Elements([8, 1, 1]);
    let params = ScaleParams { scale: 1. };
    assert!(is_invalid(encoder.dispatch(
        &KernelCall::new(&Scale, UnaryInputs { a: &input }, &params),
        &out,
        grid
    )));
}

/// Test operations which only change the layout of a tensor.
pub fn test_layout(device: &dyn Device) {
    let data: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let tensor = device.tensor(&data, &[2, 3, 4]).unwrap();
    assert_eq!(tensor.strides(), [12, 4, 1]);
    assert!(tensor.is_contiguous());

    let permuted = tensor.permute(&[2, 0, 1]).unwrap();
    assert_eq!(permuted.shape(), [4, 2, 3]);
    assert_eq!(permuted.strides(), [1, 12, 4]);
    assert!(!permuted.is_contiguous());

    let sliced = tensor.slice(1, 1, 2).unwrap().squeeze(1).unwrap();
    assert_eq!(sliced.shape(), [2, 4]);
    assert_eq!(sliced.strides(), [12, 1]);

    let row = sliced.slice(0, 1, 2).unwrap();
    assert!(row.is_contiguous());
    assert_eq!(read(&mut encoder(device), &row), [16., 17., 18., 19.]);

    let x = device.tensor(&[1f32; 6], &[1, 2, 3]).unwrap();
    for result in [
        x.permute(&[0, 1]),
        x.permute(&[0, 0, 1]),
        x.permute(&[0, 1, 3]),
        x.slice(1, 1, 3),
        x.slice(1, 2, 1),
        x.slice(3, 0, 0),
        x.step_by(1, 0),
        x.step_by(3, 1),
        x.split_dim(1, &[2, 2]),
        x.split_dim(3, &[1]),
        x.squeeze(1),
        x.squeeze(3),
        x.unsqueeze(4),
    ] {
        assert!(is_invalid(result));
    }
}

/// Test reading tensors.
pub fn test_read(device: &dyn Device) {
    let mut encoder = encoder(device);
    let ints = device.tensor(&[1i32, 0, 3, 4], &[2, 2]).unwrap();
    let row = ints.slice(0, 1, 2).unwrap();
    assert_eq!(row.dtype(), DataType::Int32);
    let mut data: Vec<i32> = Vec::new();
    encoder.read(&row, &mut data).unwrap();
    assert_eq!(data, [3, 4]);
    assert!(is_invalid(encoder.read(&row, &mut Vec::<f32>::new())));

    // Read the result of a command without using an encoder.
    let mut pool = BufferPool::new();
    let mut commands = device.commands().unwrap();
    let bytes = [1u8, 2, 3, 4];
    // Safety: The buffer is kept alive by `buffer`, and is only used by `commands`.
    let buffer = unsafe { commands.upload(&bytes, &mut pool) }.unwrap();
    let mut dest = [MaybeUninit::new(0u8); 4];
    let src = BufferSlice {
        buffer: buffer.as_ref(),
        byte_offset: 0,
        byte_len: bytes.len(),
    };
    commands.read(src, &mut dest).unwrap();
    // Safety: All of the elements are initialized.
    assert_eq!(dest.map(|x| unsafe { x.assume_init() }), bytes);
}

/// Test that new buffers contain zeros. Devices can use other values, so this is not one of the
/// tests that [`device_tests`] defines by default.
pub fn test_alloc_zeros(device: &dyn Device) {
    // Fill and free a buffer first, as the device may use the same memory again.
    let byte_len = 1 << 20;
    drop(device.alloc_with_data(&vec![0xff; byte_len]).unwrap());

    let buffer = device.alloc(byte_len).unwrap();
    let src = BufferSlice {
        buffer: &*buffer,
        byte_offset: 0,
        byte_len,
    };
    let mut dest = vec![MaybeUninit::new(1u8); byte_len];
    device.commands().unwrap().read(src, &mut dest).unwrap();
    // Safety: All of the elements are initialized.
    assert!(dest.iter().all(|x| unsafe { x.assume_init() } == 0));
}

/// Test that the outputs of kernels can't be used by other encoders before they are ready.
pub fn test_incomplete_kernels(device: &dyn Device) {
    let x = device.tensor(&[1f32, 2.], &[2]).unwrap();
    let mut first = encoder(device);
    let mut second = encoder(device);

    let y = scale(&mut first, &x, -1.).unwrap();
    assert!(is_invalid(second.read(&y, &mut Vec::<f32>::new())));
    assert!(is_invalid(scale(&mut second, &y, -1.)));

    first.finish().unwrap();
    let z = scale(&mut second, &y, -1.).unwrap();
    assert_eq!(read(&mut second, &z), [1., 2.]);

    // Kernels which may have been discarded never complete.
    let y = scale(&mut first, &x, -1.).unwrap();
    first.take_pool();
    first.finish().unwrap();
    assert!(is_invalid(first.read(&y, &mut Vec::<f32>::new())));
}

/// Test dropping the inputs of kernels before they have completed.
pub fn test_drop_inputs(device: &dyn Device) {
    let data = values(1 << 16);
    let shape = [data.len()];
    let expected: Vec<f32> = data.iter().map(|x| -x).collect();
    let mut other = encoder(device);
    let mut encoder = encoder(device);
    let mut results = Vec::new();
    for _ in 0..20 {
        let x = device.tensor(&data, &shape).unwrap();
        results.push(scale(&mut encoder, &x, -1.).unwrap());
        drop(x);

        // Use a buffer from a different encoder's pool, which must not be reused by
        // that encoder yet.
        let x = other.tensor(&data, &shape).unwrap();
        let x = scale(&mut other, &x, 1.).unwrap();
        other.finish().unwrap();
        results.push(scale(&mut encoder, &x, -1.).unwrap());
        drop(x);
        for _ in 0..3 {
            let zeros = other.tensor(&vec![0f32; data.len()], &shape).unwrap();
            scale(&mut other, &zeros, 1.).unwrap();
        }
    }
    drop(other);

    encoder.finish().unwrap();
    for result in results {
        assert!(read(&mut encoder, &result) == expected);
    }
}

/// Test using a device from several threads.
pub fn test_concurrent_encoders(device: &dyn Device) {
    let data = values(10_000);
    let x = device.tensor(&data, &[data.len()]).unwrap();
    std::thread::scope(|scope| {
        for i in 0..4 {
            let (x, data) = (&x, &data);
            scope.spawn(move || {
                let mut pool = BufferPool::new();
                for _ in 0..20 {
                    let mut encoder = Encoder::new(device, pool).unwrap();
                    let mut sum = x.clone();
                    // Reuse buffers which are needed by earlier kernels.
                    for j in 0..10 {
                        let y = vec![(i * j) as f32; data.len()];
                        let y = encoder.tensor(&y, x.shape()).unwrap();
                        let out = encoder.alloc(x.shape()).unwrap();
                        let grid = Grid::Elements([x.len(), 1, 1]);
                        let params = ScaleParams { scale: 1. };
                        encoder
                            .dispatch(
                                &KernelCall::new(
                                    &ScaleAdd,
                                    BinaryInputs { a: &sum, b: &y },
                                    &params,
                                ),
                                &out,
                                grid,
                            )
                            .unwrap();
                        sum = out;
                    }
                    let expected: Vec<f32> = data.iter().map(|x| x + (i * 45) as f32).collect();
                    assert!(read(&mut encoder, &sum) == expected);
                    drop(sum);
                    pool = encoder.take_pool();
                }
            });
        }
    });
}

/// Test measuring the time spent on labeled kernels.
pub fn test_timings(device: &dyn Device) {
    let mut encoder = encoder(device);
    // Use the output of each kernel in the next one, so that they don't run at the same time.
    let mut x = device.tensor(&values(1 << 14), &[1 << 14]).unwrap();
    // Record more kernels than fit in one command buffer.
    for _ in 0..100 {
        x = scale(&mut encoder, &x, 1.).unwrap();
    }
    for label in [Some(5), Some(3), None] {
        encoder.set_label(label);
        x = scale(&mut encoder, &x, 1.).unwrap();
    }

    // The time for kernels that `read` waits for is included later.
    read(&mut encoder, &x);
    let total = encoder.finish().unwrap();
    let timings = encoder.take_timings();
    let labels: Vec<u32> = timings.iter().map(|(label, _)| *label).collect();
    assert_eq!(labels, [5, 3]);
    assert!(timings.iter().all(|(_, time)| *time > 0.));
    assert!(timings.iter().map(|(_, time)| time).sum::<f64>() < total);
    assert!(encoder.take_timings().is_empty());
    assert_eq!(encoder.finish().unwrap(), 0.);
}
