//! Tests for arguments which are invalid or empty.

use rten_gpu::{BufferPool, DataType, Encoder, GpuError, Grid, KernelCall, Tensor};
use rten_gpu_kernel::NoInputs;

use super::{device, eval};
use crate::algorithms::conv::{Conv, conv};
use crate::algorithms::matmul::{MatMul, MatMulOptions, matmul};
use crate::kernels::elementwise::{Fill, FillParams};
use crate::kernels::params::{MatMulParams, WindowParams};
use crate::{BinaryOp, OpEncoder, PoolOp, ReduceOp, UnaryOp, Window};

/// Test that invalid arguments are reported as errors.
#[test]
fn test_invalid_arguments() {
    let device = device();
    let x = device.tensor(&[1f32; 6], &[1, 2, 3]).unwrap();
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    for result in [
        encoder.pad(&x, &[(1, 1)], 0.),
        encoder.concat(&[], 0),
        encoder.concat(std::slice::from_ref(&x), 3),
        encoder.reduce(ReduceOp::Sum, &x, 4),
        encoder.layer_norm(&x, 4, None, None, 1e-5, false),
    ] {
        assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
    }
}

/// Test shapes for which the number of elements overflows.
#[test]
fn test_invalid_shapes() {
    let device = device();
    // The products wrap to 0 and 4.
    let huge = [1 << (usize::BITS / 2); 2];
    let wraps_to_4 = [(1 << (usize::BITS - 2)) + 1, 4];

    let panics = |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err();
    let x = device.tensor(&[1f32; 4], &[4]).unwrap();
    let scalar = device.tensor(&[1f32], &[]).unwrap();
    assert!(panics(&|| drop(device.tensor::<f32>(&[], &huge))));
    assert!(x.split_dim(0, &wraps_to_4).is_err());
    assert!(scalar.broadcast(&huge).is_err());

    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    assert!(encoder.reshape(&x, &wraps_to_4).is_err());

    // Slices without elements have an offset inside the buffer.
    let x = device.tensor(&[1f32; 6], &[2, 3]).unwrap();
    let x = x
        .slice(0, 2, 2)
        .unwrap()
        .slice(1, 3, 3)
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let x = x.unsqueeze(0).unwrap();
    let result = eval(device, |enc| enc.reduce(ReduceOp::Sum, &x, 2)).unwrap();
    assert_eq!(result, [0.]);
}

/// Test that invalid arguments for convolutions and pooling are rejected.
#[test]
fn test_invalid_windows() {
    let device = device();
    let x = device.tensor(&[1f32; 4], &[1, 1, 2, 2]).unwrap();
    let window = |strides| Window {
        strides,
        dilations: [1, 1],
        pad_start: [0, 0],
        out_size: [1, 1],
    };
    let check = |result: Result<Vec<f32>, GpuError>| {
        assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
    };
    for strides in [[0, 1], [1, 0]] {
        let window = window(strides);
        check(eval(device, |enc| enc.conv(&x, &x, None, 1, &window)));
        check(eval(device, |enc| {
            enc.conv_transpose(&x, &x, None, &window)
        }));
        check(eval(device, |enc| {
            enc.pool(PoolOp::Max, &x, [2, 2], &window)
        }));
    }
    let no_channels = device.tensor::<f32>(&[], &[1, 0, 2, 2]).unwrap();
    let no_outputs = device.tensor::<f32>(&[], &[0, 1, 1, 1]).unwrap();
    check(eval(device, |enc| {
        enc.conv(&no_channels, &no_outputs, None, 0, &window([1, 1]))
    }));
}

/// Test that the types of tensors are checked.
#[test]
fn test_dtypes() {
    let device = device();
    let shape = [2, 2];
    let floats = device.tensor(&[1f32, 2., 3., 4.], &shape).unwrap();
    let ints = device.tensor(&[1i32, 0, 3, 4], &shape).unwrap();
    assert_eq!(floats.dtype(), DataType::Float32);
    assert_eq!(ints.dtype(), DataType::Int32);

    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    let image = |x: &Tensor| x.unsqueeze(0).unwrap().unsqueeze(0).unwrap();
    let window = Window {
        strides: [1, 1],
        dilations: [1, 1],
        pad_start: [0, 0],
        out_size: [1, 1],
    };
    for result in [
        encoder.unary(UnaryOp::Neg, &ints),
        encoder.binary(BinaryOp::Add, &floats, &ints),
        encoder.matmul(&floats, &ints, 1.),
        encoder.conv(&image(&floats), &image(&ints), None, 1, &window),
        encoder.select(&floats, &floats, &floats),
        encoder.select(&ints, &ints, &floats),
    ] {
        assert!(matches!(result, Err(GpuError::Unsupported(_))));
    }
}

/// Test operations whose inputs are empty.
#[test]
fn test_empty_inputs() {
    let device = device();
    // Fill the buffer that will be used for the output, to check that it is
    // overwritten.
    let eval = |op: &dyn Fn(&mut OpEncoder) -> Result<Tensor, GpuError>| {
        eval(device, |enc| {
            let x = enc.tensor(&[5f32], &[1])?;
            enc.pad(&x, &[(0, 1023)], 5.)?;
            op(enc)
        })
    };
    let empty = |shape: &[usize]| device.tensor::<f32>(&[], shape).unwrap();

    struct Case {
        a: Tensor,
        b: Tensor,
        out_len: usize,
    }
    let cases = [
        // The output is not empty, so it is filled with zeros.
        Case {
            a: empty(&[6, 0]),
            b: empty(&[0, 5]),
            out_len: 30,
        },
        Case {
            a: empty(&[2, 3, 0]),
            b: empty(&[0, 5]),
            out_len: 30,
        },
        Case {
            a: empty(&[2, 3, 0]),
            b: empty(&[2, 0, 5]),
            out_len: 30,
        },
        Case {
            a: empty(&[0, 6]).permute(&[1, 0]).unwrap(),
            b: empty(&[5, 0]).permute(&[1, 0]).unwrap(),
            out_len: 30,
        },
        // The output is empty.
        Case {
            a: empty(&[0, 2]),
            b: device.tensor(&[1f32; 4], &[2, 2]).unwrap(),
            out_len: 0,
        },
        Case {
            a: empty(&[0, 2, 2]),
            b: device.tensor(&[1f32; 4], &[2, 2]).unwrap(),
            out_len: 0,
        },
    ];
    for Case { a, b, out_len } in cases {
        let result = eval(&|enc| enc.matmul(&a, &b, 1.)).unwrap();
        assert_eq!(result, vec![0.; out_len], "{:?} {:?}", a.shape(), b.shape());
    }

    let x = empty(&[3, 0]);
    for op in [ReduceOp::Sum, ReduceOp::L2] {
        let result = eval(&|enc| enc.reduce(op, &x, 1)).unwrap();
        assert_eq!(result, [0.; 3]);
    }
    assert!(eval(&|enc| enc.unary(UnaryOp::Exp, &x)).unwrap().is_empty());
    assert!(
        eval(&|enc| enc.softmax(&x, None, false))
            .unwrap()
            .is_empty()
    );
    let layer_norm = eval(&|enc| enc.layer_norm(&x, 1, None, None, 1e-5, false));
    assert!(layer_norm.unwrap().is_empty());

    let window = Window {
        strides: [1, 1],
        dilations: [1, 1],
        pad_start: [0, 0],
        out_size: [2, 2],
    };
    // Without input channels, the output is filled with zeros.
    let (x, weights) = (empty(&[1, 0, 3, 3]), empty(&[2, 0, 2, 2]));
    let result = eval(&|enc| enc.conv(&x, &weights, None, 1, &window));
    assert_eq!(result.unwrap(), [0.; 8]);

    let x = empty(&[0, 1, 3, 3]);
    let weights = device.tensor(&[1f32; 4], &[1, 1, 2, 2]).unwrap();
    let result = eval(&|enc| enc.conv(&x, &weights, None, 1, &window));
    assert!(result.unwrap().is_empty());
}

/// Test that operations with several implementations do nothing if the output is empty.
#[test]
fn test_empty_outputs() {
    let device = device();
    let mut encoder = Encoder::new(device, BufferPool::new()).unwrap();
    let options = MatMulOptions::for_format(device.kernel_format());
    let input = encoder.tensor(&[1f32; 4], &[4]).unwrap();
    let out = encoder.alloc(&[4]).unwrap();
    let grid = Grid::Elements([4, 1, 1]);
    encoder
        .dispatch(
            &KernelCall::new(&Fill, NoInputs, &FillParams { value: 5. }),
            &out,
            grid,
        )
        .unwrap();

    for [rows, cols, batch] in [[0, 1, 1], [1, 0, 1], [1, 1, 0], [0, 0, 0]] {
        let op = MatMul {
            a: &input,
            b: &input,
            out: &out,
            bias: None,
            addend: None,
            activation: UnaryOp::Identity,
            params: MatMulParams {
                alpha: 1.,
                rows,
                cols,
                depth: 1,
                a_strides: [1, 1],
                b_strides: [cols, 1],
                batch_shape: [batch, 1, 1],
                ..Default::default()
            },
        };
        // Safety: The output is empty.
        matmul(&mut encoder, options, &op).unwrap();
    }

    for [batch, out_channels, out_h] in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
        let op = Conv {
            input: &input,
            weights: &input,
            out: &out,
            bias: None,
            addend: None,
            activation: UnaryOp::Identity,
            batch,
            groups: 1,
            params: WindowParams {
                in_channels: 1,
                out_channels,
                in_h: 2,
                in_w: 2,
                out_h,
                out_w: 1,
                kernel_h: 2,
                kernel_w: 2,
                stride_y: 1,
                stride_x: 1,
                dilation_y: 1,
                dilation_x: 1,
                pad_top: 0,
                pad_left: 0,
            },
        };
        // Safety: The output is empty.
        conv(&mut encoder, options, &op).unwrap();
    }

    let mut data: Vec<f32> = Vec::new();
    encoder.read(&out, &mut data).unwrap();
    assert_eq!(data, [5.; 4]);
}
