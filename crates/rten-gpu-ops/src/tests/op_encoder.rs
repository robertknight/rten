//! Tests for reading results, waiting for operations and measuring them.

use rten_gpu::{BufferPool, GpuError};

use super::{device, values};
use crate::{BinaryOp, OpEncoder, UnaryOp};

/// Test reading data without calling `finish` first.
#[test]
fn test_read_waits() {
    let device = device();
    let n = 512;
    let data = values(n * n, 1);
    let x = device.tensor(&data, &[n, n]).unwrap();
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    let mut result: Vec<f32> = Vec::new();

    let mut y = x.clone();
    for _ in 0..21 {
        y = encoder.unary(UnaryOp::Neg, &y).unwrap();
    }
    encoder.read(&y, &mut result).unwrap();
    assert!(result.iter().zip(&data).all(|(y, x)| *y == -x));

    // The time spent on operations that `read` waited for is not lost.
    assert!(encoder.finish().unwrap() > 0.);
    assert_eq!(encoder.finish().unwrap(), 0.);

    // This also applies if the operations don't write to the tensor.
    encoder.unary(UnaryOp::Neg, &x).unwrap();
    encoder.read(&x, &mut Vec::<f32>::new()).unwrap();
    assert!(encoder.finish().unwrap() > 0.);
}

/// Test that the results of operations can't be accessed before they are ready.
#[test]
fn test_incomplete_operations() {
    let device = device();
    let x = device.tensor(&[1f32, 2.], &[2]).unwrap();
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    let mut other = OpEncoder::new(device, BufferPool::new()).unwrap();
    let mut data: Vec<f32> = Vec::new();

    let y = encoder.unary(UnaryOp::Neg, &x).unwrap();
    let is_invalid = |err| matches!(err, GpuError::InvalidArgument(_));
    assert!(is_invalid(other.read(&y, &mut data).unwrap_err()));
    assert!(is_invalid(other.unary(UnaryOp::Neg, &y).unwrap_err()));

    encoder.finish().unwrap();
    encoder.read(&y, &mut data).unwrap();
    assert_eq!(data, [-1., -2.]);
    let z = other.unary(UnaryOp::Neg, &y).unwrap();
    other.finish().unwrap();
    data.clear();
    other.read(&z, &mut data).unwrap();
    assert_eq!(data, [1., 2.]);

    // Operations which may have been discarded never complete.
    let y = encoder.unary(UnaryOp::Neg, &x).unwrap();
    encoder.take_pool();
    encoder.finish().unwrap();
    assert!(is_invalid(encoder.read(&y, &mut data).unwrap_err()));
}

/// Test measuring the time spent on labeled operations.
#[test]
fn test_timings() {
    let device = device();
    let x = device
        .tensor(&vec![1.; 1 << 14], &[1 << 7, 1 << 7])
        .unwrap();
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();

    // Record more operations than fit in one command buffer.
    for _ in 0..100 {
        encoder.unary(UnaryOp::Exp, &x).unwrap();
    }
    // Use the result of each operation in the next one, so that they don't run at the same
    // time as a labeled one.
    encoder.set_label(Some(5));
    let y = encoder.matmul(&x, &x, 1.).unwrap();
    encoder.set_label(Some(3));
    let y = encoder.unary(UnaryOp::Exp, &y).unwrap();
    // A combined operation has the label of the first part.
    encoder.set_label(Some(4));
    let sum = encoder.binary(BinaryOp::Add, &y, &y).unwrap();
    encoder.set_label(Some(6));
    let y = encoder.unary_overwrite(UnaryOp::Exp, &sum).unwrap();
    encoder.set_label(None);
    encoder.unary(UnaryOp::Exp, &y).unwrap();

    let total = encoder.finish().unwrap();
    let timings = encoder.take_timings();
    let labels: Vec<u32> = timings.iter().map(|(label, _)| *label).collect();
    assert_eq!(labels, [5, 3, 4]);
    assert!(timings.iter().all(|(_, time)| *time > 0.));
    assert!(timings.iter().map(|(_, time)| time).sum::<f64>() < total);
    assert!(encoder.take_timings().is_empty());
}
