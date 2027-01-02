//! Tests of kernels that are written using rten-gpu-kernel-ng.
//!
//! [`device_tests`](crate::device_tests) doesn't define these by default, because rten-vulkan
//! doesn't support these kernels yet.

use rten_gpu_kernel_ng::{
    Builder, Fields, KernelTemplate, Slots, SubgroupNames, group_sum, inputs, params,
};

use super::{encoder, is_invalid, read, values};
use crate::{Device, Encoder, GpuError, Grid, KernelCall, Tensor};

inputs! {
    struct UnaryInputs<T> {
        a: T,
    }

    struct NormalizeInputs<T> {
        a: T,
        scale: Option<T>,
    }
}

params! {
    struct TransposeParams {
        /// Shape of each matrix in the input.
        shape: [u32; 2],
    }

    struct NormalizeParams {
        cols: u32,
    }
}

/// Squares each element. This has no parameters.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Square;

impl KernelTemplate for Square {
    const NAME: &'static str = "square";
    type Inputs = UnaryInputs;
    type Params = ();

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<UnaryInputs>, _: ()) {
        let a = k.input(inputs.a);
        let output = k.output();
        let [i] = k.thread_position(["i"]);
        let x = k.let_("x", a.load(i));
        output.store(i, x * x);
    }
}

/// Transposes each matrix in a batch.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Transpose {
    /// Use a thread for each element.
    Threads,

    /// Use a group of 4x8 threads for each tile of the input.
    Tiles,
}

const TILE_ROWS: u32 = 4;
const TILE_COLS: u32 = 8;

impl KernelTemplate for Transpose {
    const NAME: &'static str = "transpose";
    type Inputs = UnaryInputs;
    type Params = TransposeParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<UnaryInputs>,
        p: Fields<'k, TransposeParams>,
    ) {
        let a = k.input(inputs.a);
        let output = k.output();
        let [rows, cols] = p.shape;
        let (col, row, matrix) = match self {
            Transpose::Threads => {
                let [col, row, matrix] = k.thread_position(["col", "row", "matrix"]);
                (col, row, matrix)
            }
            Transpose::Tiles => {
                let [tile_col, tile_row, matrix] =
                    k.group_position(["tile_col", "tile_row", "matrix"]);
                let [x, y] = k.local_position(["x", "y"]);
                k.require_group_size([TILE_COLS, TILE_ROWS]);
                (tile_col * TILE_COLS + x, tile_row * TILE_ROWS + y, matrix)
            }
        };
        let x = k.let_("value", a.load((matrix * rows + row) * cols + col));
        output.store((matrix * cols + col) * rows + row, x);
    }
}

/// Divides each row by its sum, and optionally multiplies each column by a value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Normalize {
    has_scale: bool,
}

impl KernelTemplate for Normalize {
    const NAME: &'static str = "normalize";
    type Inputs = NormalizeInputs;
    type Params = NormalizeParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<NormalizeInputs>,
        p: Fields<'k, NormalizeParams>,
    ) {
        let a = k.input(inputs.a);
        let scale = self.has_scale.then(|| k.input(inputs.scale));
        let output = k.output();
        let [row] = k.group_position(["row"]);
        let [local] = k.local_position(["local"]);
        let subgroup = k.subgroup(SubgroupNames {
            index: "subgroup",
            lane: "lane",
            count: "n_subgroups",
        });

        let thread_sum = k.var("thread_sum", 0.0);
        k.for_step("col", local, p.cols, k.group_size(), |col| {
            thread_sum.add_assign(k.let_("x", a.load(row * p.cols + col)));
        });
        let total = group_sum(k, "total", thread_sum, subgroup);
        k.for_step("col", local, p.cols, k.group_size(), |col| {
            let mut x = k.let_("x", a.load(row * p.cols + col)) / total;
            if let Some(scale) = scale {
                x = x * k.let_("factor", scale.load(col));
            }
            output.store(row * p.cols + col, x);
        });
    }
}

fn transpose(
    encoder: &mut Encoder,
    op: &Transpose,
    x: &Tensor,
    out: &Tensor,
) -> Result<(), GpuError> {
    let &[matrices, rows, cols] = x.shape() else {
        panic!("expected three dimensions");
    };
    let params = TransposeParams {
        shape: [rows as u32, cols as u32],
    };
    let call = KernelCall::from_ng(op, UnaryInputs { a: x }, &params);
    let grid = match op {
        Transpose::Threads => Grid::Elements([cols, rows, matrices]),
        Transpose::Tiles => Grid::Tiles([
            cols.div_ceil(TILE_COLS as usize),
            rows.div_ceil(TILE_ROWS as usize),
            matrices,
        ]),
    };
    encoder.dispatch(&call, out, grid)
}

/// Run [`Normalize`], using a scale for all variants so that it can be invalid.
fn normalize(
    encoder: &mut Encoder,
    op: &Normalize,
    a: &Tensor,
    scale: Option<&Tensor>,
    out: &Tensor,
) -> Result<(), GpuError> {
    let &[count, row_len] = a.shape() else {
        panic!("expected a matrix");
    };
    let params = NormalizeParams {
        cols: row_len as u32,
    };
    let call = KernelCall::from_ng(op, NormalizeInputs { a, scale }, &params);
    encoder.dispatch(&call, out, Grid::Rows { count, row_len })
}

/// Test kernels which use threads, rows and tiles.
pub fn test_ng_kernels(device: &dyn Device) {
    let mut encoder = encoder(device);

    // Use tensors that don't start at the beginning of a buffer.
    let data = values(100);
    let x = device.tensor(&data, &[100]).unwrap();
    let x = x.slice(0, 30, 100).unwrap();
    let out = encoder.alloc(&[100]).unwrap().slice(0, 20, 90).unwrap();
    let call = KernelCall::from_ng(&Square, UnaryInputs { a: &x }, &());
    (encoder.dispatch(&call, &out, Grid::Elements([70, 1, 1]))).unwrap();
    let expected: Vec<f32> = data[30..].iter().map(|x| x * x).collect();
    assert_eq!(read(&mut encoder, &out), expected);

    let [matrices, rows, cols] = [3, 12, 40];
    let data = values(matrices * rows * cols);
    let x = device.tensor(&data, &[matrices, rows, cols]).unwrap();
    let mut expected = Vec::new();
    for matrix in data.chunks(rows * cols) {
        for col in 0..cols {
            expected.extend((0..rows).map(|row| matrix[row * cols + col]));
        }
    }
    for op in [Transpose::Threads, Transpose::Tiles] {
        let out = encoder.alloc(&[matrices, cols, rows]).unwrap();
        transpose(&mut encoder, &op, &x, &out).unwrap();
        assert!(read(&mut encoder, &out) == expected, "{op:?}");
    }

    // Use lengths which devices choose different group sizes for.
    for cols in [1, 31, 300, 1100, 2500] {
        let rows = 3;
        let data: Vec<f32> = (0..rows * cols).map(|i| (i % 7 + 1) as f32).collect();
        let scale = values(cols);
        let x = device.tensor(&data, &[rows, cols]).unwrap();
        let scale_tensor = device.tensor(&scale, &[cols]).unwrap();
        for has_scale in [false, true] {
            let out = encoder.alloc(&[rows, cols]).unwrap();
            let scale_tensor = has_scale.then_some(&scale_tensor);
            let op = Normalize { has_scale };
            normalize(&mut encoder, &op, &x, scale_tensor, &out).unwrap();
            let result = read(&mut encoder, &out);
            for (row, result) in data.chunks(cols).zip(result.chunks(cols)) {
                let total: f32 = row.iter().sum();
                for (col, (x, result)) in row.iter().zip(result).enumerate() {
                    let factor = if has_scale { scale[col] } else { 1. };
                    let expected = x / total * factor;
                    let error = (result - expected).abs();
                    assert!(error <= expected.abs() * 1e-5, "{result} != {expected}");
                }
            }
        }
    }
}

/// Test that invalid launches are rejected, and that empty grids are supported.
pub fn test_ng_invalid_launches(device: &dyn Device) {
    let mut encoder = encoder(device);
    let x = device.tensor(&[1f32; 8], &[2, 4]).unwrap();
    let scale = device.tensor(&[1f32; 4], &[4]).unwrap();
    let out = encoder.alloc(&[8]).unwrap();
    let short_scale = scale.slice(0, 0, 3).unwrap();
    let [with_scale, without_scale] = [true, false].map(|has_scale| Normalize { has_scale });
    normalize(&mut encoder, &without_scale, &x, None, &out).unwrap();
    let expected = [0.25; 8];
    assert_eq!(read(&mut encoder, &out), expected);

    let out = encoder.alloc(&[8]).unwrap();
    normalize(&mut encoder, &with_scale, &x, Some(&scale), &out).unwrap();

    let mut error = |op, scale, out: &Tensor| {
        let result = normalize(&mut encoder, op, &x, scale, out);
        result.unwrap_err().to_string()
    };
    for (details, op, scale) in [
        ("missing input \"scale\"", &with_scale, None),
        (
            "input \"scale\" is not used by the kernel",
            &without_scale,
            Some(&scale),
        ),
    ] {
        let message = error(op, scale, &out);
        assert!(message.contains(details), "{message}");
    }

    // The tensors are too small, although their buffers aren't.
    error(&with_scale, Some(&short_scale), &out);
    error(&without_scale, None, &out.slice(0, 0, 7).unwrap());

    // The kernel has fewer dimensions than the grid, or the wrong kind of grid.
    let square = KernelCall::from_ng(&Square, UnaryInputs { a: &out }, &());
    let result = encoder.alloc(&[8]).unwrap();
    for grid in [
        Grid::Elements([4, 2, 1]),
        Grid::Elements([9, 1, 1]),
        Grid::Elements([1 << 32, 1, 1]),
        Grid::Tiles([1; 3]),
        Grid::Rows {
            count: 1,
            row_len: 8,
        },
    ] {
        assert!(
            encoder.dispatch(&square, &result, grid).is_err(),
            "{grid:?}"
        );
    }

    // The output overlaps the input, or the input has the wrong type.
    let grid = Grid::Elements([8, 1, 1]);
    assert!(is_invalid(encoder.dispatch(&square, &out, grid)));
    let ints = device.tensor(&[1i32; 8], &[8]).unwrap();
    let call = KernelCall::from_ng(&Square, UnaryInputs { a: &ints }, &());
    let error = encoder.dispatch(&call, &result, grid).unwrap_err();
    assert!(matches!(error, GpuError::Unsupported(_)));

    // Empty grids do nothing.
    encoder.dispatch(&square, &result, grid).unwrap();
    for size in [[0, 1, 1], [8, 0, 1]] {
        let call = KernelCall::from_ng(&Square, UnaryInputs { a: &result }, &());
        (encoder.dispatch(&call, &out, Grid::Elements(size))).unwrap();
    }
    let no_rows = encoder.tensor::<f32>(&[], &[0, 4]).unwrap();
    normalize(&mut encoder, &without_scale, &no_rows, None, &out).unwrap();
    assert_eq!(read(&mut encoder, &out), expected);
}
