//! Examples of kernels.
//!
//! This prints the source for the kernel with a given name, in Metal by default or in CUDA. It can
//! also write a SPIR-V module, which is binary:
//!
//! ```sh
//! cargo run -p rten-gpu-kernel-ng --example kernels square
//! cargo run -p rten-gpu-kernel-ng --example kernels square cuda
//! cargo run -p rten-gpu-kernel-ng --example kernels square spirv > square.spv
//! ```

use std::io::{self, Write};
use std::process::ExitCode;

use rten_gpu_kernel_ng::{
    Builder, Expr, Fields, Kernel, KernelTemplate, Slots, SubgroupNames, group_max, group_sum,
    inputs, params,
};

inputs! {
    /// Inputs of kernels which only have one.
    struct UnaryInputs<T> {
        input: T,
    }

    struct BinaryInputs<T> {
        a: T,
        b: T,
    }

    struct SoftmaxInputs<T> {
        input: T,
        bias: Option<T>,
    }
}

/// Number of dimensions that the rows of [`SoftmaxInputs::input`] can have.
const OUTER_DIMS: usize = 3;

params! {
    struct CopyParams {
        in_stride: u32,
        out_stride: u32,
    }

    struct TransposeParams {
        rows: u32,
        cols: u32,
    }

    /// Parameters of kernels which process the rows of a matrix.
    struct RowParams {
        cols: u32,
    }

    struct SoftmaxParams {
        cols: u32,
        bias_stride: u32,

        /// Shape of the rows, and the strides of the bias for these dimensions. The innermost
        /// dimension is first.
        outer_shape: [u32; OUTER_DIMS],
        bias_outer_strides: [u32; OUTER_DIMS],
    }

    struct MatMulParams {
        rows: u32,
        cols: u32,

        /// Number of columns in the first matrix.
        depth: u32,
    }
}

/// Square each element of a buffer.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Square;

impl KernelTemplate for Square {
    const NAME: &'static str = "square";
    type Inputs = UnaryInputs;
    type Params = ();

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<UnaryInputs>, _: ()) {
        let input = k.input(inputs.input);
        let output = k.output();
        let [i] = k.thread_position(["i"]);

        let x = k.let_("x", input.load(i));
        output.store(i, x * x);
    }
}

/// Multiply the elements of two buffers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Multiply;

impl KernelTemplate for Multiply {
    const NAME: &'static str = "multiply";
    type Inputs = BinaryInputs;
    type Params = ();

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<BinaryInputs>, _: ()) {
        let a = k.input(inputs.a);
        let b = k.input(inputs.b);
        let output = k.output();
        let [i] = k.thread_position(["i"]);

        let x = k.let_("x", a.load(i));
        let y = k.let_("y", b.load(i));
        output.store(i, x * y);
    }
}

/// Copy a matrix. There can be gaps between rows.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CopyMatrix;

impl KernelTemplate for CopyMatrix {
    const NAME: &'static str = "copy_matrix";
    type Inputs = UnaryInputs;
    type Params = CopyParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<UnaryInputs>, p: Fields<'k, CopyParams>) {
        let input = k.input(inputs.input);
        let output = k.output();
        let [col, row] = k.thread_position(["col", "row"]);

        let x = k.let_("x", input.load(row * p.in_stride + col));
        output.store(row * p.out_stride + col, x);
    }
}

/// Transpose each matrix in a batch.
///
/// The grid has the shape of the input, and all elements are contiguous.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Transpose;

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
        let input = k.input(inputs.input);
        let output = k.output();
        let [col, row, matrix] = k.thread_position(["col", "row", "matrix"]);

        let x = k.let_("x", input.load((matrix * p.rows + row) * p.cols + col));
        output.store((matrix * p.cols + col) * p.rows + row, x);
    }
}

/// Sum each row of a matrix.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SumRows;

impl KernelTemplate for SumRows {
    const NAME: &'static str = "sum_rows";
    type Inputs = UnaryInputs;
    type Params = RowParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<UnaryInputs>, p: Fields<'k, RowParams>) {
        let input = k.input(inputs.input);
        let output = k.output();
        let [row] = k.thread_position(["row"]);

        let sum = k.var("sum", 0.0);
        k.for_("col", p.cols, |col| {
            let x = k.let_("x", input.load(row * p.cols + col));
            sum.add_assign(x);
        });
        output.store(row, sum);
    }
}

/// Square each element of a matrix, using a group of threads for each row.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SquareRows;

impl KernelTemplate for SquareRows {
    const NAME: &'static str = "square_rows";
    type Inputs = UnaryInputs;
    type Params = RowParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<UnaryInputs>, p: Fields<'k, RowParams>) {
        let input = k.input(inputs.input);
        let output = k.output();
        let [row] = k.group_position(["row"]);
        let [local] = k.local_position(["local"]);

        k.for_step("col", local, p.cols, k.group_size(), |col| {
            let x = k.let_("x", input.load(row * p.cols + col));
            output.store(row * p.cols + col, x * x);
        });
    }
}

/// Divide each row of a matrix by its sum, using a group of threads for each row.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Normalize;

impl KernelTemplate for Normalize {
    const NAME: &'static str = "normalize";
    type Inputs = UnaryInputs;
    type Params = RowParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<UnaryInputs>, p: Fields<'k, RowParams>) {
        let input = k.input(inputs.input);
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
            let x = k.let_("x", input.load(row * p.cols + col));
            thread_sum.add_assign(x);
        });
        let total = group_sum(k, "total", thread_sum, subgroup);

        k.for_step("col", local, p.cols, k.group_size(), |col| {
            let x = k.let_("x", input.load(row * p.cols + col));
            output.store(row * p.cols + col, x / total);
        });
    }
}

/// Compute the softmax of each row of a matrix, using a group of threads for each row.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct Softmax {
    /// Add a bias to the input first.
    ///
    /// The rows of the input have several dimensions, which the bias can be broadcast to. It has a
    /// stride for each of them, which is zero if it has the same elements for all positions.
    has_bias: bool,

    /// Return zeros for rows where all elements are negative infinity, instead of NaNs.
    flush_nans: bool,

    /// Return the logarithm of the result.
    log: bool,
}

impl KernelTemplate for Softmax {
    const NAME: &'static str = "softmax";
    type Inputs = SoftmaxInputs;
    type Params = SoftmaxParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<SoftmaxInputs>,
        p: Fields<'k, SoftmaxParams>,
    ) {
        let input = k.input(inputs.input);
        let bias = self.has_bias.then(|| k.input(inputs.bias));
        let output = k.output();
        let [row] = k.group_position(["row"]);
        let [local] = k.local_position(["local"]);
        let subgroup = k.subgroup(SubgroupNames {
            index: "subgroup",
            lane: "lane",
            count: "n_subgroups",
        });

        let bias = bias.map(|bias| {
            let offset = broadcast_offset(row, p.outer_shape, p.bias_outer_strides);
            (bias, k.let_("bias_offset", offset))
        });
        // Load an element in the group's row.
        let load = |col| {
            let x = k.let_("x", input.load(row * p.cols + col));
            match bias {
                Some((bias, offset)) => {
                    x + k.let_("bias_value", bias.load(offset + col * p.bias_stride))
                }
                None => x,
            }
        };

        // Find the highest value, which is subtracted to avoid overflow. This is finite even if all
        // elements are negative infinity.
        let thread_max = k.var("thread_max", f32::MIN);
        k.for_step("col", local, p.cols, k.group_size(), |col| {
            thread_max.max_assign(load(col));
        });
        let highest = group_max(k, "highest", thread_max, subgroup);

        let thread_sum = k.var("thread_sum", 0.0);
        k.for_step("col", local, p.cols, k.group_size(), |col| {
            thread_sum.add_assign((load(col) - highest).exp());
        });
        let total = group_sum(k, "total", thread_sum, subgroup);
        let log_total = self.log.then(|| k.let_("log_total", total.ln()));

        k.for_step("col", local, p.cols, k.group_size(), |col| {
            let x = load(col) - highest;
            let result = if let Some(log_total) = log_total {
                x - log_total
            } else if self.flush_nans {
                total.greater_than(0.0).select(x.exp() / total, 0.0)
            } else {
                x.exp() / total
            };
            output.store(row * p.cols + col, result);
        });
    }
}

/// Return the offset of a row in a buffer which is broadcast to several dimensions, given the shape
/// and the buffer's strides. The innermost dimension is first.
fn broadcast_offset<'k, const N: usize>(
    row: Expr<'k, u32>,
    shape: [Expr<'k, u32>; N],
    strides: [Expr<'k, u32>; N],
) -> Expr<'k, u32> {
    let mut rest = row;
    let offsets = std::array::from_fn::<_, N, _>(|dim| {
        let position = rest % shape[dim];
        rest = rest / shape[dim];
        position * strides[dim]
    });
    let offset = offsets.into_iter().reduce(|sum, offset| sum + offset);
    offset.expect("there are no dimensions")
}

/// Multiply two matrices, using one thread for each element of the output.
///
/// This is much slower than kernels which divide the matrices into tiles.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct MatMul;

impl KernelTemplate for MatMul {
    const NAME: &'static str = "matmul";
    type Inputs = BinaryInputs;
    type Params = MatMulParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<BinaryInputs>, p: Fields<'k, MatMulParams>) {
        let a = k.input(inputs.a);
        let b = k.input(inputs.b);
        let output = k.output();
        let [col, row] = k.thread_position(["col", "row"]);

        let sum = k.var("sum", 0.0);
        k.for_("i", p.depth, |i| {
            let x = k.let_("x", a.load(row * p.depth + i));
            let y = k.let_("y", b.load(i * p.cols + col));
            sum.add_assign(x * y);
        });
        output.store(row * p.cols + col, sum);
    }
}

/// Multiply two matrices, using a group of threads for each tile of the output.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct TiledMatMul;

impl KernelTemplate for TiledMatMul {
    const NAME: &'static str = "tiled_matmul";
    type Inputs = BinaryInputs;
    type Params = MatMulParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<BinaryInputs>, p: Fields<'k, MatMulParams>) {
        // Number of rows and columns in each tile of the output.
        const TILE: u32 = 64;

        // Number of columns of `a` and rows of `b` to process at a time.
        const TILE_DEPTH: u32 = 32;

        // Number of threads in each dimension of a group.
        const GROUP: u32 = 16;

        // Number of rows, columns and part of the depth for each thread.
        const THREAD_TILE: u32 = TILE / GROUP;
        const THREAD_DEPTH: u32 = TILE_DEPTH / GROUP;

        let a = k.input(inputs.a);
        let b = k.input(inputs.b);
        let output = k.output();
        let [tile_col, tile_row] = k.group_position(["tile_col", "tile_row"]);
        let [thread_col, thread_row] = k.local_position(["thread_col", "thread_row"]);

        k.require_group_size([GROUP, GROUP]);
        let a_tile = k.shared_array("a_tile", TILE * TILE_DEPTH);
        let b_tile = k.shared_array("b_tile", TILE_DEPTH * TILE);
        let sums = k.array("sums", THREAD_TILE * THREAD_TILE);

        k.for_step("start", 0, p.depth, TILE_DEPTH, |start| {
            // Copy part of each input to shared memory. Elements outside of the matrices are zero.
            k.for_("i", THREAD_TILE, |i| {
                k.for_("j", THREAD_DEPTH, |j| {
                    let y = k.let_("y", thread_row * THREAD_TILE + i);
                    let x = k.let_("x", thread_col * THREAD_DEPTH + j);
                    let row = k.let_("row", tile_row * TILE + y);
                    let col = k.let_("col", start + x);
                    let value = k.var("value", 0.0);
                    k.if_(row.less_than(p.rows), || {
                        k.if_(col.less_than(p.depth), || {
                            value.set(k.let_("loaded", a.load(row * p.depth + col)));
                        });
                    });
                    a_tile.store(y * TILE_DEPTH + x, value);
                });
            });
            k.for_("i", THREAD_DEPTH, |i| {
                k.for_("j", THREAD_TILE, |j| {
                    let y = k.let_("y", thread_row * THREAD_DEPTH + i);
                    let x = k.let_("x", thread_col * THREAD_TILE + j);
                    let row = k.let_("row", start + y);
                    let col = k.let_("col", tile_col * TILE + x);
                    let value = k.var("value", 0.0);
                    k.if_(row.less_than(p.depth), || {
                        k.if_(col.less_than(p.cols), || {
                            value.set(k.let_("loaded", b.load(row * p.cols + col)));
                        });
                    });
                    b_tile.store(y * TILE + x, value);
                });
            });
            k.barrier();

            k.for_("d", TILE_DEPTH, |d| {
                k.for_("i", THREAD_TILE, |i| {
                    let row = k.let_("row", thread_row * THREAD_TILE + i);
                    let x = k.let_("x", a_tile.load(row * TILE_DEPTH + d));
                    k.for_("j", THREAD_TILE, |j| {
                        let col = k.let_("col", thread_col * THREAD_TILE + j);
                        let y = k.let_("y", b_tile.load(d * TILE + col));
                        sums.add_assign(i * THREAD_TILE + j, x * y);
                    });
                });
            });
            // Finish reading the tiles before the next iteration replaces them.
            k.barrier();
        });

        k.for_("i", THREAD_TILE, |i| {
            k.for_("j", THREAD_TILE, |j| {
                let row = k.let_("row", tile_row * TILE + (thread_row * THREAD_TILE + i));
                let col = k.let_("col", tile_col * TILE + (thread_col * THREAD_TILE + j));
                k.if_(row.less_than(p.rows), || {
                    k.if_(col.less_than(p.cols), || {
                        let sum = k.let_("sum", sums.load(i * THREAD_TILE + j));
                        output.store(row * p.cols + col, sum);
                    });
                });
            });
        });
    }
}

/// The name of an example and a function that records it.
type Example = (&'static str, fn() -> Kernel);

const KERNELS: [Example; 13] = [
    ("square", || Kernel::from_template(&Square)),
    ("multiply", || Kernel::from_template(&Multiply)),
    ("copy_matrix", || Kernel::from_template(&CopyMatrix)),
    ("transpose", || Kernel::from_template(&Transpose)),
    ("sum_rows", || Kernel::from_template(&SumRows)),
    ("square_rows", || Kernel::from_template(&SquareRows)),
    ("normalize", || Kernel::from_template(&Normalize)),
    ("softmax", || Kernel::from_template(&Softmax::default())),
    ("softmax_bias", || {
        Kernel::from_template(&Softmax {
            has_bias: true,
            ..Softmax::default()
        })
    }),
    ("softmax_flush_nans", || {
        Kernel::from_template(&Softmax {
            flush_nans: true,
            ..Softmax::default()
        })
    }),
    ("log_softmax", || {
        Kernel::from_template(&Softmax {
            log: true,
            ..Softmax::default()
        })
    }),
    ("matmul", || Kernel::from_template(&MatMul)),
    ("tiled_matmul", || Kernel::from_template(&TiledMatMul)),
];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (name, language) = match args.as_slice() {
        [name] => (*name, "metal"),
        [name, language @ ("metal" | "cuda" | "spirv")] => (*name, *language),
        _ => ("", ""),
    };
    let Some((_, record)) = KERNELS.iter().find(|(other, _)| *other == name) else {
        eprintln!("Usage: kernels <name> [metal|cuda|spirv]\n\nKernels:");
        for (name, _) in KERNELS {
            eprintln!("  {name}");
        }
        return ExitCode::FAILURE;
    };
    let kernel = record();
    let code = match language {
        "cuda" => kernel.to_cuda().into_bytes(),
        "spirv" => (kernel.to_spirv().iter())
            .flat_map(|word| word.to_le_bytes())
            .collect(),
        _ => kernel.to_metal().into_bytes(),
    };
    match io::stdout().write_all(&code) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Failed to write output: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use rten_gpu_kernel_ng::args::{InputValues, Inputs, Params};
    use rten_gpu_kernel_ng::{Grid, Kernel, KernelTemplate};

    use super::{
        BinaryInputs, CopyMatrix, CopyParams, MatMul, MatMulParams, Multiply, Normalize, RowParams,
        Softmax, SoftmaxInputs, SoftmaxParams, Square, SquareRows, SumRows, TiledMatMul, Transpose,
        TransposeParams, UnaryInputs,
    };

    /// Return different values, where the sum of a few is small.
    fn values(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 7 + seed * 5) % 31) as f32 / 8.0 - 1.5)
            .collect()
    }

    type InputSlices<'a, K> = <<K as KernelTemplate>::Inputs as Inputs>::Values<&'a [f32]>;

    /// Run a kernel and return its output.
    fn run<K: KernelTemplate>(
        template: &K,
        grid: Grid,
        params: K::Params,
        inputs: InputSlices<K>,
        out_len: usize,
    ) -> Vec<f32> {
        let kernel = Kernel::from_template(template);
        let inputs = kernel.bind_inputs(inputs.values()).unwrap();
        let mut buffers: Vec<Vec<f32>> = inputs.iter().map(|input| input.to_vec()).collect();
        // Use NaNs, so that tests fail if an element is not stored.
        buffers.push(vec![f32::NAN; out_len]);
        let result = kernel.run(grid, &params.values(), &mut buffers);
        assert_eq!(result, Ok(()), "{template:?}");
        buffers.pop().unwrap()
    }

    /// Check that values are almost equal. NaNs are equal to each other.
    #[track_caller]
    fn assert_close(actual: &[f32], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (x, y)) in actual.iter().zip(expected).enumerate() {
            let x = f64::from(*x);
            let is_close = (x - y).abs() <= 1e-5 * y.abs().max(1e-3);
            assert!(
                is_close || x == *y || (x.is_nan() && y.is_nan()),
                "index {i}: {x} vs {y}"
            );
        }
    }

    #[test]
    fn test_elementwise() {
        let [a, b] = [1, 2].map(|seed| values(70, seed));
        let grid = Grid::Threads(&[70]);
        let squares: Vec<f32> = a.iter().map(|x| x * x).collect();
        assert_eq!(
            run(&Square, grid, (), UnaryInputs { input: &a }, 70),
            squares
        );
        let products: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
        assert_eq!(
            run(&Multiply, grid, (), BinaryInputs { a: &a, b: &b }, 70),
            products
        );
    }

    #[test]
    fn test_layout() {
        let (rows, cols, stride) = (5, 7, 9);
        let input = values(rows * stride, 1);
        let params = CopyParams {
            in_stride: stride as u32,
            out_stride: cols as u32,
        };
        let grid = Grid::Threads(&[cols as u32, rows as u32]);
        let expected: Vec<f32> = (input.chunks(stride))
            .flat_map(|row| &row[..cols])
            .copied()
            .collect();
        let result = run(
            &CopyMatrix,
            grid,
            params,
            UnaryInputs { input: &input },
            rows * cols,
        );
        assert_eq!(result, expected);

        let matrices = 3;
        let len = matrices * rows * cols;
        let input = values(len, 1);
        let grid = Grid::Threads(&[cols as u32, rows as u32, matrices as u32]);
        let params = TransposeParams {
            rows: rows as u32,
            cols: cols as u32,
        };
        let result = run(&Transpose, grid, params, UnaryInputs { input: &input }, len);
        for (i, x) in result.into_iter().enumerate() {
            let (matrix, col, row) = (i / (rows * cols), i / rows % cols, i % rows);
            assert_eq!(x, input[(matrix * rows + row) * cols + col]);
        }
    }

    #[test]
    fn test_rows() {
        let (rows, cols) = (7, 100);
        let input: Vec<f32> = values(rows * cols, 1).iter().map(|x| x + 2.0).collect();
        let map_rows = |f: &dyn Fn(&[f64]) -> Vec<f64>| -> Vec<f64> {
            let input: Vec<f64> = input.iter().map(|x| f64::from(*x)).collect();
            input.chunks(cols).flat_map(f).collect()
        };
        let sum = |row: &[f64]| row.iter().sum::<f64>();

        let params = RowParams { cols: cols as u32 };
        let inputs = UnaryInputs {
            input: input.as_slice(),
        };
        let grid = Grid::Threads(&[rows as u32]);
        let result = run(&SumRows, grid, params, inputs, rows);
        assert_close(&result, &map_rows(&|row| vec![sum(row)]));

        for_each_group(rows, |grid| {
            let expected = map_rows(&|row| row.iter().map(|x| x * x).collect());
            assert_close(
                &run(&SquareRows, grid, params, inputs, input.len()),
                &expected,
            );
            let expected = map_rows(&|row| row.iter().map(|x| x / sum(row)).collect());
            assert_close(
                &run(&Normalize, grid, params, inputs, input.len()),
                &expected,
            );
        });
    }

    /// Call a function with different sizes of groups and subgroups.
    fn for_each_group(count: usize, f: impl Fn(Grid)) {
        for (size, min_subgroup_size) in [(32, 32), (128, 32), (64, 8), (256, 16)] {
            f(Grid::Groups {
                count: &[count as u32],
                size: &[size],
                min_subgroup_size,
            });
        }
    }

    fn softmax(row: &[f64]) -> Vec<f64> {
        let highest = row.iter().copied().fold(f64::MIN, f64::max);
        let exp: Vec<f64> = row.iter().map(|x| (x - highest).exp()).collect();
        let total: f64 = exp.iter().sum();
        exp.iter().map(|x| x / total).collect()
    }

    #[test]
    fn test_softmax() {
        let cols = 100;
        let row = values(cols, 1);
        let mut input = row.clone();
        // This overflows unless the maximum is subtracted.
        input.extend(row.iter().map(|x| x + 1000.0));
        // Mask some elements.
        let mask = |(i, x): (usize, &f32)| if i % 3 > 0 { f32::NEG_INFINITY } else { *x };
        input.extend(row.iter().enumerate().map(mask));
        // Mask all elements.
        input.extend(vec![f32::NEG_INFINITY; cols]);

        let map_rows = |f: &dyn Fn(f64) -> f64| -> Vec<f64> {
            let input: Vec<f64> = input.iter().map(|x| f64::from(*x)).collect();
            input.chunks(cols).flat_map(softmax).map(f).collect()
        };
        for_each_group(4, |grid| {
            let run = |op| {
                let params = SoftmaxParams {
                    cols: cols as u32,
                    ..SoftmaxParams::default()
                };
                let inputs = SoftmaxInputs {
                    input: input.as_slice(),
                    bias: None,
                };
                run(&op, grid, params, inputs, input.len())
            };
            let result = run(Softmax::default());
            assert!(result[3 * cols..].iter().all(|x| x.is_nan()));
            assert_close(&result, &map_rows(&|x| x));
            let flushed = map_rows(&|x| if x.is_nan() { 0.0 } else { x });
            assert_close(
                &run(Softmax {
                    flush_nans: true,
                    ..Softmax::default()
                }),
                &flushed,
            );
            assert_close(
                &run(Softmax {
                    log: true,
                    ..Softmax::default()
                }),
                &map_rows(&f64::ln),
            );
        });
    }

    #[test]
    fn test_softmax_bias() {
        // The shape of the input is [2, 2, 3, cols], and the shape of the bias is [2, 1, 3, cols].
        // The bias has a stride of two in the last dimension.
        let cols = 50;
        let input = values(12 * cols, 1);
        let bias = values(2 * 3 * cols * 2, 2);
        let params = SoftmaxParams {
            cols: cols as u32,
            bias_stride: 2,
            outer_shape: [3, 2, 2],
            bias_outer_strides: [2 * cols, 0, 6 * cols].map(|stride| stride as u32),
        };
        let inputs = SoftmaxInputs {
            input: input.as_slice(),
            bias: Some(bias.as_slice()),
        };
        let op = Softmax {
            has_bias: true,
            ..Softmax::default()
        };

        let mut expected = Vec::new();
        for (row, x) in input.chunks(cols).enumerate() {
            let start = (row % 3) * 2 * cols + (row / 6) * 6 * cols;
            let biased: Vec<f64> = (x.iter().enumerate())
                .map(|(i, x)| f64::from(*x) + f64::from(bias[start + i * 2]))
                .collect();
            expected.extend(softmax(&biased));
        }
        for_each_group(12, |grid| {
            let result = run(&op, grid, params, inputs, input.len());
            assert_close(&result, &expected);
        });
    }

    #[test]
    fn test_matmul() {
        for [rows, cols, depth] in [[1, 1, 1], [5, 7, 6], [66, 5, 33], [7, 70, 20]] {
            let a = values(rows * depth, 1);
            let b = values(depth * cols, 2);
            let element = |i: usize| -> f64 {
                let (row, col) = (i / cols, i % cols);
                (0..depth)
                    .map(|i| f64::from(a[row * depth + i]) * f64::from(b[i * cols + col]))
                    .sum()
            };
            let len = rows * cols;
            let expected: Vec<f64> = (0..len).map(element).collect();

            let inputs = BinaryInputs {
                a: a.as_slice(),
                b: b.as_slice(),
            };
            let [rows, cols, depth] = [rows, cols, depth].map(|size| size as u32);
            let params = MatMulParams { rows, cols, depth };
            let grid = Grid::Threads(&[cols, rows]);
            assert_close(&run(&MatMul, grid, params, inputs, len), &expected);
            let grid = Grid::Groups {
                count: &[cols.div_ceil(64), rows.div_ceil(64)],
                size: &[16, 16],
                min_subgroup_size: 32,
            };
            let result = run(&TiledMatMul, grid, params, inputs, len);
            assert_close(&result, &expected);
        }
    }
}
