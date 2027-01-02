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

use rten_gpu_kernel_ng::{Builder, Expr, Kernel, SubgroupNames, group_max, group_sum};

/// Square each element of a buffer.
fn square(k: Builder) {
    let input = k.input("input");
    let output = k.output("output");
    let [i] = k.thread_position(["i"]);

    let x = k.let_("x", input.load(i));
    output.store(i, x * x);
}

/// Multiply the elements of two buffers.
fn multiply(k: Builder) {
    let a = k.input("a");
    let b = k.input("b");
    let output = k.output("output");
    let [i] = k.thread_position(["i"]);

    let x = k.let_("x", a.load(i));
    let y = k.let_("y", b.load(i));
    output.store(i, x * y);
}

/// Copy a matrix. There can be gaps between rows.
fn copy_matrix(k: Builder) {
    let input = k.input("input");
    let output = k.output("output");
    let in_stride = k.param("in_stride");
    let out_stride = k.param("out_stride");
    let [col, row] = k.thread_position(["col", "row"]);

    let x = k.let_("x", input.load(row * in_stride + col));
    output.store(row * out_stride + col, x);
}

/// Transpose each matrix in a batch.
///
/// The grid has the shape of the input, and all elements are contiguous.
fn transpose(k: Builder) {
    let input = k.input("input");
    let output = k.output("output");
    let rows = k.param("rows");
    let cols = k.param("cols");
    let [col, row, matrix] = k.thread_position(["col", "row", "matrix"]);

    let x = k.let_("x", input.load((matrix * rows + row) * cols + col));
    output.store((matrix * cols + col) * rows + row, x);
}

/// Sum each row of a matrix.
fn sum_rows(k: Builder) {
    let input = k.input("input");
    let output = k.output("output");
    let cols = k.param("cols");
    let [row] = k.thread_position(["row"]);

    let sum = k.var("sum", 0.0);
    k.for_("col", cols, |col| {
        let x = k.let_("x", input.load(row * cols + col));
        sum.add_assign(x);
    });
    output.store(row, sum);
}

/// Square each element of a matrix, using a group of threads for each row.
fn square_rows(k: Builder) {
    let input = k.input("input");
    let output = k.output("output");
    let cols = k.param("cols");
    let [row] = k.group_position(["row"]);
    let [local] = k.local_position(["local"]);

    k.for_step("col", local, cols, k.group_size(), |col| {
        let x = k.let_("x", input.load(row * cols + col));
        output.store(row * cols + col, x * x);
    });
}

/// Divide each row of a matrix by its sum, using a group of threads for each row.
fn normalize(k: Builder) {
    let input = k.input("input");
    let output = k.output("output");
    let cols = k.param("cols");
    let [row] = k.group_position(["row"]);
    let [local] = k.local_position(["local"]);
    let subgroup = k.subgroup(SubgroupNames {
        index: "subgroup",
        lane: "lane",
        count: "n_subgroups",
    });

    let thread_sum = k.var("thread_sum", 0.0);
    k.for_step("col", local, cols, k.group_size(), |col| {
        let x = k.let_("x", input.load(row * cols + col));
        thread_sum.add_assign(x);
    });
    let total = group_sum(k, "total", thread_sum, subgroup);

    k.for_step("col", local, cols, k.group_size(), |col| {
        let x = k.let_("x", input.load(row * cols + col));
        output.store(row * cols + col, x / total);
    });
}

/// Compute the softmax of each row of a matrix, using a group of threads for each row.
fn softmax(k: Builder) {
    record_softmax(k, SoftmaxOptions::default());
}

/// Like [`softmax`], but adds a bias to the input first.
///
/// The rows of the input have several dimensions, which the bias can be broadcast to. It has a
/// stride for each of them, which is zero if it has the same elements for all positions.
fn softmax_bias(k: Builder) {
    let options = SoftmaxOptions {
        has_bias: true,
        ..SoftmaxOptions::default()
    };
    record_softmax(k, options);
}

/// Like [`softmax`], but returns zeros for rows where all elements are negative infinity. The
/// result for these is otherwise NaN.
fn softmax_flush_nans(k: Builder) {
    let options = SoftmaxOptions {
        flush_nans: true,
        ..SoftmaxOptions::default()
    };
    record_softmax(k, options);
}

/// Compute the logarithm of [`softmax`].
fn log_softmax(k: Builder) {
    let options = SoftmaxOptions {
        log: true,
        ..SoftmaxOptions::default()
    };
    record_softmax(k, options);
}

#[derive(Default)]
struct SoftmaxOptions {
    has_bias: bool,
    flush_nans: bool,
    log: bool,
}

fn record_softmax(k: Builder, options: SoftmaxOptions) {
    let input = k.input("input");
    let bias = options.has_bias.then(|| k.input("bias"));
    let output = k.output("output");
    let cols = k.param("cols");
    let [row] = k.group_position(["row"]);
    let [local] = k.local_position(["local"]);
    let subgroup = k.subgroup(SubgroupNames {
        index: "subgroup",
        lane: "lane",
        count: "n_subgroups",
    });

    let bias = bias.map(|bias| {
        let stride = k.param("bias_stride");
        (bias, broadcast_offset(k, row), stride)
    });
    // Load an element in the group's row.
    let load = |col| {
        let x = k.let_("x", input.load(row * cols + col));
        match bias {
            Some((bias, offset, stride)) => {
                x + k.let_("bias_value", bias.load(offset + col * stride))
            }
            None => x,
        }
    };

    // Find the highest value, which is subtracted to avoid overflow. This is finite even if all
    // elements are negative infinity.
    let thread_max = k.var("thread_max", f32::MIN);
    k.for_step("col", local, cols, k.group_size(), |col| {
        thread_max.max_assign(load(col));
    });
    let highest = group_max(k, "highest", thread_max, subgroup);

    let thread_sum = k.var("thread_sum", 0.0);
    k.for_step("col", local, cols, k.group_size(), |col| {
        thread_sum.add_assign((load(col) - highest).exp());
    });
    let total = group_sum(k, "total", thread_sum, subgroup);

    k.for_step("col", local, cols, k.group_size(), |col| {
        let x = load(col) - highest;
        let result = if options.log {
            x - total.ln()
        } else if options.flush_nans {
            total.greater_than(0.0).select(x.exp() / total, 0.0)
        } else {
            x.exp() / total
        };
        output.store(row * cols + col, result);
    });
}

/// Return the offset of a row in a buffer which is broadcast to several dimensions.
///
/// This declares a parameter for the size and stride of each dimension, starting from the innermost
/// one.
fn broadcast_offset<'k>(k: Builder<'k>, row: Expr<'k, u32>) -> Expr<'k, u32> {
    const DIMS: usize = 3;

    let dims: [_; DIMS] = std::array::from_fn(|dim| {
        ["size", "bias_stride"].map(|name| k.param(&format!("{name}{dim}")))
    });
    let mut rest = row;
    let offsets = dims.map(|[size, stride]| {
        let position = rest % size;
        rest = rest / size;
        position * stride
    });
    let offset = offsets.into_iter().reduce(|sum, offset| sum + offset);
    k.let_("bias_offset", offset.expect("there are no dimensions"))
}

/// Multiply two matrices, using one thread for each element of the output.
///
/// This is much slower than kernels which divide the matrices into tiles.
fn matmul(k: Builder) {
    let a = k.input("a");
    let b = k.input("b");
    let output = k.output("output");
    let cols = k.param("cols");
    let depth = k.param("depth");
    let [col, row] = k.thread_position(["col", "row"]);

    let sum = k.var("sum", 0.0);
    k.for_("i", depth, |i| {
        let x = k.let_("x", a.load(row * depth + i));
        let y = k.let_("y", b.load(i * cols + col));
        sum.add_assign(x * y);
    });
    output.store(row * cols + col, sum);
}

/// Multiply two matrices, using a group of threads for each tile of the output.
fn tiled_matmul(k: Builder) {
    // Number of rows and columns in each tile of the output.
    const TILE: u32 = 64;

    // Number of columns of `a` and rows of `b` to process at a time.
    const TILE_DEPTH: u32 = 32;

    // Number of threads in each dimension of a group.
    const GROUP: u32 = 16;

    // Number of rows, columns and part of the depth for each thread.
    const THREAD_TILE: u32 = TILE / GROUP;
    const THREAD_DEPTH: u32 = TILE_DEPTH / GROUP;

    let a = k.input("a");
    let b = k.input("b");
    let output = k.output("output");
    let [rows, cols, depth] = ["rows", "cols", "depth"].map(|name| k.param(name));
    let [tile_col, tile_row] = k.group_position(["tile_col", "tile_row"]);
    let [thread_col, thread_row] = k.local_position(["thread_col", "thread_row"]);

    k.require_group_size([GROUP, GROUP]);
    let a_tile = k.shared_array("a_tile", TILE * TILE_DEPTH);
    let b_tile = k.shared_array("b_tile", TILE_DEPTH * TILE);
    let sums = k.array("sums", THREAD_TILE * THREAD_TILE);

    k.for_step("start", 0, depth, TILE_DEPTH, |start| {
        // Copy part of each input to shared memory. Elements outside of the matrices are zero.
        k.for_("i", THREAD_TILE, |i| {
            k.for_("j", THREAD_DEPTH, |j| {
                let y = k.let_("y", thread_row * THREAD_TILE + i);
                let x = k.let_("x", thread_col * THREAD_DEPTH + j);
                let row = k.let_("row", tile_row * TILE + y);
                let col = k.let_("col", start + x);
                let value = k.var("value", 0.0);
                k.if_(row.less_than(rows), || {
                    k.if_(col.less_than(depth), || {
                        value.set(k.let_("loaded", a.load(row * depth + col)));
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
                k.if_(row.less_than(depth), || {
                    k.if_(col.less_than(cols), || {
                        value.set(k.let_("loaded", b.load(row * cols + col)));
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
            k.if_(row.less_than(rows), || {
                k.if_(col.less_than(cols), || {
                    let sum = k.let_("sum", sums.load(i * THREAD_TILE + j));
                    output.store(row * cols + col, sum);
                });
            });
        });
    });
}

/// The name of a kernel and the function that records it.
type Example = (&'static str, fn(Builder));

const KERNELS: [Example; 13] = [
    ("square", square),
    ("multiply", multiply),
    ("copy_matrix", copy_matrix),
    ("transpose", transpose),
    ("sum_rows", sum_rows),
    ("square_rows", square_rows),
    ("normalize", normalize),
    ("softmax", softmax),
    ("softmax_bias", softmax_bias),
    ("softmax_flush_nans", softmax_flush_nans),
    ("log_softmax", log_softmax),
    ("matmul", matmul),
    ("tiled_matmul", tiled_matmul),
];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (name, language) = match args.as_slice() {
        [name] => (*name, "metal"),
        [name, language @ ("metal" | "cuda" | "spirv")] => (*name, *language),
        _ => ("", ""),
    };
    let Some((name, record)) = KERNELS.iter().find(|(other, _)| *other == name) else {
        eprintln!("Usage: kernels <name> [metal|cuda|spirv]\n\nKernels:");
        for (name, _) in KERNELS {
            eprintln!("  {name}");
        }
        return ExitCode::FAILURE;
    };
    let kernel = Kernel::record(name, record);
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
    use rten_gpu_kernel_ng::{Grid, Kernel};

    use super::KERNELS;

    /// Return different values, where the sum of a few is small.
    fn values(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 7 + seed * 5) % 31) as f32 / 8.0 - 1.5)
            .collect()
    }

    /// Run an example and return its output.
    fn run(name: &str, grid: Grid, params: &[u32], inputs: &[&[f32]], out_len: usize) -> Vec<f32> {
        let (_, record) = (KERNELS.iter())
            .find(|(other, _)| *other == name)
            .expect("kernel should exist");
        let mut buffers: Vec<Vec<f32>> = inputs.iter().map(|input| input.to_vec()).collect();
        // Use NaNs, so that tests fail if an element is not stored.
        buffers.push(vec![f32::NAN; out_len]);
        let result = Kernel::record(name, record).run(grid, params, &mut buffers);
        assert_eq!(result, Ok(()), "{name}");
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
        assert_eq!(run("square", grid, &[], &[&a], 70), squares);
        let products: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
        assert_eq!(run("multiply", grid, &[], &[&a, &b], 70), products);
    }

    #[test]
    fn test_layout() {
        let (rows, cols, stride) = (5, 7, 9);
        let input = values(rows * stride, 1);
        let params = [stride as u32, cols as u32];
        let grid = Grid::Threads(&[cols as u32, rows as u32]);
        let expected: Vec<f32> = (input.chunks(stride))
            .flat_map(|row| &row[..cols])
            .copied()
            .collect();
        let result = run("copy_matrix", grid, &params, &[&input], rows * cols);
        assert_eq!(result, expected);

        let matrices = 3;
        let len = matrices * rows * cols;
        let input = values(len, 1);
        let grid = Grid::Threads(&[cols as u32, rows as u32, matrices as u32]);
        let params = [rows as u32, cols as u32];
        let result = run("transpose", grid, &params, &[&input], len);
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

        let grid = Grid::Threads(&[rows as u32]);
        let result = run("sum_rows", grid, &[cols as u32], &[&input], rows);
        assert_close(&result, &map_rows(&|row| vec![sum(row)]));

        for_each_group(rows, |grid| {
            let run = |name| run(name, grid, &[cols as u32], &[&input], input.len());
            let expected = map_rows(&|row| row.iter().map(|x| x * x).collect());
            assert_close(&run("square_rows"), &expected);
            let expected = map_rows(&|row| row.iter().map(|x| x / sum(row)).collect());
            assert_close(&run("normalize"), &expected);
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
            let run = |name| run(name, grid, &[cols as u32], &[&input], input.len());
            let result = run("softmax");
            assert!(result[3 * cols..].iter().all(|x| x.is_nan()));
            assert_close(&result, &map_rows(&|x| x));
            let flushed = map_rows(&|x| if x.is_nan() { 0.0 } else { x });
            assert_close(&run("softmax_flush_nans"), &flushed);
            assert_close(&run("log_softmax"), &map_rows(&f64::ln));
        });
    }

    #[test]
    fn test_softmax_bias() {
        // The shape of the input is [2, 2, 3, cols], and the shape of the bias is [2, 1, 3, cols].
        // The bias has a stride of two in the last dimension.
        let cols = 50;
        let input = values(12 * cols, 1);
        let bias = values(2 * 3 * cols * 2, 2);
        let strides = [2, 2 * cols, 0, 6 * cols].map(|stride| stride as u32);
        let [col_stride, stride0, stride1, stride2] = strides;
        let params = [cols as u32, col_stride, 3, stride0, 2, stride1, 2, stride2];

        let mut expected = Vec::new();
        for (row, x) in input.chunks(cols).enumerate() {
            let start = (row % 3) * 2 * cols + (row / 6) * 6 * cols;
            let biased: Vec<f64> = (x.iter().enumerate())
                .map(|(i, x)| f64::from(*x) + f64::from(bias[start + i * 2]))
                .collect();
            expected.extend(softmax(&biased));
        }
        for_each_group(12, |grid| {
            let inputs = [input.as_slice(), &bias];
            let result = run("softmax_bias", grid, &params, &inputs, input.len());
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

            let inputs = [a.as_slice(), &b];
            let [rows, cols, depth] = [rows, cols, depth].map(|size| size as u32);
            let grid = Grid::Threads(&[cols, rows]);
            assert_close(
                &run("matmul", grid, &[cols, depth], &inputs, len),
                &expected,
            );
            let grid = Grid::Groups {
                count: &[cols.div_ceil(64), rows.div_ceil(64)],
                size: &[16, 16],
                min_subgroup_size: 32,
            };
            let result = run("tiled_matmul", grid, &[rows, cols, depth], &inputs, len);
            assert_close(&result, &expected);
        }
    }
}
