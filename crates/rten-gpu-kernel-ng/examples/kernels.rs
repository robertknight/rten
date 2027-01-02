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
