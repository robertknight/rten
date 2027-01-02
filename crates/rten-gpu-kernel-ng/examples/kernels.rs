//! Examples of kernels.
//!
//! This prints the source for the kernel with a given name, in Metal by default or in CUDA:
//!
//! ```sh
//! cargo run -p rten-gpu-kernel-ng --example kernels square
//! cargo run -p rten-gpu-kernel-ng --example kernels square cuda
//! ```

use std::process::ExitCode;

use rten_gpu_kernel_ng::{Builder, Kernel, SubgroupNames, group_max, group_sum};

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
    let total = k.let_("total", sum.get());
    output.store(row, total);
}

/// Square each element of a matrix, using a group of threads for each row.
fn square_rows(k: Builder) {
    let input = k.input("input");
    let output = k.output("output");
    let cols = k.param("cols");
    let [row] = k.group_position(["row"]);
    let local = k.local_position("local");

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
    let local = k.local_position("local");
    let subgroup = k.subgroup(SubgroupNames {
        index: "subgroup",
        lane: "lane",
        count: "n_subgroups",
    });

    let sum = k.var("sum", 0.0);
    k.for_step("col", local, cols, k.group_size(), |col| {
        let x = k.let_("x", input.load(row * cols + col));
        sum.add_assign(x);
    });
    let thread_sum = k.let_("thread_sum", sum.get());
    let total = group_sum(k, "total", thread_sum, subgroup);

    k.for_step("col", local, cols, k.group_size(), |col| {
        let x = k.let_("x", input.load(row * cols + col));
        output.store(row * cols + col, x / total);
    });
}

/// Compute the softmax of each row of a matrix, using a group of threads for each row.
fn softmax(k: Builder) {
    let input = k.input("input");
    let output = k.output("output");
    let cols = k.param("cols");
    let [row] = k.group_position(["row"]);
    let local = k.local_position("local");
    let subgroup = k.subgroup(SubgroupNames {
        index: "subgroup",
        lane: "lane",
        count: "n_subgroups",
    });

    // Find the highest value, which is subtracted to avoid overflow. This is finite even if all
    // elements are negative infinity.
    let thread_max = k.var("thread_max", f32::MIN);
    k.for_step("col", local, cols, k.group_size(), |col| {
        let x = k.let_("x", input.load(row * cols + col));
        thread_max.max_assign(x);
    });
    let max = k.let_("max_value", thread_max.get());
    let highest = group_max(k, "highest", max, subgroup);

    let thread_sum = k.var("thread_sum", 0.0);
    k.for_step("col", local, cols, k.group_size(), |col| {
        let x = k.let_("x", input.load(row * cols + col));
        thread_sum.add_assign((x - highest).exp());
    });
    let sum = k.let_("sum", thread_sum.get());
    let total = group_sum(k, "total", sum, subgroup);

    k.for_step("col", local, cols, k.group_size(), |col| {
        let x = k.let_("x", input.load(row * cols + col));
        output.store(row * cols + col, (x - highest).exp() / total);
    });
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
    let total = k.let_("total", sum.get());
    output.store(row * cols + col, total);
}

/// The name of a kernel and the function that records it.
type Example = (&'static str, fn(Builder));

const KERNELS: [Example; 9] = [
    ("square", square),
    ("multiply", multiply),
    ("copy_matrix", copy_matrix),
    ("transpose", transpose),
    ("sum_rows", sum_rows),
    ("square_rows", square_rows),
    ("normalize", normalize),
    ("softmax", softmax),
    ("matmul", matmul),
];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (name, to_source): (_, fn(&Kernel) -> String) = match args.as_slice() {
        [name] | [name, "metal"] => (*name, Kernel::to_metal),
        [name, "cuda"] => (*name, Kernel::to_cuda),
        _ => ("", Kernel::to_metal),
    };
    let Some((name, record)) = KERNELS.iter().find(|(other, _)| *other == name) else {
        eprintln!("Usage: kernels <name> [metal|cuda]\n\nKernels:");
        for (name, _) in KERNELS {
            eprintln!("  {name}");
        }
        return ExitCode::FAILURE;
    };
    print!("{}", to_source(&Kernel::record(name, record)));
    ExitCode::SUCCESS
}
