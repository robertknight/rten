//! Examples of kernels.
//!
//! This prints the Metal source for the kernel with a given name:
//!
//! ```sh
//! cargo run -p rten-gpu-kernel-ng --example kernels square
//! ```

use std::process::ExitCode;

use rten_gpu_kernel_ng::{Builder, Kernel};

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

/// The name of a kernel and the function that records it.
type Example = (&'static str, fn(Builder));

const KERNELS: [Example; 4] = [
    ("square", square),
    ("multiply", multiply),
    ("copy_matrix", copy_matrix),
    ("transpose", transpose),
];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let kernel = match args.as_slice() {
        [name] => KERNELS.iter().find(|(other, _)| other == name),
        _ => None,
    };
    let Some((name, record)) = kernel else {
        eprintln!("Usage: kernels <name>\n\nKernels:");
        for (name, _) in KERNELS {
            eprintln!("  {name}");
        }
        return ExitCode::FAILURE;
    };
    print!("{}", Kernel::record(name, record).to_metal());
    ExitCode::SUCCESS
}
