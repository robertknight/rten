//! Translates kernels to CUDA.

use super::{Language, element_type, params_struct, with_valid_names, write_block};
use crate::ir::{Buffer, ElementType, GridKind, ReduceOp};
use crate::kernel::Kernel;

/// Return the definition of a function which combines a value from each thread in a warp.
///
/// All threads in the warp must call this.
fn subgroup_function(op: ReduceOp, ty: ElementType) -> String {
    let other = "__shfl_xor_sync(0xffffffffu, value, offset)";
    let [min, max] = match ty {
        ElementType::F32 => ["fminf", "fmaxf"],
        ElementType::I32 => ["min", "max"],
    };
    let (name, description, update) = match op {
        ReduceOp::Sum => ("sum", "sum", format!("value += {other};")),
        ReduceOp::Product => ("product", "product", format!("value *= {other};")),
        ReduceOp::Min => ("min", "minimum", format!("value = {min}(value, {other});")),
        ReduceOp::Max => ("max", "maximum", format!("value = {max}(value, {other});")),
    };
    let ty = element_type(ty);
    format!(
        "\
// Return the {description} of a value from each thread in a warp.
__device__ {ty} subgroup_{name}({ty} value) {{
    for (int offset = 16; offset > 0; offset /= 2) {{
        {update}
    }}
    return value;
}}

"
    )
}

/// Implements [`Kernel::to_cuda`].
pub(crate) fn write_kernel(kernel: &Kernel) -> String {
    let kernel = &with_valid_names(kernel);
    let mut source = "typedef unsigned int uint;\n\n".to_string();
    source += &params_struct(kernel);

    for (op, ty) in &kernel.subgroup_ops {
        source += &subgroup_function(*op, *ty);
    }

    let mut args = Vec::new();
    for buffer in &kernel.buffers {
        let qualifier = match buffer {
            // Volatile stores are relaxed atomic operations in PTX.
            Buffer {
                is_atomic: true, ..
            } => "volatile ",
            Buffer {
                is_output: true, ..
            } => "",
            _ => "const ",
        };
        let ty = element_type(buffer.ty);
        args.push(format!("{qualifier}{ty}* {}", buffer.name));
    }
    if !kernel.params.is_empty() {
        args.push(format!("const {} params", kernel.params_name));
    }

    // Statements which declare the position of the thread.
    let mut lines = Vec::new();
    let position: Vec<&str> = (kernel.grid_position.iter())
        .map(|var| kernel.vars[var.0].as_str())
        .collect();
    let index = match kernel.grid_kind {
        Some(GridKind::Groups) => "blockIdx.x",
        _ => "blockIdx.x * blockDim.x + threadIdx.x",
    };
    // Grids are launched with one dimension, because CUDA limits the size of the others.
    match position.as_slice() {
        [] => {}
        [x] => lines.push(format!("const uint {x} = {index};")),
        [x, y] => lines.extend([
            format!("const uint grid_index = {index};"),
            format!("const uint {x} = grid_index % grid_size.x;"),
            format!("const uint {y} = grid_index / grid_size.x;"),
        ]),
        [x, y, z] => lines.extend([
            format!("const uint grid_index = {index};"),
            format!("const uint {x} = grid_index % grid_size.x;"),
            format!("const uint {y} = grid_index / grid_size.x % grid_size.y;"),
            format!("const uint {z} = grid_index / grid_size.x / grid_size.y;"),
        ]),
        _ => unreachable!("grids have at most three dimensions"),
    }
    let is_thread_grid = kernel.grid_kind == Some(GridKind::Threads);
    if is_thread_grid && let Some(last) = position.last() {
        // The number of threads is a multiple of the block size, so there can be too many.
        let field = ["x", "y", "z"][position.len() - 1];
        lines.push(format!("if ({last} >= grid_size.{field}) return;"));
    }
    if is_thread_grid || position.len() > 1 {
        args.push("const uint3 grid_size".to_string());
    }
    for (var, field) in kernel.local_position.iter().zip(["x", "y", "z"]) {
        let name = &kernel.vars[var.0];
        lines.push(format!("const uint {name} = threadIdx.{field};"));
    }
    if let Some(vars) = kernel.subgroup {
        for (var, value) in [
            (vars.index, "threadIdx.x / warpSize"),
            (vars.lane, "threadIdx.x % warpSize"),
            (vars.count, "blockDim.x / warpSize"),
        ] {
            lines.push(format!("const uint {} = {value};", kernel.vars[var.0]));
        }
    }

    source += &format!(
        "extern \"C\" __global__ void {}(\n    {}\n) {{\n",
        kernel.name,
        args.join(",\n    ")
    );
    for line in lines {
        source += &format!("    {line}\n");
    }
    write_block(kernel, Language::Cuda, &kernel.body, 1, &mut source);
    source += "}\n";
    source
}

#[cfg(test)]
mod tests {
    use crate::{Builder, Kernel, SubgroupNames, group_sum};

    #[test]
    fn test_thread_positions() {
        struct Case {
            kernel: fn(Builder),
            expected: &'static str,
        }
        let cases = [
            Case {
                kernel: |k| {
                    let output = k.output();
                    let [i] = k.thread_position(["i"]);
                    let one = k.let_("one", k.var("value", 1.0).get());
                    output.store(i, one);
                },
                expected: "\
typedef unsigned int uint;

extern \"C\" __global__ void test(
    float* output,
    const uint3 grid_size
) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= grid_size.x) return;
    float value = 1.0f;
    const float one = value;
    output[i] = one;
}
",
            },
            Case {
                kernel: |k| {
                    let input = k.named_input("input");
                    let output = k.output();
                    let stride = k.param("stride");
                    let [x, y, z] = k.thread_position(["x", "y", "z"]);
                    let value = k.let_("value", input.load(x));
                    output.store((z * stride + y) * stride + x, value);
                },
                expected: "\
typedef unsigned int uint;

struct Params {
    uint stride;
};

extern \"C\" __global__ void test(
    const float* input,
    float* output,
    const Params params,
    const uint3 grid_size
) {
    const uint grid_index = blockIdx.x * blockDim.x + threadIdx.x;
    const uint x = grid_index % grid_size.x;
    const uint y = grid_index / grid_size.x % grid_size.y;
    const uint z = grid_index / grid_size.x / grid_size.y;
    if (z >= grid_size.z) return;
    const float value = input[x];
    output[(z * params.stride + y) * params.stride + x] = value;
}
",
            },
        ];
        for Case { kernel, expected } in cases {
            assert_eq!(Kernel::record("test", kernel).to_cuda(), expected);
        }
    }

    #[test]
    fn test_groups() {
        let kernel = Kernel::record("test", |k| {
            let input = k.named_input("input");
            let output = k.output();
            let cols = k.param("cols");
            let [row, matrix] = k.group_position(["row", "matrix"]);
            let [local] = k.local_position(["local"]);
            let subgroup = k.subgroup(SubgroupNames {
                index: "subgroup",
                lane: "lane",
                count: "n_subgroups",
            });
            let x = k.let_("x", input.load(local));
            let total = group_sum(k, "total", x, subgroup);
            k.for_step("col", local, cols, k.group_size(), |col| {
                output.store((matrix * cols + row) * cols + col, total);
            });
        });
        let source = kernel.to_cuda();
        let expected = "\
    return value;
}

extern \"C\" __global__ void test(
    const float* input,
    float* output,
    const Params params,
    const uint3 grid_size
) {
    const uint grid_index = blockIdx.x;
    const uint row = grid_index % grid_size.x;
    const uint matrix = grid_index / grid_size.x;
    const uint local = threadIdx.x;
    const uint subgroup = threadIdx.x / warpSize;
    const uint lane = threadIdx.x % warpSize;
    const uint n_subgroups = blockDim.x / warpSize;
    const float x = input[local];
    __shared__ float total_partials[32];
    const float total_partial = subgroup_sum(x);
    float total_result = total_partial;
    if (n_subgroups > 1u) {
        if (lane == 0u) {
            total_partials[subgroup] = total_partial;
        }
        __syncthreads();
        total_result = 0.0f;
        for (uint i = 0u; i < n_subgroups; i++) {
            const float partial = total_partials[i];
            total_result += partial;
        }
    }
    const float total = total_result;
    for (uint col = local; col < params.cols; col += blockDim.x) {
        output[(matrix * params.cols + row) * params.cols + col] = total;
    }
}
";
        assert!(source.ends_with(expected), "{source}");
    }

    #[test]
    fn test_group_dims() {
        let kernel = Kernel::record("group_dims", |k| {
            let output = k.output();
            let n = k.param("n");
            let [tile] = k.group_position(["tile"]);
            let [x, y, z] = k.local_position(["x", "y", "z"]);
            let sums = k.array("sums", 2);
            sums.store(1, 0.5);
            k.for_step("start", 0, n, 8, |start| {
                let i = k.let_("i", start + x);
                k.if_(i.less_than(n), || sums.add_assign(y, 0.5));
                k.barrier();
            });
            let sum = k.let_("sum", sums.load(y));
            output.store(((tile * 4 + z) * 2 + y) * 8 + x, sum);
        });
        let source = kernel.to_cuda();
        let expected = "
    const Params params
) {
    const uint tile = blockIdx.x;
    const uint x = threadIdx.x;
    const uint y = threadIdx.y;
    const uint z = threadIdx.z;
    float sums[2] = {};
    sums[1u] = 0.5f;
    for (uint start = 0u; start < params.n; start += 8u) {
        const uint i = start + x;
        if (i < params.n) {
            sums[y] += 0.5f;
        }
        __syncthreads();
    }
    const float sum = sums[y];
    output[((tile * 4u + z) * 2u + y) * 8u + x] = sum;
}
";
        assert!(source.ends_with(expected), "{source}");
    }
}
