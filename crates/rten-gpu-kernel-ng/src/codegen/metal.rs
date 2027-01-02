//! Translates kernels to Metal.

use super::{Language, element_type, params_struct, with_valid_names, write_block};
use crate::ir::{GridKind, VarId};
use crate::kernel::Kernel;

/// Implements [`Kernel::to_metal`].
pub(crate) fn write_kernel(kernel: &Kernel) -> String {
    let kernel = &with_valid_names(kernel);
    let mut source = "#include <metal_stdlib>\nusing namespace metal;\n\n".to_string();
    if kernel.uses_group_size {
        source += "constant uint GROUP_SIZE [[function_constant(0)]];\n\n";
    }
    let mut args = Vec::new();
    for (i, buffer) in kernel.buffers.iter().enumerate() {
        let qualifier = if buffer.is_output { "" } else { "const " };
        let name = &buffer.name;
        // Atomic floats are not supported by all devices.
        let ty = if buffer.is_atomic {
            "atomic_int"
        } else {
            element_type(buffer.ty)
        };
        args.push(format!("{qualifier}device {ty}* {name} [[buffer({i})]]"));
    }
    if !kernel.params.is_empty() {
        source += &params_struct(kernel);
        let binding = kernel.buffers.len();
        args.push(format!(
            "constant {}& params [[buffer({binding})]]",
            kernel.params_name
        ));
    }
    let mut body = String::new();
    let (position, attribute) = match kernel.grid_kind {
        Some(GridKind::Groups) => ("group_position", "threadgroup_position_in_grid"),
        _ => ("thread_position", "thread_position_in_grid"),
    };
    // Metal requires all positions to have the same number of dimensions, except for indices.
    let has_local_dims = kernel.local_position.len() > 1;
    let n_dims = if has_local_dims {
        kernel.grid_position.len().max(kernel.local_position.len())
    } else {
        kernel.grid_position.len()
    };
    let mut declare = |vars: &[VarId], position: &str, attribute: &str| match vars {
        [] => {}
        [var] if n_dims == 1 => {
            let name = &kernel.vars[var.0];
            args.push(format!("uint {name} [[{attribute}]]"));
        }
        vars => {
            args.push(format!("uint{n_dims} {position} [[{attribute}]]"));
            for (var, field) in vars.iter().zip(["x", "y", "z"]) {
                let name = &kernel.vars[var.0];
                body += &format!("    const uint {name} = {position}.{field};\n");
            }
        }
    };
    declare(&kernel.grid_position, position, attribute);
    if has_local_dims {
        declare(
            &kernel.local_position,
            "local_position",
            "thread_position_in_threadgroup",
        );
    } else if let [var] = kernel.local_position.as_slice() {
        let name = &kernel.vars[var.0];
        args.push(format!("uint {name} [[thread_index_in_threadgroup]]"));
    }
    if let Some(vars) = kernel.subgroup {
        for (var, attribute) in [
            (vars.index, "simdgroup_index_in_threadgroup"),
            (vars.lane, "thread_index_in_simdgroup"),
            (vars.count, "simdgroups_per_threadgroup"),
        ] {
            args.push(format!("uint {} [[{attribute}]]", kernel.vars[var.0]));
        }
    }
    write_block(kernel, Language::Metal, &kernel.body, 1, &mut body);

    source += &format!(
        "kernel void {}(\n    {}\n) {{\n",
        kernel.name,
        args.join(",\n    ")
    );
    source += &body;
    source += "}\n";
    source
}

#[cfg(test)]
mod tests {
    use crate::{Kernel, SubgroupNames, group_sum};

    #[test]
    fn test_statement_order() {
        let kernel = Kernel::record("products", |k| {
            let a = k.named_input("a");
            let b = k.named_input("b");
            let out1 = k.named_output("out1");
            let out2 = k.named_output("out2");
            let [i] = k.thread_position(["i"]);

            let x = k.let_("x", a.load(i));
            out1.store(i, x * x * x);
            let y = k.let_("y", b.load(i));
            out2.store(i, x * (x * y));
        });
        let source = kernel.to_metal();
        let expected = ") {
    const float x = a[i];
    out1[i] = x * x * x;
    const float y = b[i];
    out2[i] = x * (x * y);
}
";
        assert!(source.ends_with(expected), "{source}");
    }

    #[test]
    fn test_loops() {
        let kernel = Kernel::record("loops", |k| {
            let input = k.named_input("input");
            let output = k.output();
            let [n, m] = ["n", "m"].map(|name| k.param(name));
            let [i] = k.thread_position(["i"]);

            let sum = k.var("sum", -0.5);
            k.for_("j", n + m, |j| {
                let partial = k.var("partial", 1e-7);
                k.for_("k", j, |k_| {
                    partial.add_assign(k.let_("x", input.load(j * m + k_)));
                });
                let y = k.let_("y", partial.get());
                sum.set((y + y) * y);
            });
            // Names from the previous loop can be used again.
            k.for_("j", n, |j| {
                sum.add_assign(k.let_("x", input.load(j)));
            });
            output.store(i, k.let_("total", sum.get()));
        });
        let source = kernel.to_metal();
        let expected = ") {
    float sum = -0.5f;
    for (uint j = 0u; j < params.n + params.m; j++) {
        float partial = 1e-7f;
        for (uint k = 0u; k < j; k++) {
            const float x = input[j * params.m + k];
            partial += x;
        }
        const float y = partial;
        sum = (y + y) * y;
    }
    for (uint j = 0u; j < params.n; j++) {
        const float x = input[j];
        sum += x;
    }
    const float total = sum;
    output[i] = total;
}
";
        assert!(source.ends_with(expected), "{source}");
    }

    #[test]
    fn test_groups() {
        let kernel = Kernel::record("groups", |k| {
            let input = k.named_input("input");
            let output = k.output();
            let cols = k.param("cols");
            let [row, matrix] = k.group_position(["row", "matrix"]);
            let [local] = k.local_position(["local"]);
            k.for_step("col", local, cols, k.group_size(), |col| {
                let x = k.let_("x", input.load(row * cols + col));
                output.store(matrix * cols + col, x);
            });
        });
        let source = kernel.to_metal();
        let expected = "
constant uint GROUP_SIZE [[function_constant(0)]];

struct Params {
    uint cols;
};

kernel void groups(
    const device float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant Params& params [[buffer(2)]],
    uint2 group_position [[threadgroup_position_in_grid]],
    uint local [[thread_index_in_threadgroup]]
) {
    const uint row = group_position.x;
    const uint matrix = group_position.y;
    for (uint col = local; col < params.cols; col += GROUP_SIZE) {
        const float x = input[row * params.cols + col];
        output[matrix * params.cols + col] = x;
    }
}
";
        assert!(source.ends_with(expected), "{source}");
    }

    #[test]
    fn test_group_sum() {
        let kernel = Kernel::record("group_sum", |k| {
            let output = k.output();
            let [a, b] = ["a", "b"].map(|name| k.named_input(name));
            let [row] = k.group_position(["row"]);
            let [local] = k.local_position(["local"]);
            let subgroup = k.subgroup(SubgroupNames {
                index: "subgroup",
                lane: "lane",
                count: "n_subgroups",
            });
            let x = k.let_("x", a.load(local));
            let y = k.let_("y", b.load(local));
            let total = group_sum(k, "total", x / (y / x), subgroup);
            k.if_(local.equals(0), || output.store(row, total));
        });
        let source = kernel.to_metal();
        let expected = "
    uint row [[threadgroup_position_in_grid]],
    uint local [[thread_index_in_threadgroup]],
    uint subgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint n_subgroups [[simdgroups_per_threadgroup]]
) {
    const float x = a[local];
    const float y = b[local];
    threadgroup float total_partials[32];
    const float total_partial = simd_sum(x / (y / x));
    float total_result = total_partial;
    if (n_subgroups > 1u) {
        if (lane == 0u) {
            total_partials[subgroup] = total_partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total_result = 0.0f;
        for (uint i = 0u; i < n_subgroups; i++) {
            const float partial = total_partials[i];
            total_result += partial;
        }
    }
    const float total = total_result;
    if (local == 0u) {
        output[row] = total;
    }
}
";
        assert!(source.ends_with(expected), "{source}");
    }

    #[test]
    fn test_parentheses() {
        let kernel = Kernel::record("parentheses", |k| {
            let input = k.named_input("input");
            let [a, b] = ["a", "b"].map(|name| k.param(name));
            let [x, y, z] = k.thread_position(["x", "y", "z"]);
            k.let_("v0", input.load(x * a + y * b + z));
            k.let_("v1", input.load((x + y) * (a + b)));
            k.let_("v2", input.load(x + (y + z * (a * b))));
            k.let_("v3", input.load((x + y) / a % b + x * (y / (a * 2))));
        });
        let source = kernel.to_metal();
        let expected = "
    const uint x = thread_position.x;
    const uint y = thread_position.y;
    const uint z = thread_position.z;
    const float v0 = input[x * params.a + y * params.b + z];
    const float v1 = input[(x + y) * (params.a + params.b)];
    const float v2 = input[x + (y + z * (params.a * params.b))];
    const float v3 = input[(x + y) / params.a % params.b + x * (y / (params.a * 2u))];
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
        let source = kernel.to_metal();
        let expected = "
    uint3 group_position [[threadgroup_position_in_grid]],
    uint3 local_position [[thread_position_in_threadgroup]]
) {
    const uint tile = group_position.x;
    const uint x = local_position.x;
    const uint y = local_position.y;
    const uint z = local_position.z;
    float sums[2] = {};
    sums[1u] = 0.5f;
    for (uint start = 0u; start < params.n; start += 8u) {
        const uint i = start + x;
        if (i < params.n) {
            sums[y] += 0.5f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sum = sums[y];
    output[((tile * 4u + z) * 2u + y) * 8u + x] = sum;
}
";
        assert!(source.ends_with(expected), "{source}");
    }
}
