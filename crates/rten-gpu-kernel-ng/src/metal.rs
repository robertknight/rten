//! Translates kernels to Metal.

use crate::ir::{ExprId, ExprKind, GridKind, Source, Stmt};
use crate::kernel::Kernel;

/// Names which are used by the generated code, in addition to those declared by kernels.
pub(crate) const RESERVED_NAMES: [&str; 5] = [
    "GROUP_SIZE",
    "Params",
    "group_position",
    "params",
    "thread_position",
];

/// Implements [`Kernel::to_metal`].
pub(crate) fn write_kernel(kernel: &Kernel) -> String {
    let mut source = "#include <metal_stdlib>\nusing namespace metal;\n\n".to_string();
    if kernel.uses_group_size {
        source += "constant uint GROUP_SIZE [[function_constant(0)]];\n\n";
    }
    let mut args = Vec::new();
    for (i, buffer) in kernel.buffers.iter().enumerate() {
        let qualifier = if buffer.is_output { "" } else { "const " };
        let name = &buffer.name;
        args.push(format!("{qualifier}device float* {name} [[buffer({i})]]"));
    }
    if !kernel.params.is_empty() {
        source += "struct Params {\n";
        for name in &kernel.params {
            source += &format!("    uint {name};\n");
        }
        source += "};\n\n";
        let binding = kernel.buffers.len();
        args.push(format!("constant Params& params [[buffer({binding})]]"));
    }
    let mut body = String::new();
    let (position, attribute) = match kernel.grid_kind {
        Some(GridKind::Groups) => ("group_position", "threadgroup_position_in_grid"),
        _ => ("thread_position", "thread_position_in_grid"),
    };
    match kernel.grid_position.as_slice() {
        [] => {}
        [var] => {
            let name = &kernel.vars[var.0];
            args.push(format!("uint {name} [[{attribute}]]"));
        }
        vars => {
            args.push(format!("uint{} {position} [[{attribute}]]", vars.len()));
            for (var, field) in vars.iter().zip(["x", "y", "z"]) {
                let name = &kernel.vars[var.0];
                body += &format!("    const uint {name} = {position}.{field};\n");
            }
        }
    }
    if let Some(var) = kernel.local_position {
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
    write_block(kernel, &kernel.body, 1, &mut body);

    source += &format!(
        "kernel void {}(\n    {}\n) {{\n",
        kernel.name,
        args.join(",\n    ")
    );
    source += &body;
    source += "}\n";
    source
}

/// Write a list of statements.
fn write_block(kernel: &Kernel, block: &[Stmt], indent: usize, source: &mut String) {
    let margin = "    ".repeat(indent);
    let expr = |id: &ExprId| write_expr(kernel, *id);
    for stmt in block {
        let text = match stmt {
            Stmt::Let { var, value } => {
                let value = match value {
                    Source::Buffer { buffer, index } => {
                        format!("{}[{}]", kernel.buffers[buffer.0].name, expr(index))
                    }
                    Source::Shared { array, index } => {
                        format!("{}[{}]", kernel.shared_arrays[array.0].name, expr(index))
                    }
                    Source::Var(var) => kernel.vars[var.0].clone(),
                    Source::SubgroupSum(value) => format!("simd_sum({})", expr(value)),
                };
                format!("const float {} = {value};", kernel.vars[var.0])
            }
            Stmt::Var { var, initial } => {
                format!("float {} = {initial:?}f;", kernel.vars[var.0])
            }
            Stmt::Assign { var, value } => {
                format!("{} = {};", kernel.vars[var.0], expr(value))
            }
            Stmt::AddAssign { var, value } => {
                format!("{} += {};", kernel.vars[var.0], expr(value))
            }
            Stmt::Store {
                buffer,
                index,
                value,
            } => {
                let buffer = &kernel.buffers[buffer.0].name;
                format!("{buffer}[{}] = {};", expr(index), expr(value))
            }
            Stmt::Shared(array) => {
                let array = &kernel.shared_arrays[array.0];
                format!("threadgroup float {}[{}];", array.name, array.len)
            }
            Stmt::StoreShared {
                array,
                index,
                value,
            } => {
                let array = &kernel.shared_arrays[array.0].name;
                format!("{array}[{}] = {};", expr(index), expr(value))
            }
            Stmt::Barrier => "threadgroup_barrier(mem_flags::mem_threadgroup);".to_string(),
            Stmt::If { condition, body } => {
                let mut text = format!("if ({}) {{\n", expr(condition));
                write_block(kernel, body, indent + 1, &mut text);
                text + &margin + "}"
            }
            Stmt::For {
                index,
                end,
                steps,
                body,
            } => {
                let index = &kernel.vars[index.0];
                let end = expr(end);
                let (start, step) = match steps {
                    Some(steps) => (
                        expr(&steps.start),
                        format!("{index} += {}", expr(&steps.step)),
                    ),
                    None => ("0u".to_string(), format!("{index}++")),
                };
                let mut text =
                    format!("for (uint {index} = {start}; {index} < {end}; {step}) {{\n");
                write_block(kernel, body, indent + 1, &mut text);
                text + &margin + "}"
            }
        };
        *source += &format!("{margin}{text}\n");
    }
}

fn write_expr(kernel: &Kernel, id: ExprId) -> String {
    match &kernel.exprs[id.0] {
        ExprKind::GroupSize => "GROUP_SIZE".to_string(),
        ExprKind::Param(param) => format!("params.{}", kernel.params[*param]),
        ExprKind::Index(var) | ExprKind::Var(var) => kernel.vars[var.0].clone(),
        ExprKind::Add(x, y) => write_binary(kernel, id, *x, "+", *y),
        ExprKind::Mul(x, y) => write_binary(kernel, id, *x, "*", *y),
        ExprKind::Div(x, y) => write_binary(kernel, id, *x, "/", *y),
        ExprKind::Equal(x, value) => format!("{} == {value}u", write_expr(kernel, *x)),
    }
}

/// Write an expression with two operands, using parentheses only where they are needed to preserve
/// the order of operations.
fn write_binary(kernel: &Kernel, id: ExprId, x: ExprId, operator: &str, y: ExprId) -> String {
    let [precedence, x_precedence, y_precedence] =
        [id, x, y].map(|id| precedence(&kernel.exprs[id.0]));
    let [mut x, mut y] = [x, y].map(|id| write_expr(kernel, id));
    if x_precedence < precedence {
        x = format!("({x})");
    }
    // Operators are left-associative.
    if y_precedence <= precedence {
        y = format!("({y})");
    }
    format!("{x} {operator} {y}")
}

/// Return the precedence of an expression. Higher values bind more tightly.
fn precedence(expr: &ExprKind) -> u32 {
    match expr {
        ExprKind::Equal(..) => 0,
        ExprKind::Add(..) => 1,
        ExprKind::Mul(..) | ExprKind::Div(..) => 2,
        ExprKind::Index(_) | ExprKind::GroupSize | ExprKind::Param(_) | ExprKind::Var(_) => 3,
    }
}

#[cfg(test)]
mod tests {
    use crate::{Kernel, SubgroupNames, group_sum};

    #[test]
    fn test_statement_order() {
        let kernel = Kernel::record("products", |k| {
            let a = k.input("a");
            let b = k.input("b");
            let out1 = k.output("out1");
            let out2 = k.output("out2");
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
            let input = k.input("input");
            let output = k.output("output");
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
            let input = k.input("input");
            let output = k.output("output");
            let cols = k.param("cols");
            let [row, matrix] = k.group_position(["row", "matrix"]);
            let local = k.local_position("local");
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
            let output = k.output("output");
            let [a, b] = ["a", "b"].map(|name| k.input(name));
            let [row] = k.group_position(["row"]);
            let local = k.local_position("local");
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
    if (lane == 0u) {
        total_partials[subgroup] = total_partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sum = 0.0f;
    for (uint i = 0u; i < n_subgroups; i++) {
        const float partial = total_partials[i];
        total_sum += partial;
    }
    const float total = total_sum;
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
            let input = k.input("input");
            let [a, b] = ["a", "b"].map(|name| k.param(name));
            let [x, y, z] = k.thread_position(["x", "y", "z"]);
            k.let_("v0", input.load(x * a + y * b + z));
            k.let_("v1", input.load((x + y) * (a + b)));
            k.let_("v2", input.load(x + (y + z * (a * b))));
        });
        let source = kernel.to_metal();
        let expected = "
    const uint x = thread_position.x;
    const uint y = thread_position.y;
    const uint z = thread_position.z;
    const float v0 = input[x * params.a + y * params.b + z];
    const float v1 = input[(x + y) * (params.a + params.b)];
    const float v2 = input[x + (y + z * (params.a * params.b))];
}
";
        assert!(source.ends_with(expected), "{source}");
    }
}
