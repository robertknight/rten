//! Translates kernels to Metal.

use crate::ir::{ExprId, ExprKind, Stmt};
use crate::kernel::Kernel;

/// Names which are used by the generated code, in addition to those declared by kernels.
pub(crate) const RESERVED_NAMES: [&str; 3] = ["Params", "params", "thread_position"];

/// Implements [`Kernel::to_metal`].
pub(crate) fn write_kernel(kernel: &Kernel) -> String {
    let mut source = "#include <metal_stdlib>\nusing namespace metal;\n\n".to_string();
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
    let mut body = Vec::new();
    match kernel.thread_position.as_slice() {
        [] => {}
        [name] => args.push(format!("uint {name} [[thread_position_in_grid]]")),
        names => {
            args.push(format!(
                "uint{} thread_position [[thread_position_in_grid]]",
                names.len()
            ));
            for (name, field) in names.iter().zip(["x", "y", "z"]) {
                body.push(format!("const uint {name} = thread_position.{field};"));
            }
        }
    }
    body.extend(kernel.body.iter().map(|stmt| write_stmt(kernel, stmt)));

    source += &format!(
        "kernel void {}(\n    {}\n) {{\n",
        kernel.name,
        args.join(",\n    ")
    );
    for stmt in body {
        source += &format!("    {stmt}\n");
    }
    source += "}\n";
    source
}

fn write_stmt(kernel: &Kernel, stmt: &Stmt) -> String {
    match stmt {
        Stmt::Load { var, buffer, index } => {
            let buffer = &kernel.buffers[buffer.0].name;
            format!(
                "const float {var} = {buffer}[{}];",
                write_expr(kernel, *index)
            )
        }
        Stmt::Store {
            buffer,
            index,
            value,
        } => {
            let buffer = &kernel.buffers[buffer.0].name;
            let [index, value] = [index, value].map(|id| write_expr(kernel, *id));
            format!("{buffer}[{index}] = {value};")
        }
    }
}

fn write_expr(kernel: &Kernel, id: ExprId) -> String {
    match &kernel.exprs[id.0] {
        ExprKind::ThreadPosition(dim) => kernel.thread_position[*dim].clone(),
        ExprKind::Param(param) => format!("params.{}", kernel.params[*param]),
        ExprKind::Var(name) => name.clone(),
        ExprKind::Add(x, y) => write_binary(kernel, id, *x, "+", *y),
        ExprKind::Mul(x, y) => write_binary(kernel, id, *x, "*", *y),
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
        ExprKind::Add(..) => 0,
        ExprKind::Mul(..) => 1,
        ExprKind::ThreadPosition(_) | ExprKind::Param(_) | ExprKind::Var(_) => 2,
    }
}

#[cfg(test)]
mod tests {
    use crate::Kernel;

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
