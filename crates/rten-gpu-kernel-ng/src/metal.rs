//! Translates kernels to Metal.

use crate::ir::{ExprId, ExprKind, Stmt};
use crate::kernel::Kernel;

/// Implements [`Kernel::to_metal`].
pub(crate) fn write_kernel(kernel: &Kernel) -> String {
    let mut args = Vec::new();
    for (i, buffer) in kernel.buffers.iter().enumerate() {
        let qualifier = if buffer.is_output { "" } else { "const " };
        let name = &buffer.name;
        args.push(format!(
            "    {qualifier}device float* {name} [[buffer({i})]]"
        ));
    }
    if let Some(name) = &kernel.thread_position {
        args.push(format!("    uint {name} [[thread_position_in_grid]]"));
    }
    let body: String = (kernel.body.iter())
        .map(|stmt| format!("    {}\n", write_stmt(kernel, stmt)))
        .collect();
    format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\nkernel void {}(\n{}\n) {{\n{body}}}\n",
        kernel.name,
        args.join(",\n"),
    )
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
        ExprKind::ThreadPosition => {
            let name = kernel.thread_position.as_ref();
            name.expect("thread position is not declared").clone()
        }
        ExprKind::Var(name) => name.clone(),
        ExprKind::Mul(x, y) => {
            let [lhs, rhs] = [x, y].map(|id| write_expr(kernel, *id));
            // Multiplication is left-associative, so only the right operand needs parentheses.
            match kernel.exprs[y.0] {
                ExprKind::Mul(..) => format!("{lhs} * ({rhs})"),
                _ => format!("{lhs} * {rhs}"),
            }
        }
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
            let i = k.thread_position("i");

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
}
