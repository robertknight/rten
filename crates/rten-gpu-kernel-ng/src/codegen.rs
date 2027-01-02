//! Translates kernels to the languages used by backends.
//!
//! Statements and expressions are almost the same in all languages. Each language has its own module
//! for the code around them, such as the kernel's arguments.

use crate::ir::{ExprId, ExprKind, Source, Stmt};
use crate::kernel::Kernel;

pub(crate) mod cuda;
pub(crate) mod metal;

/// Names which are used by the generated code in any language, in addition to those declared by
/// kernels.
pub(crate) const RESERVED_NAMES: [&str; 12] = [
    "GROUP_SIZE",
    "Params",
    "blockDim",
    "blockIdx",
    "grid_index",
    "grid_size",
    "group_position",
    "params",
    "subgroup_sum",
    "threadIdx",
    "thread_position",
    "warpSize",
];

#[derive(Copy, Clone, Debug, PartialEq)]
enum Language {
    Metal,
    Cuda,
}

/// Return the definition of a struct containing the kernel's parameters, or an empty string if it
/// doesn't have any.
fn params_struct(kernel: &Kernel) -> String {
    if kernel.params.is_empty() {
        return String::new();
    }
    let fields: String = (kernel.params.iter())
        .map(|name| format!("    uint {name};\n"))
        .collect();
    format!("struct Params {{\n{fields}}};\n\n")
}

/// Write a list of statements.
fn write_block(
    kernel: &Kernel,
    language: Language,
    block: &[Stmt],
    indent: usize,
    source: &mut String,
) {
    let margin = "    ".repeat(indent);
    let expr = |id: &ExprId| write_expr(kernel, language, *id);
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
                    Source::SubgroupSum(value) => {
                        let function = match language {
                            Language::Metal => "simd_sum",
                            Language::Cuda => "subgroup_sum",
                        };
                        format!("{function}({})", expr(value))
                    }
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
                let qualifier = match language {
                    Language::Metal => "threadgroup",
                    Language::Cuda => "__shared__",
                };
                format!("{qualifier} float {}[{}];", array.name, array.len)
            }
            Stmt::StoreShared {
                array,
                index,
                value,
            } => {
                let array = &kernel.shared_arrays[array.0].name;
                format!("{array}[{}] = {};", expr(index), expr(value))
            }
            Stmt::Barrier => match language {
                Language::Metal => "threadgroup_barrier(mem_flags::mem_threadgroup);".to_string(),
                Language::Cuda => "__syncthreads();".to_string(),
            },
            Stmt::If { condition, body } => {
                let mut text = format!("if ({}) {{\n", expr(condition));
                write_block(kernel, language, body, indent + 1, &mut text);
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
                write_block(kernel, language, body, indent + 1, &mut text);
                text + &margin + "}"
            }
        };
        *source += &format!("{margin}{text}\n");
    }
}

fn write_expr(kernel: &Kernel, language: Language, id: ExprId) -> String {
    match &kernel.exprs[id.0] {
        ExprKind::GroupSize => match language {
            Language::Metal => "GROUP_SIZE".to_string(),
            Language::Cuda => "blockDim.x".to_string(),
        },
        ExprKind::Param(param) => format!("params.{}", kernel.params[*param]),
        ExprKind::Index(var) | ExprKind::Var(var) => kernel.vars[var.0].clone(),
        ExprKind::Add(x, y) => write_binary(kernel, language, id, *x, "+", *y),
        ExprKind::Mul(x, y) => write_binary(kernel, language, id, *x, "*", *y),
        ExprKind::Div(x, y) => write_binary(kernel, language, id, *x, "/", *y),
        ExprKind::Equal(x, value) => format!("{} == {value}u", write_expr(kernel, language, *x)),
    }
}

/// Write an expression with two operands, using parentheses only where they are needed to preserve
/// the order of operations.
fn write_binary(
    kernel: &Kernel,
    language: Language,
    id: ExprId,
    x: ExprId,
    operator: &str,
    y: ExprId,
) -> String {
    let [precedence, x_precedence, y_precedence] =
        [id, x, y].map(|id| precedence(&kernel.exprs[id.0]));
    let [mut x, mut y] = [x, y].map(|id| write_expr(kernel, language, id));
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
