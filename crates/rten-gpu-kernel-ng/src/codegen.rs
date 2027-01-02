//! Translates kernels to the languages used by backends.
//!
//! Statements and expressions are almost the same in all languages. Each language has its own module
//! for the code around them, such as the kernel's arguments.

use crate::ir::{
    Array, CompareOp, ElementType, ExprId, ExprKind, Function, ParamField, ParamType, ReduceOp,
    Source, Stmt,
};
use crate::kernel::Kernel;

pub(crate) mod cuda;
pub(crate) mod metal;
pub(crate) mod spirv;

/// Names which are used by the generated code in any language, in addition to those declared by
/// kernels.
pub(crate) const RESERVED_NAMES: [&str; 27] = [
    "GROUP_SIZE",
    "abs",
    "blockDim",
    "blockIdx",
    "exp",
    "expf",
    "fabsf",
    "fmaxf",
    "fminf",
    "grid_index",
    "grid_size",
    "group_position",
    "local_position",
    "log",
    "logf",
    "max",
    "min",
    "params",
    "sqrt",
    "sqrtf",
    "subgroup_max",
    "subgroup_min",
    "subgroup_product",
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
    let fields: String = (kernel.param_fields.iter())
        .map(|ParamField { name, ty, len }| {
            let ty = match ty {
                ParamType::Float => "float",
                ParamType::Integer => "uint",
            };
            let len = len.map_or(String::new(), |len| format!("[{len}]"));
            format!("    {ty} {name}{len};\n")
        })
        .collect();
    format!("struct {} {{\n{fields}}};\n\n", kernel.params_name)
}

/// Return the name of a type.
fn element_type(ty: ElementType) -> &'static str {
    match ty {
        ElementType::F32 => "float",
        ElementType::I32 => "int",
    }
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
            Stmt::Let { var, ty, value } => {
                let value = match value {
                    Source::Buffer { buffer, index } => {
                        format!("{}[{}]", kernel.buffers[buffer.0].name, expr(index))
                    }
                    Source::Shared { array, index } => {
                        format!("{}[{}]", kernel.shared_arrays[array.0].name, expr(index))
                    }
                    Source::Array { array, index } => {
                        let var = kernel.arrays[array.0].var;
                        format!("{}[{}]", kernel.vars[var.0], expr(index))
                    }
                    Source::Var(var) => kernel.vars[var.0].clone(),
                    Source::SubgroupReduce(op, value) => {
                        let function = match (op, language) {
                            (ReduceOp::Sum, Language::Metal) => "simd_sum",
                            (ReduceOp::Sum, Language::Cuda) => "subgroup_sum",
                            (ReduceOp::Product, Language::Metal) => "simd_product",
                            (ReduceOp::Product, Language::Cuda) => "subgroup_product",
                            (ReduceOp::Min, Language::Metal) => "simd_min",
                            (ReduceOp::Min, Language::Cuda) => "subgroup_min",
                            (ReduceOp::Max, Language::Metal) => "simd_max",
                            (ReduceOp::Max, Language::Cuda) => "subgroup_max",
                        };
                        format!("{function}({})", expr(value))
                    }
                };
                let ty = element_type(*ty);
                format!("const {ty} {} = {value};", kernel.vars[var.0])
            }
            Stmt::LetInteger { var, value } => {
                format!("const uint {} = {};", kernel.vars[var.0], expr(value))
            }
            Stmt::LetElement { var, ty, value } => {
                let ty = element_type(*ty);
                format!("const {ty} {} = {};", kernel.vars[var.0], expr(value))
            }
            Stmt::Var { var, ty, initial } => {
                let ty = element_type(*ty);
                format!("{ty} {} = {};", kernel.vars[var.0], expr(initial))
            }
            Stmt::Assign { var, value } => {
                format!("{} = {};", kernel.vars[var.0], expr(value))
            }
            Stmt::Update { var, ty, op, value } => {
                let var = &kernel.vars[var.0];
                let value = expr(value);
                // `fminf` and `fmaxf` return the other value if one is NaN.
                let is_cuda_float = language == Language::Cuda && *ty == ElementType::F32;
                match op {
                    ReduceOp::Sum => format!("{var} += {value};"),
                    ReduceOp::Product => format!("{var} *= {value};"),
                    ReduceOp::Min if !is_cuda_float => format!("{var} = min({var}, {value});"),
                    ReduceOp::Min => format!("{var} = fminf({var}, {value});"),
                    ReduceOp::Max if !is_cuda_float => format!("{var} = max({var}, {value});"),
                    ReduceOp::Max => format!("{var} = fmaxf({var}, {value});"),
                }
            }
            Stmt::Store {
                buffer,
                index,
                value,
            } => {
                let buffer = &kernel.buffers[buffer.0].name;
                format!("{buffer}[{}] = {};", expr(index), expr(value))
            }
            Stmt::Array(array) => {
                let Array { var, len } = &kernel.arrays[array.0];
                format!("float {}[{len}] = {{}};", kernel.vars[var.0])
            }
            Stmt::AddAssignArray {
                array,
                index,
                value,
            } => {
                let var = kernel.arrays[array.0].var;
                format!(
                    "{}[{}] += {};",
                    kernel.vars[var.0],
                    expr(index),
                    expr(value)
                )
            }
            Stmt::Shared(array) => {
                let array = &kernel.shared_arrays[array.0];
                let qualifier = match language {
                    Language::Metal => "threadgroup",
                    Language::Cuda => "__shared__",
                };
                let ty = element_type(array.ty);
                format!("{qualifier} {ty} {}[{}];", array.name, array.len)
            }
            Stmt::StoreShared {
                array,
                index,
                value,
                ..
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
        ExprKind::Constant(value) => format!("{value:?}f"),
        ExprKind::Integer(value) => format!("{value}u"),
        // The digits of `i32::MIN` are too large for an `int`.
        ExprKind::SignedInteger(i32::MIN) => format!("({} - 1)", i32::MIN + 1),
        ExprKind::SignedInteger(value) => value.to_string(),
        ExprKind::Param(param) | ExprKind::FloatParam(param) => {
            format!("params.{}", kernel.params[*param])
        }
        ExprKind::Index(var) | ExprKind::Named(var, _) | ExprKind::Var(var, _) => {
            kernel.vars[var.0].clone()
        }
        ExprKind::Add(x, y) => write_binary(kernel, language, id, *x, "+", *y),
        ExprKind::Sub(x, y) => write_binary(kernel, language, id, *x, "-", *y),
        ExprKind::Mul(x, y) => write_binary(kernel, language, id, *x, "*", *y),
        ExprKind::Div(x, y) | ExprKind::DivInteger(x, y) => {
            write_binary(kernel, language, id, *x, "/", *y)
        }
        ExprKind::RemInteger(x, y) => write_binary(kernel, language, id, *x, "%", *y),
        ExprKind::Function(function, x) => {
            let function = match (function, language) {
                (Function::Abs, Language::Metal) => "abs",
                (Function::Abs, Language::Cuda) => "fabsf",
                (Function::Exp, Language::Metal) => "exp",
                (Function::Exp, Language::Cuda) => "expf",
                (Function::Ln, Language::Metal) => "log",
                (Function::Ln, Language::Cuda) => "logf",
                (Function::Sqrt, Language::Metal) => "sqrt",
                (Function::Sqrt, Language::Cuda) => "sqrtf",
            };
            format!("{function}({})", write_expr(kernel, language, *x))
        }
        ExprKind::ClampIndex { value, size } => {
            let [value, size] = [value, size].map(|id| write_expr(kernel, language, *id));
            format!("min(uint({value}), {size} - 1u)")
        }
        ExprKind::ToSigned(x) => format!("int({})", write_expr(kernel, language, *x)),
        ExprKind::ToFloat(x) => format!("float({})", write_expr(kernel, language, *x)),
        ExprKind::Compare(op, x, y) | ExprKind::CompareValues(op, x, y) => {
            let operator = match op {
                CompareOp::Equal => "==",
                CompareOp::Greater => ">",
                CompareOp::Less => "<",
            };
            write_binary(kernel, language, id, *x, operator, *y)
        }
        ExprKind::Select {
            condition,
            if_true,
            if_false,
        } => {
            let [condition, if_true, if_false] =
                [condition, if_true, if_false].map(|id| write_expr(kernel, language, *id));
            format!("{condition} ? {if_true} : {if_false}")
        }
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
        ExprKind::Select { .. } => 0,
        ExprKind::Compare(..) | ExprKind::CompareValues(..) => 1,
        ExprKind::Add(..) | ExprKind::Sub(..) => 2,
        ExprKind::Mul(..)
        | ExprKind::Div(..)
        | ExprKind::DivInteger(..)
        | ExprKind::RemInteger(..) => 3,
        ExprKind::Index(_)
        | ExprKind::Named(..)
        | ExprKind::GroupSize
        | ExprKind::Param(_)
        | ExprKind::FloatParam(_)
        | ExprKind::ToFloat(_)
        | ExprKind::ToSigned(_)
        | ExprKind::ClampIndex { .. }
        | ExprKind::SignedInteger(_)
        | ExprKind::Constant(_)
        | ExprKind::Integer(_)
        | ExprKind::Var(..)
        | ExprKind::Function(..) => 4,
    }
}

#[cfg(test)]
mod tests {
    use crate::Kernel;

    #[test]
    fn test_math() {
        let kernel = Kernel::record("math", |k| {
            let [a, b] = ["a", "b"].map(|name| k.named_input(name));
            let output = k.output();
            let [local] = k.local_position(["local"]);
            let x = k.let_("x", a.load(local));
            let y = k.let_("y", b.load(local));
            let highest = k.var("highest", f32::MIN);
            highest.max_assign(x - (y - x));
            let z = k.let_("z", highest.get());
            let w = k.let_("w", k.subgroup_max(z));
            output.store(local, (x - y).exp() * w);
            highest.min_assign(x.abs());
            highest.mul_assign(x - y);
            k.let_("lowest", k.subgroup_min(y.sqrt()));
            k.let_("product", k.subgroup_product(x));
            let is_valid = (x + y).greater_than(0.0);
            let result = is_valid.select((x + y).ln(), x.equals(y).select(0.0, w)) - w;
            k.if_(x.less_than(y), || highest.set(result));
        });
        let metal = "
    const float x = a[local];
    const float y = b[local];
    float highest = -3.4028235e38f;
    highest = max(highest, x - (y - x));
    const float z = highest;
    const float w = simd_max(z);
    output[local] = exp(x - y) * w;
    highest = min(highest, abs(x));
    highest *= x - y;
    const float lowest = simd_min(sqrt(y));
    const float product = simd_product(x);
    if (x < y) {
        highest = (x + y > 0.0f ? log(x + y) : x == y ? 0.0f : w) - w;
    }
}
";
        let cuda = metal
            .replace(" max(", " fmaxf(")
            .replace(" min(", " fminf(")
            .replace("simd_", "subgroup_")
            .replace("abs(", "fabsf(")
            .replace("sqrt(", "sqrtf(")
            .replace("exp(", "expf(")
            .replace("log(", "logf(");
        for (source, expected) in [
            (kernel.to_metal(), metal.to_string()),
            (kernel.to_cuda(), cuda),
        ] {
            assert!(source.ends_with(&expected), "{source}");
        }
    }

    #[test]
    fn test_integers() {
        let kernel = Kernel::record("integers", |k| {
            let indices = k.named_typed_input::<i32>("indices");
            let output = k.output();
            let [local] = k.local_position(["local"]);
            let shared = k.shared_array("shared", 4);
            let index = k.let_("index", indices.load(local)).clamp_index(8);
            let value = k.let_("value", (index + local).to_i32());
            shared.store(local, value);
            let lowest = k.var("lowest", i32::MIN);
            lowest.min_assign(-3);
            lowest.max_assign(value);
            let result = k.let_("result", k.subgroup_min(lowest));
            output.store(local, result);
        });
        let metal = "
    threadgroup int shared[4];
    const int index = indices[local];
    const int value = int(min(uint(index), 8u - 1u) + local);
    shared[local] = value;
    int lowest = (-2147483647 - 1);
    lowest = min(lowest, -3);
    lowest = max(lowest, value);
    const int result = simd_min(lowest);
    output[local] = result;
}
";
        let cuda = (metal.replace("threadgroup", "__shared__")).replace("simd_min", "subgroup_min");
        let sources = [
            (kernel.to_metal(), metal, "    device int* output"),
            (kernel.to_cuda(), &cuda, "    int* output\n"),
        ];
        for (source, body, output) in sources {
            assert!(source.ends_with(body), "{source}");
            assert!(source.contains(output), "{source}");
        }
        let function = "
__device__ int subgroup_min(int value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = min(value, __shfl_xor_sync(0xffffffffu, value, offset));
";
        assert!(kernel.to_cuda().contains(function));
    }
}
