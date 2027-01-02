//! Translates kernels to the languages used by backends.
//!
//! Statements and expressions are almost the same in all languages. Each language has its own module
//! for the code around them, such as the kernel's arguments.

use crate::ir::{
    Array, BinaryFunction, Buffer, CompareOp, ElementType, ExprId, ExprKind, Function, ParamField,
    ParamType, ReduceOp, Source, Stmt,
};
use crate::kernel::Kernel;

pub(crate) mod cuda;
pub(crate) mod metal;
pub(crate) mod spirv;

/// Names which are used by the generated code in Metal or CUDA, in addition to those declared by
/// kernels.
const RESERVED_NAMES: [&str; 45] = [
    "GROUP_SIZE",
    "abs",
    "as_type",
    "atomic_int",
    "atomic_store_explicit",
    "blockDim",
    "blockIdx",
    "ceil",
    "ceilf",
    "exp",
    "expf",
    "fabsf",
    "floor",
    "floorf",
    "fma",
    "fmaf",
    "fmax",
    "fmaxf",
    "fmin",
    "fminf",
    "grid_index",
    "grid_size",
    "group_position",
    "local_position",
    "log",
    "logf",
    "max",
    "memory_order_relaxed",
    "min",
    "params",
    "pow",
    "powf",
    "rint",
    "rintf",
    "sqrt",
    "sqrtf",
    "subgroup_max",
    "subgroup_min",
    "subgroup_product",
    "subgroup_sum",
    "tanh",
    "tanhf",
    "threadIdx",
    "thread_position",
    "warpSize",
];

/// Keywords of C++, and keywords and types that Metal and CUDA add.
#[rustfmt::skip]
const KEYWORDS: [&str; 91] = [
    "alignas", "alignof", "and", "asm", "auto", "bfloat", "bool",
    "break", "case", "catch", "char", "class", "compl", "concept",
    "const", "constant", "consteval", "constexpr", "constinit", "continue", "decltype",
    "default", "delete", "device", "do", "double", "else", "enum",
    "explicit", "export", "extern", "false", "float", "for", "fragment",
    "friend", "goto", "half", "if", "inline", "int", "kernel",
    "long", "metal", "mutable", "namespace", "new", "noexcept", "not",
    "nullptr", "object", "operator", "or", "private", "protected", "ptrdiff_t",
    "public", "register", "requires", "return", "short", "signed", "size_t",
    "sizeof", "static", "struct", "switch", "template", "this", "thread",
    "threadgroup", "throw", "true", "try", "typedef", "typeid", "typename",
    "uchar", "uint", "uint3", "ulong", "union", "unsigned", "ushort",
    "using", "vertex", "virtual", "void", "volatile", "while", "xor",
];

/// Return the name to use in Metal and CUDA code for a name that a kernel declares.
///
/// This adds an underscore to names which have another meaning in either language. Different names
/// always have different results.
pub(crate) fn valid_name(name: &str) -> String {
    // Include names which already end with underscores, so that the result for `kernel` is not the
    // same as another name.
    let base = name.trim_end_matches('_');
    if RESERVED_NAMES.contains(&base) || KEYWORDS.contains(&base) {
        format!("{name}_")
    } else {
        name.to_string()
    }
}

/// Return a copy of a kernel where all names can be used in Metal and CUDA code. See
/// [`valid_name`].
fn with_valid_names(kernel: &Kernel) -> Kernel {
    let mut kernel = kernel.clone();
    let buffers = kernel.buffers.iter_mut().map(|buffer| &mut buffer.name);
    let shared_arrays = (kernel.shared_arrays.iter_mut()).map(|array| &mut array.name);
    let param_fields = (kernel.param_fields.iter_mut()).map(|field| &mut field.name);
    for name in (kernel.vars.iter_mut())
        .chain(buffers)
        .chain(shared_arrays)
        .chain(param_fields)
    {
        *name = valid_name(name);
    }
    for param in &mut kernel.params {
        // Elements of arrays have an index after the name.
        let name_len = param.find('[').unwrap_or(param.len());
        let name = valid_name(&param[..name_len]);
        param.replace_range(..name_len, &name);
    }
    kernel
}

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
                let Buffer {
                    name,
                    ty,
                    is_atomic,
                    ..
                } = &kernel.buffers[buffer.0];
                let element = format!("{name}[{}]", expr(index));
                let value = expr(value);
                // For CUDA, atomic outputs are declared as volatile instead.
                if *is_atomic && language == Language::Metal {
                    let value = match ty {
                        ElementType::F32 => format!("as_type<int>({value})"),
                        ElementType::I32 => value,
                    };
                    format!("atomic_store_explicit(&{element}, {value}, memory_order_relaxed);")
                } else {
                    format!("{element} = {value};")
                }
            }
            Stmt::Array(array) => {
                let Array { var, len } = &kernel.arrays[array.0];
                format!("float {}[{len}] = {{}};", kernel.vars[var.0])
            }
            Stmt::StoreArray {
                array,
                index,
                value,
            } => {
                let var = kernel.arrays[array.0].var;
                let name = &kernel.vars[var.0];
                format!("{name}[{}] = {};", expr(index), expr(value))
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
        ExprKind::Function(Function::Neg, x) => {
            let operand = write_expr(kernel, language, *x);
            // Don't write `--`, which is a different operator.
            if precedence(&kernel.exprs[x.0]) < PRIMARY || operand.starts_with('-') {
                format!("-({operand})")
            } else {
                format!("-{operand}")
            }
        }
        ExprKind::Function(function, x) => {
            let names = match function {
                Function::Abs => ["abs", "fabsf"],
                Function::Ceil => ["ceil", "ceilf"],
                Function::Exp => ["exp", "expf"],
                Function::Floor => ["floor", "floorf"],
                Function::Ln => ["log", "logf"],
                Function::Neg => unreachable!("negation is not a function"),
                Function::Round => ["rint", "rintf"],
                Function::Sqrt => ["sqrt", "sqrtf"],
                Function::Tanh => ["tanh", "tanhf"],
            };
            write_call(kernel, language, names, &[*x])
        }
        ExprKind::BinaryFunction(function, x, y) => {
            let names = match function {
                BinaryFunction::Max => ["max", "fmaxf"],
                BinaryFunction::Min => ["min", "fminf"],
                BinaryFunction::Pow => ["pow", "powf"],
            };
            write_call(kernel, language, names, &[*x, *y])
        }
        ExprKind::MulAdd(x, y, z) => write_call(kernel, language, ["fma", "fmaf"], &[*x, *y, *z]),
        ExprKind::And(x, y) => write_binary(kernel, language, id, *x, "&&", *y),
        ExprKind::Or(x, y) => write_binary(kernel, language, id, *x, "||", *y),
        ExprKind::Not(x) => {
            let operand = write_expr(kernel, language, *x);
            if precedence(&kernel.exprs[x.0]) < PRIMARY {
                format!("!({operand})")
            } else {
                format!("!{operand}")
            }
        }
        ExprKind::RoundToSigned(x) => {
            let x = write_expr(kernel, language, *x);
            let [min, max] = match language {
                Language::Metal => ["fmin", "fmax"],
                Language::Cuda => ["fminf", "fmaxf"],
            };
            // The result of converting a value which is out of range is undefined in C++. The upper
            // limit is the largest float which fits.
            format!("int({min}({max}({x}, -2147483648.0f), 2147483520.0f))")
        }
        ExprKind::AddSigned(x, y) | ExprKind::SubSigned(x, y) => {
            let operator = match kernel.exprs[id.0] {
                ExprKind::AddSigned(..) => "+",
                _ => "-",
            };
            let [x, y] = [x, y].map(|id| write_expr(kernel, language, *id));
            // Use unsigned integers, because overflow of signed ones is undefined in C++.
            format!("int(uint({x}) {operator} uint({y}))")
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

/// Write a call of a function, given its names in Metal and CUDA.
fn write_call(
    kernel: &Kernel,
    language: Language,
    [metal, cuda]: [&str; 2],
    args: &[ExprId],
) -> String {
    let function = match language {
        Language::Metal => metal,
        Language::Cuda => cuda,
    };
    let args: Vec<_> = (args.iter())
        .map(|arg| write_expr(kernel, language, *arg))
        .collect();
    format!("{function}({})", args.join(", "))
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

/// Precedence of expressions which never need parentheses as an operand.
const PRIMARY: u32 = 6;

/// Return the precedence of an expression. Higher values bind more tightly.
fn precedence(expr: &ExprKind) -> u32 {
    match expr {
        ExprKind::Select { .. } => 0,
        ExprKind::Or(..) => 1,
        ExprKind::And(..) => 2,
        ExprKind::Compare(..) | ExprKind::CompareValues(..) => 3,
        ExprKind::Add(..) | ExprKind::Sub(..) => 4,
        ExprKind::Mul(..)
        | ExprKind::Div(..)
        | ExprKind::DivInteger(..)
        | ExprKind::RemInteger(..) => 5,
        ExprKind::Index(_)
        | ExprKind::Named(..)
        | ExprKind::GroupSize
        | ExprKind::Param(_)
        | ExprKind::FloatParam(_)
        | ExprKind::AddSigned(..)
        | ExprKind::SubSigned(..)
        | ExprKind::ToFloat(_)
        | ExprKind::ToSigned(_)
        | ExprKind::RoundToSigned(_)
        | ExprKind::Not(_)
        | ExprKind::ClampIndex { .. }
        | ExprKind::SignedInteger(_)
        | ExprKind::Constant(_)
        | ExprKind::Integer(_)
        | ExprKind::Var(..)
        | ExprKind::Function(..)
        | ExprKind::BinaryFunction(..)
        | ExprKind::MulAdd(..) => PRIMARY,
    }
}

#[cfg(test)]
mod tests {
    use crate::{Builder, Element, Kernel};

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
    fn test_functions() {
        let kernel = Kernel::record("functions", |k| {
            let input = k.named_input("input");
            let output = k.output();
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", input.load(i));
            let y = k.let_unique("x", -x * -(x + 1.0) - -(-x));
            let z = k.let_unique("x", x.floor().max(y.ceil()).min(x.round()));
            let w = k.let_("w", x.mul_add(y, -1.0).pow(z.tanh()));
            let is_valid = x.less_than(y).and(z.equals(w));
            output.store(i, is_valid.select(w, 0.0));
        });
        let metal = "
    const float x = input[i];
    const float x2 = -x * -(x + 1.0f) - -(-x);
    const float x3 = min(max(floor(x), ceil(x2)), rint(x));
    const float w = pow(fma(x, x2, -1.0f), tanh(min(max(x3, -20.0f), 20.0f)));
    output[i] = x < x2 && x3 == w ? w : 0.0f;
}
";
        let cuda = (metal.replace("min(", "fminf(").replace("max(", "fmaxf("))
            .replace("floor(", "floorf(")
            .replace("ceil(", "ceilf(")
            .replace("rint(", "rintf(")
            .replace("pow(", "powf(")
            .replace("fma(", "fmaf(")
            .replace("tanh(", "tanhf(");
        for (source, expected) in [
            (kernel.to_metal(), metal.to_string()),
            (kernel.to_cuda(), cuda),
        ] {
            assert!(source.ends_with(&expected), "{source}");
        }
    }

    #[test]
    fn test_conditions() {
        let kernel = Kernel::record("conditions", |k| {
            let input = k.named_input("input");
            let output = k.output();
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", input.load(i));
            let y = k.let_("y", x.to_i32());
            let is_nan = !x.equals(x);
            let is_small = y.less_than(4).and(y.greater_than(-4).or(!is_nan));
            output.store(i, is_small.to_i32());
        });
        let metal = "
    const float x = input[i];
    const int y = int(fmin(fmax(x, -2147483648.0f), 2147483520.0f));
    output[i] = int(y < 4 && (y > -4 || !!(x == x)));
}
";
        let cuda = metal.replace("fmin(", "fminf(").replace("fmax(", "fmaxf(");
        for (source, expected) in [
            (kernel.to_metal(), metal.to_string()),
            (kernel.to_cuda(), cuda),
        ] {
            assert!(source.ends_with(&expected), "{source}");
        }
    }

    #[test]
    fn test_signed_arithmetic() {
        let kernel = Kernel::record("signed_arithmetic", |k| {
            let input = k.named_typed_input::<i32>("input");
            let output = k.output();
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", input.load(i));
            output.store(i, x.less_than(0).select(x + 8, x - 1 - x));
        });
        let body = "
    const int x = input[i];
    output[i] = x < 0 ? int(uint(x) + uint(8)) : int(uint(int(uint(x) - uint(1))) - uint(x));
}
";
        for source in [kernel.to_metal(), kernel.to_cuda()] {
            assert!(source.ends_with(body), "{source}");
        }
    }

    #[test]
    fn test_atomic_output() {
        fn record<T: Element>(k: Builder) {
            let indices = k.named_typed_input::<i32>("indices");
            let input = k.named_typed_input::<T>("input");
            let output = k.atomic_output();
            let [i] = k.thread_position(["i"]);
            let index = k.let_("index", indices.load(i));
            let x = k.let_("x", input.load(i));
            output.store(index.clamp_index(8), x);
        }
        let floats = Kernel::record("scatter", record::<f32>);
        let ints = Kernel::record("scatter", record::<i32>);

        let source = floats.to_metal();
        assert!(source.contains("    device atomic_int* output [[buffer(2)]]"));
        let store = "
    atomic_store_explicit(&output[min(uint(index), 8u - 1u)], as_type<int>(x), memory_order_relaxed);
}
";
        assert!(source.ends_with(store), "{source}");
        let source = ints.to_metal();
        assert!(source.contains("    device atomic_int* output [[buffer(2)]]"));
        let store = store.replace("as_type<int>(x)", "x");
        assert!(source.ends_with(&store), "{source}");

        let store = "\n    output[min(uint(index), 8u - 1u)] = x;\n}\n";
        for (kernel, ty) in [(floats, "float"), (ints, "int")] {
            let source = kernel.to_cuda();
            assert!(source.contains(&format!("    volatile {ty}* output")));
            assert!(source.ends_with(store), "{source}");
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
