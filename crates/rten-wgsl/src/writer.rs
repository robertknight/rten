//! Writes kernels in languages based on C.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use naga::proc::TypeResolution;
use naga::valid::FunctionInfo;
use naga::{
    AddressSpace, Barrier, BinaryOperator, Binding, Block, BuiltIn, CollectiveOperation,
    Expression, Function, GlobalVariable, Handle, Literal, LocalVariable, MathFunction, Module,
    Scalar, Statement, StorageAccess, SubgroupOperation, SwitchCase, SwitchValue, Type, TypeInner,
    UnaryOperator, VectorSize,
};

use crate::{Kernel, Language};

type Result<T> = std::result::Result<T, String>;

/// Names which have a meaning in at least one of the languages, or are used by
/// generated code.
const RESERVED_NAMES: [&str; 14] = [
    "buffer",
    "constant",
    "device",
    "grid",
    "half",
    "input",
    "kernel",
    "output",
    "sample",
    "shared",
    "thread",
    "threadgroup",
    "uniform",
    "variant",
];

/// Number of threads in each subgroup in Metal and CUDA.
const SUBGROUP_SIZE: u32 = 32;

/// Precedence of operators. Larger values bind more tightly.
mod precedence {
    pub const TERNARY: u8 = 0;
    pub const UNARY: u8 = 11;
    pub const PRIMARY: u8 = 12;
}

/// Source code for an expression.
struct Source {
    code: String,
    precedence: u8,
}

impl Source {
    fn primary(code: impl Into<String>) -> Source {
        Source {
            code: code.into(),
            precedence: precedence::PRIMARY,
        }
    }

    /// Return the source, with parentheses if its precedence is less than `min`.
    fn with_precedence(self, min: u8) -> String {
        if self.precedence < min {
            format!("({})", self.code)
        } else {
            self.code
        }
    }
}

pub fn write_kernel(kernel: &Kernel, language: Language) -> Result<String> {
    let module = &kernel.module;
    let mut out = String::new();

    // Functions refer to these, so they must be declared first.
    if language == Language::Glsl {
        let mut starts = String::new();
        out += "\n";
        for (i, buffer) in kernel.buffers.iter().enumerate() {
            let name = module.global_variables[*buffer].name.as_deref();
            let name = name.unwrap_or_default();
            let ty = kernel.buffer_type(*buffer)?;
            writeln!(out, "BUFFER({i}, {ty}, {name});").unwrap();
            // Upper case prevents conflicts with variables in the kernel.
            writeln!(starts, "    uint START_{name};").unwrap();
        }
        out += "layout(push_constant, scalar) uniform Push {\n";
        out += &starts;
        let name = module.global_variables[kernel.params].name.as_deref();
        let ty = kernel.params_type()?;
        writeln!(out, "    {ty} {};", name.unwrap_or_default()).unwrap();
        out += "    uvec3 grid;\n};\n";
    }
    // Threadgroup memory is passed as an argument in Metal.
    if language != Language::Metal {
        for (handle, var) in module.global_variables.iter() {
            if var.space == AddressSpace::WorkGroup {
                let qualifier = match language {
                    Language::Cuda => "static __shared__",
                    _ => "shared",
                };
                let declaration = declare_array(kernel, handle)?;
                write!(out, "\n{qualifier} {declaration};\n").unwrap();
            }
        }
    }
    for (handle, function) in module.functions.iter() {
        let writer = FunctionWriter::new(kernel, language, function, &kernel.info[handle])?;
        out += &writer.write_function()?;
    }
    let function = &module.entry_points[0].function;
    let info = kernel.info.get_entry_point(0);
    let writer = FunctionWriter::new(kernel, language, function, info)?;
    out += &writer.write_entry_point()?;
    Ok(out)
}

/// Add the kernel's name to the name of a function or variable, so that it is unique
/// when kernels are compiled together.
fn global_name(kernel: &Kernel, name: &Option<String>) -> String {
    format!("{}_{}", kernel.name(), name.as_deref().unwrap_or_default())
}

/// Return the declaration of an array in workgroup memory.
fn declare_array(kernel: &Kernel, var: Handle<GlobalVariable>) -> Result<String> {
    let var = &kernel.module.global_variables[var];
    match float_array_len(&kernel.module, var.ty) {
        Some(len) => Ok(format!("float {}[{len}]", global_name(kernel, &var.name))),
        None => Err(format!("unsupported type for variable {:?}", var.name)),
    }
}

/// Return the length of a type if it is an array of floats with a constant length.
fn float_array_len(module: &Module, ty: Handle<Type>) -> Option<u32> {
    match module.types[ty].inner {
        TypeInner::Array {
            base,
            size: naga::ArraySize::Constant(size),
            ..
        } if module.types[base].inner == TypeInner::Scalar(Scalar::F32) => Some(size.get()),
        _ => None,
    }
}

fn write_literal(literal: Literal) -> Result<Source> {
    let (code, is_negative) = match literal {
        Literal::F32(value) => (format!("{value:?}f"), value.is_sign_negative()),
        Literal::U32(value) => (format!("{value}u"), false),
        Literal::I32(value) if value != i32::MIN => (value.to_string(), value < 0),
        Literal::Bool(value) => (value.to_string(), false),
        _ => return Err(format!("unsupported literal {literal:?}")),
    };
    Ok(Source {
        code,
        precedence: if is_negative {
            precedence::UNARY
        } else {
            precedence::PRIMARY
        },
    })
}

/// Return an operator and its precedence.
fn binary_operator(op: BinaryOperator) -> (&'static str, u8) {
    match op {
        BinaryOperator::LogicalOr => ("||", 1),
        BinaryOperator::LogicalAnd => ("&&", 2),
        BinaryOperator::InclusiveOr => ("|", 3),
        BinaryOperator::ExclusiveOr => ("^", 4),
        BinaryOperator::And => ("&", 5),
        BinaryOperator::Equal => ("==", 6),
        BinaryOperator::NotEqual => ("!=", 6),
        BinaryOperator::Less => ("<", 7),
        BinaryOperator::LessEqual => ("<=", 7),
        BinaryOperator::Greater => (">", 7),
        BinaryOperator::GreaterEqual => (">=", 7),
        BinaryOperator::ShiftLeft => ("<<", 8),
        BinaryOperator::ShiftRight => (">>", 8),
        BinaryOperator::Add => ("+", 9),
        BinaryOperator::Subtract => ("-", 9),
        BinaryOperator::Multiply => ("*", 10),
        BinaryOperator::Divide => ("/", 10),
        BinaryOperator::Modulo => ("%", 10),
    }
}

/// Return the name of a built-in function.
fn math_function(fun: MathFunction, language: Language, is_float: bool) -> Option<&'static str> {
    // These are the names in most languages, and for floats in CUDA.
    let (name, cuda_name) = match fun {
        MathFunction::Max => ("max", "fmaxf"),
        MathFunction::Min => ("min", "fminf"),
        _ if !is_float => return None,
        MathFunction::Abs => ("abs", "fabsf"),
        MathFunction::Ceil => ("ceil", "ceilf"),
        MathFunction::Exp => ("exp", "expf"),
        MathFunction::Floor => ("floor", "floorf"),
        MathFunction::Fma => ("fma", "fmaf"),
        MathFunction::Log => ("log", "logf"),
        MathFunction::Pow => ("pow", "powf"),
        MathFunction::Round if language == Language::Metal => ("rint", ""),
        MathFunction::Round => ("roundEven", "rintf"),
        MathFunction::Sqrt => ("sqrt", "sqrtf"),
        MathFunction::Tanh => ("tanh", "tanhf"),
        _ => return None,
    };
    Some(if language == Language::Cuda && is_float {
        cuda_name
    } else {
        name
    })
}

/// Return the expressions which an expression uses.
fn operands(expr: &Expression) -> Result<Vec<Handle<Expression>>> {
    Ok(match *expr {
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_)
        | Expression::CallResult(_)
        | Expression::SubgroupOperationResult { .. } => vec![],
        Expression::Access { base, index } => vec![base, index],
        Expression::AccessIndex { base, .. } => vec![base],
        Expression::Load { pointer } => vec![pointer],
        Expression::Unary { expr, .. } | Expression::As { expr, .. } => vec![expr],
        Expression::Binary { left, right, .. } => vec![left, right],
        Expression::Select {
            condition,
            accept,
            reject,
        } => vec![condition, accept, reject],
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => [Some(arg), arg1, arg2, arg3]
            .into_iter()
            .flatten()
            .collect(),
        _ => return Err(format!("unsupported expression {expr:?}")),
    })
}

/// Return the expressions which are used by a statement, excluding nested statements.
fn statement_operands(statement: &Statement) -> Vec<Handle<Expression>> {
    match statement {
        Statement::If { condition, .. } => vec![*condition],
        Statement::Switch { selector, .. } => vec![*selector],
        Statement::Return { value } => value.iter().copied().collect(),
        Statement::Store { pointer, value } => vec![*pointer, *value],
        Statement::Call { arguments, .. } => arguments.clone(),
        Statement::SubgroupCollectiveOperation { argument, .. } => vec![*argument],
        // Other statements are not supported or don't have any.
        _ => vec![],
    }
}

/// Count the number of times that each expression is used by statements.
fn count_statement_uses(block: &Block, uses: &mut HashMap<Handle<Expression>, usize>) {
    for statement in block {
        for operand in statement_operands(statement) {
            *uses.entry(operand).or_default() += 1;
        }
        match statement {
            Statement::Block(block) => count_statement_uses(block, uses),
            Statement::If { accept, reject, .. } => {
                count_statement_uses(accept, uses);
                count_statement_uses(reject, uses);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    count_statement_uses(&case.body, uses);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                count_statement_uses(body, uses);
                count_statement_uses(continuing, uses);
            }
            _ => {}
        }
    }
}

/// Remove the statements at the start of a block which evaluate expressions.
fn skip_emit<'a, 'b>(mut statements: &'b [&'a Statement]) -> &'b [&'a Statement] {
    while let [Statement::Emit(_), rest @ ..] = statements {
        statements = rest;
    }
    statements
}

/// Return true if a function or its callees use the `VARIANT` override.
fn uses_variant(module: &Module, function: &Function) -> bool {
    function.expressions.iter().any(|(_, expr)| match *expr {
        Expression::Override(handle) => module.overrides[handle].name.as_deref() == Some("VARIANT"),
        Expression::CallResult(callee) => uses_variant(module, &module.functions[callee]),
        _ => false,
    })
}

/// Return the global variables that a function or its callees use and which are
/// passed as arguments, with their names and declarations. In CUDA this includes
/// the variant.
///
/// GLSL has global variables, so they don't need to be passed.
fn global_args(
    kernel: &Kernel,
    language: Language,
    function: &Function,
    info: &FunctionInfo,
) -> Result<Vec<(String, String)>> {
    let mut args = Vec::new();
    if language == Language::Glsl {
        return Ok(args);
    }
    for (handle, var) in kernel.module.global_variables.iter() {
        if info[handle].is_empty() {
            continue;
        }
        let name = global_var_name(kernel, handle);
        let declaration = match var.space {
            _ if handle == kernel.params => {
                let qualifier = match language {
                    Language::Metal => "constant",
                    _ => "const",
                };
                format!("{qualifier} {}& {name}", kernel.params_type()?)
            }
            AddressSpace::Storage { .. } => format!("{} {name}", kernel.buffer_type(handle)?),
            AddressSpace::WorkGroup if language == Language::Metal => {
                let array = declare_array(kernel, handle)?;
                format!(
                    "threadgroup {}",
                    array.replace(&name, &format!("(&{name})"))
                )
            }
            _ => continue,
        };
        args.push((name, declaration));
    }
    if language == Language::Cuda && uses_variant(&kernel.module, function) {
        args.push(("variant".to_string(), "int variant".to_string()));
    }
    Ok(args)
}

/// Return the name of a global variable.
fn global_var_name(kernel: &Kernel, handle: Handle<GlobalVariable>) -> String {
    let var = &kernel.module.global_variables[handle];
    if var.space == AddressSpace::WorkGroup {
        global_name(kernel, &var.name)
    } else {
        var.name.clone().unwrap_or_default()
    }
}

struct FunctionWriter<'a> {
    kernel: &'a Kernel,
    language: Language,
    function: &'a Function,
    info: &'a FunctionInfo,

    /// Type of floats in declarations of variables and results.
    float_type: &'static str,

    out: String,
    indent: usize,

    /// Names that are already used in this function.
    used_names: HashSet<String>,
    args: Vec<String>,
    locals: HashMap<Handle<LocalVariable>, String>,

    /// Names of variables which contain the values of expressions. Other expressions
    /// are written where they are used.
    values: HashMap<Handle<Expression>, String>,
    n_unnamed_values: usize,

    /// Number of times that each expression is used.
    uses: HashMap<Handle<Expression>, usize>,
}

impl<'a> FunctionWriter<'a> {
    fn new(
        kernel: &'a Kernel,
        language: Language,
        function: &'a Function,
        info: &'a FunctionInfo,
    ) -> Result<FunctionWriter<'a>> {
        let mut uses = HashMap::new();
        for (_, expr) in function.expressions.iter() {
            for operand in operands(expr)? {
                *uses.entry(operand).or_default() += 1;
            }
        }
        count_statement_uses(&function.body, &mut uses);

        let mut used_names: HashSet<String> = RESERVED_NAMES.map(str::to_string).into();
        used_names.extend(
            kernel
                .module
                .global_variables
                .iter()
                .filter_map(|(_, var)| var.name.clone()),
        );
        // GLSL compilers can combine or reorder operations, unless the result is
        // `precise`. This matters for functions which use `fma`, as they depend on how
        // results are rounded. It is not used everywhere because it is slower.
        let uses_fma = function.expressions.iter().any(|(_, expr)| {
            matches!(
                expr,
                Expression::Math {
                    fun: MathFunction::Fma,
                    ..
                }
            )
        });
        let mut writer = FunctionWriter {
            kernel,
            language,
            function,
            info,
            float_type: if language == Language::Glsl && uses_fma {
                "precise float"
            } else {
                "float"
            },
            out: String::new(),
            indent: 1,
            used_names,
            args: Vec::new(),
            locals: HashMap::new(),
            values: HashMap::new(),
            n_unnamed_values: 0,
            uses,
        };
        for arg in &function.arguments {
            let name = writer.unique_name(&arg.name);
            writer.args.push(name);
        }
        for (handle, var) in function.local_variables.iter() {
            let name = writer.unique_name(&var.name);
            writer.locals.insert(handle, name);
        }
        Ok(writer)
    }

    /// Return a name which is not used for anything else in this function.
    fn unique_name(&mut self, name: &Option<String>) -> String {
        let name = name.as_deref().unwrap_or("unnamed");
        let mut unique = name.to_string();
        while !self.used_names.insert(unique.clone()) {
            unique.push('_');
        }
        unique
    }

    fn line(&mut self, code: impl AsRef<str>) {
        writeln!(self.out, "{}{}", "    ".repeat(self.indent), code.as_ref()).unwrap();
    }

    fn type_name(&self, ty: &TypeInner) -> Result<&'static str> {
        match *ty {
            TypeInner::Scalar(Scalar::F32) => Ok("float"),
            TypeInner::Scalar(Scalar::I32) => Ok("int"),
            TypeInner::Scalar(Scalar::U32) => Ok("uint"),
            TypeInner::Scalar(Scalar::BOOL) => Ok("bool"),
            TypeInner::Vector {
                size: VectorSize::Tri,
                scalar: Scalar::U32,
            } => Ok(match self.language {
                Language::Metal => "uint3",
                Language::Cuda => "Grid",
                Language::Glsl => "uvec3",
            }),
            _ => Err(format!("unsupported type {ty:?}")),
        }
    }

    fn handle_type_name(&self, ty: Handle<Type>) -> Result<&'a str> {
        let ty = &self.kernel.module.types[ty];
        match (&ty.inner, &ty.name) {
            (TypeInner::Struct { .. }, Some(name)) => Ok(name),
            _ => self.type_name(&ty.inner),
        }
    }

    /// Return the type used to declare a variable or result.
    fn declared_type<'b>(&self, name: &'b str) -> &'b str {
        if name == "float" {
            self.float_type
        } else {
            name
        }
    }

    fn resolve(&self, expr: Handle<Expression>) -> &TypeInner {
        let ty: &TypeResolution = &self.info[expr].ty;
        ty.inner_with(&self.kernel.module.types)
    }

    fn is_pointer(&self, expr: Handle<Expression>) -> bool {
        self.resolve(expr).pointer_space().is_some()
    }

    fn write_function(mut self) -> Result<String> {
        let mut args = Vec::new();
        for (arg, name) in self.function.arguments.iter().zip(&self.args) {
            args.push(format!("{} {name}", self.handle_type_name(arg.ty)?));
        }
        args.extend(
            global_args(self.kernel, self.language, self.function, self.info)?
                .into_iter()
                .map(|(_, decl)| decl),
        );
        let result = match &self.function.result {
            Some(result) => self.declared_type(self.handle_type_name(result.ty)?),
            None => "void",
        };
        let name = global_name(self.kernel, &self.function.name);
        self.write_body()?;
        Ok(format!(
            "\nFUNCTION {result} {name}({}) {{\n{}}}\n",
            args.join(", "),
            self.out
        ))
    }

    fn write_entry_point(mut self) -> Result<String> {
        let kernel = self.kernel;
        let name = kernel.name();
        let mut params = Vec::new();
        for (i, buffer) in kernel.buffers.iter().enumerate() {
            let mut param = format!(
                "{} {}",
                kernel.buffer_type(*buffer)?,
                global_var_name(self.kernel, *buffer)
            );
            if self.language == Language::Metal {
                write!(param, " [[buffer({i})]]").unwrap();
            }
            params.push(param);
        }
        let param_struct = format!(
            "{} {}",
            kernel.params_type()?,
            global_var_name(self.kernel, kernel.params)
        );

        let header = match self.language {
            Language::Metal => {
                params.push(format!(
                    "constant {} [[buffer({})]]",
                    param_struct.replacen(' ', "& ", 1),
                    kernel.buffers.len()
                ));
                self.metal_builtins(&mut params)?;
                for (handle, var) in kernel.module.global_variables.iter() {
                    if var.space == AddressSpace::WorkGroup {
                        let array = declare_array(kernel, handle)?;
                        self.line(format!("threadgroup {array};"));
                    }
                }
                format!("kernel void {name}(\n    {}\n)", params.join(",\n    "))
            }
            Language::Cuda => {
                params.push(format!("const {param_struct}"));
                params.push("int variant".to_string());
                params.push("Grid grid".to_string());
                self.cuda_builtins()?;
                format!(
                    "extern \"C\" __global__ void {name}(\n    {}\n)",
                    params.join(",\n    ")
                )
            }
            Language::Glsl => {
                self.glsl_builtins()?;
                "void main()".to_string()
            }
        };
        self.write_body()?;
        Ok(format!("\n{header} {{\n{}}}\n", self.out))
    }

    /// Return the name of each of an entry point's arguments and its value.
    fn builtins(&self) -> Result<Vec<(String, BuiltIn)>> {
        self.function
            .arguments
            .iter()
            .zip(&self.args)
            .map(|(arg, name)| match arg.binding {
                Some(Binding::BuiltIn(builtin)) => Ok((name.clone(), builtin)),
                _ => Err(format!("unsupported argument {name}")),
            })
            .collect()
    }

    fn metal_builtins(&mut self, params: &mut Vec<String>) -> Result<()> {
        for (name, builtin) in self.builtins()? {
            let (ty, attribute) = match builtin {
                BuiltIn::GlobalInvocationId => ("uint3", "thread_position_in_grid"),
                BuiltIn::WorkGroupId => ("uint3", "threadgroup_position_in_grid"),
                BuiltIn::LocalInvocationIndex => ("uint", "thread_index_in_threadgroup"),
                BuiltIn::SubgroupId => ("uint", "simdgroup_index_in_threadgroup"),
                BuiltIn::SubgroupInvocationId => ("uint", "thread_index_in_simdgroup"),
                BuiltIn::NumSubgroups => {
                    // This is a constant, unlike `simdgroups_per_threadgroup`, so that
                    // code which combines results from subgroups can be removed if there
                    // is only one.
                    self.line(format!("uint {name} = WORKGROUP_SIZE / {SUBGROUP_SIZE}u;"));
                    continue;
                }
                _ => return Err(format!("unsupported builtin {builtin:?}")),
            };
            params.push(format!("{ty} {name} [[{attribute}]]"));
        }
        Ok(())
    }

    fn cuda_builtins(&mut self) -> Result<()> {
        for (name, builtin) in self.builtins()? {
            let value = match builtin {
                BuiltIn::GlobalInvocationId => {
                    self.grid_position("Grid", &name);
                    continue;
                }
                BuiltIn::WorkGroupId => {
                    self.line(format!("Grid {name} = {{blockIdx.x, 0, 0}};"));
                    continue;
                }
                BuiltIn::LocalInvocationIndex => "threadIdx.x".to_string(),
                BuiltIn::SubgroupId => format!("threadIdx.x / {SUBGROUP_SIZE}"),
                BuiltIn::SubgroupInvocationId => format!("threadIdx.x % {SUBGROUP_SIZE}"),
                BuiltIn::NumSubgroups => format!("blockDim.x / {SUBGROUP_SIZE}"),
                _ => return Err(format!("unsupported builtin {builtin:?}")),
            };
            self.line(format!("uint {name} = {value};"));
        }
        Ok(())
    }

    fn glsl_builtins(&mut self) -> Result<()> {
        for (name, builtin) in self.builtins()? {
            let value = match builtin {
                BuiltIn::GlobalInvocationId => {
                    self.grid_position("uvec3", &name);
                    continue;
                }
                BuiltIn::WorkGroupId => {
                    self.line(format!("uvec3 {name} = uvec3(workgroup_index(), 0u, 0u);"));
                    self.line(format!("if ({name}.x >= grid.x) {{"));
                    self.line("    return;");
                    self.line("}");
                    continue;
                }
                BuiltIn::LocalInvocationIndex => "gl_LocalInvocationIndex",
                BuiltIn::SubgroupId => "gl_SubgroupID",
                BuiltIn::SubgroupInvocationId => "gl_SubgroupInvocationID",
                BuiltIn::NumSubgroups => "gl_NumSubgroups",
                _ => return Err(format!("unsupported builtin {builtin:?}")),
            };
            self.line(format!("uint {name} = {value};"));
        }
        Ok(())
    }

    /// Get the position of this thread in the grid, and return if it is outside.
    fn grid_position(&mut self, ty: &str, name: &str) {
        self.line(format!("{ty} {name};"));
        self.line(format!("if (!grid_position(grid, {name})) {{"));
        self.line("    return;");
        self.line("}");
    }

    fn write_body(&mut self) -> Result<()> {
        for (handle, var) in self.function.local_variables.iter() {
            if let Some(len) = float_array_len(&self.kernel.module, var.ty) {
                if var.init.is_some() {
                    return Err("unsupported array initializer".to_string());
                }
                // Variables which don't have an initial value are zero.
                let value = match self.language {
                    Language::Metal | Language::Cuda => "{}".to_string(),
                    Language::Glsl => {
                        format!("float[{len}]({})", vec!["0.0f"; len as usize].join(", "))
                    }
                };
                let ty = self.declared_type("float");
                let name = &self.locals[&handle];
                self.line(format!("{ty} {name}[{len}] = {value};"));
                continue;
            }
            let ty = self.declared_type(self.handle_type_name(var.ty)?);
            let value = match var.init {
                Some(init) => self.expr(init)?.code,
                // Variables which don't have an initial value are zero.
                None => match self.kernel.module.types[var.ty].inner {
                    TypeInner::Scalar(Scalar::F32) => "0.0f".to_string(),
                    TypeInner::Scalar(Scalar::I32) => "0".to_string(),
                    TypeInner::Scalar(Scalar::U32) => "0u".to_string(),
                    TypeInner::Scalar(Scalar::BOOL) => "false".to_string(),
                    _ => return Err(format!("unsupported type for variable {:?}", var.name)),
                },
            };
            let name = &self.locals[&handle];
            self.line(format!("{ty} {name} = {value};"));
        }
        // naga adds a return statement to the end of functions without a result.
        let mut statements: Vec<&Statement> = self.function.body.iter().collect();
        if let Some(Statement::Return { value: None }) = statements.last() {
            statements.pop();
        }
        self.write_statements(&statements)
    }

    fn write_block(&mut self, block: &Block) -> Result<()> {
        self.write_statements(&block.iter().collect::<Vec<_>>())
    }

    fn write_nested_block(&mut self, block: &Block) -> Result<()> {
        self.indent += 1;
        self.write_block(block)?;
        self.indent -= 1;
        Ok(())
    }

    fn write_statements(&mut self, statements: &[&Statement]) -> Result<()> {
        let mut evaluated = Vec::new();
        for statement in statements {
            // Evaluate expressions once the statement that uses them is known.
            if let Statement::Emit(range) = statement {
                evaluated.extend(range.clone());
                continue;
            }
            self.write_values(&evaluated, &statement_operands(statement))?;
            evaluated.clear();

            match statement {
                Statement::Block(block) => self.write_block(block)?,
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let condition = self.expr(*condition)?.code;
                    self.line(format!("if ({condition}) {{"));
                    self.write_nested_block(accept)?;
                    if !reject.is_empty() {
                        self.line("} else {");
                        self.write_nested_block(reject)?;
                    }
                    self.line("}");
                }
                Statement::Switch { selector, cases } => self.write_switch(*selector, cases)?,
                Statement::Loop {
                    body,
                    continuing,
                    break_if: None,
                } => self.write_loop(body, continuing)?,
                Statement::Break => self.line("break;"),
                Statement::Continue => self.line("continue;"),
                Statement::Return { value: None } => self.line("return;"),
                Statement::Return { value: Some(value) } => {
                    let value = self.expr(*value)?.code;
                    self.line(format!("return {value};"));
                }
                Statement::ControlBarrier(Barrier::WORK_GROUP) => self.line(match self.language {
                    Language::Metal => "threadgroup_barrier(mem_flags::mem_threadgroup);",
                    Language::Cuda => "__syncthreads();",
                    Language::Glsl => "barrier();",
                }),
                Statement::Store { pointer, value } => {
                    let store = self.store(*pointer, *value)?;
                    self.line(format!("{store};"));
                }
                Statement::Call {
                    function,
                    arguments,
                    result,
                } => {
                    let result = result.ok_or("unsupported call to function without a result")?;
                    self.write_call(*function, arguments, result)?;
                }
                Statement::SubgroupCollectiveOperation {
                    op,
                    collective_op: CollectiveOperation::Reduce,
                    argument,
                    result,
                } => {
                    let name = match (op, self.language) {
                        (SubgroupOperation::Add, Language::Metal) => "simd_sum",
                        (SubgroupOperation::Add, Language::Cuda) => "subgroup_add",
                        (SubgroupOperation::Add, Language::Glsl) => "subgroupAdd",
                        (SubgroupOperation::Max, Language::Metal) => "simd_max",
                        (SubgroupOperation::Max, Language::Cuda) => "subgroup_max",
                        (SubgroupOperation::Max, Language::Glsl) => "subgroupMax",
                        _ => return Err(format!("unsupported subgroup operation {op:?}")),
                    };
                    let argument = self.expr(*argument)?.code;
                    self.write_value(*result, format!("{name}({argument})"))?;
                }
                _ => return Err(format!("unsupported statement {statement:?}")),
            }
        }
        Ok(())
    }

    fn write_switch(&mut self, selector: Handle<Expression>, cases: &[SwitchCase]) -> Result<()> {
        let selector = self.expr(selector)?.code;
        self.line(format!("switch ({selector}) {{"));
        self.indent += 1;
        for case in cases {
            let label = match case.value {
                SwitchValue::I32(value) => format!("case {value}:"),
                SwitchValue::U32(value) => format!("case {value}u:"),
                SwitchValue::Default => "default:".to_string(),
            };
            // Cases with several values are represented as empty cases which fall through.
            if case.fall_through {
                self.line(label);
                continue;
            }
            self.line(format!("{label} {{"));
            self.write_nested_block(&case.body)?;
            if !matches!(case.body.last(), Some(Statement::Return { .. })) {
                self.line("    break;");
            }
            self.line("}");
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// Write a loop that was a `for` or `while` loop in WGSL.
    ///
    /// The body of these starts by checking a condition, and exiting if it is false.
    /// Using a `for` loop makes some kernels much faster in Metal than an infinite loop
    /// which exits.
    fn write_loop(&mut self, body: &Block, continuing: &Block) -> Result<()> {
        const ERROR: &str = "unsupported loop. Only `for` and `while` loops are supported";
        let body: Vec<_> = body.iter().collect();
        let is_break = |block: &Block| matches!(block[..], [Statement::Break]);
        // Expressions in the condition and update are evaluated where they are used.
        let (condition, body) = match skip_emit(&body) {
            [
                Statement::If {
                    condition,
                    accept,
                    reject,
                },
                body @ ..,
            ] if accept.is_empty() && is_break(reject) => (*condition, body),
            _ => return Err(ERROR.to_string()),
        };
        let condition = self.expr(condition)?.code;
        let continuing: Vec<_> = continuing.iter().collect();
        let update = match skip_emit(&continuing) {
            [] => String::new(),
            [Statement::Store { pointer, value }] => {
                format!(" {}", self.store(*pointer, *value)?)
            }
            _ => return Err(ERROR.to_string()),
        };
        self.line(format!("for (; {condition};{update}) {{"));
        self.indent += 1;
        self.write_statements(body)?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn write_call(
        &mut self,
        function: Handle<Function>,
        arguments: &[Handle<Expression>],
        result: Handle<Expression>,
    ) -> Result<()> {
        let kernel = self.kernel;
        let callee = &kernel.module.functions[function];
        let mut args = Vec::new();
        for arg in arguments {
            args.push(self.expr(*arg)?.code);
        }
        let info = &kernel.info[function];
        let globals = global_args(kernel, self.language, callee, info)?;
        args.extend(globals.into_iter().map(|(name, _)| name));
        let name = global_name(kernel, &callee.name);
        self.write_value(result, format!("{name}({})", args.join(", ")))
    }

    /// Evaluate a sequence of expressions, given those used by the next statement.
    ///
    /// Expressions are written where they are used if they are used once, unless this
    /// would read a variable after it might have been modified.
    fn write_values(
        &mut self,
        evaluated: &[Handle<Expression>],
        next_operands: &[Handle<Expression>],
    ) -> Result<()> {
        // Count uses which happen before any other statement.
        let mut immediate_uses: HashMap<Handle<Expression>, usize> = HashMap::new();
        for operand in next_operands {
            *immediate_uses.entry(*operand).or_default() += 1;
        }
        let is_used_later = |handle, immediate_uses: &HashMap<_, usize>| {
            let uses = self.uses.get(&handle).copied().unwrap_or(0);
            immediate_uses.get(&handle).copied().unwrap_or(0) < uses
        };
        for &handle in evaluated.iter().rev() {
            // Pointers are written where they are used, so if that is later then so are
            // the uses of their operands.
            if self.is_pointer(handle) && is_used_later(handle, &immediate_uses) {
                continue;
            }
            for operand in operands(&self.function.expressions[handle])? {
                *immediate_uses.entry(operand).or_default() += 1;
            }
        }
        let used_later: HashSet<_> = evaluated
            .iter()
            .copied()
            .filter(|handle| is_used_later(*handle, &immediate_uses))
            .collect();

        // Expressions which read a variable where they are used.
        let mut reads_variable = HashSet::new();
        for &handle in evaluated {
            let expr = &self.function.expressions[handle];
            // Pointers can't be assigned to variables. Their operands are values.
            let is_pointer = self.is_pointer(handle);
            let reads = self.is_variable_load(expr)
                || operands(expr)?
                    .iter()
                    .any(|operand| reads_variable.contains(operand));
            let uses = self.uses.get(&handle).copied().unwrap_or(0);
            let used_later = used_later.contains(&handle);
            let is_named = self.function.named_expressions.contains_key(&handle);

            if !is_pointer && (is_named || uses > 1 || (reads && used_later)) {
                let value = self.expr(handle)?.code;
                self.write_value(handle, value)?;
            } else if reads {
                if is_pointer && used_later {
                    return Err("unsupported pointer".to_string());
                }
                reads_variable.insert(handle);
            }
        }
        Ok(())
    }

    /// Assign the value of an expression to a new variable.
    fn write_value(&mut self, expr: Handle<Expression>, value: String) -> Result<()> {
        let name = match self.function.named_expressions.get(&expr) {
            Some(name) => self.unique_name(&Some(name.clone())),
            None => {
                let name = format!("v{}", self.n_unnamed_values);
                self.n_unnamed_values += 1;
                self.unique_name(&Some(name))
            }
        };
        let ty = self.declared_type(self.type_name(self.resolve(expr))?);
        self.line(format!("{ty} {name} = {value};"));
        self.values.insert(expr, name);
        Ok(())
    }

    /// Return true if an expression reads from memory that can be modified.
    fn is_variable_load(&self, expr: &Expression) -> bool {
        let Expression::Load { mut pointer } = *expr else {
            return false;
        };
        loop {
            match self.function.expressions[pointer] {
                Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                    pointer = base;
                }
                Expression::GlobalVariable(var) => {
                    return match self.kernel.module.global_variables[var].space {
                        AddressSpace::Storage { access } => access.contains(StorageAccess::STORE),
                        _ => true,
                    };
                }
                _ => return true,
            }
        }
    }

    /// Return the name of a storage buffer and the index of an element, if `pointer`
    /// refers to one.
    fn buffer_element(&self, pointer: Handle<Expression>) -> Result<Option<(String, String)>> {
        let (base, index) = match self.function.expressions[pointer] {
            Expression::Access { base, index } => (base, self.expr(index)?.code),
            Expression::AccessIndex { base, index } => (base, format!("{index}u")),
            _ => return Ok(None),
        };
        let Expression::GlobalVariable(var) = self.function.expressions[base] else {
            return Ok(None);
        };
        let is_storage = self.kernel.buffers.contains(&var);
        Ok(is_storage.then(|| (global_var_name(self.kernel, var), index)))
    }

    fn store(&self, pointer: Handle<Expression>, value: Handle<Expression>) -> Result<String> {
        let value = self.expr(value)?.code;
        if self.language == Language::Glsl
            && let Some((buffer, index)) = self.buffer_element(pointer)?
        {
            return Ok(format!("store({buffer}, {index}, {value})"));
        }
        Ok(format!("{} = {value}", self.expr(pointer)?.code))
    }

    /// Return the source for an expression.
    ///
    /// The source for a pointer is the location it refers to.
    fn expr(&self, handle: Handle<Expression>) -> Result<Source> {
        if let Some(name) = self.values.get(&handle) {
            return Ok(Source::primary(name));
        }
        let expr = &self.function.expressions[handle];
        let source = match *expr {
            Expression::Literal(literal) => write_literal(literal)?,
            Expression::Constant(constant) => {
                let init = self.kernel.module.constants[constant].init;
                match self.kernel.module.global_expressions[init] {
                    Expression::Literal(literal) => write_literal(literal)?,
                    _ => return Err("unsupported constant".to_string()),
                }
            }
            Expression::Override(handle) => {
                let name = self.kernel.module.overrides[handle].name.as_deref();
                Source::primary(match (name, self.language) {
                    (Some("VARIANT"), Language::Metal | Language::Glsl) => "VARIANT",
                    (Some("VARIANT"), Language::Cuda) => "variant",
                    (Some("WORKGROUP_SIZE"), Language::Metal) => "WORKGROUP_SIZE",
                    (Some("WORKGROUP_SIZE"), Language::Cuda) => "blockDim.x",
                    (Some("WORKGROUP_SIZE"), Language::Glsl) => "gl_WorkGroupSize.x",
                    _ => return Err(format!("unsupported use of override {name:?}")),
                })
            }
            Expression::FunctionArgument(index) => Source::primary(&self.args[index as usize]),
            Expression::GlobalVariable(var) => Source::primary(global_var_name(self.kernel, var)),
            Expression::LocalVariable(var) => Source::primary(&self.locals[&var]),
            Expression::Load { pointer } => {
                if self.language == Language::Glsl
                    && let Some((buffer, index)) = self.buffer_element(pointer)?
                {
                    Source::primary(format!("load({buffer}, {index})"))
                } else {
                    self.expr(pointer)?
                }
            }
            Expression::Access { base, index } => {
                let base = self.expr(base)?.with_precedence(precedence::PRIMARY);
                let index = self.expr(index)?.code;
                Source::primary(format!("{base}[{index}]"))
            }
            Expression::AccessIndex { base, index } => {
                let source = self.expr(base)?.with_precedence(precedence::PRIMARY);
                let types = &self.kernel.module.types;
                let ty = match self.resolve(base) {
                    TypeInner::Pointer { base, .. } => &types[*base].inner,
                    ty => ty,
                };
                Source::primary(match ty {
                    TypeInner::Struct { members, .. } => {
                        let name = members[index as usize].name.as_deref();
                        format!("{source}.{}", name.unwrap_or_default())
                    }
                    TypeInner::Vector { .. } => {
                        format!("{source}.{}", ["x", "y", "z", "w"][index as usize])
                    }
                    _ => format!("{source}[{index}]"),
                })
            }
            Expression::Unary { op, expr } => {
                let op = match op {
                    UnaryOperator::Negate => "-",
                    UnaryOperator::LogicalNot => "!",
                    UnaryOperator::BitwiseNot => "~",
                };
                let operand = self.expr(expr)?.with_precedence(precedence::PRIMARY);
                Source {
                    code: format!("{op}{operand}"),
                    precedence: precedence::UNARY,
                }
            }
            Expression::Binary { op, left, right } => {
                // Bitwise operators don't support booleans in GLSL.
                let op = match (op, self.resolve(left)) {
                    (BinaryOperator::And, &TypeInner::Scalar(Scalar::BOOL)) => {
                        BinaryOperator::LogicalAnd
                    }
                    (BinaryOperator::InclusiveOr, &TypeInner::Scalar(Scalar::BOOL)) => {
                        BinaryOperator::LogicalOr
                    }
                    _ => op,
                };
                let (op, precedence) = binary_operator(op);
                let left = self.expr(left)?.with_precedence(precedence);
                let right = self.expr(right)?.with_precedence(precedence + 1);
                Source {
                    code: format!("{left} {op} {right}"),
                    precedence,
                }
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let [condition, accept, reject] =
                    [condition, accept, reject].map(|expr| -> Result<String> {
                        Ok(self.expr(expr)?.with_precedence(precedence::TERNARY + 1))
                    });
                Source {
                    code: format!("{} ? {} : {}", condition?, accept?, reject?),
                    precedence: precedence::TERNARY,
                }
            }
            Expression::As { expr, target } => {
                let ty = self.type_name(&TypeInner::Scalar(target))?;
                Source::primary(format!("{ty}({})", self.expr(expr)?.code))
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                ..
            } => {
                let is_float = *self.resolve(arg) == TypeInner::Scalar(Scalar::F32);
                let name = math_function(fun, self.language, is_float)
                    .ok_or_else(|| format!("unsupported function {fun:?}"))?;
                let args = [Some(arg), arg1, arg2]
                    .into_iter()
                    .flatten()
                    .map(|arg| Ok(self.expr(arg)?.code))
                    .collect::<Result<Vec<_>>>()?;
                Source::primary(format!("{name}({})", args.join(", ")))
            }
            _ => return Err(format!("unsupported expression {expr:?}")),
        };
        Ok(source)
    }
}
