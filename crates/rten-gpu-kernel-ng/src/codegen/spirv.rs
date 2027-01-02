//! Translates kernels to SPIR-V.
//!
//! SPIR-V is a binary format, where each instruction does one operation. This means that the
//! operators in an expression become separate instructions. Otherwise the structure is the same as
//! in other languages:
//!
//! - Each statement of the kernel writes instructions in the same order as the kernel's statements.
//! - Loops and conditions are groups of labelled blocks, which declare the block that follows them.
//! - Names from the kernel are debug information for the results of instructions.

pub(crate) mod module;

use module::{BuiltIn, Id, Module, StorageClass, Type, decoration, glsl, op};

use crate::ir::{
    Array, ArrayId, BinaryFunction, Buffer, BufferId, CompareOp, ElementType, ExprId, ExprKind,
    Function, GridKind, ReduceOp, SharedId, Source, Stmt, VarId,
};
use crate::kernel::Kernel;

const SELECTION_CONTROL_NONE: u32 = 0;
const LOOP_CONTROL_NONE: u32 = 0;
const GROUP_OPERATION_REDUCE: u32 = 0;
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
const SEMANTICS_ACQUIRE_RELEASE: u32 = 0x8;
const SEMANTICS_WORKGROUP_MEMORY: u32 = 0x100;

/// Return the type that a buffer's elements are declared with.
fn buffer_type(buffer: &Buffer) -> Type {
    if buffer.is_atomic {
        // Atomic operations on floats are an optional feature of devices.
        Type::I32
    } else {
        buffer.ty.into()
    }
}

/// Implements [`Kernel::to_spirv`].
pub(crate) fn write_kernel(kernel: &Kernel) -> Vec<u32> {
    let mut module = Module::new();
    let buffers = (kernel.buffers.iter().enumerate())
        .map(|(binding, buffer)| {
            let id = module.buffer(binding as u32, buffer_type(buffer), buffer.is_output);
            module.name(id, &buffer.name);
            id
        })
        .collect();

    let offsets = (kernel.buffers.iter()).map(|buffer| format!("{}_offset", buffer.name));
    let fields: Vec<String> = offsets
        .chain(["x", "y", "z"].map(|dim| format!("grid_size_{dim}")))
        .chain(kernel.params.iter().cloned())
        .collect();
    let push_constants = module.push_constants(&fields);
    module.name(push_constants, "params");

    let shared_arrays = (kernel.shared_arrays.iter())
        .map(|array| {
            let ty = module.array_type(array.ty.into(), array.len);
            let id = module.global_variable(StorageClass::Workgroup, ty);
            module.name(id, &array.name);
            id
        })
        .collect();

    // Number of threads in each dimension of a group.
    let n_dims = kernel.local_position.len().max(1);
    let group_size = [0, 1, 2].map(|dim| match &kernel.required_group_size {
        Some(size) => module.u32(size.get(dim).copied().unwrap_or(1)),
        None if dim < n_dims => module.specialization_constant(dim as u32),
        None => module.u32(1),
    });

    let mut writer = Writer {
        kernel,
        module,
        buffers,
        push_constants,
        shared_arrays,
        group_size,
        vars: vec![None; kernel.vars.len()],
        uses_mul_add: (kernel.exprs.iter()).any(|expr| matches!(expr, ExprKind::MulAdd(..))),
    };
    writer.write_positions();
    writer.write_block(&kernel.body);
    (writer.module).finish(&kernel.name, group_size, kernel.uses_subgroups())
}

impl From<ElementType> for Type {
    fn from(ty: ElementType) -> Type {
        match ty {
            ElementType::F32 => Type::F32,
            ElementType::I32 => Type::I32,
        }
    }
}

struct Writer<'a> {
    kernel: &'a Kernel,
    module: Module,
    buffers: Vec<Id>,

    /// The struct which contains the offset of each buffer, the size of the grid and the parameters.
    push_constants: Id,
    shared_arrays: Vec<Id>,

    /// Constants containing the number of threads in each dimension of a group.
    group_size: [Id; 3],

    /// The value of each constant variable, or a pointer for mutable variables and arrays. This is
    /// set when the variable is declared.
    vars: Vec<Option<Id>>,

    /// Whether the kernel contains [`ExprKind::MulAdd`].
    uses_mul_add: bool,
}

impl Writer<'_> {
    /// Write the variables which contain the position of the thread.
    fn write_positions(&mut self) {
        let m = &mut self.module;
        if !self.kernel.grid_position.is_empty() {
            // Devices limit the number of groups in each dimension, so the grid is launched as if
            // it had one dimension, which is then divided into two.
            let group = m.built_in(BuiltIn::WorkgroupId, Type::Uvec3);
            let count = m.built_in(BuiltIn::NumWorkgroups, Type::Uvec3);
            let [x, y] = [0, 1].map(|dim| m.component(group, dim));
            let width = m.component(count, 0);
            let start = m.instruction(op::I_MUL, Type::U32, &[y, width]);
            let mut index = m.instruction(op::I_ADD, Type::U32, &[start, x]);
            if self.kernel.grid_kind == Some(GridKind::Threads) {
                let local = m.built_in(BuiltIn::LocalInvocationIndex, Type::U32);
                let start = m.instruction(op::I_MUL, Type::U32, &[index, self.group_size[0]]);
                index = m.instruction(op::I_ADD, Type::U32, &[start, local]);
            }
            self.write_grid_position(index);
        }

        match self.kernel.local_position.as_slice() {
            [] => {}
            [var] => {
                let value = (self.module).built_in(BuiltIn::LocalInvocationIndex, Type::U32);
                self.declare(*var, value);
            }
            vars => {
                let position = (self.module).built_in(BuiltIn::LocalInvocationId, Type::Uvec3);
                for (dim, var) in vars.iter().enumerate() {
                    let value = self.module.component(position, dim as u32);
                    self.declare(*var, value);
                }
            }
        }
        if let Some(vars) = self.kernel.subgroup {
            for (var, built_in) in [
                (vars.index, BuiltIn::SubgroupId),
                (vars.lane, BuiltIn::SubgroupLocalInvocationId),
                (vars.count, BuiltIn::NumSubgroups),
            ] {
                let value = self.module.built_in(built_in, Type::U32);
                self.declare(var, value);
            }
        }
    }

    /// Calculate the position in each dimension of the grid, and return from the shader if it is
    /// outside of the grid.
    fn write_grid_position(&mut self, index: Id) {
        let first_size = self.kernel.buffers.len();
        let vars = &self.kernel.grid_position;
        let mut rest = index;
        for (dim, var) in vars.iter().enumerate() {
            let size = self.load_push_constant(first_size + dim);
            let m = &mut self.module;
            if dim < vars.len() - 1 {
                let position = m.instruction(op::U_MOD, Type::U32, &[rest, size]);
                rest = m.instruction(op::U_DIV, Type::U32, &[rest, size]);
                self.declare(*var, position);
            } else {
                // There can be more threads or groups than the grid contains.
                let is_outside = m.instruction(op::U_GREATER_THAN_EQUAL, Type::Bool, &[rest, size]);
                self.declare(*var, rest);
                self.write_if(is_outside, |w| w.module.emit(op::RETURN, &[]), true);
            }
        }
    }

    /// Set the value of a constant variable, or the pointer to a mutable one.
    fn declare(&mut self, var: VarId, id: Id) {
        self.module.name(id, &self.kernel.vars[var.0]);
        self.vars[var.0] = Some(id);
    }

    fn var(&self, var: VarId) -> Id {
        self.vars[var.0].expect("variable should be declared")
    }

    /// Load the bits of a parameter.
    fn load_param(&mut self, param: usize) -> Id {
        let first_param = self.kernel.buffers.len() + 3;
        self.load_push_constant(first_param + param)
    }

    /// Load an integer from the push constants, given its position.
    fn load_push_constant(&mut self, index: usize) -> Id {
        let index = self.module.u32(index as u32);
        let class = StorageClass::PushConstant;
        let pointer = (self.module).access(self.push_constants, class, Type::U32, &[index]);
        self.module.load(Type::U32, pointer)
    }

    /// Return a pointer to an element of a buffer.
    fn buffer_element(&mut self, buffer: BufferId, index: ExprId) -> Id {
        let (index, _) = self.write_expr(index);
        let offset = self.load_push_constant(buffer.0);
        let index = (self.module).instruction(op::I_ADD, Type::U32, &[offset, index]);
        // Select the array inside the struct.
        let field = self.module.u32(0);
        let class = StorageClass::StorageBuffer;
        let ty = buffer_type(&self.kernel.buffers[buffer.0]);
        (self.module).access(self.buffers[buffer.0], class, ty, &[field, index])
    }

    fn shared_element(&mut self, array: SharedId, index: ExprId) -> Id {
        let (index, _) = self.write_expr(index);
        let ty = self.kernel.shared_arrays[array.0].ty.into();
        let array = self.shared_arrays[array.0];
        (self.module).access(array, StorageClass::Workgroup, ty, &[index])
    }

    fn array_element(&mut self, array: ArrayId, index: ExprId) -> Id {
        let (index, _) = self.write_expr(index);
        let array = self.var(self.kernel.arrays[array.0].var);
        (self.module).access(array, StorageClass::Function, Type::F32, &[index])
    }

    fn write_block(&mut self, block: &[Stmt]) {
        for stmt in block {
            self.write_stmt(stmt);
        }
    }

    fn write_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let { var, ty, value } => {
                let value = self.write_source(value, (*ty).into());
                self.declare(*var, value);
            }
            Stmt::LetInteger { var, value } | Stmt::LetElement { var, value, .. } => {
                let (value, ty) = self.write_expr(*value);
                // The value can be the result of another variable, which has a different name.
                let value = (self.module).instruction(op::COPY_OBJECT, ty, &[value]);
                self.declare(*var, value);
            }
            Stmt::Var { var, ty, initial } => {
                let ty = self.module.type_id((*ty).into());
                let pointer = self.module.local_variable(ty);
                self.declare(*var, pointer);
                let (value, _) = self.write_expr(*initial);
                self.module.store(pointer, value);
            }
            Stmt::Assign { var, value } => {
                let (value, _) = self.write_expr(*value);
                self.module.store(self.var(*var), value);
            }
            Stmt::Update { var, ty, op, value } => {
                let pointer = self.var(*var);
                self.write_update(pointer, (*ty).into(), *op, *value);
            }
            Stmt::Store {
                buffer,
                index,
                value,
            } => {
                let pointer = self.buffer_element(*buffer, *index);
                let (value, ty) = self.write_expr(*value);
                let m = &mut self.module;
                if self.kernel.buffers[buffer.0].is_atomic {
                    let value = match ty {
                        Type::F32 => m.instruction(op::BITCAST, Type::I32, &[value]),
                        _ => value,
                    };
                    // This doesn't order accesses to other elements.
                    let [scope, semantics] = [SCOPE_DEVICE, 0].map(|value| m.u32(value));
                    m.emit(op::ATOMIC_STORE, &[pointer, scope, semantics, value]);
                } else {
                    m.store(pointer, value);
                }
            }
            Stmt::Array(array) => {
                let Array { var, len } = &self.kernel.arrays[array.0];
                let ty = self.module.array_type(Type::F32, *len);
                let pointer = self.module.local_variable(ty);
                self.declare(*var, pointer);
                // Set all elements to zero. This is not part of the variable's declaration, because
                // it has to happen in each iteration if the array is declared in a loop.
                let zeros = self.module.global(op::CONSTANT_NULL, Some(ty), &[]);
                self.module.store(pointer, zeros);
            }
            Stmt::StoreArray {
                array,
                index,
                value,
            } => {
                let pointer = self.array_element(*array, *index);
                let (value, _) = self.write_expr(*value);
                self.module.store(pointer, value);
            }
            Stmt::AddAssignArray {
                array,
                index,
                value,
            } => {
                let pointer = self.array_element(*array, *index);
                self.write_update(pointer, Type::F32, ReduceOp::Sum, *value);
            }
            // These are declared outside of the function.
            Stmt::Shared(_) => {}
            Stmt::StoreShared {
                array,
                index,
                value,
                ..
            } => {
                let pointer = self.shared_element(*array, *index);
                let (value, _) = self.write_expr(*value);
                self.module.store(pointer, value);
            }
            Stmt::Barrier => {
                let scope = self.module.u32(SCOPE_WORKGROUP);
                let semantics =
                    (self.module).u32(SEMANTICS_ACQUIRE_RELEASE | SEMANTICS_WORKGROUP_MEMORY);
                (self.module).emit(op::CONTROL_BARRIER, &[scope, scope, semantics]);
            }
            Stmt::If { condition, body } => {
                let (condition, _) = self.write_expr(*condition);
                self.write_if(condition, |w| w.write_block(body), false);
            }
            Stmt::For {
                index,
                end,
                steps,
                body,
            } => {
                let start = match steps {
                    Some(steps) => self.write_expr(steps.start).0,
                    None => self.module.u32(0),
                };
                let ty = self.module.type_id(Type::U32);
                let counter = self.module.local_variable(ty);
                self.module.store(counter, start);
                let [header, condition, first, next, merge] = [(); 5].map(|_| self.module.new_id());
                self.module.branch(header);

                self.module.label(header);
                let operands = [merge, next, LOOP_CONTROL_NONE];
                self.module.emit(op::LOOP_MERGE, &operands);
                self.module.branch(condition);

                self.module.label(condition);
                let value = self.module.load(Type::U32, counter);
                self.declare(*index, value);
                let (end, _) = self.write_expr(*end);
                let is_inside =
                    (self.module).instruction(op::U_LESS_THAN, Type::Bool, &[value, end]);
                (self.module).emit(op::BRANCH_CONDITIONAL, &[is_inside, first, merge]);

                self.module.label(first);
                self.write_block(body);
                self.module.branch(next);

                self.module.label(next);
                let step = match steps {
                    Some(steps) => self.write_expr(steps.step).0,
                    None => self.module.u32(1),
                };
                let value = (self.module).instruction(op::I_ADD, Type::U32, &[value, step]);
                self.module.store(counter, value);
                self.module.branch(header);

                self.module.label(merge);
            }
        }
    }

    /// Write a block that runs if a condition is true.
    ///
    /// `returns` is true if the body ends by returning from the shader.
    fn write_if(&mut self, condition: Id, body: impl FnOnce(&mut Self), returns: bool) {
        let [first, merge] = [(); 2].map(|_| self.module.new_id());
        (self.module).emit(op::SELECTION_MERGE, &[merge, SELECTION_CONTROL_NONE]);
        (self.module).emit(op::BRANCH_CONDITIONAL, &[condition, first, merge]);
        self.module.label(first);
        body(self);
        if !returns {
            self.module.branch(merge);
        }
        self.module.label(merge);
    }

    /// Combine the value that a pointer refers to with another value of the same type.
    fn write_update(&mut self, pointer: Id, ty: Type, op: ReduceOp, value: ExprId) {
        let (value, _) = self.write_expr(value);
        let m = &mut self.module;
        let previous = m.load(ty, pointer);
        let is_float = ty == Type::F32;
        let result = match op {
            ReduceOp::Sum => m.instruction(op::F_ADD, ty, &[previous, value]),
            ReduceOp::Product => m.instruction(op::F_MUL, ty, &[previous, value]),
            ReduceOp::Min => {
                let function = if is_float { glsl::F_MIN } else { glsl::S_MIN };
                m.glsl(function, ty, &[previous, value])
            }
            ReduceOp::Max => {
                let function = if is_float { glsl::F_MAX } else { glsl::S_MAX };
                m.glsl(function, ty, &[previous, value])
            }
        };
        m.store(pointer, result);
    }

    /// Write the instructions which load a value, given its type.
    fn write_source(&mut self, source: &Source, ty: Type) -> Id {
        let pointer = match *source {
            Source::Buffer { buffer, index } => self.buffer_element(buffer, index),
            Source::Shared { array, index } => self.shared_element(array, index),
            Source::Array { array, index } => self.array_element(array, index),
            Source::Var(var) => self.var(var),
            Source::SubgroupReduce(op, value) => {
                let (value, _) = self.write_expr(value);
                let is_float = ty == Type::F32;
                let op = match op {
                    ReduceOp::Sum => op::GROUP_NON_UNIFORM_F_ADD,
                    ReduceOp::Product => op::GROUP_NON_UNIFORM_F_MUL,
                    ReduceOp::Min if is_float => op::GROUP_NON_UNIFORM_F_MIN,
                    ReduceOp::Min => op::GROUP_NON_UNIFORM_S_MIN,
                    ReduceOp::Max if is_float => op::GROUP_NON_UNIFORM_F_MAX,
                    ReduceOp::Max => op::GROUP_NON_UNIFORM_S_MAX,
                };
                let scope = self.module.u32(SCOPE_SUBGROUP);
                let operands = [scope, GROUP_OPERATION_REDUCE, value];
                return self.module.instruction(op, ty, &operands);
            }
        };
        self.module.load(ty, pointer)
    }

    /// Write the instructions which calculate an expression. Returns the result and its type.
    fn write_expr(&mut self, id: ExprId) -> (Id, Type) {
        let (op, x, y) = match self.kernel.exprs[id.0] {
            ExprKind::Index(var) | ExprKind::Named(var, _) => return (self.var(var), Type::U32),
            // This is only used by kernels whose groups have one dimension.
            ExprKind::GroupSize => return (self.group_size[0], Type::U32),
            ExprKind::Param(param) => {
                return (self.load_param(param), Type::U32);
            }
            ExprKind::FloatParam(param) => {
                let bits = self.load_param(param);
                let value = self.module.instruction(op::BITCAST, Type::F32, &[bits]);
                return (value, Type::F32);
            }
            ExprKind::SignedInteger(value) => return (self.module.i32(value), Type::I32),
            ExprKind::ClampIndex { value, size } => {
                let [(value, _), (size, _)] = [value, size].map(|id| self.write_expr(id));
                let m = &mut self.module;
                let value = m.instruction(op::BITCAST, Type::U32, &[value]);
                let one = m.u32(1);
                let max = m.instruction(op::I_SUB, Type::U32, &[size, one]);
                return (m.glsl(glsl::U_MIN, Type::U32, &[value, max]), Type::U32);
            }
            ExprKind::ToSigned(x) => {
                let (x, ty) = self.write_expr(x);
                let m = &mut self.module;
                let value = if ty == Type::Bool {
                    let values = [1, 0].map(|value| m.i32(value));
                    m.instruction(op::SELECT, Type::I32, &[x, values[0], values[1]])
                } else {
                    m.instruction(op::BITCAST, Type::I32, &[x])
                };
                return (value, Type::I32);
            }
            ExprKind::RoundToSigned(x) => {
                // The result of converting a value which is out of range is undefined. The upper
                // limit is the largest float which fits.
                let (x, _) = self.write_expr(x);
                let m = &mut self.module;
                let [min, max] = [-2147483648.0, 2147483520.0].map(|limit| m.f32(limit));
                let x = m.glsl(glsl::N_MAX, Type::F32, &[x, min]);
                let x = m.glsl(glsl::N_MIN, Type::F32, &[x, max]);
                let value = m.instruction(op::CONVERT_F_TO_S, Type::I32, &[x]);
                return (value, Type::I32);
            }
            ExprKind::ToFloat(x) => {
                let (x, ty) = self.write_expr(x);
                let op = match ty {
                    Type::I32 => op::CONVERT_S_TO_F,
                    _ => op::CONVERT_U_TO_F,
                };
                let value = self.module.instruction(op, Type::F32, &[x]);
                return (value, Type::F32);
            }
            ExprKind::Integer(value) => return (self.module.u32(value), Type::U32),
            ExprKind::Constant(value) => return (self.module.f32(value), Type::F32),
            ExprKind::Var(var, ty) => {
                let ty = ty.into();
                let is_mutable = self.kernel.is_mutable(var);
                let id = self.var(var);
                let value = if is_mutable {
                    self.module.load(ty, id)
                } else {
                    id
                };
                return (value, ty);
            }
            ExprKind::Function(function, x) => {
                let (x, _) = self.write_expr(x);
                let function = match function {
                    Function::Abs => glsl::F_ABS,
                    Function::Ceil => glsl::CEIL,
                    Function::Exp => glsl::EXP,
                    Function::Floor => glsl::FLOOR,
                    Function::Ln => glsl::LOG,
                    Function::Neg => {
                        let value = (self.module).instruction(op::F_NEGATE, Type::F32, &[x]);
                        return (value, Type::F32);
                    }
                    Function::Round => glsl::ROUND_EVEN,
                    Function::Sqrt => glsl::SQRT,
                    Function::Tanh => glsl::TANH,
                };
                return (self.module.glsl(function, Type::F32, &[x]), Type::F32);
            }
            ExprKind::BinaryFunction(function, x, y) => {
                let function = match function {
                    BinaryFunction::Max => glsl::F_MAX,
                    BinaryFunction::Min => glsl::F_MIN,
                    BinaryFunction::Pow => glsl::POW,
                };
                let args = [x, y].map(|id| self.write_expr(id).0);
                return (self.module.glsl(function, Type::F32, &args), Type::F32);
            }
            ExprKind::MulAdd(x, y, z) => {
                let args = [x, y, z].map(|id| self.write_expr(id).0);
                let result = self.module.glsl(glsl::FMA, Type::F32, &args);
                self.module
                    .decorate(result, decoration::NO_CONTRACTION, &[]);
                return (result, Type::F32);
            }
            ExprKind::And(x, y) => {
                let operands = [x, y].map(|id| self.write_expr(id).0);
                let result = (self.module).instruction(op::LOGICAL_AND, Type::Bool, &operands);
                return (result, Type::Bool);
            }
            ExprKind::Or(x, y) => {
                let operands = [x, y].map(|id| self.write_expr(id).0);
                let result = (self.module).instruction(op::LOGICAL_OR, Type::Bool, &operands);
                return (result, Type::Bool);
            }
            ExprKind::Not(x) => {
                let (x, _) = self.write_expr(x);
                let result = (self.module).instruction(op::LOGICAL_NOT, Type::Bool, &[x]);
                return (result, Type::Bool);
            }
            ExprKind::Select {
                condition,
                if_true,
                if_false,
            } => {
                let [(condition, _), (if_true, ty), (if_false, _)] =
                    [condition, if_true, if_false].map(|operand| self.write_expr(operand));
                let operands = [condition, if_true, if_false];
                return (self.module.instruction(op::SELECT, ty, &operands), ty);
            }
            // Instructions for integers and floats.
            ExprKind::Add(x, y) => ([op::I_ADD, op::F_ADD], x, y),
            ExprKind::Mul(x, y) => ([op::I_MUL, op::F_MUL], x, y),
            ExprKind::Sub(x, y) => ([op::F_SUB; 2], x, y),
            ExprKind::AddSigned(x, y) => ([op::I_ADD; 2], x, y),
            ExprKind::SubSigned(x, y) => ([op::I_SUB; 2], x, y),
            ExprKind::Div(x, y) => ([op::F_DIV; 2], x, y),
            ExprKind::DivInteger(x, y) => ([op::U_DIV; 2], x, y),
            ExprKind::RemInteger(x, y) => ([op::U_MOD; 2], x, y),
            ExprKind::Compare(op, x, y) | ExprKind::CompareValues(op, x, y) => {
                let [(x, ty), (y, _)] = [x, y].map(|id| self.write_expr(id));
                let op = match (op, ty) {
                    (CompareOp::Equal, Type::F32) => op::F_ORD_EQUAL,
                    (CompareOp::Equal, _) => op::I_EQUAL,
                    (CompareOp::Greater, Type::F32) => op::F_ORD_GREATER_THAN,
                    (CompareOp::Greater, Type::I32) => op::S_GREATER_THAN,
                    (CompareOp::Greater, _) => op::U_GREATER_THAN,
                    (CompareOp::Less, Type::F32) => op::F_ORD_LESS_THAN,
                    (CompareOp::Less, Type::I32) => op::S_LESS_THAN,
                    (CompareOp::Less, _) => op::U_LESS_THAN,
                };
                let result = self.module.instruction(op, Type::Bool, &[x, y]);
                return (result, Type::Bool);
            }
        };
        let [(x, ty), (y, _)] = [x, y].map(|id| self.write_expr(id));
        let op = op[usize::from(ty == Type::F32)];
        let result = self.module.instruction(op, ty, &[x, y]);
        // Prevent multiplications and additions from being combined, as kernels which use `MulAdd`
        // expect a specific rounding of each operation.
        if self.uses_mul_add && matches!(op, op::F_ADD | op::F_SUB | op::F_MUL) {
            self.module
                .decorate(result, decoration::NO_CONTRACTION, &[]);
        }
        (result, ty)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Write;
    use std::process::{Command, Stdio};

    use super::module::{HEADER_LEN, op};
    use crate::{Builder, Kernel, SubgroupNames, group_max, group_sum};

    /// Check that a module is valid, using `spirv-val` from
    /// [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools).
    pub(crate) fn validate(code: &[u32]) -> Result<(), String> {
        let mut validator = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spirv-val should be installed");
        let bytes: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
        let mut stdin = validator.stdin.take().unwrap();
        stdin.write_all(&bytes).unwrap();
        drop(stdin);
        let output = validator.wait_with_output().unwrap();
        if output.status.success() {
            Ok(())
        } else {
            Err(String::from_utf8_lossy(&output.stderr).into_owned())
        }
    }

    /// Return the instructions in the function of a module, without their operands.
    fn function_ops(code: &[u32]) -> Vec<u32> {
        let mut ops = Vec::new();
        let mut rest = &code[HEADER_LEN..];
        while let [first, ..] = rest {
            ops.push(first & 0xffff);
            rest = &rest[(first >> 16) as usize..];
        }
        let start = ops.iter().position(|op| *op == op::FUNCTION).unwrap();
        ops.split_off(start)
    }

    #[test]
    fn test_statements() {
        let kernel = Kernel::record("statements", |k| {
            let input = k.named_input("input");
            let output = k.output();
            let [local] = k.local_position(["local"]);
            let x = k.let_("x", input.load(local));
            k.if_(local.less_than(4), || output.store(local, x * x));
        });
        let expected = [
            op::FUNCTION,
            op::LABEL,
            // Local position
            op::LOAD,
            // let x = input[input_offset + local];
            op::ACCESS_CHAIN,
            op::LOAD,
            op::I_ADD,
            op::ACCESS_CHAIN,
            op::LOAD,
            // if (local < 4) {
            op::U_LESS_THAN,
            op::SELECTION_MERGE,
            op::BRANCH_CONDITIONAL,
            op::LABEL,
            // output[output_offset + local] = x * x;
            op::ACCESS_CHAIN,
            op::LOAD,
            op::I_ADD,
            op::ACCESS_CHAIN,
            op::F_MUL,
            op::STORE,
            // }
            op::BRANCH,
            op::LABEL,
            op::RETURN,
            op::FUNCTION_END,
        ];
        assert_eq!(function_ops(&kernel.to_spirv()), expected);
    }

    #[test]
    #[ignore = "requires spirv-val"]
    fn test_validate() {
        fn no_grid(k: Builder) {
            let output = k.output();
            output.store(k.param("n"), 1.0);
        }

        fn threads(k: Builder) {
            let output = k.output();
            let [n, m] = ["n", "m"].map(|name| k.param(name));
            let [x, y, z] = k.thread_position(["x", "y", "z"]);
            output.store((z * m + y) * n + x, 1.0);
        }

        fn rows(k: Builder) {
            let input = k.named_input("input");
            let output = k.output();
            let cols = k.param("cols");
            let [row] = k.group_position(["row"]);
            let [local] = k.local_position(["local"]);
            let subgroup = k.subgroup(SubgroupNames {
                index: "subgroup",
                lane: "lane",
                count: "n_subgroups",
            });
            let x = k.let_("x", input.load(row / 3 % cols + local));
            let highest = group_max(k, "highest", x, subgroup);
            let total = group_sum(k, "total", (x - highest).exp(), subgroup);
            k.for_step("col", local, cols, k.group_size(), |col| {
                let same_col = k.let_("same_col", col);
                output.store(row * cols + same_col, x / total + highest);
            });
        }

        fn tiles(k: Builder) {
            let output = k.output();
            let n = k.param("n");
            let [tile] = k.group_position(["tile"]);
            let [x, y] = k.local_position(["x", "y"]);
            let shared = k.shared_array("shared", 64);
            let sums = k.var("sums", 0.0);
            k.for_step("start", 0, n, 8, |start| {
                let array = k.array("array", 8);
                shared.store(y * 8 + x, 0.5);
                k.barrier();
                array.store(0, 0.5);
                array.add_assign(x, k.let_("value", shared.load(x * 8 + y)));
                let value = k.let_("element", array.load(x));
                k.if_((start + x).less_than(n), || {
                    k.if_(y.greater_than(2), || sums.add_assign(value));
                    k.if_(y.equals(1), || sums.max_assign(value));
                });
                k.barrier();
            });
            output.store((tile * 8 + y) * 8 + x, sums);
        }

        fn fixed_tiles(k: Builder) {
            k.require_group_size([8, 8]);
            tiles(k);
        }

        for (i, kernel) in [no_grid, threads, rows, tiles, fixed_tiles]
            .into_iter()
            .enumerate()
        {
            let result = validate(&Kernel::record("test", kernel).to_spirv());
            assert!(result.is_ok(), "kernel {i}: {result:?}");
        }
    }
}
