//! Builds SPIR-V modules which contain a compute shader.
//!
//! See the [SPIR-V](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html) and
//! [GLSL.std.450](https://registry.khronos.org/SPIR-V/specs/unified1/GLSL.std.450.html)
//! specifications.

use std::collections::HashMap;

use crate::ir::{BinaryOp, Literal, ReduceOp, UnaryOp, ValueType};

const MAGIC: u32 = 0x0723_0203;
const VERSION_1_6: u32 = 0x0001_0600;

/// Instructions.
mod op {
    pub const EXT_INST_IMPORT: u32 = 11;
    pub const EXT_INST: u32 = 12;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT_TRUE: u32 = 41;
    pub const CONSTANT_FALSE: u32 = 42;
    pub const CONSTANT: u32 = 43;
    pub const SPEC_CONSTANT: u32 = 50;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const COMPOSITE_CONSTRUCT: u32 = 80;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const CONVERT_F_TO_S: u32 = 110;
    pub const CONVERT_S_TO_F: u32 = 111;
    pub const CONVERT_U_TO_F: u32 = 112;
    pub const BITCAST: u32 = 124;
    pub const S_NEGATE: u32 = 126;
    pub const F_NEGATE: u32 = 127;
    pub const I_ADD: u32 = 128;
    pub const F_ADD: u32 = 129;
    pub const I_SUB: u32 = 130;
    pub const F_SUB: u32 = 131;
    pub const I_MUL: u32 = 132;
    pub const F_MUL: u32 = 133;
    pub const U_DIV: u32 = 134;
    pub const S_DIV: u32 = 135;
    pub const F_DIV: u32 = 136;
    pub const U_MOD: u32 = 137;
    pub const S_REM: u32 = 138;
    pub const F_REM: u32 = 140;
    pub const LOGICAL_EQUAL: u32 = 164;
    pub const LOGICAL_AND: u32 = 167;
    pub const SELECT: u32 = 169;
    pub const I_EQUAL: u32 = 170;
    pub const U_GREATER_THAN: u32 = 172;
    pub const S_GREATER_THAN: u32 = 173;
    pub const U_LESS_THAN: u32 = 176;
    pub const S_LESS_THAN: u32 = 177;
    pub const F_ORD_EQUAL: u32 = 180;
    pub const F_ORD_LESS_THAN: u32 = 184;
    pub const F_ORD_GREATER_THAN: u32 = 186;
    pub const CONTROL_BARRIER: u32 = 224;
    pub const ATOMIC_STORE: u32 = 228;
    pub const LOOP_MERGE: u32 = 246;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const RETURN: u32 = 253;
    pub const EXECUTION_MODE_ID: u32 = 331;
    pub const GROUP_NON_UNIFORM_ELECT: u32 = 333;
    pub const GROUP_NON_UNIFORM_F_ADD: u32 = 350;
    pub const GROUP_NON_UNIFORM_F_MUL: u32 = 352;
    pub const GROUP_NON_UNIFORM_U_MIN: u32 = 354;
    pub const GROUP_NON_UNIFORM_F_MAX: u32 = 358;
}

/// Functions from the GLSL.std.450 instruction set.
mod glsl {
    pub const ROUND_EVEN: u32 = 2;
    pub const F_ABS: u32 = 4;
    pub const S_ABS: u32 = 5;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const TANH: u32 = 21;
    pub const POW: u32 = 26;
    pub const EXP: u32 = 27;
    pub const LOG: u32 = 28;
    pub const SQRT: u32 = 31;
    pub const F_MIN: u32 = 37;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const F_MAX: u32 = 40;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const FMA: u32 = 50;
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
}

mod capability {
    pub const SHADER: u32 = 1;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
    pub const SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
}

mod execution_mode {
    pub const LOCAL_SIZE_ID: u32 = 38;
    pub const SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
}

mod decoration {
    pub const SPEC_ID: u32 = 1;
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const ALIASED: u32 = 20;
    pub const NON_WRITABLE: u32 = 24;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
    pub const NO_CONTRACTION: u32 = 42;
}

const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_MODEL_GLSL450: u32 = 1;
const EXECUTION_MODEL_GL_COMPUTE: u32 = 5;
const FUNCTION_CONTROL_NONE: u32 = 0;
const SELECTION_CONTROL_NONE: u32 = 0;
const LOOP_CONTROL_NONE: u32 = 0;
const LOOP_CONTROL_UNROLL: u32 = 1;
const GROUP_OPERATION_REDUCE: u32 = 0;
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
const SEMANTICS_ACQUIRE_RELEASE: u32 = 0x8;
const SEMANTICS_WORKGROUP_MEMORY: u32 = 0x100;

/// Name of the function that runs the kernel.
const ENTRY_POINT: &str = "main";

/// Values which are provided by the device.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BuiltIn {
    NumWorkgroups = 24,
    WorkgroupId = 26,
    LocalInvocationIndex = 29,
    NumSubgroups = 38,
    SubgroupId = 40,
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum StorageClass {
    Input = 1,
    Workgroup = 4,
    Function = 7,
    PushConstant = 9,
    StorageBuffer = 12,
}

type Id = u32;

/// Types of values in shaders.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Type {
    Scalar(ValueType),

    /// A vector of 4 floats.
    Vec4,

    /// A vector of 3 unsigned integers.
    Uvec3,
}

pub const BOOL: Type = Type::Scalar(ValueType::Bool);
pub const F32: Type = Type::Scalar(ValueType::F32);
pub const I32: Type = Type::Scalar(ValueType::I32);
pub const U32: Type = Type::Scalar(ValueType::U32);

/// The result of an instruction.
#[derive(Copy, Clone, Debug)]
pub struct Value {
    id: Id,
    ty: Type,
}

/// A variable which is different for each thread.
#[derive(Copy, Clone, Debug)]
pub struct Variable(Value);

/// An array that is not a value, because it is in a buffer or in shared memory.
#[derive(Copy, Clone, Debug)]
pub struct Array {
    id: Id,
    class: StorageClass,
    element: Type,
}

/// A block that has not been completed.
#[must_use]
pub struct OpenIf {
    merge: Id,
}

/// A loop that has not been completed.
#[must_use]
pub struct OpenLoop {
    counter: Variable,
    step: Value,
    header: Id,
    next: Id,
    merge: Id,
}

/// Append an instruction to a list.
fn emit(code: &mut Vec<u32>, op: u32, operands: &[u32]) {
    code.push((operands.len() as u32 + 1) << 16 | op);
    code.extend_from_slice(operands);
}

/// Return the words that contain a null-terminated string.
fn string_words(value: &str) -> Vec<u32> {
    let mut bytes = value.as_bytes().to_vec();
    bytes.resize((bytes.len() + 1).next_multiple_of(4), 0);
    (bytes.as_chunks().0.iter())
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

pub struct Builder {
    next_id: Id,

    /// IDs of types and constants, which should only be declared once.
    globals_by_content: HashMap<Vec<u32>, Id>,
    decorations: Vec<u32>,

    /// Types, constants and global variables.
    globals: Vec<u32>,

    /// Declarations of [`Variable`]s, which must be at the start of the function.
    variables: Vec<u32>,

    /// Instructions that run before `body`. See [`at_start`](Self::at_start).
    start: Vec<u32>,
    body: Vec<u32>,

    /// Global variables that the shader uses.
    interface: Vec<Id>,
    built_ins: HashMap<BuiltIn, Value>,
    glsl: Id,
    workgroup_size: Value,
    uses_subgroups: bool,

    /// Whether multiplications and additions must be rounded separately.
    exact: bool,
}

impl Builder {
    /// Create a shader. The number of threads in each workgroup is a specialization constant with
    /// an ID of zero.
    ///
    /// If `exact` is true, devices must round the result of each operation, instead of combining
    /// multiplications and additions.
    pub fn new(exact: bool) -> Builder {
        let mut builder = Builder {
            next_id: 2,
            globals_by_content: HashMap::new(),
            decorations: Vec::new(),
            globals: Vec::new(),
            variables: Vec::new(),
            start: Vec::new(),
            body: Vec::new(),
            interface: Vec::new(),
            built_ins: HashMap::new(),
            glsl: 1,
            workgroup_size: Value { id: 0, ty: U32 },
            uses_subgroups: false,
            exact,
        };
        let ty = builder.type_id(U32);
        let id = builder.new_id();
        emit(&mut builder.globals, op::SPEC_CONSTANT, &[ty, id, 1]);
        builder.decorate(id, decoration::SPEC_ID, &[0]);
        builder.workgroup_size.id = id;
        builder
    }

    /// Return the code of the shader.
    pub fn finish(mut self) -> Vec<u32> {
        emit(&mut self.body, op::RETURN, &[]);
        emit(&mut self.body, op::FUNCTION_END, &[]);
        let void = self.global(op::TYPE_VOID, None, &[]);
        let function_type = self.global(op::TYPE_FUNCTION, None, &[void]);
        let one = self.u32(1).id;
        let main = self.new_id();
        let label = self.new_id();

        let mut code = vec![MAGIC, VERSION_1_6, 0 /* generator */, self.next_id, 0];
        let mut capabilities = vec![capability::SHADER, capability::SIGNED_ZERO_INF_NAN_PRESERVE];
        if self.uses_subgroups {
            capabilities.extend([
                capability::GROUP_NON_UNIFORM,
                capability::GROUP_NON_UNIFORM_ARITHMETIC,
            ]);
        }
        for capability in capabilities {
            emit(&mut code, op::CAPABILITY, &[capability]);
        }
        let import = [vec![self.glsl], string_words("GLSL.std.450")].concat();
        emit(&mut code, op::EXT_INST_IMPORT, &import);
        emit(
            &mut code,
            op::MEMORY_MODEL,
            &[ADDRESSING_LOGICAL, MEMORY_MODEL_GLSL450],
        );
        let entry_point = [
            vec![EXECUTION_MODEL_GL_COMPUTE, main],
            string_words(ENTRY_POINT),
            self.interface,
        ];
        emit(&mut code, op::ENTRY_POINT, &entry_point.concat());
        emit(
            &mut code,
            op::EXECUTION_MODE_ID,
            &[
                main,
                execution_mode::LOCAL_SIZE_ID,
                self.workgroup_size.id,
                one,
                one,
            ],
        );
        emit(
            &mut code,
            op::EXECUTION_MODE,
            &[main, execution_mode::SIGNED_ZERO_INF_NAN_PRESERVE, 32],
        );
        code.extend(self.decorations);
        code.extend(self.globals);
        let function = [void, main, FUNCTION_CONTROL_NONE, function_type];
        emit(&mut code, op::FUNCTION, &function);
        emit(&mut code, op::LABEL, &[label]);
        code.extend(self.variables);
        code.extend(self.start);
        code.extend(self.body);
        code
    }

    fn new_id(&mut self) -> Id {
        self.next_id += 1;
        self.next_id - 1
    }

    fn decorate(&mut self, id: Id, decoration: u32, args: &[u32]) {
        let operands = [&[id, decoration], args].concat();
        emit(&mut self.decorations, op::DECORATE, &operands);
    }

    /// Return the ID of a type or constant, after declaring it if this is the first use.
    ///
    /// Constants have a type, which precedes the result in instructions.
    fn global(&mut self, op: u32, ty: Option<Id>, operands: &[u32]) -> Id {
        let key = [&[op, ty.unwrap_or(0)], operands].concat();
        if let Some(id) = self.globals_by_content.get(&key) {
            return *id;
        }
        let id = self.new_id();
        let words: Vec<_> = ty.into_iter().chain([id]).collect();
        emit(&mut self.globals, op, &[&words, operands].concat());
        self.globals_by_content.insert(key, id);
        id
    }

    fn type_id(&mut self, ty: Type) -> Id {
        match ty {
            Type::Scalar(ValueType::Bool) => self.global(op::TYPE_BOOL, None, &[]),
            Type::Scalar(ValueType::I32) => self.global(op::TYPE_INT, None, &[32, 1]),
            Type::Scalar(ValueType::U32) => self.global(op::TYPE_INT, None, &[32, 0]),
            Type::Scalar(ValueType::F32) => self.global(op::TYPE_FLOAT, None, &[32]),
            Type::Vec4 => {
                let element = self.type_id(F32);
                self.global(op::TYPE_VECTOR, None, &[element, 4])
            }
            Type::Uvec3 => {
                let element = self.type_id(U32);
                self.global(op::TYPE_VECTOR, None, &[element, 3])
            }
        }
    }

    fn pointer_type(&mut self, class: StorageClass, target: Id) -> Id {
        self.global(op::TYPE_POINTER, None, &[class as u32, target])
    }

    /// Declare a variable outside of the function.
    fn global_variable(&mut self, class: StorageClass, ty: Id) -> Id {
        let pointer = self.pointer_type(class, ty);
        let id = self.new_id();
        emit(
            &mut self.globals,
            op::VARIABLE,
            &[pointer, id, class as u32],
        );
        self.interface.push(id);
        id
    }

    /// Declare a struct which contains an array of 4-byte values, and return a variable with this
    /// type.
    fn block(&mut self, class: StorageClass, element: Type, array_type: Id) -> Array {
        let block = self.new_id();
        emit(&mut self.globals, op::TYPE_STRUCT, &[block, array_type]);
        self.decorate(array_type, decoration::ARRAY_STRIDE, &[4]);
        self.decorate(block, decoration::BLOCK, &[]);
        emit(
            &mut self.decorations,
            op::MEMBER_DECORATE,
            &[block, 0, decoration::OFFSET, 0],
        );
        Array {
            id: self.global_variable(class, block),
            class,
            element,
        }
    }

    /// Declare a storage buffer, which can overlap other buffers.
    pub fn buffer(&mut self, binding: u32, element: Type, is_writable: bool) -> Array {
        let element_type = self.type_id(element);
        let array_type = self.new_id();
        emit(
            &mut self.globals,
            op::TYPE_RUNTIME_ARRAY,
            &[array_type, element_type],
        );
        let array = self.block(StorageClass::StorageBuffer, element, array_type);
        self.decorate(array.id, decoration::DESCRIPTOR_SET, &[0]);
        self.decorate(array.id, decoration::BINDING, &[binding]);
        self.decorate(array.id, decoration::ALIASED, &[]);
        if !is_writable {
            self.decorate(array.id, decoration::NON_WRITABLE, &[]);
        }
        array
    }

    /// Declare push constants, which are an array of unsigned integers.
    ///
    /// A shader can only have one of these.
    pub fn push_constants(&mut self, len: u32) -> Array {
        let element_type = self.type_id(U32);
        let len = self.u32(len).id;
        let array_type = self.new_id();
        emit(
            &mut self.globals,
            op::TYPE_ARRAY,
            &[array_type, element_type, len],
        );
        self.block(StorageClass::PushConstant, U32, array_type)
    }

    /// Declare an array which is shared by the threads in a workgroup.
    pub fn shared_array(&mut self, element: Type, len: usize) -> Array {
        let element_type = self.type_id(element);
        let len = self.u32(len as u32).id;
        let array_type = self.global(op::TYPE_ARRAY, None, &[element_type, len]);
        Array {
            id: self.global_variable(StorageClass::Workgroup, array_type),
            class: StorageClass::Workgroup,
            element,
        }
    }

    /// Declare a variable and set its value.
    pub fn variable(&mut self, value: Value) -> Variable {
        let ty = self.type_id(value.ty);
        let pointer = self.pointer_type(StorageClass::Function, ty);
        let id = self.new_id();
        emit(
            &mut self.variables,
            op::VARIABLE,
            &[pointer, id, StorageClass::Function as u32],
        );
        let variable = Variable(Value { id, ty: value.ty });
        self.set(variable, value);
        variable
    }

    pub fn get(&mut self, variable: Variable) -> Value {
        let Variable(Value { id, ty }) = variable;
        self.instruction(op::LOAD, ty, &[id])
    }

    pub fn set(&mut self, variable: Variable, value: Value) {
        assert_eq!(variable.0.ty, value.ty);
        emit(&mut self.body, op::STORE, &[variable.0.id, value.id]);
    }

    fn element_pointer(&mut self, array: Array, index: Value) -> Id {
        let element = self.type_id(array.element);
        let pointer = self.pointer_type(array.class, element);
        let id = self.new_id();
        let mut operands = vec![pointer, id, array.id];
        if array.class != StorageClass::Workgroup {
            // Select the array inside the struct.
            operands.push(self.u32(0).id);
        }
        operands.push(index.id);
        emit(&mut self.body, op::ACCESS_CHAIN, &operands);
        id
    }

    pub fn load(&mut self, array: Array, index: Value) -> Value {
        let pointer = self.element_pointer(array, index);
        self.instruction(op::LOAD, array.element, &[pointer])
    }

    pub fn store(&mut self, array: Array, index: Value, value: Value) {
        assert_eq!(array.element, value.ty);
        let pointer = self.element_pointer(array, index);
        emit(&mut self.body, op::STORE, &[pointer, value.id]);
    }

    /// Store an integer in an element that other threads can store to at the same time.
    pub fn store_atomic(&mut self, array: Array, index: Value, value: Value) {
        assert_eq!(array.element, value.ty);
        let pointer = self.element_pointer(array, index);
        let scope = self.u32(SCOPE_DEVICE).id;
        // This doesn't order accesses to other elements.
        let semantics = self.u32(0).id;
        emit(
            &mut self.body,
            op::ATOMIC_STORE,
            &[pointer, scope, semantics, value.id],
        );
    }

    /// Write instructions at the start of the function, so that the result can be used in any block.
    ///
    /// `write` can only use values which were created in the same way, and can't create blocks.
    pub fn at_start(&mut self, write: impl FnOnce(&mut Self) -> Value) -> Value {
        std::mem::swap(&mut self.start, &mut self.body);
        let value = write(self);
        std::mem::swap(&mut self.start, &mut self.body);
        value
    }

    /// Return a value which is provided by the device.
    pub fn built_in(&mut self, built_in: BuiltIn) -> Value {
        if let Some(value) = self.built_ins.get(&built_in) {
            return *value;
        }
        let ty = match built_in {
            BuiltIn::NumWorkgroups | BuiltIn::WorkgroupId => Type::Uvec3,
            BuiltIn::LocalInvocationIndex => U32,
            BuiltIn::NumSubgroups | BuiltIn::SubgroupId => {
                self.uses_subgroups = true;
                U32
            }
        };
        let type_id = self.type_id(ty);
        let id = self.global_variable(StorageClass::Input, type_id);
        self.decorate(id, decoration::BUILT_IN, &[built_in as u32]);
        let value = self.at_start(|b| b.instruction(op::LOAD, ty, &[id]));
        self.built_ins.insert(built_in, value);
        value
    }

    /// Return the number of threads in each workgroup.
    pub fn workgroup_size(&self) -> Value {
        self.workgroup_size
    }

    pub fn literal(&mut self, literal: Literal) -> Value {
        let (ty, bits) = match literal {
            Literal::F32(value) => (F32, value.to_bits()),
            Literal::I32(value) => (I32, value as u32),
            Literal::U32(value) => (U32, value),
            Literal::Bool(value) => {
                let ty = self.type_id(BOOL);
                let op = match value {
                    true => op::CONSTANT_TRUE,
                    false => op::CONSTANT_FALSE,
                };
                let id = self.global(op, Some(ty), &[]);
                return Value { id, ty: BOOL };
            }
        };
        let type_id = self.type_id(ty);
        let id = self.global(op::CONSTANT, Some(type_id), &[bits]);
        Value { id, ty }
    }

    pub fn u32(&mut self, value: u32) -> Value {
        self.literal(Literal::U32(value))
    }

    pub fn f32(&mut self, value: f32) -> Value {
        self.literal(Literal::F32(value))
    }

    /// Append an instruction which has a result.
    fn instruction(&mut self, op: u32, ty: Type, operands: &[u32]) -> Value {
        let type_id = self.type_id(ty);
        let id = self.new_id();
        emit(&mut self.body, op, &[&[type_id, id], operands].concat());
        Value { id, ty }
    }

    /// Call a function from the GLSL.std.450 instruction set.
    fn glsl(&mut self, function: u32, args: &[Value]) -> Value {
        let mut operands = vec![self.glsl, function];
        operands.extend(args.iter().map(|arg| arg.id));
        self.instruction(op::EXT_INST, args[0].ty, &operands)
    }

    pub fn unary(&mut self, op: UnaryOp, x: Value) -> Value {
        let function = match (op, x.ty) {
            (UnaryOp::Neg, F32) => return self.instruction(op::F_NEGATE, F32, &[x.id]),
            (UnaryOp::Neg, ty) => return self.instruction(op::S_NEGATE, ty, &[x.id]),
            (UnaryOp::ToFloat, F32) | (UnaryOp::ToUint, U32) => return x,
            (UnaryOp::ToFloat, I32) => return self.instruction(op::CONVERT_S_TO_F, F32, &[x.id]),
            (UnaryOp::ToFloat, _) => return self.instruction(op::CONVERT_U_TO_F, F32, &[x.id]),
            (UnaryOp::ToUint, F32) => {
                // The result of converting a value which is out of range is undefined. The upper
                // limit is the largest float that fits in an `i32`.
                let [min, max] = [-2147483648.0, 2147483520.0].map(|limit| self.f32(limit));
                let x = self.glsl(glsl::N_MAX, &[x, min]);
                let x = self.glsl(glsl::N_MIN, &[x, max]);
                let x = self.instruction(op::CONVERT_F_TO_S, I32, &[x.id]);
                return self.bitcast(x, U32);
            }
            (UnaryOp::ToUint, _) => return self.bitcast(x, U32),
            (UnaryOp::ToInt, _) => return self.bitcast(x, I32),
            (UnaryOp::Abs, I32) => glsl::S_ABS,
            (UnaryOp::Abs, _) => glsl::F_ABS,
            (UnaryOp::Ceil, _) => glsl::CEIL,
            (UnaryOp::Exp, _) => glsl::EXP,
            (UnaryOp::Floor, _) => glsl::FLOOR,
            (UnaryOp::Log, _) => glsl::LOG,
            (UnaryOp::Round, _) => glsl::ROUND_EVEN,
            (UnaryOp::Sqrt, _) => glsl::SQRT,
            (UnaryOp::Tanh, _) => glsl::TANH,
        };
        self.glsl(function, &[x])
    }

    pub fn binary(&mut self, op: BinaryOp, x: Value, y: Value) -> Value {
        assert_eq!(x.ty, y.ty, "types of operands for {op:?} don't match");
        let is_float = matches!(x.ty, F32 | Type::Vec4);
        let is_signed = x.ty == I32;
        // Choose from instructions for floats, signed integers and unsigned integers.
        let choose = |float, signed, unsigned| match (is_float, is_signed) {
            (true, _) => float,
            (false, true) => signed,
            (false, false) => unsigned,
        };
        let (instruction, ty) = match op {
            BinaryOp::Add => (choose(op::F_ADD, op::I_ADD, op::I_ADD), x.ty),
            BinaryOp::Sub => (choose(op::F_SUB, op::I_SUB, op::I_SUB), x.ty),
            BinaryOp::Mul => (choose(op::F_MUL, op::I_MUL, op::I_MUL), x.ty),
            BinaryOp::Div => (choose(op::F_DIV, op::S_DIV, op::U_DIV), x.ty),
            BinaryOp::Rem => (choose(op::F_REM, op::S_REM, op::U_MOD), x.ty),
            BinaryOp::Greater => (
                choose(
                    op::F_ORD_GREATER_THAN,
                    op::S_GREATER_THAN,
                    op::U_GREATER_THAN,
                ),
                BOOL,
            ),
            BinaryOp::Less => (
                choose(op::F_ORD_LESS_THAN, op::S_LESS_THAN, op::U_LESS_THAN),
                BOOL,
            ),
            BinaryOp::Equal if x.ty == BOOL => (op::LOGICAL_EQUAL, BOOL),
            BinaryOp::Equal => (choose(op::F_ORD_EQUAL, op::I_EQUAL, op::I_EQUAL), BOOL),
            BinaryOp::And => (op::LOGICAL_AND, BOOL),
            BinaryOp::Min => {
                return self.glsl(choose(glsl::F_MIN, glsl::S_MIN, glsl::U_MIN), &[x, y]);
            }
            BinaryOp::Max => {
                return self.glsl(choose(glsl::F_MAX, glsl::S_MAX, glsl::U_MAX), &[x, y]);
            }
            BinaryOp::Pow => return self.glsl(glsl::POW, &[x, y]),
        };
        let result = self.instruction(instruction, ty, &[x.id, y.id]);
        if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul) && is_float {
            self.set_exact(result);
        }
        result
    }

    fn set_exact(&mut self, result: Value) {
        if self.exact {
            self.decorate(result.id, decoration::NO_CONTRACTION, &[]);
        }
    }

    pub fn add(&mut self, x: Value, y: Value) -> Value {
        self.binary(BinaryOp::Add, x, y)
    }

    pub fn mul(&mut self, x: Value, y: Value) -> Value {
        self.binary(BinaryOp::Mul, x, y)
    }

    pub fn less(&mut self, x: Value, y: Value) -> Value {
        self.binary(BinaryOp::Less, x, y)
    }

    /// Multiply by a constant.
    pub fn scale(&mut self, x: Value, by: usize) -> Value {
        let by = self.u32(by as u32);
        self.mul(x, by)
    }

    /// Add a constant.
    pub fn offset(&mut self, x: Value, by: usize) -> Value {
        let by = self.u32(by as u32);
        self.add(x, by)
    }

    /// Divide by a constant, and return the result and remainder.
    pub fn div_rem(&mut self, x: Value, by: usize) -> [Value; 2] {
        let by = self.u32(by as u32);
        [BinaryOp::Div, BinaryOp::Rem].map(|op| self.binary(op, x, by))
    }

    /// Return `x * y + z`.
    pub fn mul_add(&mut self, x: Value, y: Value, z: Value) -> Value {
        let result = self.glsl(glsl::FMA, &[x, y, z]);
        self.set_exact(result);
        result
    }

    pub fn select(&mut self, condition: Value, if_true: Value, if_false: Value) -> Value {
        assert_eq!(if_true.ty, if_false.ty);
        let operands = [condition.id, if_true.id, if_false.id];
        self.instruction(op::SELECT, if_true.ty, &operands)
    }

    /// Return a value with the same bits and a different type.
    pub fn bitcast(&mut self, x: Value, ty: Type) -> Value {
        self.instruction(op::BITCAST, ty, &[x.id])
    }

    pub fn vec4(&mut self, elements: [Value; 4]) -> Value {
        let ids = elements.map(|x| x.id);
        self.instruction(op::COMPOSITE_CONSTRUCT, Type::Vec4, &ids)
    }

    /// Return a component of a vector.
    pub fn component(&mut self, vector: Value, index: usize) -> Value {
        let ty = match vector.ty {
            Type::Vec4 => F32,
            Type::Uvec3 => U32,
            Type::Scalar(_) => unreachable!("value is not a vector"),
        };
        self.instruction(op::COMPOSITE_EXTRACT, ty, &[vector.id, index as u32])
    }

    /// Wait for all threads in the workgroup, and make changes to shared memory visible to them.
    pub fn barrier(&mut self) {
        let scope = self.u32(SCOPE_WORKGROUP).id;
        let semantics = SEMANTICS_ACQUIRE_RELEASE | SEMANTICS_WORKGROUP_MEMORY;
        let semantics = self.u32(semantics).id;
        let operands = [scope, scope, semantics];
        emit(&mut self.body, op::CONTROL_BARRIER, &operands);
    }

    /// Combine a value from each thread in a subgroup.
    pub fn subgroup_reduce(&mut self, op: ReduceOp, x: Value) -> Value {
        self.uses_subgroups = true;
        let scope = self.u32(SCOPE_SUBGROUP).id;
        let op = match op {
            ReduceOp::Sum => op::GROUP_NON_UNIFORM_F_ADD,
            ReduceOp::Product => op::GROUP_NON_UNIFORM_F_MUL,
            ReduceOp::Max => op::GROUP_NON_UNIFORM_F_MAX,
            ReduceOp::Min => op::GROUP_NON_UNIFORM_U_MIN,
        };
        self.instruction(op, x.ty, &[scope, GROUP_OPERATION_REDUCE, x.id])
    }

    /// Return a boolean which is true in one thread of each subgroup.
    pub fn subgroup_elect(&mut self) -> Value {
        self.uses_subgroups = true;
        let scope = self.u32(SCOPE_SUBGROUP).id;
        self.instruction(op::GROUP_NON_UNIFORM_ELECT, BOOL, &[scope])
    }

    fn label(&mut self, id: Id) {
        emit(&mut self.body, op::LABEL, &[id]);
    }

    fn branch(&mut self, target: Id) {
        emit(&mut self.body, op::BRANCH, &[target]);
    }

    fn branch_if(&mut self, condition: Value, if_true: Id, if_false: Id) {
        let operands = [condition.id, if_true, if_false];
        emit(&mut self.body, op::BRANCH_CONDITIONAL, &operands);
    }

    /// Start a block that only runs if a condition is true.
    pub fn begin_if(&mut self, condition: Value) -> OpenIf {
        let [body, merge] = [(); 2].map(|_| self.new_id());
        let operands = [merge, SELECTION_CONTROL_NONE];
        emit(&mut self.body, op::SELECTION_MERGE, &operands);
        self.branch_if(condition, body, merge);
        self.label(body);
        OpenIf { merge }
    }

    pub fn end_if(&mut self, block: OpenIf) {
        self.branch(block.merge);
        self.label(block.merge);
    }

    /// Start a loop over the integers from `start` to `end`, and return the current one.
    ///
    /// If `unroll` is true, `end` should be a small constant.
    pub fn begin_loop(
        &mut self,
        [start, end, step]: [Value; 3],
        unroll: bool,
    ) -> (OpenLoop, Value) {
        let counter = self.variable(start);
        let [header, condition, body, next, merge] = [(); 5].map(|_| self.new_id());
        self.branch(header);
        self.label(header);
        let control = if unroll {
            LOOP_CONTROL_UNROLL
        } else {
            LOOP_CONTROL_NONE
        };
        emit(&mut self.body, op::LOOP_MERGE, &[merge, next, control]);
        self.branch(condition);
        self.label(condition);
        let index = self.get(counter);
        let is_inside = self.less(index, end);
        self.branch_if(is_inside, body, merge);
        self.label(body);
        let block = OpenLoop {
            counter,
            step,
            header,
            next,
            merge,
        };
        (block, index)
    }

    pub fn end_loop(&mut self, block: OpenLoop) {
        self.branch(block.next);
        self.label(block.next);
        let index = self.get(block.counter);
        let index = self.add(index, block.step);
        self.set(block.counter, index);
        self.branch(block.header);
        self.label(block.merge);
    }
}
