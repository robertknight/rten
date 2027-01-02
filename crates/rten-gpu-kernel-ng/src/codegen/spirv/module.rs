//! Builds SPIR-V modules.
//!
//! See the [SPIR-V](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html) and
//! [GLSL.std.450](https://registry.khronos.org/SPIR-V/specs/unified1/GLSL.std.450.html)
//! specifications.

use std::collections::HashMap;

const MAGIC: u32 = 0x0723_0203;
const VERSION_1_6: u32 = 0x0001_0600;

/// Number of words before the first instruction.
#[cfg(any(test, feature = "interpreter"))]
pub const HEADER_LEN: usize = 5;

/// Instructions.
pub mod op {
    pub const NAME: u32 = 5;
    pub const MEMBER_NAME: u32 = 6;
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
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_NULL: u32 = 46;
    pub const SPEC_CONSTANT: u32 = 50;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const COPY_OBJECT: u32 = 83;
    pub const CONVERT_F_TO_S: u32 = 110;
    pub const CONVERT_S_TO_F: u32 = 111;
    pub const CONVERT_U_TO_F: u32 = 112;
    pub const BITCAST: u32 = 124;
    pub const F_NEGATE: u32 = 127;
    pub const I_ADD: u32 = 128;
    pub const F_ADD: u32 = 129;
    pub const I_SUB: u32 = 130;
    pub const F_SUB: u32 = 131;
    pub const I_MUL: u32 = 132;
    pub const F_MUL: u32 = 133;
    pub const U_DIV: u32 = 134;
    pub const F_DIV: u32 = 136;
    pub const U_MOD: u32 = 137;
    pub const LOGICAL_OR: u32 = 166;
    pub const LOGICAL_AND: u32 = 167;
    pub const LOGICAL_NOT: u32 = 168;
    pub const SELECT: u32 = 169;
    pub const I_EQUAL: u32 = 170;
    pub const U_GREATER_THAN: u32 = 172;
    pub const S_GREATER_THAN: u32 = 173;
    pub const U_GREATER_THAN_EQUAL: u32 = 174;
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
    pub const GROUP_NON_UNIFORM_F_ADD: u32 = 350;
    pub const GROUP_NON_UNIFORM_F_MUL: u32 = 352;
    pub const GROUP_NON_UNIFORM_S_MIN: u32 = 353;
    pub const GROUP_NON_UNIFORM_F_MIN: u32 = 355;
    pub const GROUP_NON_UNIFORM_S_MAX: u32 = 356;
    pub const GROUP_NON_UNIFORM_F_MAX: u32 = 358;
}

/// Functions from the GLSL.std.450 instruction set.
pub mod glsl {
    pub const ROUND_EVEN: u32 = 2;
    pub const F_ABS: u32 = 4;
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

pub mod decoration {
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

/// Values which are provided by the device.
#[derive(Copy, Clone, Debug)]
pub enum BuiltIn {
    NumWorkgroups = 24,
    WorkgroupId = 26,
    LocalInvocationId = 27,
    LocalInvocationIndex = 29,
    NumSubgroups = 38,
    SubgroupId = 40,
    SubgroupLocalInvocationId = 41,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum StorageClass {
    Input = 1,
    Workgroup = 4,
    Function = 7,
    PushConstant = 9,
    StorageBuffer = 12,
}

/// Identifies the result of an instruction.
pub type Id = u32;

/// Types of values.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Type {
    Bool,
    U32,
    I32,
    F32,

    /// A vector of 3 unsigned integers.
    Uvec3,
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

/// A module which contains one compute shader.
///
/// The instructions in a module have a fixed order, so this has a list for each section.
pub struct Module {
    next_id: Id,

    /// IDs of types and constants, which can only be declared once.
    globals_by_content: HashMap<Vec<u32>, Id>,
    names: Vec<u32>,
    decorations: Vec<u32>,

    /// Types, constants and variables outside of the function.
    globals: Vec<u32>,

    /// Variables in the function, which have to be declared at the start of it.
    variables: Vec<u32>,
    body: Vec<u32>,

    /// Variables outside of the function.
    interface: Vec<Id>,

    /// ID of the GLSL.std.450 instruction set.
    glsl: Id,
}

impl Module {
    pub fn new() -> Module {
        Module {
            next_id: 2,
            globals_by_content: HashMap::new(),
            names: Vec::new(),
            decorations: Vec::new(),
            globals: Vec::new(),
            variables: Vec::new(),
            body: Vec::new(),
            interface: Vec::new(),
            glsl: 1,
        }
    }

    /// Return the code of the module.
    ///
    /// `name` is a name for the function, and `group_size` contains the IDs of constants.
    pub fn finish(mut self, name: &str, group_size: [Id; 3], uses_subgroups: bool) -> Vec<u32> {
        self.emit(op::RETURN, &[]);
        self.emit(op::FUNCTION_END, &[]);
        let void = self.global(op::TYPE_VOID, None, &[]);
        let function_type = self.global(op::TYPE_FUNCTION, None, &[void]);
        let [function, label] = [(); 2].map(|_| self.new_id());
        self.name(function, name);

        let mut code = vec![MAGIC, VERSION_1_6, 0 /* generator */, self.next_id, 0];
        let mut capabilities = vec![capability::SHADER, capability::SIGNED_ZERO_INF_NAN_PRESERVE];
        if uses_subgroups {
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
        let memory_model = [ADDRESSING_LOGICAL, MEMORY_MODEL_GLSL450];
        emit(&mut code, op::MEMORY_MODEL, &memory_model);
        let entry_point = [
            vec![EXECUTION_MODEL_GL_COMPUTE, function],
            string_words("main"),
            self.interface,
        ];
        emit(&mut code, op::ENTRY_POINT, &entry_point.concat());
        let [x, y, z] = group_size;
        let local_size = [function, execution_mode::LOCAL_SIZE_ID, x, y, z];
        emit(&mut code, op::EXECUTION_MODE_ID, &local_size);
        // Kernels can use infinity, for example to mask elements.
        let float_mode = [function, execution_mode::SIGNED_ZERO_INF_NAN_PRESERVE, 32];
        emit(&mut code, op::EXECUTION_MODE, &float_mode);
        code.extend(self.names);
        code.extend(self.decorations);
        code.extend(self.globals);
        let declaration = [void, function, FUNCTION_CONTROL_NONE, function_type];
        emit(&mut code, op::FUNCTION, &declaration);
        emit(&mut code, op::LABEL, &[label]);
        code.extend(self.variables);
        code.extend(self.body);
        code
    }

    pub fn new_id(&mut self) -> Id {
        self.next_id += 1;
        self.next_id - 1
    }

    /// Set the name of a result. This only helps people to read the module.
    pub fn name(&mut self, id: Id, name: &str) {
        let operands = [vec![id], string_words(name)].concat();
        emit(&mut self.names, op::NAME, &operands);
    }

    pub fn decorate(&mut self, id: Id, decoration: u32, args: &[u32]) {
        let operands = [&[id, decoration], args].concat();
        emit(&mut self.decorations, op::DECORATE, &operands);
    }

    /// Append an instruction without a result to the function.
    pub fn emit(&mut self, op: u32, operands: &[u32]) {
        emit(&mut self.body, op, operands);
    }

    /// Append an instruction with a result to the function.
    pub fn instruction(&mut self, op: u32, ty: Type, operands: &[u32]) -> Id {
        let ty = self.type_id(ty);
        let id = self.new_id();
        self.emit(op, &[&[ty, id], operands].concat());
        id
    }

    /// Call a function from the GLSL.std.450 instruction set.
    pub fn glsl(&mut self, function: u32, ty: Type, args: &[Id]) -> Id {
        let operands = [&[self.glsl, function], args].concat();
        self.instruction(op::EXT_INST, ty, &operands)
    }

    /// Return the ID of a type or constant, after declaring it if this is the first use.
    ///
    /// Constants have a type, which precedes the result in instructions.
    pub fn global(&mut self, op: u32, ty: Option<Id>, operands: &[u32]) -> Id {
        let key = [&[op, ty.unwrap_or(0)], operands].concat();
        if let Some(id) = self.globals_by_content.get(&key) {
            return *id;
        }
        let id = self.declare_global(op, ty, operands);
        self.globals_by_content.insert(key, id);
        id
    }

    /// Declare a type or constant which is different from all others.
    fn declare_global(&mut self, op: u32, ty: Option<Id>, operands: &[u32]) -> Id {
        let id = self.new_id();
        let result: Vec<_> = ty.into_iter().chain([id]).collect();
        emit(&mut self.globals, op, &[&result, operands].concat());
        id
    }

    pub fn type_id(&mut self, ty: Type) -> Id {
        match ty {
            Type::Bool => self.global(op::TYPE_BOOL, None, &[]),
            Type::U32 => self.global(op::TYPE_INT, None, &[32, 0]),
            Type::I32 => self.global(op::TYPE_INT, None, &[32, 1]),
            Type::F32 => self.global(op::TYPE_FLOAT, None, &[32]),
            Type::Uvec3 => {
                let element = self.type_id(Type::U32);
                self.global(op::TYPE_VECTOR, None, &[element, 3])
            }
        }
    }

    pub fn u32(&mut self, value: u32) -> Id {
        let ty = self.type_id(Type::U32);
        self.global(op::CONSTANT, Some(ty), &[value])
    }

    pub fn i32(&mut self, value: i32) -> Id {
        let ty = self.type_id(Type::I32);
        self.global(op::CONSTANT, Some(ty), &[value.cast_unsigned()])
    }

    pub fn f32(&mut self, value: f32) -> Id {
        let ty = self.type_id(Type::F32);
        self.global(op::CONSTANT, Some(ty), &[value.to_bits()])
    }

    /// Declare an integer which is set when the shader is compiled for a device.
    pub fn specialization_constant(&mut self, spec_id: u32) -> Id {
        let ty = self.type_id(Type::U32);
        let id = self.declare_global(op::SPEC_CONSTANT, Some(ty), &[1]);
        self.decorate(id, decoration::SPEC_ID, &[spec_id]);
        id
    }

    /// Return the type of an array.
    pub fn array_type(&mut self, ty: Type, len: u32) -> Id {
        let element = self.type_id(ty);
        let len = self.u32(len);
        self.global(op::TYPE_ARRAY, None, &[element, len])
    }

    /// Declare a variable outside of the function, given the ID of its type.
    pub fn global_variable(&mut self, class: StorageClass, ty: Id) -> Id {
        let pointer = self.global(op::TYPE_POINTER, None, &[class as u32, ty]);
        let id = self.declare_global(op::VARIABLE, Some(pointer), &[class as u32]);
        self.interface.push(id);
        id
    }

    /// Declare a variable in the function, given the ID of its type.
    pub fn local_variable(&mut self, ty: Id) -> Id {
        let class = StorageClass::Function as u32;
        let pointer = self.global(op::TYPE_POINTER, None, &[class, ty]);
        let id = self.new_id();
        emit(&mut self.variables, op::VARIABLE, &[pointer, id, class]);
        id
    }

    /// Declare a struct and a variable which contains it. `fields` has the type and name of each
    /// field. They all have a size of 4 bytes, except that the last one can be an array.
    fn block(&mut self, class: StorageClass, fields: &[(Id, &str)]) -> Id {
        let types: Vec<Id> = fields.iter().map(|(ty, _)| *ty).collect();
        let block = self.declare_global(op::TYPE_STRUCT, None, &types);
        self.decorate(block, decoration::BLOCK, &[]);
        for (i, (_, name)) in fields.iter().enumerate() {
            let i = i as u32;
            let offset = [block, i, decoration::OFFSET, i * 4];
            emit(&mut self.decorations, op::MEMBER_DECORATE, &offset);
            let name = [vec![block, i], string_words(name)].concat();
            emit(&mut self.names, op::MEMBER_NAME, &name);
        }
        self.global_variable(class, block)
    }

    /// Declare a buffer, given the type of its elements.
    pub fn buffer(&mut self, binding: u32, ty: Type, is_writable: bool) -> Id {
        let element = self.type_id(ty);
        let array = self.declare_global(op::TYPE_RUNTIME_ARRAY, None, &[element]);
        self.decorate(array, decoration::ARRAY_STRIDE, &[4]);
        let id = self.block(StorageClass::StorageBuffer, &[(array, "elements")]);
        self.decorate(id, decoration::DESCRIPTOR_SET, &[0]);
        self.decorate(id, decoration::BINDING, &[binding]);
        // An output can be the same buffer as an input.
        self.decorate(id, decoration::ALIASED, &[]);
        if !is_writable {
            self.decorate(id, decoration::NON_WRITABLE, &[]);
        }
        id
    }

    /// Declare push constants, which are unsigned integers with the given names.
    pub fn push_constants(&mut self, names: &[String]) -> Id {
        let ty = self.type_id(Type::U32);
        let fields: Vec<_> = names.iter().map(|name| (ty, name.as_str())).collect();
        self.block(StorageClass::PushConstant, &fields)
    }

    /// Return a pointer to part of a variable, given the indices of a field or element.
    pub fn access(&mut self, variable: Id, class: StorageClass, ty: Type, indices: &[Id]) -> Id {
        let ty = self.type_id(ty);
        let pointer = self.global(op::TYPE_POINTER, None, &[class as u32, ty]);
        let id = self.new_id();
        self.emit(
            op::ACCESS_CHAIN,
            &[&[pointer, id, variable], indices].concat(),
        );
        id
    }

    pub fn load(&mut self, ty: Type, pointer: Id) -> Id {
        self.instruction(op::LOAD, ty, &[pointer])
    }

    pub fn store(&mut self, pointer: Id, value: Id) {
        self.emit(op::STORE, &[pointer, value]);
    }

    /// Load a value which is provided by the device.
    pub fn built_in(&mut self, built_in: BuiltIn, ty: Type) -> Id {
        let type_id = self.type_id(ty);
        let id = self.global_variable(StorageClass::Input, type_id);
        self.decorate(id, decoration::BUILT_IN, &[built_in as u32]);
        self.load(ty, id)
    }

    /// Return an element of a vector of integers.
    pub fn component(&mut self, vector: Id, index: u32) -> Id {
        self.instruction(op::COMPOSITE_EXTRACT, Type::U32, &[vector, index])
    }

    pub fn label(&mut self, id: Id) {
        self.emit(op::LABEL, &[id]);
    }

    pub fn branch(&mut self, target: Id) {
        self.emit(op::BRANCH, &[target]);
    }
}
