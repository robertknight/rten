//! Runs kernels on the CPU, for testing.
//!
//! This runs the SPIR-V code for a kernel, so it also tests how kernels are translated to SPIR-V. It
//! only supports the instructions that are used by [`Kernel::to_spirv`].
//!
//! Threads in a group take turns. Each one runs until it has to wait for the others, at a barrier or
//! subgroup reduction. Errors are returned for behavior which is undefined on GPUs, even if this
//! launch would have the expected result:
//!
//! - Accessing elements which are outside of a buffer or array
//! - Loading elements of shared arrays before they are stored
//! - Threads accessing the same element without a barrier, if one of them stores to it
//! - Dividing integers by zero
//! - Threads in a group waiting at different statements

use std::collections::HashMap;

use crate::codegen::spirv::module::{BuiltIn, HEADER_LEN, Id, StorageClass, decoration, glsl, op};
use crate::ir::GridKind;
use crate::{ElementType, Grid, Kernel};

impl Kernel {
    /// Run the kernel on the CPU, after checking the launch with
    /// [`check_launch`](Self::check_launch). This is slow, and is intended for testing.
    ///
    /// `buffers` contains the elements of each buffer, in the order that the kernel declares them.
    /// Subgroups have the smallest size that the grid allows.
    ///
    /// Panics if the kernel has a buffer which doesn't contain floats. Use
    /// [`run_with_bits`](Self::run_with_bits) for these.
    pub fn run(&self, grid: Grid, params: &[u32], buffers: &mut [Vec<f32>]) -> Result<(), String> {
        let buffer_lens: Vec<usize> = buffers.iter().map(|buffer| buffer.len()).collect();
        self.check_launch(grid, params, &buffer_lens)?;
        self.run_unchecked(grid, params, buffers)
    }

    /// Run the kernel in the same way as [`run`](Self::run), using buffers which contain the bits of
    /// each element.
    pub fn run_with_bits(
        &self,
        grid: Grid,
        params: &[u32],
        buffers: &mut [Vec<u32>],
    ) -> Result<(), String> {
        let buffer_lens: Vec<usize> = buffers.iter().map(|buffer| buffer.len()).collect();
        self.check_launch(grid, params, &buffer_lens)?;
        self.run_bits_unchecked(grid, params, buffers)
    }

    /// Implements [`run`](Self::run). This returns an error for invalid launches, unless they have a
    /// loop that doesn't end.
    pub(crate) fn run_unchecked(
        &self,
        grid: Grid,
        params: &[u32],
        buffers: &mut [Vec<f32>],
    ) -> Result<(), String> {
        assert!(
            self.buffer_types().all(|ty| ty == ElementType::F32),
            "a buffer doesn't contain floats"
        );
        let mut bits: Vec<Vec<u32>> = (buffers.iter())
            .map(|buffer| buffer.iter().map(|x| x.to_bits()).collect())
            .collect();
        let result = self.run_bits_unchecked(grid, params, &mut bits);
        for (buffer, bits) in buffers.iter_mut().zip(bits) {
            *buffer = bits.into_iter().map(f32::from_bits).collect();
        }
        result
    }

    /// Implements [`run_with_bits`](Self::run_with_bits), without checking the launch.
    fn run_bits_unchecked(
        &self,
        grid: Grid,
        params: &[u32],
        buffers: &mut [Vec<u32>],
    ) -> Result<(), String> {
        /// Number of threads in each group if the grid contains threads.
        const THREADS: u32 = 32;

        let (count, group_size, subgroup_size) = match grid {
            Grid::Threads(count) => (count, [THREADS].as_slice(), THREADS),
            Grid::Groups {
                count,
                size,
                min_subgroup_size,
            } => (count, size, min_subgroup_size),
        };
        // Use different offsets, to check that the shader adds them.
        let buffer_offsets: Vec<u32> = (0..buffers.len() as u32).map(|i| i * 3 + 1).collect();
        let grid_size = (0..3).map(|dim| count.get(dim).copied().unwrap_or(1));
        let push_constants: Vec<u32> = (buffer_offsets.iter().copied())
            .chain(grid_size)
            .chain(params.iter().copied())
            .collect();
        let total: u32 = count.iter().product();
        let n_groups = match self.grid_kind {
            Some(GridKind::Groups) => total,
            _ => total.div_ceil(THREADS),
        };
        // Use two dimensions, like backends do if there are many groups.
        let width = n_groups.min(5);
        let dispatch = Dispatch {
            n_groups: [width, n_groups.div_ceil(width.max(1)), 1],
            group_size,
            subgroup_size,
            push_constants: &push_constants,
            buffer_offsets: &buffer_offsets,
        };
        run_shader(&self.to_spirv(), &dispatch, buffers)
    }
}

/// Describes how to launch a shader.
struct Dispatch<'a> {
    /// Number of groups in each dimension.
    n_groups: [u32; 3],

    /// Values for the specialization constants, which are the number of threads in each dimension of
    /// a group.
    group_size: &'a [u32],
    subgroup_size: u32,
    push_constants: &'a [u32],

    /// Index that the shader must use for the first element of each buffer.
    buffer_offsets: &'a [u32],
}

/// The result of an instruction. Integers and floats are represented by their bits.
#[derive(Copy, Clone, Debug)]
enum Value {
    /// The instruction has not run, or its result isn't used by other instructions.
    Undefined,
    Scalar(u32),
    Vector([u32; 3]),
    Pointer {
        variable: Variable,

        /// An element of an array, or `None` for the whole variable.
        element: Option<u32>,
    },

    /// Zeros in all elements of an array.
    Zeros,
}

impl Value {
    fn scalar(self) -> u32 {
        match self {
            Value::Scalar(value) => value,
            _ => panic!("expected a scalar instead of {self:?}"),
        }
    }

    fn float(self) -> f32 {
        f32::from_bits(self.scalar())
    }
}

impl From<f32> for Value {
    fn from(value: f32) -> Value {
        Value::Scalar(value.to_bits())
    }
}

impl From<i32> for Value {
    fn from(value: i32) -> Value {
        Value::Scalar(value.cast_unsigned())
    }
}

impl From<bool> for Value {
    fn from(value: bool) -> Value {
        Value::Scalar(value.into())
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum Variable {
    /// An input with a value of [`BuiltIn`].
    BuiltIn(u32),
    PushConstants,

    /// A buffer with this binding.
    Buffer(usize),

    /// An array which is shared by a group, given its position in [`Shader::shared_lens`].
    Shared(usize),

    /// A variable in the function, given its position in [`Shader::private_lens`].
    Private(usize),
}

/// The parts of a module which are needed to run it.
struct Shader<'a> {
    code: &'a [u32],

    /// Names of results, for errors.
    names: HashMap<Id, String>,

    /// The value of each constant and variable, which are the same in all threads.
    globals: Vec<Value>,

    /// Number of threads in each dimension of a group.
    group_size: [u32; 3],

    /// Number of elements in each shared array.
    shared_lens: Vec<u32>,

    /// Number of elements in each variable of the function. This is one if it isn't an array.
    private_lens: Vec<u32>,

    /// Whether each buffer can be stored to, in the order of their bindings.
    buffers: Vec<bool>,

    /// Offset in `code` of the first instruction in the function.
    start: usize,

    /// Offset in `code` of each label.
    labels: HashMap<Id, usize>,
}

impl<'a> Shader<'a> {
    /// Find the declarations in a module.
    fn new(code: &'a [u32], group_size: &[u32]) -> Shader<'a> {
        let mut shader = Shader {
            code,
            names: HashMap::new(),
            globals: vec![Value::Undefined; code[3] as usize],
            group_size: [1; 3],
            shared_lens: Vec::new(),
            private_lens: Vec::new(),
            buffers: Vec::new(),
            start: 0,
            labels: HashMap::new(),
        };
        let mut group_size_ids = [0; 3];
        let mut decorations = HashMap::new();
        // Number of elements in each array type, and the type that pointers refer to.
        let mut array_lens = HashMap::new();
        let mut pointees = HashMap::new();

        let mut pos = HEADER_LEN;
        while pos < code.len() {
            let (op, operands) = shader.instruction(pos);
            match (op, operands) {
                (op::NAME, [id, name @ ..]) => {
                    let bytes = name.iter().flat_map(|word| word.to_le_bytes());
                    let bytes: Vec<u8> = bytes.take_while(|byte| *byte != 0).collect();
                    let name = String::from_utf8(bytes).expect("name should be valid");
                    shader.names.insert(*id, name);
                }
                (op::EXECUTION_MODE_ID, [_, _, ids @ ..]) => {
                    group_size_ids.copy_from_slice(ids);
                }
                (op::DECORATE, [id, decoration, args @ ..]) => {
                    decorations.insert((*id, *decoration), args.first().copied());
                }
                (op::TYPE_ARRAY, [id, _, len]) => {
                    array_lens.insert(*id, shader.globals[*len as usize].scalar());
                }
                (op::TYPE_POINTER, [id, _, ty]) => {
                    pointees.insert(*id, *ty);
                }
                (op::CONSTANT, [_, id, value]) => {
                    shader.globals[*id as usize] = Value::Scalar(*value);
                }
                (op::CONSTANT_NULL, [_, id]) => shader.globals[*id as usize] = Value::Zeros,
                (op::SPEC_CONSTANT, [_, id, _]) => {
                    let index = decorations[&(*id, decoration::SPEC_ID)].unwrap();
                    shader.globals[*id as usize] = Value::Scalar(group_size[index as usize]);
                }
                (op::VARIABLE, [ty, id, class]) => {
                    let decoration = |decoration| decorations.get(&(*id, decoration)).copied();
                    let len = array_lens.get(&pointees[ty]).copied();
                    let variable = if *class == StorageClass::Input as u32 {
                        Variable::BuiltIn(decoration(decoration::BUILT_IN).unwrap().unwrap())
                    } else if *class == StorageClass::PushConstant as u32 {
                        Variable::PushConstants
                    } else if *class == StorageClass::StorageBuffer as u32 {
                        let binding = decoration(decoration::BINDING).unwrap().unwrap() as usize;
                        assert_eq!(binding, shader.buffers.len());
                        let is_writable = decoration(decoration::NON_WRITABLE).is_none();
                        shader.buffers.push(is_writable);
                        Variable::Buffer(binding)
                    } else if *class == StorageClass::Workgroup as u32 {
                        shader.shared_lens.push(len.unwrap());
                        Variable::Shared(shader.shared_lens.len() - 1)
                    } else if *class == StorageClass::Function as u32 {
                        shader.private_lens.push(len.unwrap_or(1));
                        Variable::Private(shader.private_lens.len() - 1)
                    } else {
                        panic!("unsupported storage class {class}")
                    };
                    shader.globals[*id as usize] = Value::Pointer {
                        variable,
                        element: None,
                    };
                }
                (op::FUNCTION, _) => shader.start = pos,
                (op::LABEL, [id]) => {
                    shader.labels.insert(*id, pos);
                }
                // The function's instructions are checked when they run.
                _ => {}
            }
            pos += operands.len() + 1;
        }
        shader.group_size = group_size_ids.map(|id| shader.globals[id as usize].scalar());
        shader
    }

    /// Return the instruction at an offset and its operands.
    fn instruction(&self, pos: usize) -> (u32, &'a [u32]) {
        let first = self.code[pos];
        let len = (first >> 16) as usize;
        (first & 0xffff, &self.code[pos + 1..pos + len])
    }

    fn name(&self, id: Id) -> &str {
        self.names.get(&id).map_or("unnamed", |name| name)
    }
}

/// A way to use an element.
#[derive(Copy, Clone, Debug, PartialEq)]
enum Access {
    Load,
    Store,
    AtomicStore,
}

/// Records which threads used an element, to find race conditions.
#[derive(Copy, Clone, Debug, Default)]
struct Accesses {
    /// The first thread which used the element, or `None` if it hasn't been used.
    first_thread: Option<u32>,
    has_other_threads: bool,
    has_load: bool,
    has_store: bool,
    has_atomic_store: bool,
}

impl Accesses {
    /// Record an access. Returns an error if it conflicts with another thread.
    fn add(&mut self, thread: u32, access: Access) -> Result<(), &'static str> {
        self.has_other_threads |= *self.first_thread.get_or_insert(thread) != thread;
        match access {
            Access::Load => self.has_load = true,
            Access::Store => self.has_store = true,
            Access::AtomicStore => self.has_atomic_store = true,
        }
        // Atomic stores don't conflict with each other.
        let needs_one_thread = self.has_store || (self.has_load && self.has_atomic_store);
        if needs_one_thread && self.has_other_threads {
            return Err("threads race for");
        }
        Ok(())
    }
}

/// An element of an array which is not a buffer.
#[derive(Copy, Clone, Debug, Default)]
struct Element {
    /// The value, or `None` if it hasn't been stored.
    value: Option<u32>,
    accesses: Accesses,
}

/// State which is used by several threads.
struct Memory<'a> {
    dispatch: &'a Dispatch<'a>,
    /// The bits of each element.
    buffers: &'a mut [Vec<u32>],
    buffer_accesses: Vec<Vec<Accesses>>,

    /// Arrays which are shared by the current group.
    shared: Vec<Vec<Element>>,
}

/// An instruction where a thread waits for others.
#[derive(Copy, Clone, Debug, PartialEq)]
enum Wait {
    Barrier,

    /// Combine a value from each thread in the subgroup, which is given by its ID.
    Reduce {
        op: u32,
        value: Id,
        result: Id,
    },
}

/// Run all groups in a dispatch.
fn run_shader(code: &[u32], dispatch: &Dispatch, buffers: &mut [Vec<u32>]) -> Result<(), String> {
    let shader = Shader::new(code, dispatch.group_size);
    assert_eq!(shader.buffers.len(), buffers.len());
    let mut memory = Memory {
        dispatch,
        buffer_accesses: (buffers.iter())
            .map(|buffer| vec![Accesses::default(); buffer.len()])
            .collect(),
        buffers,
        shared: Vec::new(),
    };
    let [width, height, depth] = dispatch.n_groups;
    for z in 0..depth {
        for y in 0..height {
            for x in 0..width {
                run_group(&shader, &mut memory, [x, y, z])?;
            }
        }
    }
    Ok(())
}

fn run_group(shader: &Shader, memory: &mut Memory, group: [u32; 3]) -> Result<(), String> {
    memory.shared = (shader.shared_lens.iter())
        .map(|len| vec![Element::default(); *len as usize])
        .collect();
    let n_threads: u32 = shader.group_size.iter().product();
    let mut threads: Vec<Thread> = (0..n_threads)
        .map(|index| Thread {
            shader,
            group,
            index,
            pos: shader.start,
            values: shader.globals.clone(),
            private: (shader.private_lens.iter())
                .map(|len| vec![None; *len as usize])
                .collect(),
        })
        .collect();
    loop {
        // Run each thread until it waits or returns.
        let mut state = None;
        for thread in &mut threads {
            let wait = thread.run(memory)?;
            if *state.get_or_insert((thread.pos, wait)) != (thread.pos, wait) {
                return Err("threads in a group wait at different statements".to_string());
            }
        }
        match state.and_then(|(_, wait)| wait) {
            None => return Ok(()),
            Some(Wait::Barrier) => {
                for element in memory.shared.iter_mut().flatten() {
                    element.accesses = Accesses::default();
                }
            }
            Some(Wait::Reduce { op, value, result }) => {
                for subgroup in threads.chunks_mut(memory.dispatch.subgroup_size as usize) {
                    let bits = subgroup.iter().map(|thread| thread.value(value).scalar());
                    let values = bits.clone().map(f32::from_bits);
                    let integers = bits.map(u32::cast_signed);
                    let reduced = match op {
                        op::GROUP_NON_UNIFORM_S_MIN => integers.min().map(Value::from),
                        op::GROUP_NON_UNIFORM_S_MAX => integers.max().map(Value::from),
                        op::GROUP_NON_UNIFORM_F_ADD => values.reduce(|x, y| x + y).map(Value::from),
                        op::GROUP_NON_UNIFORM_F_MUL => values.reduce(|x, y| x * y).map(Value::from),
                        op::GROUP_NON_UNIFORM_F_MIN => values.reduce(f32::min).map(Value::from),
                        op::GROUP_NON_UNIFORM_F_MAX => values.reduce(f32::max).map(Value::from),
                        _ => panic!("unsupported reduction {op}"),
                    };
                    for thread in subgroup {
                        thread.values[result as usize] = reduced.unwrap();
                    }
                }
            }
        }
    }
}

struct Thread<'a> {
    shader: &'a Shader<'a>,

    /// Position of the group in each dimension.
    group: [u32; 3],

    /// Position of the thread in its group.
    index: u32,

    /// Offset of the next instruction.
    pos: usize,

    /// The result of each instruction.
    values: Vec<Value>,

    /// The elements of each variable in the function, or `None` if they haven't been stored.
    private: Vec<Vec<Option<u32>>>,
}

impl Thread<'_> {
    fn value(&self, id: Id) -> Value {
        self.values[id as usize]
    }

    /// Run instructions until the thread has to wait for others. Returns `None` if the kernel has
    /// ended.
    fn run(&mut self, memory: &mut Memory) -> Result<Option<Wait>, String> {
        loop {
            let (op, operands) = self.shader.instruction(self.pos);
            self.pos += operands.len() + 1;
            let (id, result) = match (op, operands) {
                (
                    op::FUNCTION | op::LABEL | op::VARIABLE | op::LOOP_MERGE | op::SELECTION_MERGE,
                    _,
                ) => continue,
                (op::BRANCH, [target]) => {
                    self.pos = self.shader.labels[target];
                    continue;
                }
                (op::BRANCH_CONDITIONAL, [condition, if_true, if_false]) => {
                    let is_true = self.value(*condition).scalar() != 0;
                    let target = if is_true { if_true } else { if_false };
                    self.pos = self.shader.labels[target];
                    continue;
                }
                (op::RETURN, _) => {
                    // Threads can return from different places.
                    self.pos = self.shader.code.len();
                    return Ok(None);
                }
                (op::CONTROL_BARRIER, _) => return Ok(Some(Wait::Barrier)),
                (
                    op::GROUP_NON_UNIFORM_F_ADD
                    | op::GROUP_NON_UNIFORM_F_MUL
                    | op::GROUP_NON_UNIFORM_F_MIN
                    | op::GROUP_NON_UNIFORM_S_MIN
                    | op::GROUP_NON_UNIFORM_S_MAX
                    | op::GROUP_NON_UNIFORM_F_MAX,
                    [_, result, _, _, value],
                ) => {
                    return Ok(Some(Wait::Reduce {
                        op,
                        value: *value,
                        result: *result,
                    }));
                }
                (op::STORE, [pointer, value]) => {
                    self.store(memory, *pointer, self.value(*value), Access::Store)
                        .map_err(|err| self.access_error(memory.dispatch, err, *pointer))?;
                    continue;
                }
                (op::ATOMIC_STORE, [pointer, _scope, _semantics, value]) => {
                    self.store(memory, *pointer, self.value(*value), Access::AtomicStore)
                        .map_err(|err| self.access_error(memory.dispatch, err, *pointer))?;
                    continue;
                }
                (op::LOAD, [_, result, pointer]) => {
                    let value = (self.load(memory, *pointer))
                        .map_err(|err| self.access_error(memory.dispatch, err, *pointer))?;
                    (*result, value)
                }
                (op::ACCESS_CHAIN, [_, result, base, indices @ ..]) => {
                    let Value::Pointer { variable, .. } = self.value(*base) else {
                        panic!("expected a pointer");
                    };
                    // Buffers are in a struct with one field. Other variables have one index.
                    let index = indices.last().expect("there should be an index");
                    let pointer = Value::Pointer {
                        variable,
                        element: Some(self.value(*index).scalar()),
                    };
                    (*result, pointer)
                }
                (op::COMPOSITE_EXTRACT, [_, result, vector, index]) => {
                    let Value::Vector(elements) = self.value(*vector) else {
                        panic!("expected a vector");
                    };
                    (*result, Value::Scalar(elements[*index as usize]))
                }
                (op::EXT_INST, [_, result, _, function, args @ ..]) => {
                    let arg = |index: usize| self.value(args[index]).float();
                    let integer = |index: usize| self.value(args[index]).scalar().cast_signed();
                    let value: Value = match *function {
                        glsl::U_MIN => {
                            let [x, y] = [0, 1].map(|index| self.value(args[index]).scalar());
                            Value::Scalar(x.min(y))
                        }
                        glsl::S_MIN => integer(0).min(integer(1)).into(),
                        glsl::S_MAX => integer(0).max(integer(1)).into(),
                        glsl::F_ABS => arg(0).abs().into(),
                        glsl::CEIL => arg(0).ceil().into(),
                        glsl::FLOOR => arg(0).floor().into(),
                        glsl::ROUND_EVEN => arg(0).round_ties_even().into(),
                        glsl::TANH => arg(0).tanh().into(),
                        glsl::POW => arg(0).powf(arg(1)).into(),
                        glsl::FMA => arg(0).mul_add(arg(1), arg(2)).into(),
                        glsl::EXP => arg(0).exp().into(),
                        glsl::LOG => arg(0).ln().into(),
                        glsl::SQRT => arg(0).sqrt().into(),
                        // `f32::min` and `f32::max` return the other value if one is NaN.
                        glsl::F_MIN | glsl::N_MIN => arg(0).min(arg(1)).into(),
                        glsl::F_MAX | glsl::N_MAX => arg(0).max(arg(1)).into(),
                        function => panic!("unsupported function {function}"),
                    };
                    (*result, value)
                }
                // Values don't have types, so there is nothing to do for `BITCAST`.
                (op::COPY_OBJECT | op::BITCAST, [_, result, value]) => {
                    (*result, self.value(*value))
                }
                (op::F_NEGATE, [_, result, value]) => {
                    (*result, (-self.value(*value).float()).into())
                }
                (op::LOGICAL_NOT, [_, result, value]) => {
                    (*result, Value::from(self.value(*value).scalar() == 0))
                }
                (op::CONVERT_F_TO_S, [_, result, value]) => {
                    (*result, (self.value(*value).float() as i32).into())
                }
                (op::CONVERT_S_TO_F, [_, result, value]) => {
                    let value = self.value(*value).scalar().cast_signed();
                    (*result, (value as f32).into())
                }
                (op::CONVERT_U_TO_F, [_, result, value]) => {
                    (*result, (self.value(*value).scalar() as f32).into())
                }
                (op::SELECT, [_, result, condition, if_true, if_false]) => {
                    let is_true = self.value(*condition).scalar() != 0;
                    let value = if is_true { if_true } else { if_false };
                    (*result, self.value(*value))
                }
                (op, [_, result, x, y]) => {
                    let value = binary_op(op, self.value(*x), self.value(*y))?;
                    (*result, value)
                }
                _ => panic!("unsupported instruction {op}"),
            };
            self.values[id as usize] = result;
        }
    }

    fn load(&self, memory: &mut Memory, pointer: Id) -> Result<Value, &'static str> {
        const OUT_OF_BOUNDS: &str = "load is out of bounds for";
        const NOT_STORED: &str = "load before storing to";

        let Value::Pointer { variable, element } = self.value(pointer) else {
            panic!("expected a pointer");
        };
        let element = element.unwrap_or(0) as usize;
        let buffer_element =
            |buffer: usize| element.checked_sub(memory.dispatch.buffer_offsets[buffer] as usize);
        let value = match variable {
            Variable::BuiltIn(built_in) => return Ok(self.built_in(memory.dispatch, built_in)),
            Variable::PushConstants => memory.dispatch.push_constants[element],
            Variable::Buffer(buffer) => {
                let element = buffer_element(buffer).ok_or(OUT_OF_BOUNDS)?;
                let value = *memory.buffers[buffer].get(element).ok_or(OUT_OF_BOUNDS)?;
                let thread = self.global_index(memory.dispatch);
                memory.buffer_accesses[buffer][element].add(thread, Access::Load)?;
                value
            }
            Variable::Shared(array) => {
                let element = memory.shared[array].get_mut(element).ok_or(OUT_OF_BOUNDS)?;
                element.accesses.add(self.index, Access::Load)?;
                element.value.ok_or(NOT_STORED)?
            }
            Variable::Private(array) => {
                let value = self.private[array].get(element).ok_or(OUT_OF_BOUNDS)?;
                value.ok_or(NOT_STORED)?
            }
        };
        Ok(Value::Scalar(value))
    }

    fn store(
        &mut self,
        memory: &mut Memory,
        pointer: Id,
        value: Value,
        access: Access,
    ) -> Result<(), &'static str> {
        const OUT_OF_BOUNDS: &str = "store is out of bounds for";

        let Value::Pointer { variable, element } = self.value(pointer) else {
            panic!("expected a pointer");
        };
        if let (Variable::Private(array), Value::Zeros) = (variable, value) {
            self.private[array].fill(Some(0));
            return Ok(());
        }
        let element = element.unwrap_or(0) as usize;
        let value = value.scalar();
        match variable {
            Variable::BuiltIn(_) | Variable::PushConstants => {
                return Err("store to read-only");
            }
            Variable::Buffer(buffer) => {
                if !self.shader.buffers[buffer] {
                    return Err("store to read-only");
                }
                let offset = memory.dispatch.buffer_offsets[buffer] as usize;
                let element = element.checked_sub(offset).ok_or(OUT_OF_BOUNDS)?;
                let dest = memory.buffers[buffer].get_mut(element);
                *dest.ok_or(OUT_OF_BOUNDS)? = value;
                let thread = self.global_index(memory.dispatch);
                memory.buffer_accesses[buffer][element].add(thread, access)?;
            }
            Variable::Shared(array) => {
                let element = memory.shared[array].get_mut(element).ok_or(OUT_OF_BOUNDS)?;
                element.accesses.add(self.index, access)?;
                element.value = Some(value);
            }
            Variable::Private(array) => {
                *self.private[array].get_mut(element).ok_or(OUT_OF_BOUNDS)? = Some(value);
            }
        }
        Ok(())
    }

    /// Add the variable and thread to the description of an invalid access.
    fn access_error(&self, dispatch: &Dispatch, error: &str, pointer: Id) -> String {
        let Value::Pointer { variable, element } = self.value(pointer) else {
            unreachable!("pointer should have been checked");
        };
        // Pointers to elements don't have names, so find the ID of the variable.
        let is_variable = |value: &Value| match value {
            Value::Pointer {
                variable: other, ..
            } => *other == variable,
            _ => false,
        };
        let id = self.shader.globals.iter().position(is_variable);
        let name = self.shader.name(id.expect("variable should exist") as Id);
        // Subtract the offset, to get the index that the kernel used.
        let offset = match variable {
            Variable::Buffer(buffer) => dispatch.buffer_offsets[buffer],
            _ => 0,
        };
        let element = element.map_or(String::new(), |element| {
            format!("element {} of ", element.wrapping_sub(offset))
        });
        let (group, thread) = (self.group, self.index);
        format!("{error} {element}\"{name}\" in thread {thread} of group {group:?}")
    }

    /// Return a value which is different for each thread in the dispatch.
    fn global_index(&self, dispatch: &Dispatch) -> u32 {
        let [x, y, z] = self.group;
        let [width, height, _] = dispatch.n_groups;
        let n_threads: u32 = self.shader.group_size.iter().product();
        ((z * height + y) * width + x) * n_threads + self.index
    }

    fn built_in(&self, dispatch: &Dispatch, built_in: u32) -> Value {
        let [width, height, depth] = self.shader.group_size;
        let n_threads = width * height * depth;
        let scalar = match built_in {
            _ if built_in == BuiltIn::NumWorkgroups as u32 => {
                return Value::Vector(dispatch.n_groups);
            }
            _ if built_in == BuiltIn::WorkgroupId as u32 => return Value::Vector(self.group),
            _ if built_in == BuiltIn::LocalInvocationId as u32 => {
                let index = self.index;
                let position = [
                    index % width,
                    index / width % height,
                    index / width / height,
                ];
                return Value::Vector(position);
            }
            _ if built_in == BuiltIn::LocalInvocationIndex as u32 => self.index,
            _ if built_in == BuiltIn::NumSubgroups as u32 => {
                n_threads.div_ceil(dispatch.subgroup_size)
            }
            _ if built_in == BuiltIn::SubgroupId as u32 => self.index / dispatch.subgroup_size,
            _ if built_in == BuiltIn::SubgroupLocalInvocationId as u32 => {
                self.index % dispatch.subgroup_size
            }
            _ => panic!("unsupported built-in {built_in}"),
        };
        Value::Scalar(scalar)
    }
}

/// Run an instruction which has two operands.
fn binary_op(op: u32, x: Value, y: Value) -> Result<Value, String> {
    let compare_integers = |f: fn(&u32, &u32) -> bool| Value::from(f(&x.scalar(), &y.scalar()));
    let compare_floats = |f: fn(&f32, &f32) -> bool| Value::from(f(&x.float(), &y.float()));
    let integer = |f: fn(u32, u32) -> u32| Value::Scalar(f(x.scalar(), y.scalar()));
    let float = |f: fn(f32, f32) -> f32| Value::from(f(x.float(), y.float()));
    let divide = |f: fn(u32, u32) -> Option<u32>| {
        let result = f(x.scalar(), y.scalar()).ok_or("integer is divided by zero")?;
        Ok::<_, String>(Value::Scalar(result))
    };
    let value = match op {
        op::I_ADD => integer(u32::wrapping_add),
        op::I_SUB => integer(u32::wrapping_sub),
        op::I_MUL => integer(u32::wrapping_mul),
        op::U_DIV => divide(u32::checked_div)?,
        op::U_MOD => divide(u32::checked_rem)?,
        // Conditions are zero or one.
        op::LOGICAL_AND => integer(|x, y| x & y),
        op::LOGICAL_OR => integer(|x, y| x | y),
        op::F_ADD => float(|x, y| x + y),
        op::F_SUB => float(|x, y| x - y),
        op::F_MUL => float(|x, y| x * y),
        op::F_DIV => float(|x, y| x / y),
        op::I_EQUAL => compare_integers(u32::eq),
        op::U_GREATER_THAN => compare_integers(u32::gt),
        op::U_GREATER_THAN_EQUAL => compare_integers(u32::ge),
        op::U_LESS_THAN => compare_integers(u32::lt),
        op::S_GREATER_THAN => compare_integers(|x, y| x.cast_signed() > y.cast_signed()),
        op::S_LESS_THAN => compare_integers(|x, y| x.cast_signed() < y.cast_signed()),
        op::F_ORD_EQUAL => compare_floats(f32::eq),
        op::F_ORD_GREATER_THAN => compare_floats(f32::gt),
        op::F_ORD_LESS_THAN => compare_floats(f32::lt),
        _ => panic!("unsupported instruction {op}"),
    };
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::Accesses;
    use crate::ir::{BufferId, ExprId, Stmt};
    use crate::{Builder, ElementType, Expr, Grid, Kernel, SubgroupNames, group_max, group_min};

    /// Two groups with two subgroups of two threads.
    const GROUPS: Grid = Grid::Groups {
        count: &[2],
        size: &[4],
        min_subgroup_size: 2,
    };

    fn run(grid: Grid, buffers: &mut [Vec<f32>], record: fn(Builder)) -> Result<(), String> {
        Kernel::record("test", record).run_unchecked(grid, &[], buffers)
    }

    #[test]
    fn test_positions() {
        let mut buffers = [vec![0.0; 8], vec![0.0; 8]];
        let result = run(GROUPS, &mut buffers, |k| {
            let [subgroups, lanes] = ["subgroups", "lanes"].map(|name| k.named_output(name));
            let [group] = k.group_position(["group"]);
            let [local] = k.local_position(["local"]);
            let subgroup = k.subgroup(SubgroupNames {
                index: "subgroup",
                lane: "lane",
                count: "n_subgroups",
            });
            let index = group * 4 + local;
            subgroups.store(index, subgroup.index.to_f32());
            lanes.store(index, subgroup.lane.to_f32());
        });
        assert_eq!(result, Ok(()));
        assert_eq!(buffers[0], [0., 0., 1., 1., 0., 0., 1., 1.]);
        assert_eq!(buffers[1], [0., 1., 0., 1., 0., 1., 0., 1.]);
    }

    /// Test that each kind of undefined behavior returns an error.
    #[test]
    fn test_errors() {
        struct Case {
            record: fn(Builder),
            expected: &'static str,
        }
        let cases = [
            Case {
                record: |k| {
                    let [local] = k.local_position(["local"]);
                    k.let_("x", k.named_input("input").load(local * 3));
                },
                expected: "load is out of bounds for element 9 of \"input\" in thread 3 of group [0, 0, 0]",
            },
            Case {
                record: |k| {
                    let [group] = k.group_position(["group"]);
                    k.named_input("input");
                    k.if_(group.equals(1), || {
                        let [local] = k.local_position(["local"]);
                        k.output().store(local * 3, 1.0);
                    });
                },
                expected: "store is out of bounds for element 9 of \"output\" in thread 3 of group [1, 0, 0]",
            },
            Case {
                record: |k| {
                    let [local] = k.local_position(["local"]);
                    k.named_input("input");
                    k.let_("x", k.array("array", 2).load(local));
                },
                expected: "load is out of bounds for element 2 of \"array\" in thread 2 of group [0, 0, 0]",
            },
            Case {
                record: |k| {
                    let [local] = k.local_position(["local"]);
                    k.named_input("input");
                    k.shared_array("shared", 2).store(local, 1.0);
                },
                expected: "store is out of bounds for element 2 of \"shared\" in thread 2 of group [0, 0, 0]",
            },
            Case {
                record: |k| {
                    let [local] = k.local_position(["local"]);
                    k.named_input("input");
                    k.let_("x", k.shared_array::<f32>("shared", 4).load(local));
                },
                expected: "load before storing to element 0 of \"shared\" in thread 0 of group [0, 0, 0]",
            },
            // Threads in the same group.
            Case {
                record: |k| {
                    let [group] = k.group_position(["group"]);
                    k.named_input("input");
                    k.output().store(group, 1.0);
                },
                expected: "threads race for element 0 of \"output\" in thread 1 of group [0, 0, 0]",
            },
            // Threads in different groups.
            Case {
                record: |k| {
                    k.group_position(["group"]);
                    let [local] = k.local_position(["local"]);
                    k.named_input("input");
                    k.output().store(local, 1.0);
                },
                expected: "threads race for element 0 of \"output\" in thread 0 of group [1, 0, 0]",
            },
            Case {
                record: |k| {
                    let [group] = k.group_position(["group"]);
                    k.named_input("input");
                    k.shared_array("shared", 2).store(group, 1.0);
                },
                expected: "threads race for element 0 of \"shared\" in thread 1 of group [0, 0, 0]",
            },
            Case {
                record: |k| {
                    let zero = k.group_size() / 5;
                    k.let_("x", k.named_input("input").load(zero / zero));
                },
                expected: "integer is divided by zero",
            },
        ];
        for Case { record, expected } in cases {
            let mut buffers = vec![vec![0.0; 8]];
            if Kernel::record("test", record).buffers.len() == 2 {
                buffers.push(vec![0.0; 8]);
            }
            let result = run(GROUPS, &mut buffers, record);
            assert_eq!(result.as_ref().map_err(String::as_str), Err(expected));
        }
    }

    #[test]
    fn test_floats() {
        const NAN: f32 = f32::NAN;
        const INF: f32 = f32::INFINITY;

        let a = vec![1., 2., 3., NAN, 1., NAN, -INF, 0.];
        let b = vec![2., 2., 2., 1., NAN, NAN, INF, -0.];
        let empty = || vec![0.0; 8];
        let mut buffers = [a, b, empty(), empty(), empty()];
        let result = run(Grid::Threads(&[8]), &mut buffers, |k| {
            let [a, b] = ["a", "b"].map(|name| k.named_input(name));
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", a.load(i));
            let y = k.let_("y", b.load(i));
            for (name, condition) in [
                ("equal", x.equals(y)),
                ("greater", x.greater_than(y)),
                ("less", x.less_than(y)),
            ] {
                k.named_output(name).store(i, condition.select(1.0, 0.0));
            }
        });
        assert_eq!(result, Ok(()));
        let [_, _, equal, greater, less] = buffers;
        assert_eq!(equal, [0., 1., 0., 0., 0., 0., 0., 1.]);
        assert_eq!(greater, [0., 0., 1., 0., 0., 0., 0., 0.]);
        assert_eq!(less, [1., 0., 0., 0., 0., 0., 1., 0.]);
    }

    #[test]
    fn test_functions() {
        let data: Vec<f32> = vec![0.5, 1.5, -2.5, 3.0];
        // The exact product needs more bits than a float has.
        let factor = 1.0 + f32::EPSILON;
        type Function = fn(Expr<f32>) -> Expr<f32>;
        let cases: [(Function, [f32; 4]); 9] = [
            (|x| x.ceil(), [1., 2., -2., 3.]),
            (|x| x.floor(), [0., 1., -3., 3.]),
            (|x| x.round(), [0., 2., -2., 3.]),
            (|x| -x, [-0.5, -1.5, 2.5, -3.]),
            (|x| x.min(1.0), [0.5, 1., -2.5, 1.]),
            (|x| x.max(1.0), [1., 1.5, 1., 3.]),
            (|x| x.abs().pow(2.0), [0.25, 2.25, 6.25, 9.]),
            (|x| (x * 1e9).tanh(), [1., 1., -1., 1.]),
            (
                |x| x.greater_than(0.0).and(x.less_than(2.0)).select(1.0, 0.0),
                [1., 1., 0., 0.],
            ),
        ];
        for (i, (function, expected)) in cases.into_iter().enumerate() {
            let mut buffers = [data.clone(), vec![0.; 4]];
            let kernel = Kernel::record("function", |k| {
                let [i] = k.thread_position(["i"]);
                let x = k.let_("x", k.named_input("input").load(i));
                k.output().store(i, function(x));
            });
            let result = kernel.run(Grid::Threads(&[4]), &[], &mut buffers);
            assert_eq!(result, Ok(()));
            assert_eq!(buffers[1], expected, "case {i}");
        }

        let mut buffers = [vec![factor], vec![0.]];
        let result = run(Grid::Threads(&[1]), &mut buffers, |k| {
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", k.named_input("input").load(i));
            k.output().store(i, x.mul_add(x, -(x * x)));
        });
        assert_eq!(result, Ok(()));
        assert_eq!(buffers[1], [f32::EPSILON * f32::EPSILON]);
    }

    #[test]
    fn test_conditions() {
        type Function = for<'k> fn(Expr<'k, i32>, Expr<'k, i32>) -> Expr<'k, bool>;
        let x = [-1, 1, 2, i32::MIN];
        let y = [1, -1, 2, i32::MAX];
        let cases: [(Function, [i32; 4]); 6] = [
            (|x, y| x.less_than(y), [1, 0, 0, 1]),
            (|x, y| x.greater_than(y), [0, 1, 0, 0]),
            (|x, y| !x.equals(y), [1, 1, 0, 1]),
            (|x, y| x.less_than(y).or(x.equals(y)), [1, 0, 1, 1]),
            (|x, y| x.less_than(0).and(y.less_than(2)), [1, 0, 0, 0]),
            // Conversions keep the sign.
            (|x, y| x.to_f32().less_than(y.to_f32()), [1, 0, 0, 1]),
        ];
        for (i, (function, expected)) in cases.into_iter().enumerate() {
            let kernel = Kernel::record("conditions", |k| {
                let [x, y] = ["x", "y"].map(|name| k.named_typed_input::<i32>(name));
                let output = k.output();
                let [i] = k.thread_position(["i"]);
                let x = k.let_("x_value", x.load(i));
                let y = k.let_("y_value", y.load(i));
                output.store(i, function(x, y).to_i32());
            });
            let mut buffers = [x, y, [0; 4]].map(|data| data.map(i32::cast_unsigned).to_vec());
            let result = kernel.run_with_bits(Grid::Threads(&[4]), &[], &mut buffers);
            assert_eq!(result, Ok(()));
            assert_eq!(buffers[2], expected.map(i32::cast_unsigned), "case {i}");
        }
    }

    #[test]
    fn test_signed_arithmetic() {
        let kernel = Kernel::record("signed_arithmetic", |k| {
            let [x, y] = ["x", "y"].map(|name| k.named_typed_input::<i32>(name));
            let output = k.output();
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x_value", x.load(i));
            let y = k.let_("y_value", y.load(i));
            output.store(i, x.less_than(0).select(x + y, x - y));
        });
        // The last two overflow.
        let x = [-3, 3, -1, i32::MIN, i32::MAX];
        let y = [1, 5, 4, -1, -1];
        let mut buffers = [x, y, [0; 5]].map(|data| data.map(i32::cast_unsigned).to_vec());
        let result = kernel.run_with_bits(Grid::Threads(&[5]), &[], &mut buffers);
        assert_eq!(result, Ok(()));
        let expected = [-2, -2, 3, i32::MAX, i32::MIN];
        assert_eq!(buffers[2], expected.map(i32::cast_unsigned));
    }

    #[test]
    fn test_compare_integers() {
        let kernel = Kernel::record("compare_integers", |k| {
            let input = k.named_typed_input::<i32>("input");
            let output = k.output();
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", input.load(i));
            output.store(i, x.equals(-2).select(1.0, 0.0));
        });
        assert!(
            kernel
                .to_metal()
                .contains("output[i] = x == -2 ? 1.0f : 0.0f;")
        );
        let input = [0, -2, 2, i32::MIN].map(i32::cast_unsigned).to_vec();
        let mut buffers = [input, vec![0; 4]];
        let result = kernel.run_with_bits(Grid::Threads(&[4]), &[], &mut buffers);
        assert_eq!(result, Ok(()));
        let output = buffers[1].iter().map(|x| f32::from_bits(*x));
        assert!(output.eq([0., 1., 0., 0.]));
    }

    /// Test operators with constants, and variables which contain an expression.
    #[test]
    fn test_float_expressions() {
        let record = |k: Builder<'_>| {
            let input = k.named_input("input");
            let output = k.output();
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", input.load(i));
            let y = k.let_("y", 1.0 / (x - 2.0));
            // Modifying a variable doesn't change values that were calculated from it.
            let sum = k.var("sum", y);
            let z = k.let_("z", k.let_("old_sum", sum.get()) * 0.5);
            sum.add_assign(x);
            let new_sum = k.let_("new_sum", sum.get());
            output.store(i, 3.0 - z + new_sum * (2.0 * x));
        };
        let kernel = Kernel::record("test", record);
        let source = kernel.to_metal();
        for line in [
            "const float y = 1.0f / (x - 2.0f);",
            "const float z = old_sum * 0.5f;",
        ] {
            assert!(source.contains(line), "{source}");
        }
        let mut buffers = [vec![3., 4., 1.], vec![0.; 3]];
        let result = run(Grid::Threads(&[3]), &mut buffers, record);
        assert_eq!(result, Ok(()));
        let expected = [3f32, 4., 1.].map(|x| {
            let y = 1. / (x - 2.);
            3. - y * 0.5 + (y + x) * (2. * x)
        });
        assert_eq!(buffers[1], expected);
    }

    /// Test variables, shared arrays, reductions and outputs which contain integers.
    #[test]
    fn test_integers() {
        fn record(k: Builder, is_max: bool) {
            let output = k.output();
            let [group] = k.group_position(["group"]);
            let [local] = k.local_position(["local"]);
            let subgroup = k.subgroup(SubgroupNames {
                index: "subgroup",
                lane: "lane",
                count: "n_subgroups",
            });
            // Values are -5 to -2 in the first group and -1 to 2 in the second.
            let position = group * 4 + local + (u32::MAX - 4);
            let value = k.let_("value", position.to_i32());
            let result = if is_max {
                let highest = k.var("highest", i32::MIN);
                highest.max_assign(value);
                group_max(k, "result", highest, subgroup)
            } else {
                let lowest = k.var("lowest", i32::MAX);
                lowest.min_assign(value);
                group_min(k, "result", lowest, subgroup)
            };
            k.if_(local.equals(0), || output.store(group, result));
        }

        for (is_max, expected) in [(false, [-5, -1]), (true, [-2, 2])] {
            let kernel = Kernel::record("integers", |k| record(k, is_max));
            assert!(kernel.buffer_types().eq([ElementType::I32]));
            let mut buffers = [vec![0; 2]];
            kernel.run_with_bits(GROUPS, &[], &mut buffers).unwrap();
            let result: Vec<i32> = buffers[0].iter().map(|x| x.cast_signed()).collect();
            assert_eq!(result, expected);
        }
    }

    /// Test errors for statements which [`Builder`] doesn't allow.
    #[test]
    fn test_invalid_kernels() {
        let run = |add_stmt: fn(ExprId) -> Stmt| {
            let mut kernel = Kernel::record("test", |k| {
                k.named_input("input");
                let [local] = k.local_position(["local"]);
                let _ = local.equals(0);
            });
            let condition = ExprId(kernel.exprs.len() - 1);
            kernel.body.push(add_stmt(condition));
            kernel.run_unchecked(GROUPS, &[], &mut [vec![0.0; 8]])
        };
        let result = run(|condition| Stmt::If {
            condition,
            body: vec![Stmt::Barrier],
        });
        let error = "threads in a group wait at different statements";
        assert_eq!(result, Err(error.to_string()));

        let result = run(|_| Stmt::Store {
            buffer: BufferId(0),
            // The local position.
            index: ExprId(0),
            value: ExprId(0),
        });
        let error = "store to read-only element 0 of \"input\" in thread 0 of group [0, 0, 0]";
        assert_eq!(result, Err(error.to_string()));
    }

    #[test]
    fn test_races() {
        use super::Access::{AtomicStore, Load, Store};

        // The thread and what it does, for several accesses. Only the last one is an error.
        let races = [
            [(0, Store), (0, Load), (1, Load)],
            [(0, Load), (1, Load), (0, Store)],
            [(0, Load), (0, Store), (1, Store)],
            [(0, AtomicStore), (1, AtomicStore), (1, Load)],
            [(0, AtomicStore), (1, AtomicStore), (0, Store)],
            [(0, Load), (1, Load), (1, AtomicStore)],
        ];
        for race in races {
            let mut accesses = Accesses::default();
            let results = race.map(|(thread, access)| accesses.add(thread, access).is_ok());
            assert_eq!(results, [true, true, false], "{race:?}");
        }
    }

    #[test]
    fn test_atomic_output() {
        let kernel = Kernel::record("scatter", |k| {
            let indices = k.named_typed_input::<i32>("indices");
            let output = k.atomic_output();
            let [i] = k.thread_position(["i"]);
            let size = k.param("size");
            let index = k.let_("index", indices.load(i));
            output.store(index.clamp_index(size), i.to_f32() + 1.5);
        });
        let indices = [2i32, 0, 2, -1].map(i32::cast_unsigned).to_vec();
        let run = |size, len| {
            let mut buffers = [indices.clone(), vec![0; len]];
            kernel.run_with_bits(Grid::Threads(&[4]), &[size], &mut buffers)?;
            let [_, output] = buffers;
            Ok::<_, String>(output.into_iter().map(f32::from_bits).collect::<Vec<_>>())
        };
        let output = run(4, 4).unwrap();
        // Two threads store to the third element.
        assert!([1.5, 3.5].contains(&output[2]), "{output:?}");
        assert_eq!([output[0], output[1], output[3]], [2.5, 0., 4.5]);

        // Indices are still checked.
        assert!(run(5, 4).unwrap_err().contains("out of bounds"));
    }

    /// Test that [`Kernel::run`] checks launches.
    #[test]
    fn test_check_launch() {
        let kernel = Kernel::record("square", |k| {
            let input = k.named_input("input");
            let output = k.output();
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", input.load(i));
            output.store(i, x * x);
        });
        let mut buffers = [vec![3.0; 2], vec![0.0; 3]];
        let result = kernel.run(Grid::Threads(&[3]), &[], &mut buffers);
        assert!(result.is_err());
        assert_eq!(buffers[1], [0.0; 3]);
        assert_eq!(kernel.run(Grid::Threads(&[2]), &[], &mut buffers), Ok(()));
        assert_eq!(buffers[1], [9., 9., 0.]);
    }
}
