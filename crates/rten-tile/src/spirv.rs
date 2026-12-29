//! Translates kernels to SPIR-V for use with Vulkan.
//!
//! This uses the same algorithms as the source for other languages. There are some differences:
//!
//! - Buffers are bound to the shader, because Vulkan doesn't require support for pointers. The
//!   first element is at an offset which is passed as a push constant.
//! - Subgroups can have any size.
//! - Operands of matrix multiplications are loaded before checking whether their position is inside
//!   the matrix, instead of using branches. This allows loads of contiguous elements to be
//!   combined. It relies on robust buffer access.

use std::collections::HashMap;

mod builder;
mod matrix;

use builder::{Array, Builder, BuiltIn, F32, I32, Type, Value, Variable};
use matrix::MatrixState;

use crate::ir::{
    Access, Axis, BinaryOp, Buffer, ElementType, Extent, Kernel, Kind, LoopBody, Op, Param,
    ReduceOp, StoreValue, Stride, ValueId,
};
use crate::size::Size;

/// Number of dimensions in the size of a launch.
const GRID_DIMS: usize = 3;

impl Kernel {
    /// Return the code of a SPIR-V 1.6 shader which runs this kernel.
    ///
    /// `param_index` returns the position of a parameter, in units of 4 bytes. `params_len` is the
    /// size of all parameters in the same units.
    ///
    /// The shader uses:
    ///
    /// - Storage buffers in descriptor set 0. The bindings are the kernel's inputs in the order they
    ///   were declared, followed by the output. The device must have enabled robust buffer access.
    /// - An array of push constants with 4-byte elements. This contains the index of the first
    ///   element to use in each buffer, the size of the launch in 3 dimensions, and then the
    ///   parameters. If the kernel processes rows, the first dimension is the number of rows.
    /// - A specialization constant with an ID of zero, which is the number of threads in each
    ///   workgroup. If the kernel computes tiles of matrices, this must be
    ///   [`tile_threads`](Self::tile_threads).
    ///
    /// Kernels which compute tiles need a workgroup for each one. Others need enough workgroups to
    /// have a thread for each element or one for each row. These are numbered along the first
    /// dimension and then the second, and those which aren't needed do nothing.
    pub fn write_spirv(
        &self,
        params_len: usize,
        param_index: impl Fn(Param) -> Option<usize>,
    ) -> Result<Vec<u32>, String> {
        // Kernels which use this expect a specific rounding of each operation.
        let exact = (self.values.iter()).any(|value| matches!(value.op, Op::MulAdd(..)));
        let mut code = Builder::new(exact);

        let buffers: Vec<_> = self.inputs.iter().chain([&self.output]).collect();
        let params_start = buffers.len() + GRID_DIMS;
        let push_constants = code.push_constants((params_start + params_len) as u32);
        let grid =
            [0, 1, 2].map(|dim| load_constant(&mut code, push_constants, buffers.len() + dim));
        let is_output = |index| index == buffers.len() - 1;
        let mut buffers: Vec<_> = (buffers.iter().enumerate())
            .map(|(index, buffer)| {
                let element = match buffer.element {
                    ElementType::F32 => F32,
                    ElementType::I32 => I32,
                };
                BoundBuffer {
                    array: code.buffer(index as u32, element, is_output(index)),
                    start: load_constant(&mut code, push_constants, index),
                }
            })
            .collect();

        let uses = self.find_uses();
        let writer = Writer {
            kernel: self,
            thread_index: code.built_in(BuiltIn::LocalInvocationIndex),
            output: buffers.pop().unwrap(),
            inputs: buffers,
            params: Params {
                index: &param_index,
                push_constants,
                start: params_start,
                len: params_len,
                loaded: Vec::new(),
                missing: None,
            },
            used: uses.iter().map(|uses| !uses.is_empty()).collect(),
            values: vec![None; self.values.len()],
            position: Vec::new(),
            row: None,
            row_position: None,
            range_positions: HashMap::new(),
            axis_positions: Vec::new(),
            matrix: None,
            partial: Vec::new(),
            code,
        };
        match self.kind {
            Kind::Rows => writer.write_row_kernel(grid[0]),
            Kind::Grid { .. } => writer.write_grid_kernel(grid),
            Kind::Matrices(_) => writer.write_matrix_kernel(),
        }
    }
}

/// Return a value from the push constants, which can be used in any block.
fn load_constant(code: &mut Builder, push_constants: Array, index: usize) -> Value {
    let index = code.u32(index as u32);
    code.at_start(|code| code.load(push_constants, index))
}

/// Looks up the kernel's parameters.
struct Params<'a> {
    /// Returns the position of a parameter.
    index: &'a dyn Fn(Param) -> Option<usize>,
    push_constants: Array,

    /// Position of the first parameter in `push_constants`.
    start: usize,
    len: usize,

    /// Parameters which have been used.
    loaded: Vec<(Param, Value)>,

    /// A parameter which doesn't exist, if the kernel uses one.
    missing: Option<Param>,
}

/// A buffer which is used by a shader.
#[derive(Copy, Clone)]
struct BoundBuffer {
    array: Array,

    /// Index of the first element.
    start: Value,
}

/// Writes the instructions of a kernel.
struct Writer<'a> {
    kernel: &'a Kernel,
    code: Builder,
    params: Params<'a>,
    inputs: Vec<BoundBuffer>,
    output: BoundBuffer,

    /// Position of the thread in its workgroup.
    thread_index: Value,

    /// Whether each value is needed to compute the output.
    used: Vec<bool>,

    /// Results for values which have been computed. If these belong to a loop, they are only
    /// valid inside it.
    values: Vec<Option<Value>>,

    /// Position of the current element in each dimension of the grid.
    position: Vec<Value>,

    /// The row or matrix that the workgroup processes.
    row: Option<Value>,

    /// Position of the current element in a row.
    row_position: Option<Value>,

    /// Current position in loops whose extent is a range.
    range_positions: HashMap<usize, Value>,

    /// Position of the current element in dimensions of matrices.
    axis_positions: Vec<(Axis, Value)>,
    matrix: Option<MatrixState>,

    /// Shared arrays which contain a value for each subgroup, and the types of the values.
    partial: Vec<(Type, Array)>,
}

impl Writer<'_> {
    fn param(&mut self, param: Param) -> Value {
        let params = &mut self.params;
        if let Some((_, value)) = params.loaded.iter().find(|(other, _)| *other == param) {
            return *value;
        }
        let Some(index) = (params.index)(param).filter(|index| *index < params.len) else {
            params.missing = Some(param);
            return self.code.u32(0);
        };
        let index = params.start + index;
        let value = load_constant(&mut self.code, params.push_constants, index);
        params.loaded.push((param, value));
        value
    }

    fn finish(self) -> Result<Vec<u32>, String> {
        match self.params.missing {
            Some(param) => Err(format!("unknown parameter {param:?}")),
            None => Ok(self.code.finish()),
        }
    }

    fn size(&mut self, size: Size) -> Value {
        let mut sum = None;
        for term in size.terms() {
            let mut product = None;
            for param in term.params() {
                let value = self.param(param);
                product = Some(match product {
                    Some(product) => self.code.mul(product, value),
                    None => value,
                });
            }
            let term = match product {
                Some(product) if term.constant == 1 => product,
                Some(product) => self.code.scale(product, term.constant as usize),
                None => self.code.u32(term.constant),
            };
            sum = Some(match sum {
                Some(sum) => self.code.add(sum, term),
                None => term,
            });
        }
        sum.expect("size should have a term")
    }

    fn axis_position(&self, axis: Axis) -> Value {
        let mut positions = self.axis_positions.iter().rev();
        let entry = positions.find(|(other, _)| *other == axis);
        entry.expect("position should be set").1
    }

    /// Return the result of a value which has already been computed.
    fn value(&self, id: ValueId) -> Value {
        self.values[id].expect("operand should be computed")
    }

    /// Write a block that only runs if a condition is true.
    fn write_if(&mut self, condition: Value, body: impl FnOnce(&mut Self)) {
        let block = self.code.begin_if(condition);
        body(self);
        self.code.end_if(block);
    }

    /// Write a loop, given its start, end and step. `body` takes the current position.
    fn write_loop(&mut self, range: [Value; 3], body: impl FnOnce(&mut Self, Value)) {
        let (block, position) = self.code.begin_loop(range, false);
        body(self, position);
        self.code.end_loop(block);
    }

    /// Write a loop with a small number of iterations, which should be unrolled.
    fn write_unrolled(&mut self, len: usize, body: impl FnOnce(&mut Self, Value)) {
        let range = [0, len as u32, 1].map(|value| self.code.u32(value));
        let (block, position) = self.code.begin_loop(range, true);
        body(self, position);
        self.code.end_loop(block);
    }

    /// Return the position of the workgroup, if they are numbered along the first dimension of the
    /// launch and then the second.
    fn workgroup_index(&mut self) -> Value {
        let id = self.code.built_in(BuiltIn::WorkgroupId);
        let count = self.code.built_in(BuiltIn::NumWorkgroups);
        let [x, y] = [0, 1].map(|dim| self.code.component(id, dim));
        let width = self.code.component(count, 0);
        let start = self.code.mul(y, width);
        self.code.add(start, x)
    }

    fn write_grid_kernel(mut self, grid: [Value; GRID_DIMS]) -> Result<Vec<u32>, String> {
        let workgroup = self.workgroup_index();
        let workgroup_size = self.code.workgroup_size();
        let first = self.code.mul(workgroup, workgroup_size);
        let index = self.code.add(first, self.thread_index);

        let x = self.code.binary(BinaryOp::Rem, index, grid[0]);
        let index = self.code.binary(BinaryOp::Div, index, grid[0]);
        let y = self.code.binary(BinaryOp::Rem, index, grid[1]);
        let z = self.code.binary(BinaryOp::Div, index, grid[1]);
        let is_inside = self.code.less(z, grid[2]);
        self.write_if(is_inside, |w| {
            // The grid's depth is the product of all dimensions after the first two.
            let shape = w.kernel.grid_shape();
            w.position = vec![x, y];
            let mut rest = z;
            for (dim, size) in shape.iter().enumerate().skip(2) {
                if dim == shape.len() - 1 {
                    w.position.push(rest);
                } else {
                    let size = w.size(*size);
                    let position = w.code.binary(BinaryOp::Rem, rest, size);
                    w.position.push(position);
                    rest = w.code.binary(BinaryOp::Div, rest, size);
                }
            }
            w.write_values(None);
            w.write_store_loops();
        });
        self.finish()
    }

    fn write_row_kernel(mut self, count: Value) -> Result<Vec<u32>, String> {
        let row = self.workgroup_index();
        self.row = Some(row);
        // All threads in the workgroup have the same row, so this block can contain barriers.
        let is_inside = self.code.less(row, count);
        self.write_if(is_inside, |w| {
            w.write_values(None);
            w.write_store_loops();
            if let Some(id) = w.kernel.row_value {
                let zero = w.code.u32(0);
                let is_first = w.code.binary(BinaryOp::Equal, w.thread_index, zero);
                w.write_if(is_first, |w| w.store_output(None, w.value(id)));
            }
        });
        self.finish()
    }

    /// Write the loops which store the output.
    fn write_store_loops(&mut self) {
        for (index, info) in self.kernel.loops.iter().enumerate() {
            if let LoopBody::Store(stores) = &info.body {
                match info.extent {
                    Extent::Grid => self.write_stores(index, stores),
                    Extent::Row(row_len) => {
                        self.write_row_loop(row_len, |w| w.write_stores(index, stores));
                    }
                    Extent::MatrixTile => self.write_tile(|w| w.write_stores(index, stores)),
                    Extent::Range(_) | Extent::Operand(_) => {
                        unreachable!("loop can't contain stores")
                    }
                }
            }
        }
    }

    /// Compute the values in a loop and store them in the output.
    fn write_stores(&mut self, loop_index: usize, stores: &[StoreValue]) {
        self.write_values(Some(loop_index));
        for store in stores {
            let index = store.index.map(|id| self.value(id));
            let value = self.value(store.value);
            match store.condition {
                Some(id) => {
                    self.write_if(self.value(id), |w| w.store_output(index, value));
                }
                None => self.store_output(index, value),
            }
        }
    }

    /// Store an element of the output, whose index is given by the output's access by default.
    fn store_output(&mut self, index: Option<Value>, value: Value) {
        let index = index.unwrap_or_else(|| self.element_index(&self.kernel.output));
        let index = self.code.add(self.output.start, index);
        self.code.store(self.output.array, index, value);
    }

    fn load_input(&mut self, input: usize, index: Value) -> Value {
        let BoundBuffer { array, start } = self.inputs[input];
        let index = self.code.add(start, index);
        self.code.load(array, index)
    }

    /// Write a loop over the thread's part of a row.
    fn write_row_loop(&mut self, row_len: Param, body: impl FnOnce(&mut Self)) {
        let range = [
            self.thread_index,
            self.param(row_len),
            self.code.workgroup_size(),
        ];
        self.write_loop(range, |w, position| {
            w.row_position = Some(position);
            body(w);
        });
    }

    /// Return the index in a buffer of the current element of a row, grid or matrix.
    fn element_index(&mut self, buffer: &Buffer) -> Value {
        // Return the current position in a row.
        let row_position = |w: &Self| w.row_position.expect("access should be inside a row");
        match &buffer.access {
            Access::Rows { start, .. } => self.code.add(self.value(*start), row_position(self)),
            Access::StridedRows { start, stride, .. } => {
                let stride = self.param(*stride);
                let offset = self.code.mul(row_position(self), stride);
                self.code.add(self.value(*start), offset)
            }
            Access::Grid { strides } => {
                let mut index = None;
                for (dim, stride) in strides.iter().enumerate() {
                    let position = self.position[dim];
                    let offset = match stride.as_constant() {
                        Some(0) => continue,
                        Some(1) => position,
                        _ => {
                            let stride = self.size(*stride);
                            self.code.mul(position, stride)
                        }
                    };
                    index = Some(match index {
                        Some(index) => self.code.add(index, offset),
                        None => offset,
                    });
                }
                index.unwrap_or_else(|| self.code.u32(0))
            }
            Access::Operand {
                axes,
                start,
                strides,
                ..
            } => {
                let mut index = self.value(*start);
                for (axis, stride) in axes.iter().zip(strides) {
                    let position = self.axis_position(*axis);
                    let offset = match stride {
                        Stride::Contiguous(_) => position,
                        Stride::Param(param) => {
                            let stride = self.param(*param);
                            self.code.mul(position, stride)
                        }
                    };
                    index = self.code.add(index, offset);
                }
                index
            }
            Access::Matrix { start } => {
                let matrices = self.kernel.matrices();
                let [row, col] = [Axis::Row, Axis::Column].map(|axis| self.axis_position(axis));
                let cols = self.param(matrices.cols);
                let row_start = self.code.mul(row, cols);
                let index = self.code.add(self.value(*start), row_start);
                self.code.add(index, col)
            }
            Access::Vector(axis) => self.axis_position(*axis),
            Access::SharedRow { .. } => row_position(self),
            Access::RepeatedValue { index, .. } => self.value(*index),
            Access::RowValue => self.row.expect("kernel should process rows"),
            Access::Indexed { .. } | Access::Block { .. } => {
                unreachable!("kernels compute the indices of these elements")
            }
        }
    }

    /// Write the values that are computed in a loop, or outside of all loops.
    fn write_values(&mut self, parent: Option<usize>) {
        for id in 0..self.kernel.values.len() {
            if self.kernel.values[id].parent == parent && self.used[id] {
                self.values[id] = Some(self.write_value(id));
            }
        }
    }

    fn write_value(&mut self, id: ValueId) -> Value {
        match self.kernel.values[id].op {
            Op::Literal(literal) => self.code.literal(literal),
            Op::Size(ref size) => self.size(**size),
            Op::FloatParam(param) => {
                let bits = self.param(param);
                self.code.bitcast(bits, F32)
            }
            Op::Row | Op::Matrix => self.row.expect("kernel should process rows or matrices"),
            Op::RowPosition => self.row_position.expect("value should be inside a row"),
            Op::Position(dim) => self.position[dim],
            Op::AxisPosition(axis) => self.axis_position(axis),
            Op::RangeIndex(index) => self.range_positions[&index],
            Op::Product => self.product_element(),
            Op::Scores => self.score_element(),
            Op::Unary(op, x) => self.code.unary(op, self.value(x)),
            Op::Binary(op, x, y) => self.code.binary(op, self.value(x), self.value(y)),
            Op::MulAdd(x, y, z) => (self.code).mul_add(self.value(x), self.value(y), self.value(z)),
            Op::Select {
                condition,
                if_true,
                if_false,
            } => {
                let [condition, if_true, if_false] =
                    [condition, if_true, if_false].map(|id| self.value(id));
                self.code.select(condition, if_true, if_false)
            }
            Op::Load(input) => {
                let index = self.element_index(&self.kernel.inputs[input]);
                self.load_input(input, index)
            }
            Op::LoadAt {
                input,
                index,
                otherwise,
            } => {
                let index = self.value(index);
                let Some((condition, value)) = otherwise else {
                    return self.load_input(input, index);
                };
                let [condition, value] = [condition, value].map(|id| self.value(id));
                if self.kernel.is_branch_free(&self.kernel.values[id]) {
                    let zero = self.code.u32(0);
                    let index = self.code.select(condition, index, zero);
                    let element = self.load_input(input, index);
                    return self.code.select(condition, element, value);
                }
                let result = self.code.variable(value);
                self.write_if(condition, |w| {
                    let element = w.load_input(input, index);
                    w.code.set(result, element);
                });
                self.code.get(result)
            }
            Op::Reduce(index) | Op::ReduceRange(index) => self.write_reduce(index),
        }
    }

    fn write_reduce(&mut self, loop_index: usize) -> Value {
        let info = &self.kernel.loops[loop_index];
        let LoopBody::Reduce(op, id) = info.body else {
            unreachable!("loop is not a reduction");
        };
        let identity = self.code.literal(op.identity());
        let result = self.code.variable(identity);
        let combine = |w: &mut Self| {
            w.write_values(Some(loop_index));
            let previous = w.code.get(result);
            let combined = w.code.binary(combine_op(op), previous, w.value(id));
            w.code.set(result, combined);
        };
        match info.extent {
            Extent::Range(count) => {
                let [zero, one] = [0, 1].map(|value| self.code.u32(value));
                self.write_loop([zero, self.value(count), one], |w, position| {
                    w.range_positions.insert(loop_index, position);
                    combine(w);
                });
            }
            Extent::Row(row_len) => {
                self.write_row_loop(row_len, combine);
                self.write_workgroup_reduce(op, result);
            }
            Extent::Grid | Extent::Operand(_) | Extent::MatrixTile => {
                unreachable!("reductions can't use these elements")
            }
        }
        self.code.get(result)
    }

    /// Return a shared array which has space for a value from each subgroup.
    ///
    /// Reductions of values with the same type use the same array.
    fn partial_array(&mut self, ty: Type) -> Array {
        /// Maximum number of subgroups in a workgroup.
        const MAX_SUBGROUPS: usize = 256;

        if let Some((_, array)) = self.partial.iter().find(|(other, _)| *other == ty) {
            return *array;
        }
        let array = self.code.shared_array(ty, MAX_SUBGROUPS);
        self.partial.push((ty, array));
        array
    }

    /// Combine a variable's value in each thread of the workgroup.
    fn write_workgroup_reduce(&mut self, op: ReduceOp, result: Variable) {
        let value = self.code.get(result);
        let value = self.code.subgroup_reduce(op, value);
        self.code.set(result, value);

        let partial = self.partial_array(Type::Scalar(op.identity().value_type()));
        let [zero, one] = [0, 1].map(|value| self.code.u32(value));
        let n_subgroups = self.code.built_in(BuiltIn::NumSubgroups);
        let has_several = self.code.less(one, n_subgroups);
        self.write_if(has_several, |w| {
            let is_elected = w.code.subgroup_elect();
            let subgroup = w.code.built_in(BuiltIn::SubgroupId);
            w.write_if(is_elected, |w| w.code.store(partial, subgroup, value));
            w.code.barrier();
            let identity = w.code.literal(op.identity());
            w.code.set(result, identity);
            w.write_loop([zero, n_subgroups, one], |w, index| {
                let previous = w.code.get(result);
                let value = w.code.load(partial, index);
                let combined = w.code.binary(combine_op(op), previous, value);
                w.code.set(result, combined);
            });
            // Finish reading before `partial` is used again.
            w.code.barrier();
        });
    }
}

/// Return the operator which combines two values in a reduction.
fn combine_op(op: ReduceOp) -> BinaryOp {
    match op {
        ReduceOp::Sum => BinaryOp::Add,
        ReduceOp::Product => BinaryOp::Mul,
        ReduceOp::Max => BinaryOp::Max,
        ReduceOp::Min => BinaryOp::Min,
    }
}

#[cfg(test)]
mod tests {
    use crate::{Kernel, KernelBuilder, MatrixLayout, Param, Stored, Stride};

    fn scale_rows(k: KernelBuilder<'_>) -> Stored<'_> {
        let r = k.recorder();
        let rows = k.rows(r.param("row_len"));
        let scale = r.float_param(r.param("scale"));
        let a = rows.input("a");
        let out = rows.output("result");
        out.store(|c| a.load(c) * scale)
    }

    fn matmul(k: KernelBuilder<'_>, layout: MatrixLayout) -> Stored<'_> {
        let r = k.recorder();
        let [rows, cols, depth] = ["rows", "cols", "depth"].map(|name| r.param(name));
        let grid = k.matrices([rows, cols], [], layout);
        let a = grid.left_input("a", depth, [depth, cols].map(Stride::Param), []);
        let b = grid.right_input("b", depth, [cols, depth].map(Stride::Param), []);
        let out = grid.output("result");
        let product = grid.depth_steps(depth, 8).sum(|step| {
            step.pack_left(|c| a.load(c))
                .matmul(step.pack_right(|c| b.load(c)))
        });
        out.store(|c| product.load(c))
    }

    fn param_index(param: Param) -> Option<usize> {
        ["row_len", "scale", "rows", "cols", "depth"]
            .iter()
            .position(|name| *name == param.name)
    }

    /// Return the opcode of each instruction in a shader.
    fn opcodes(code: &[u32]) -> Vec<u32> {
        const HEADER_LEN: usize = 5;

        let mut rest = &code[HEADER_LEN..];
        let mut opcodes = Vec::new();
        while let [first, ..] = rest {
            opcodes.push(first & 0xffff);
            rest = &rest[(first >> 16) as usize..];
        }
        opcodes
    }

    #[test]
    fn test_write_spirv() {
        const OP_CAPABILITY: u32 = 17;
        const OP_FUNCTION_END: u32 = 56;

        let kernel = Kernel::record(scale_rows);
        let code = kernel.write_spirv(2, param_index).unwrap();
        assert_eq!(code[..2], [0x0723_0203, 0x0001_0600]);
        let opcodes = opcodes(&code);
        assert_eq!(opcodes.first(), Some(&OP_CAPABILITY));
        assert_eq!(opcodes.last(), Some(&OP_FUNCTION_END));
    }

    #[test]
    fn test_unknown_params() {
        let kernel = Kernel::record(scale_rows);
        let err = kernel.write_spirv(2, |_| None).unwrap_err();
        assert!(err.contains("unknown parameter"), "{err}");

        // The second parameter is outside of the struct.
        let err = kernel.write_spirv(1, param_index).unwrap_err();
        assert!(err.contains("scale"), "{err}");
    }

    #[test]
    fn test_matrix_layouts() {
        struct Case {
            layout: MatrixLayout,
            is_supported: bool,
        }
        let cases = [
            Case {
                layout: MatrixLayout::Threads {
                    tile: [8, 16],
                    thread_tile: [4, 4],
                },
                is_supported: true,
            },
            Case {
                layout: MatrixLayout::Blocks {
                    blocks: [1, 1],
                    subgroups: 1,
                    whole: false,
                },
                is_supported: false,
            },
        ];
        for Case {
            layout,
            is_supported,
        } in cases
        {
            let kernel = Kernel::record(|k| matmul(k, layout));
            let result = kernel.write_spirv(5, param_index);
            assert_eq!(result.is_ok(), is_supported, "{layout:?}: {result:?}");
        }
    }
}
