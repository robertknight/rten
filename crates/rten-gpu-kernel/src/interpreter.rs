//! Runs kernels on the CPU for testing.

use crate::args::InputValues;
use crate::backend::LaunchGrid;
use crate::check::{LaunchParams, get_param, get_size, get_stride};
use crate::ir::{
    Access, Axis, BinaryOp, ElementType, Extent, Kind, Literal, LoopBody, LoopId, MAX_THREADS,
    MatMul, Op, ReduceOp, StoreValue, UnaryOp, ValueId,
};
use crate::kernel::Kernel;

/// The element that is being computed.
#[derive(Copy, Clone, Default)]
struct Position {
    /// Position in a row, or in the elements of a grid or matrix.
    index: u32,

    /// Position in the output matrix.
    row: u32,
    col: u32,

    /// Position in the depth of a matrix multiplication.
    k: u32,

    /// Position in the depth of the matrix multiplication that computes scores.
    score_k: u32,

    /// Position in the innermost loop over a range.
    range: u32,
}

impl Position {
    /// Return the position in a dimension of a matrix.
    fn axis(mut self, axis: Axis) -> u32 {
        *self.axis_mut(axis)
    }

    fn axis_mut(&mut self, axis: Axis) -> &mut u32 {
        match axis {
            Axis::Row => &mut self.row,
            Axis::Column => &mut self.col,
            Axis::Depth(_) => &mut self.k,
            Axis::ScoreDepth(_) => &mut self.score_k,
        }
    }
}

/// The elements of an input.
#[derive(Copy, Clone, Debug)]
pub enum InputData<'a> {
    F32(&'a [f32]),
    I32(&'a [i32]),
}

impl InputData<'_> {
    fn len(&self) -> usize {
        match self {
            InputData::F32(data) => data.len(),
            InputData::I32(data) => data.len(),
        }
    }
}

/// The elements of an output.
#[derive(Debug)]
pub enum OutputData<'a> {
    F32(&'a mut [f32]),
    I32(&'a mut [i32]),
}

impl OutputData<'_> {
    fn len(&self) -> usize {
        match self {
            OutputData::F32(data) => data.len(),
            OutputData::I32(data) => data.len(),
        }
    }

    /// Replace an element.
    ///
    /// Panics if `value` has the wrong type.
    fn store(&mut self, index: usize, value: Literal) {
        match (self, value) {
            (OutputData::F32(data), Literal::F32(value)) => data[index] = value,
            (OutputData::I32(data), Literal::I32(value)) => data[index] = value,
            (_, value) => panic!("value {value:?} has a different type than the output"),
        }
    }
}

/// Inputs and outputs of a kernel.
pub struct Buffers<'a> {
    /// The data for each input that the kernel loads.
    inputs: Vec<InputData<'a>>,
    output: OutputData<'a>,
}

impl<'a> Buffers<'a> {
    /// Create buffers for running `kernel`, which contain floats.
    ///
    /// Panics if an input that the kernel loads is missing.
    pub fn new(
        kernel: &Kernel,
        inputs: impl InputValues<&'a [f32]>,
        output: &'a mut [f32],
    ) -> Buffers<'a> {
        let inputs = kernel.bind_inputs(&inputs).map(InputData::F32).collect();
        Buffers::from_args(inputs, OutputData::F32(output))
    }

    /// Create buffers which can have different types. See [`new`](Self::new).
    pub fn with_types(
        kernel: &Kernel,
        inputs: impl InputValues<InputData<'a>>,
        output: OutputData<'a>,
    ) -> Buffers<'a> {
        Buffers::from_args(kernel.bind_inputs(&inputs).collect(), output)
    }

    /// Create buffers from inputs returned by [`Kernel::bind_inputs`].
    pub fn from_args(inputs: Vec<InputData<'a>>, output: OutputData<'a>) -> Buffers<'a> {
        Buffers { inputs, output }
    }
}

/// Values of a kernel. Entries are `None` if they have not been computed.
type Values = Vec<Option<Literal>>;

/// Implements [`Kernel::run`].
pub(crate) fn run_kernel(
    kernel: &Kernel,
    params: &[u8],
    buffers: &mut Buffers,
    grid: LaunchGrid,
    threads: usize,
) -> Result<(), String> {
    assert!((1..=MAX_THREADS).contains(&threads));
    let inputs = buffers.inputs.clone();
    if inputs.len() != kernel.inputs.len() {
        return Err("wrong number of inputs".to_string());
    }
    for (data, input) in inputs.iter().zip(&kernel.inputs) {
        match (data, input.element) {
            (InputData::F32(_), ElementType::F32) | (InputData::I32(_), ElementType::I32) => {}
            _ => return Err(format!("input {} has wrong type", input.name)),
        }
    }
    let output = &mut buffers.output;
    match (&output, kernel.output.element) {
        (OutputData::F32(_), ElementType::F32) | (OutputData::I32(_), ElementType::I32) => {}
        _ => return Err(format!("output {} has wrong type", kernel.output.name)),
    }
    let buffer_lens = inputs.iter().map(|data| data.len()).chain([output.len()]);
    kernel.check_launch(params, buffer_lens, grid)?;
    if grid.is_empty() {
        return Ok(());
    }
    let params = &kernel.launch_params(params, grid)?;
    let n_rows = match grid {
        LaunchGrid::Rows(count) => count,
        LaunchGrid::Elements(_) => 1,
        LaunchGrid::Tiles([.., matrices]) => matrices,
    };
    let mut interpreter = Interpreter::new(kernel, params, inputs, threads)?;
    for row in 0..n_rows {
        interpreter.run_row(output, row as u32);
    }
    Ok(())
}

impl Kernel {
    /// Return the strides that are used to compute the indices of elements, given their position.
    fn access_strides(&self, params: &LaunchParams, access: &Access) -> Result<Vec<u32>, String> {
        match access {
            Access::StridedRows { stride, .. } => Ok(vec![get_param(params, *stride)?]),
            Access::Grid { strides } => (strides.iter())
                .map(|stride| get_size(params, *stride))
                .collect(),
            Access::Operand { strides, .. } => (strides.iter())
                .map(|stride| get_stride(params, *stride))
                .collect(),
            _ => Ok(Vec::new()),
        }
    }
}

impl ReduceOp {
    /// Combine two values in a reduction.
    ///
    /// Panics if they don't have the same type as [`identity`](Self::identity).
    fn combine(self, a: Literal, b: Literal) -> Literal {
        match (self, a, b) {
            (Self::Sum, Literal::F32(a), Literal::F32(b)) => Literal::F32(a + b),
            (Self::Product, Literal::F32(a), Literal::F32(b)) => Literal::F32(a * b),
            (Self::Max, Literal::F32(a), Literal::F32(b)) => Literal::F32(a.max(b)),
            (Self::Min, Literal::U32(a), Literal::U32(b)) => Literal::U32(a.min(b)),
            _ => panic!("invalid operands for {self:?}: {a:?} and {b:?}"),
        }
    }
}

/// Runs a kernel with specific arguments.
///
/// Sizes and parameters are evaluated when this is created, so errors in them are reported before
/// running the kernel. The launch must have been checked by [`Kernel::check_launch`]. Running the
/// kernel panics if the kernel is invalid, which would be a bug in the recorder.
struct Interpreter<'a> {
    kernel: &'a Kernel,
    inputs: Vec<InputData<'a>>,
    threads: usize,

    /// Shape of the grid, or empty if there isn't one.
    grid: Vec<u32>,

    /// Number of rows and columns in each output matrix, or zero if there are none.
    matrix_size: [u32; 2],

    /// Number of columns in the left operands of [`Kernel::matmul`] and [`Kernel::scores`], or
    /// zero if the kernel doesn't compute them.
    depth: u32,
    score_depth: u32,

    /// Results of [`Kernel::matmul`] and [`Kernel::scores`] for the current matrix.
    product: Vec<f32>,
    scores: Vec<f32>,

    /// Number of iterations of each loop, except for those which depend on other values.
    loop_lens: Vec<u32>,

    /// Values which are computed by each iteration of a loop.
    loop_values: Vec<Vec<ValueId>>,

    /// Values which are computed once for each row or matrix.
    row_values: Vec<ValueId>,

    /// Strides of each input and the output. See [`Kernel::access_strides`].
    strides: Vec<Vec<u32>>,

    /// The latest values. This contains constants from the start.
    values: Values,
}

impl<'a> Interpreter<'a> {
    fn new(
        kernel: &'a Kernel,
        params: &LaunchParams,
        inputs: Vec<InputData<'a>>,
        threads: usize,
    ) -> Result<Interpreter<'a>, String> {
        let mut grid = Vec::new();
        let mut matrix_size = [0; 2];
        match &kernel.kind {
            Kind::Rows => {}
            Kind::Grid { shape, .. } => {
                for size in shape {
                    grid.push(get_size(params, *size)?);
                }
            }
            Kind::Matrices(_) => matrix_size = kernel.matrix_size(params)?,
        }
        let get_depth = |matmul: Option<&MatMul>| match matmul {
            Some(matmul) => get_param(params, matmul.depth),
            None => Ok(0),
        };
        let loop_lens = (kernel.loops.iter())
            .map(|info| match info.extent {
                Extent::Row(row_len) => get_param(params, row_len),
                Extent::Grid => (grid.iter())
                    .try_fold(1u32, |len, size| len.checked_mul(*size))
                    .ok_or_else(|| "grid is too large".to_string()),
                Extent::MatrixTile => Ok(matrix_size.into_iter().product()),
                Extent::Range(_) | Extent::Operand(..) => Ok(0),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let accesses = kernel.inputs.iter().chain([&kernel.output]);
        let strides = accesses
            .map(|buffer| kernel.access_strides(params, &buffer.access))
            .collect::<Result<Vec<_>, _>>()?;

        let mut values: Values = vec![None; kernel.values.len()];
        let mut loop_values = vec![Vec::new(); kernel.loops.len()];
        let mut row_values = Vec::new();
        let uses = kernel.find_uses();
        for id in kernel.value_ids() {
            // Skip unused values, because launches aren't checked for errors in them, such as
            // divisors which are zero.
            if uses[id.0].is_empty() {
                continue;
            }
            let value = &kernel.values[id.0];
            match value.op {
                Op::Literal(literal) => values[id.0] = Some(literal),
                Op::Size(ref size) => values[id.0] = Some(Literal::U32(get_size(params, **size)?)),
                Op::FloatParam(param) => {
                    let bits = get_param(params, param)?;
                    values[id.0] = Some(Literal::F32(f32::from_bits(bits)));
                }
                _ => match value.parent {
                    Some(parent) => loop_values[parent.0].push(id),
                    None => row_values.push(id),
                },
            }
        }
        Ok(Interpreter {
            kernel,
            inputs,
            threads,
            grid,
            matrix_size,
            depth: get_depth(kernel.matmul())?,
            score_depth: get_depth(kernel.scores())?,
            product: Vec::new(),
            scores: Vec::new(),
            loop_lens,
            loop_values,
            row_values,
            strides,
            values,
        })
    }

    /// Compute one row or matrix, or the whole grid.
    fn run_row(&mut self, output: &mut OutputData, row: u32) {
        for index in 0..self.row_values.len() {
            let id = self.row_values[index];
            self.values[id.0] = Some(match self.kernel.values[id.0].op {
                Op::RowIndex | Op::MatrixIndex => Literal::U32(row),
                Op::ReduceRow(loop_id) => self.run_loop(loop_id, output),
                _ => self.eval(id, Position::default()),
            });
        }
        let [rows, cols] = self.matrix_size;
        if let Some(scores) = self.kernel.scores() {
            self.scores = self.multiply(scores, [rows, self.score_depth, self.depth]);
        }
        if let Some(matmul) = self.kernel.matmul() {
            self.product = self.multiply(matmul, [rows, self.depth, cols]);
        }
        // Reductions were computed above, so only loops which store values remain.
        for loop_id in self.kernel.loop_ids() {
            if let LoopBody::Store(_) = self.kernel.loops[loop_id.0].body {
                self.run_loop(loop_id, output);
            }
        }
        if let Some(id) = self.kernel.row_value {
            output.store(row as usize, self.values[id.0].unwrap());
        }
    }

    /// Run a loop and return its result, which is not meaningful if it doesn't have one.
    fn run_loop(&mut self, loop_id: LoopId, output: &mut OutputData) -> Literal {
        let kernel = self.kernel;
        let info = &kernel.loops[loop_id.0];
        // The result of loops which aren't reductions is not used.
        let op = match info.body {
            LoopBody::Reduce(op, _) => op,
            _ => ReduceOp::Sum,
        };
        let mut results = vec![op.identity(); self.threads];
        for i in 0..self.loop_lens[loop_id.0] {
            let mut position = Position {
                index: i,
                ..Default::default()
            };
            if info.extent == Extent::MatrixTile {
                let [_, cols] = self.matrix_size;
                (position.row, position.col) = (i / cols, i % cols);
            }
            self.eval_loop(loop_id, position);
            let values = &self.values;
            let result = &mut results[i as usize % self.threads];
            match &info.body {
                LoopBody::Reduce(op, id) => *result = op.combine(*result, values[id.0].unwrap()),
                LoopBody::Store(stores) => {
                    for StoreValue {
                        index,
                        condition,
                        value,
                    } in stores
                    {
                        if condition.is_some_and(|id| !bool_value(values, id)) {
                            continue;
                        }
                        let index = match index {
                            Some(index) => u32_value(values, *index) as usize,
                            None => {
                                let strides = &self.strides[kernel.inputs.len()];
                                self.element_index(&kernel.output.access, strides, position)
                            }
                        };
                        output.store(index, values[value.0].unwrap());
                    }
                }
                LoopBody::Operand(_) | LoopBody::Softmax { .. } => {
                    unreachable!("operands are computed when they are used")
                }
            }
        }
        (results.into_iter()).fold(op.identity(), |result, value| op.combine(result, value))
    }

    /// Compute the values of a loop for one element.
    fn eval_loop(&mut self, loop_id: LoopId, position: Position) {
        for i in 0..self.loop_values[loop_id.0].len() {
            let id = self.loop_values[loop_id.0][i];
            self.values[id.0] = Some(self.eval(id, position));
        }
    }

    /// Return the result of a loop over a range.
    fn eval_range(&mut self, loop_id: LoopId, position: Position) -> Literal {
        let info = &self.kernel.loops[loop_id.0];
        let (Extent::Range(count), &LoopBody::Reduce(op, id)) = (info.extent, &info.body) else {
            unreachable!("loop is not a reduction over a range");
        };
        let mut result = op.identity();
        for range in 0..u32_value(&self.values, count) {
            self.eval_loop(loop_id, Position { range, ..position });
            result = op.combine(result, self.values[id.0].unwrap());
        }
        result
    }

    /// Return the position of an element of the grid in one dimension.
    fn grid_position(&self, dim: usize, element: u32) -> u32 {
        element / self.grid[..dim].iter().product::<u32>() % self.grid[dim]
    }

    /// Compute a matrix multiplication. `sizes` contains the number of rows, depth and number of
    /// columns.
    fn multiply(&mut self, matmul: &MatMul, [rows, depth, cols]: [u32; 3]) -> Vec<f32> {
        let mut left = self.eval_operand(matmul.left, [rows, depth]);
        let right = self.eval_operand(matmul.right, [depth, cols]);
        let [depth, cols] = [depth, cols].map(|size| size as usize);
        let mut result = vec![0.; rows as usize * cols];
        if depth == 0 || cols == 0 {
            return result;
        }
        if let LoopBody::Softmax { flush_nans, .. } = self.kernel.loops[matmul.left.0].body {
            for row in left.chunks_exact_mut(depth) {
                softmax(row, flush_nans);
            }
        }
        for (out_row, left_row) in result.chunks_exact_mut(cols).zip(left.chunks_exact(depth)) {
            for (x, right_row) in left_row.iter().zip(right.chunks_exact(cols)) {
                for (out, y) in out_row.iter_mut().zip(right_row) {
                    *out += x * y;
                }
            }
        }
        result
    }

    /// Compute the elements of an operand of a matrix multiplication. `size` contains the number
    /// of rows and columns.
    fn eval_operand(&mut self, loop_id: LoopId, [rows, cols]: [u32; 2]) -> Vec<f32> {
        let info = &self.kernel.loops[loop_id.0];
        let Extent::Operand(axes) = info.extent else {
            unreachable!("loop is not an operand");
        };
        let value = info.body.operand();
        let mut elements = Vec::with_capacity(rows as usize * cols as usize);
        for i in 0..rows {
            for j in 0..cols {
                let mut position = Position::default();
                for (axis, index) in axes.into_iter().zip([i, j]) {
                    *position.axis_mut(axis) = index;
                }
                self.eval_loop(loop_id, position);
                elements.push(f32_value(&self.values, value));
            }
        }
        elements
    }

    /// Compute a value for one element of a row, grid or matrix.
    fn eval(&mut self, id: ValueId, position: Position) -> Literal {
        let kernel = self.kernel;
        let op = &kernel.values[id.0].op;
        let values = &self.values;
        match *op {
            Op::Literal(_) | Op::Size(_) | Op::FloatParam(_) => {
                unreachable!("constants are evaluated in advance")
            }
            Op::GridPosition(dim) => Literal::U32(self.grid_position(dim, position.index)),
            Op::MatrixPosition(axis) => Literal::U32(position.axis(axis)),
            Op::ReduceRange(loop_id) => self.eval_range(loop_id, position),
            Op::Product => Literal::F32(self.product[position.index as usize]),
            Op::Scores => {
                let index = position.row * self.depth + position.k;
                Literal::F32(self.scores[index as usize])
            }
            Op::RangeIndex(_) => Literal::U32(position.range),
            Op::RowPosition => Literal::U32(position.index),
            Op::LoadOr {
                condition, default, ..
            } if !bool_value(values, condition) => values[default.0].unwrap(),
            Op::LoadAt { input, index } | Op::LoadOr { input, index, .. } => {
                self.load(input, u32_value(values, index) as usize)
            }
            Op::RowIndex | Op::MatrixIndex | Op::ReduceRow(_) => {
                unreachable!("these are computed for each row, not inside loops")
            }
            Op::Unary(UnaryOp::ToFloat, x) => Literal::F32(match values[x.0] {
                Some(Literal::I32(x)) => x as f32,
                _ => u32_value(values, x) as f32,
            }),
            Op::Unary(UnaryOp::ToUint, x) => Literal::U32(match values[x.0] {
                Some(Literal::I32(x)) => x as u32,
                _ => f32_value(values, x) as i32 as u32,
            }),
            Op::Unary(UnaryOp::ToInt, x) => Literal::I32(u32_value(values, x) as i32),
            Op::Unary(op, x) => {
                let x = f32_value(values, x);
                Literal::F32(match op {
                    UnaryOp::Neg => -x,
                    UnaryOp::Abs => x.abs(),
                    UnaryOp::Ceil => x.ceil(),
                    UnaryOp::Exp => x.exp(),
                    UnaryOp::Floor => x.floor(),
                    UnaryOp::Log => x.ln(),
                    UnaryOp::Round => x.round_ties_even(),
                    UnaryOp::Sqrt => x.sqrt(),
                    UnaryOp::Tanh => x.tanh(),
                    UnaryOp::ToFloat | UnaryOp::ToUint | UnaryOp::ToInt => unreachable!(),
                })
            }
            Op::Binary(op, x, y) => match (values[x.0].unwrap(), values[y.0].unwrap()) {
                (Literal::F32(x), Literal::F32(y)) => match op {
                    BinaryOp::Add => Literal::F32(x + y),
                    BinaryOp::Sub => Literal::F32(x - y),
                    BinaryOp::Mul => Literal::F32(x * y),
                    BinaryOp::Div => Literal::F32(x / y),
                    BinaryOp::Min => Literal::F32(x.min(y)),
                    BinaryOp::Max => Literal::F32(x.max(y)),
                    BinaryOp::Pow => Literal::F32(x.powf(y)),
                    BinaryOp::Greater => Literal::Bool(x > y),
                    BinaryOp::Less => Literal::Bool(x < y),
                    BinaryOp::Equal => Literal::Bool(x == y),
                    BinaryOp::Rem | BinaryOp::And => unreachable!("invalid operator {op:?}"),
                },
                (Literal::U32(x), Literal::U32(y)) => match op {
                    BinaryOp::Add => Literal::U32(x.wrapping_add(y)),
                    BinaryOp::Sub => Literal::U32(x.wrapping_sub(y)),
                    BinaryOp::Mul => Literal::U32(x.wrapping_mul(y)),
                    BinaryOp::Div => Literal::U32(x / y),
                    BinaryOp::Rem => Literal::U32(x % y),
                    BinaryOp::Greater => Literal::Bool(x > y),
                    BinaryOp::Less => Literal::Bool(x < y),
                    BinaryOp::Equal => Literal::Bool(x == y),
                    _ => unreachable!("invalid operator {op:?}"),
                },
                (Literal::I32(x), Literal::I32(y)) => match op {
                    BinaryOp::Greater => Literal::Bool(x > y),
                    BinaryOp::Less => Literal::Bool(x < y),
                    BinaryOp::Equal => Literal::Bool(x == y),
                    _ => unreachable!("invalid operator {op:?}"),
                },
                (Literal::Bool(x), Literal::Bool(y)) if op == BinaryOp::And => {
                    Literal::Bool(x && y)
                }
                operands => unreachable!("invalid operands {operands:?}"),
            },
            Op::MulAdd(x, y, z) => {
                let [x, y, z] = [x, y, z].map(|id| f32_value(values, id));
                Literal::F32(x.mul_add(y, z))
            }
            Op::Select {
                condition,
                if_true,
                if_false,
            } => match values[condition.0].unwrap() {
                Literal::Bool(true) => values[if_true.0].unwrap(),
                _ => values[if_false.0].unwrap(),
            },
            Op::Load(index) => {
                let access = &kernel.inputs[index].access;
                self.load(
                    index,
                    self.element_index(access, &self.strides[index], position),
                )
            }
        }
    }

    fn load(&self, input: usize, index: usize) -> Literal {
        match self.inputs[input] {
            InputData::F32(data) => Literal::F32(data[index]),
            InputData::I32(data) => Literal::I32(data[index]),
        }
    }

    /// Return the index in a buffer of an element of a row, grid or matrix.
    ///
    /// `strides` are the buffer's entry in [`strides`](Self::strides).
    fn element_index(&self, access: &Access, strides: &[u32], position: Position) -> usize {
        let values = &self.values;
        let element = position.index;
        let index = match access {
            Access::Rows { start, .. } => u32_value(values, *start) + element,
            Access::StridedRows { start, .. } => u32_value(values, *start) + element * strides[0],
            Access::Grid { .. } => {
                let mut rest = element;
                let mut index = 0;
                for (size, stride) in self.grid.iter().zip(strides) {
                    index += rest % size * stride;
                    rest /= size;
                }
                index
            }
            Access::Operand { axes, start, .. } => {
                let offsets =
                    (axes.iter().zip(strides)).map(|(axis, stride)| position.axis(*axis) * stride);
                u32_value(values, *start) + offsets.sum::<u32>()
            }
            Access::Matrix { start } => u32_value(values, *start) + element,
            Access::Vector(axis) => position.axis(*axis),
            Access::SharedRow { .. } => element,
            Access::RepeatedValue { index, .. } => u32_value(values, *index),
            Access::RowValue => unreachable!("access is only used for outputs"),
            Access::Indexed { .. } | Access::Block { .. } => {
                unreachable!("kernels compute the indices of these elements")
            }
        };
        index as usize
    }
}

/// Apply a softmax to a row of a matrix.
///
/// If all elements are negative infinity, the result is zero if `flush_nans` is true, or NaN
/// otherwise.
fn softmax(row: &mut [f32], flush_nans: bool) {
    let max = row.iter().copied().fold(f32::MIN, f32::max);
    for x in &mut *row {
        *x = (*x - max).exp();
    }
    let sum: f32 = row.iter().sum();
    for x in row {
        *x = if flush_nans && sum == 0. {
            0.
        } else {
            *x / sum
        };
    }
}

fn f32_value(values: &Values, id: ValueId) -> f32 {
    match values[id.0] {
        Some(Literal::F32(value)) => value,
        value => unreachable!("expected a float, got {value:?}"),
    }
}

fn bool_value(values: &Values, id: ValueId) -> bool {
    match values[id.0] {
        Some(Literal::Bool(value)) => value,
        value => unreachable!("expected a bool, got {value:?}"),
    }
}

fn u32_value(values: &Values, id: ValueId) -> u32 {
    match values[id.0] {
        Some(Literal::U32(value)) => value,
        value => unreachable!("expected an integer, got {value:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::{Buffers, InputData, OutputData};
    use crate::args::Params;
    use crate::backend::LaunchGrid;
    use crate::{Kernel, Size, inputs, params};

    inputs! {
        struct TestInputs<T> {
            a: T,
        }
    }

    params! {
        struct TestParams {
            divisor: u32,
        }
    }

    #[test]
    fn test_int_output() {
        let kernel = Kernel::record::<TestInputs, [u32; 0]>(|k, inputs, _| {
            let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
            let a = grid.input(inputs.a, [1, 0, 0]);
            let out = grid.output([1, 0, 0]);
            out.store(|c| a.load(c).gt(0.0).select(1, -1))
        });
        let run = |output: OutputData| {
            let a = InputData::F32(&[1., -2., 3.]);
            let mut buffers = Buffers::with_types(&kernel, TestInputs { a }, output);
            let grid = LaunchGrid::Elements([3, 1, 1]);
            kernel.run(&[], &mut buffers, grid, 2)
        };

        let mut ints = [0; 3];
        run(OutputData::I32(&mut ints)).unwrap();
        assert_eq!(ints, [1, -1, 1]);

        let err = run(OutputData::F32(&mut [0.; 3])).unwrap_err();
        assert!(err.contains("result has wrong type"), "{err}");
    }

    #[test]
    fn test_unused_division_by_zero() {
        let kernel = Kernel::record::<TestInputs, TestParams>(|k, inputs, p| {
            let r = k.recorder();
            let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
            let [x, ..] = grid.coords();
            let a = grid.input::<f32>(inputs.a, [1, 0, 0]);
            let out = grid.output([1, 0, 0]);
            out.store(|c| {
                let _unused = x.position(r) / r.param(p.divisor);
                a.load(c)
            })
        });
        let a: &[f32] = &[1., 2., 3.];
        let mut result = [0.; 3];
        let mut buffers = Buffers::new(&kernel, TestInputs { a }, &mut result);
        let params = TestParams { divisor: 0 };
        let grid = LaunchGrid::Elements([3, 1, 1]);
        kernel
            .run(params.as_bytes(), &mut buffers, grid, 2)
            .unwrap();
        assert_eq!(result, [1., 2., 3.]);
    }

    #[test]
    fn test_grid_too_large() {
        let kernel = Kernel::record::<TestInputs, [u32; 0]>(|k, _, _| {
            let r = k.recorder();
            let grid = k.grid([Size::LAUNCH, Size::LAUNCH, 1.into()]);
            let out = grid.indexed_output(&[], &[[1.into(), 1.into()]]);
            out.store(|_| (vec![r.constant(0).to_varying()], 1.0))
        });
        let mut result = [0.];
        let mut buffers = Buffers::new(&kernel, TestInputs { a: &[][..] }, &mut result);
        let grid = LaunchGrid::Elements([1 << 16, 1 << 16, 1]);
        let err = kernel.run(&[], &mut buffers, grid, 2).unwrap_err();
        assert!(err.contains("grid is too large"), "{err}");
    }
}
