//! Checks the arguments of kernels, and runs them on the CPU for testing.

use crate::ir::{
    Access, Axis, BinaryOp, Extent, Kernel, Literal, LoopBody, MAX_LANES, Op, Param, ReduceOp,
    Side, Stride, UnaryOp, ValueId,
};

/// Values of a kernel's parameters.
pub trait Params {
    /// Return the bits of a parameter, or `None` if it doesn't exist.
    fn get(&self, param: Param) -> Option<u32>;
}

/// Pairs of names and values.
impl<const N: usize> Params for [(&str, &[u32]); N] {
    fn get(&self, param: Param) -> Option<u32> {
        self.iter()
            .find(|(name, _)| *name == param.name)
            .and_then(|(_, values)| values.get(param.index.unwrap_or(0)))
            .copied()
    }
}

/// How the work done by a kernel is divided when it is launched.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum LaunchGrid {
    /// Number of rows. Each is computed by one workgroup.
    Rows(usize),

    /// Width, height and depth of a grid where each thread computes one element. The depth is
    /// the product of all dimensions after the first two.
    Elements([usize; 3]),

    /// Number of tiles in the columns and rows of each output matrix, and number of matrices.
    /// Each tile is computed by one workgroup.
    Tiles([usize; 3]),
}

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
}

fn get_stride(params: &dyn Params, stride: Stride) -> Result<u32, String> {
    match stride {
        Stride::One => Ok(1),
        Stride::Param(param) => get_param(params, param),
    }
}

fn get_param(params: &dyn Params, param: Param) -> Result<u32, String> {
    params
        .get(param)
        .ok_or_else(|| format!("missing parameter {param:?}"))
}

/// Inputs and outputs of a kernel.
pub struct Buffers<'a> {
    inputs: Vec<(&'a str, &'a [f32])>,
    output: (&'a str, &'a mut [f32]),
}

impl<'a> Buffers<'a> {
    pub fn new(
        inputs: impl IntoIterator<Item = (&'a str, &'a [f32])>,
        output: (&'a str, &'a mut [f32]),
    ) -> Buffers<'a> {
        Buffers {
            inputs: inputs.into_iter().collect(),
            output,
        }
    }

    fn input(&self, name: &str) -> Result<&'a [f32], String> {
        self.inputs
            .iter()
            .find(|(input_name, _)| *input_name == name)
            .map(|(_, data)| *data)
            .ok_or_else(|| format!("missing input {name}"))
    }
}

/// Values of a kernel for one row. Entries are `None` if they have not been computed.
type Values = Vec<Option<Literal>>;

impl Kernel {
    /// Check that accesses to buffers are in bounds if the kernel is launched with these
    /// arguments, and that elements of the output are only written once.
    ///
    /// `buffer_lens` contains the number of elements in each input, in the order they were
    /// declared, and the output.
    pub fn check_launch(
        &self,
        params: &dyn Params,
        buffer_lens: impl IntoIterator<Item = usize>,
        grid: LaunchGrid,
    ) -> Result<(), String> {
        let n_rows = self.check_grid(params, grid)?;
        let is_empty = match grid {
            LaunchGrid::Rows(count) => count == 0,
            LaunchGrid::Elements(size) | LaunchGrid::Tiles(size) => size.contains(&0),
        };
        if is_empty {
            return Ok(());
        }

        let matrices = self.matrices.iter();
        let matrix_sizes = matrices.flat_map(|matrices| [matrices.rows, matrices.cols]);
        let depth = self.matmul.iter().map(|matmul| matmul.depth);
        for size in matrix_sizes.chain(depth) {
            // Adding the size of a tile to an index must not overflow.
            if get_param(params, size)? > u32::MAX - MAX_LANES as u32 {
                return Err("matrix is too large".to_string());
            }
        }
        for info in &self.loops {
            // Adding the number of lanes to an index must not overflow.
            if let Extent::Row(row_len) = info.extent
                && get_param(params, row_len)? > u32::MAX - MAX_LANES as u32
            {
                return Err("rows are too long".to_string());
            }
        }

        if let (Access::Grid { strides }, Some(shape)) = (&self.output.access, &self.grid) {
            check_no_overlap(params, shape, strides)?;
        }
        let mut buffer_lens = buffer_lens.into_iter();
        for (index, buffer) in self.inputs.iter().chain([&self.output]).enumerate() {
            let name = buffer.name;
            let available = buffer_lens
                .next()
                .ok_or_else(|| format!("missing buffer {name}"))?;
            if index < self.inputs.len() && !self.is_loaded(index) {
                continue;
            }
            let len = self
                .access_len(params, &buffer.access, n_rows)
                .map_err(|err| format!("buffer {name} {err}"))?;
            // Indices are computed using `u32`.
            let available = (available as u64).min(u64::from(u32::MAX));
            if len.is_none_or(|len| len > available) {
                return Err(format!("buffer {name} is too small"));
            }
        }
        Ok(())
    }

    /// Check that a grid matches the parameters, and return the number of rows or matrices.
    fn check_grid(&self, params: &dyn Params, grid: LaunchGrid) -> Result<u32, String> {
        match (&self.grid, grid) {
            (None, LaunchGrid::Rows(count)) if self.matrices.is_none() => {
                u32::try_from(count).map_err(|_| "too many rows".to_string())
            }
            (Some(shape), LaunchGrid::Elements(size)) => {
                let mut expected = [1u64; 3];
                for (dim, param) in shape.iter().enumerate() {
                    let expected = &mut expected[dim.min(2)];
                    *expected = expected
                        .checked_mul(u64::from(get_param(params, *param)?))
                        .ok_or("grid is too large")?;
                }
                if expected != size.map(|size| size as u64) {
                    return Err(format!("grid {size:?} doesn't match shape {expected:?}"));
                }
                if expected[2] > u64::from(u32::MAX) {
                    return Err("grid is too large".to_string());
                }
                Ok(1)
            }
            (None, LaunchGrid::Tiles(size)) if let Some(matrices) = &self.matrices => {
                let [tile_rows, tile_cols] = matrices.layout.tile();
                let mut count = 1u32;
                for size in &matrices.batch_shape {
                    count = count
                        .checked_mul(get_param(params, *size)?)
                        .ok_or("batch is too large")?;
                }
                let expected = [
                    (get_param(params, matrices.cols)? as usize).div_ceil(tile_cols),
                    (get_param(params, matrices.rows)? as usize).div_ceil(tile_rows),
                    count as usize,
                ];
                if expected != size {
                    return Err(format!("grid {size:?} doesn't match tiles {expected:?}"));
                }
                Ok(count)
            }
            _ => Err("kernel has a different type of grid".to_string()),
        }
    }

    /// Return the minimum length of a buffer that is accessed when computing `n_rows` rows, or
    /// `None` if it is too large to represent.
    fn access_len(
        &self,
        params: &dyn Params,
        access: &Access,
        n_rows: u32,
    ) -> Result<Option<u64>, String> {
        let strided_len = |dims: &mut dyn Iterator<Item = (Param, Param)>| {
            let mut last = Some(0u64);
            for (size, stride) in dims {
                let max_index = get_param(params, size)?
                    .checked_sub(1)
                    .ok_or("has a size of zero")?;
                let offset = u64::from(max_index) * u64::from(get_param(params, stride)?);
                last = last.and_then(|last| last.checked_add(offset));
            }
            Ok(last.and_then(|last| last.checked_add(1)))
        };
        match access {
            Access::Rows { row_len, .. } => {
                Ok(u64::from(get_param(params, *row_len)?).checked_mul(u64::from(n_rows)))
            }
            Access::RowValue => Ok(Some(u64::from(n_rows))),
            Access::Matrix { .. } => {
                let [rows, cols] = self.matrix_size(params)?.map(u64::from);
                Ok(rows
                    .checked_mul(cols)
                    .and_then(|len| len.checked_mul(u64::from(n_rows))))
            }
            Access::Vector(axis) => {
                let [rows, cols] = self.matrix_size(params)?;
                let len = match axis {
                    Axis::Row => rows,
                    Axis::Column => cols,
                };
                Ok(Some(u64::from(len)))
            }
            Access::Operand { depth, .. } if get_param(params, *depth)? == 0 => Ok(Some(0)),
            Access::Operand {
                side,
                depth,
                strides,
                batch,
                ..
            } => {
                let matrices = self.matrices.as_ref().expect("kernel has no matrices");
                let sizes = match side {
                    Side::Left => [matrices.rows, *depth],
                    Side::Right => [*depth, matrices.cols],
                };
                let mut last =
                    strided_len(&mut batch.iter().map(|[size, stride]| (*size, *stride)))?;
                for (size, stride) in sizes.into_iter().zip(strides) {
                    let max_index = u64::from(get_param(params, size)? - 1);
                    let offset = max_index * u64::from(get_stride(params, *stride)?);
                    last = last.and_then(|last| last.checked_add(offset));
                }
                Ok(last)
            }
            Access::SharedRow { row_len } => Ok(Some(u64::from(get_param(params, *row_len)?))),
            Access::RepeatedValue { count, .. } => match get_param(params, *count)? {
                0 => Err("has a size of zero".to_string()),
                count => Ok(Some(u64::from(count))),
            },
            Access::StridedRows { row_len, .. } if get_param(params, *row_len)? == 0 => Ok(Some(0)),
            Access::StridedRows {
                row_len,
                stride,
                outer,
                ..
            } => {
                let outer = outer.iter().map(|[size, stride]| (*size, *stride));
                strided_len(&mut outer.chain([(*row_len, *stride)]))
            }
            Access::Grid { strides } => {
                let shape = self.grid.iter().flatten();
                strided_len(&mut shape.copied().zip(strides.iter().copied()))
            }
        }
    }

    /// Return the number of rows and columns in each output matrix.
    fn matrix_size(&self, params: &dyn Params) -> Result<[u32; 2], String> {
        let matrices = self.matrices.as_ref().expect("kernel has no matrices");
        Ok([
            get_param(params, matrices.rows)?,
            get_param(params, matrices.cols)?,
        ])
    }

    /// Return true if the kernel uses the content of an input.
    pub(crate) fn is_loaded(&self, index: usize) -> bool {
        self.values.iter().any(|value| value.op == Op::Load(index))
    }

    /// Run the kernel on the CPU, using tiles with a given number of lanes.
    pub fn run(
        &self,
        params: &dyn Params,
        buffers: &mut Buffers,
        grid: LaunchGrid,
        lanes: usize,
    ) -> Result<(), String> {
        assert!((1..=MAX_LANES).contains(&lanes));
        let buffer_lens = (self.inputs.iter())
            .map(|input| buffers.input(input.name).map(|data| data.len()))
            .chain([Ok(buffers.output.1.len())])
            .collect::<Result<Vec<_>, _>>()?;
        self.check_launch(params, buffer_lens, grid)?;
        let n_rows = match grid {
            LaunchGrid::Rows(count) => count,
            LaunchGrid::Elements(_) => 1,
            LaunchGrid::Tiles([.., matrices]) => matrices,
        };
        for row in 0..n_rows {
            self.run_row(params, buffers, row as u32, lanes)?;
        }
        Ok(())
    }

    /// Compute one row or matrix, or the whole grid.
    fn run_row(
        &self,
        params: &dyn Params,
        buffers: &mut Buffers,
        row: u32,
        lanes: usize,
    ) -> Result<(), String> {
        let mut values: Values = vec![None; self.values.len()];
        for (id, value) in self.values.iter().enumerate() {
            if value.parent.is_some() {
                continue;
            }
            values[id] = Some(match value.op {
                Op::Row | Op::Matrix => Literal::U32(row),
                Op::Reduce(index) => self.run_loop(index, params, buffers, &values, lanes)?,
                _ => self.eval(id, params, buffers, &values, Position::default())?,
            });
        }
        // Reductions were computed above, so only loops which store tiles remain.
        for (index, info) in self.loops.iter().enumerate() {
            if let LoopBody::Store(_) = info.body {
                self.run_loop(index, params, buffers, &values, lanes)?;
            }
        }
        if let Some(id) = self.row_value {
            buffers.output.1[row as usize] = f32_value(&values, id);
        }
        Ok(())
    }

    /// Run a loop and return its result, which is not meaningful if it doesn't have one.
    fn run_loop(
        &self,
        index: usize,
        params: &dyn Params,
        buffers: &mut Buffers,
        outer_values: &Values,
        lanes: usize,
    ) -> Result<Literal, String> {
        let info = &self.loops[index];
        let len = match info.extent {
            Extent::Row(row_len) => get_param(params, row_len)?,
            Extent::Grid => {
                let shape = self.grid.iter().flatten();
                shape
                    .map(|size| get_param(params, *size))
                    .product::<Result<u32, String>>()?
            }
            Extent::MatrixTile => self.matrix_size(params)?.into_iter().product(),
            Extent::Operand(..) => unreachable!("operands are computed when they are used"),
        };
        let start = f32::MIN;
        let mut results = vec![
            match info.body {
                LoopBody::Reduce(ReduceOp::Max, _) => start,
                _ => 0.,
            };
            lanes
        ];
        for i in 0..len {
            let mut position = Position {
                index: i,
                ..Default::default()
            };
            if info.extent == Extent::MatrixTile {
                let [_, cols] = self.matrix_size(params)?;
                (position.row, position.col) = (i / cols, i % cols);
            }
            let values = self.eval_loop(index, params, buffers, outer_values, position)?;
            let result = &mut results[i as usize % lanes];
            match info.body {
                LoopBody::Reduce(ReduceOp::Sum, id) => *result += f32_value(&values, id),
                LoopBody::Reduce(ReduceOp::Max, id) => *result = result.max(f32_value(&values, id)),
                LoopBody::Store(id) => {
                    let position =
                        { self.element_index(&self.output.access, params, &values, position)? };
                    buffers.output.1[position] = f32_value(&values, id);
                }
                LoopBody::Operand(_) => unreachable!("operands are computed when they are used"),
            }
        }
        Ok(Literal::F32(match info.body {
            LoopBody::Reduce(ReduceOp::Max, _) => results.into_iter().fold(start, f32::max),
            _ => results.into_iter().sum(),
        }))
    }

    /// Compute the values of a loop for one element.
    fn eval_loop(
        &self,
        index: usize,
        params: &dyn Params,
        buffers: &Buffers,
        outer_values: &Values,
        position: Position,
    ) -> Result<Values, String> {
        let mut values = outer_values.clone();
        for (id, value) in self.values.iter().enumerate() {
            if value.parent == Some(index) {
                values[id] = Some(self.eval(id, params, buffers, &values, position)?);
            }
        }
        Ok(values)
    }

    /// Compute an element of the result of the matrix multiplication.
    fn eval_product(
        &self,
        params: &dyn Params,
        buffers: &Buffers,
        values: &Values,
        position: Position,
    ) -> Result<f32, String> {
        let matmul = self.matmul.as_ref().expect("kernel has no matmul");
        let mut sum = 0.;
        for k in 0..get_param(params, matmul.depth)? {
            let position = Position { k, ..position };
            let operand = |index: usize| {
                let values = self.eval_loop(index, params, buffers, values, position)?;
                match self.loops[index].body {
                    LoopBody::Operand(id) => Ok::<_, String>(f32_value(&values, id)),
                    _ => unreachable!("loop is not an operand"),
                }
            };
            sum += operand(matmul.left)? * operand(matmul.right)?;
        }
        Ok(sum)
    }

    /// Compute a value for one element of a row, grid or matrix.
    fn eval(
        &self,
        id: ValueId,
        params: &dyn Params,
        buffers: &Buffers,
        values: &Values,
        position: Position,
    ) -> Result<Literal, String> {
        Ok(match self.values[id].op {
            Op::Literal(literal) => literal,
            Op::Param(param) => Literal::U32(get_param(params, param)?),
            Op::FloatParam(param) => Literal::F32(f32::from_bits(get_param(params, param)?)),
            Op::Row | Op::Matrix => values[id].unwrap(),
            Op::Product => Literal::F32(self.eval_product(params, buffers, values, position)?),
            Op::Reduce(_) => unreachable!("reductions are not used inside loops"),
            Op::Unary(UnaryOp::ToFloat, x) => Literal::F32(u32_value(values, x) as f32),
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
                    UnaryOp::ToFloat => unreachable!(),
                })
            }
            Op::Binary(op, x, y) => match (values[x].unwrap(), values[y].unwrap()) {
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
            } => match values[condition].unwrap() {
                Literal::Bool(true) => values[if_true].unwrap(),
                _ => values[if_false].unwrap(),
            },
            Op::Load(index) => {
                let input = &self.inputs[index];
                let position = self.element_index(&input.access, params, values, position)?;
                Literal::F32(buffers.input(input.name)?[position])
            }
        })
    }

    /// Return the index in a buffer of an element of a row, grid or matrix.
    fn element_index(
        &self,
        access: &Access,
        params: &dyn Params,
        values: &Values,
        position: Position,
    ) -> Result<usize, String> {
        let Position {
            index: element,
            row,
            col,
            k,
        } = position;
        let index = match access {
            Access::Rows { start, .. } => u32_value(values, *start) + element,
            Access::StridedRows { start, stride, .. } => {
                u32_value(values, *start) + element * get_param(params, *stride)?
            }
            Access::Grid { strides } => {
                let (mut index, mut rest) = (0, element);
                for (size, stride) in self.grid.iter().flatten().zip(strides) {
                    let size = get_param(params, *size)?;
                    index += rest % size * get_param(params, *stride)?;
                    rest /= size;
                }
                index
            }
            Access::Operand {
                side,
                start,
                strides,
                ..
            } => {
                let positions = match side {
                    Side::Left => [row, k],
                    Side::Right => [k, col],
                };
                let mut index = u32_value(values, *start);
                for (position, stride) in positions.into_iter().zip(strides) {
                    index += position * get_stride(params, *stride)?;
                }
                index
            }
            Access::Matrix { start } => u32_value(values, *start) + element,
            Access::Vector(Axis::Row) => row,
            Access::Vector(Axis::Column) => col,
            Access::SharedRow { .. } => element,
            Access::RepeatedValue { index, .. } => u32_value(values, *index),
            Access::RowValue => unreachable!("access is only used for outputs"),
        };
        Ok(index as usize)
    }
}

/// Check that elements with different positions have different indices.
fn check_no_overlap(params: &dyn Params, shape: &[Param], strides: &[Param]) -> Result<(), String> {
    let mut dims = Vec::with_capacity(shape.len());
    for (size, stride) in shape.iter().zip(strides) {
        let size = u64::from(get_param(params, *size)?);
        if size > 1 {
            dims.push((u64::from(get_param(params, *stride)?), size));
        }
    }
    dims.sort_unstable();
    // The largest index that can be reached using dimensions with smaller strides.
    let mut max_index = 0u64;
    for (stride, size) in dims {
        if stride <= max_index {
            return Err("elements of the output overlap".to_string());
        }
        max_index = max_index.saturating_add(stride.saturating_mul(size - 1));
    }
    Ok(())
}

fn f32_value(values: &Values, id: ValueId) -> f32 {
    match values[id] {
        Some(Literal::F32(value)) => value,
        value => unreachable!("expected a float, got {value:?}"),
    }
}

fn u32_value(values: &Values, id: ValueId) -> u32 {
    match values[id] {
        Some(Literal::U32(value)) => value,
        value => unreachable!("expected an integer, got {value:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::LaunchGrid;
    use crate::Kernel;

    #[test]
    fn test_check_grid_launch() {
        struct Case {
            shape: [u32; 4],
            a_strides: [u32; 4],
            out_strides: [u32; 4],
            grid: LaunchGrid,
            error: Option<&'static str>,
        }
        let valid = Case {
            shape: [3, 2, 1, 2],
            a_strides: [0, 1, 0, 2],
            out_strides: [1, 3, 0, 6],
            grid: LaunchGrid::Elements([3, 2, 2]),
            error: None,
        };
        let cases = [
            Case {
                grid: LaunchGrid::Elements([3, 2, 3]),
                error: Some("doesn't match shape"),
                ..valid
            },
            Case {
                grid: LaunchGrid::Rows(2),
                error: Some("different type of grid"),
                ..valid
            },
            Case {
                a_strides: [0, 1, 0, 3],
                error: Some("buffer a is too small"),
                ..valid
            },
            // The last index is `2^32 + 2`, which is 2 as a `u32`.
            Case {
                a_strides: [1, 1 << 31, 0, 1 << 31],
                error: Some("buffer a is too small"),
                ..valid
            },
            Case {
                out_strides: [1, 3, 0, 7],
                error: Some("buffer result is too small"),
                ..valid
            },
            Case {
                out_strides: [1, 2, 0, 6],
                error: Some("output overlap"),
                ..valid
            },
            Case {
                out_strides: [1, 3, 0, 0],
                error: Some("output overlap"),
                ..valid
            },
            // Dimensions of the output can be in any order.
            Case {
                out_strides: [4, 2, 0, 1],
                ..valid
            },
            Case {
                shape: [3, 0, 1, 2],
                grid: LaunchGrid::Elements([3, 0, 2]),
                ..valid
            },
            valid,
        ];
        let kernel = Kernel::record(|g| {
            let grid = g.grid(g.param_array::<4>("shape"));
            let a = grid.input("a", g.param_array("a_strides"));
            let out = grid.output("result", g.param_array("out_strides"));
            grid.for_each(|c| out.store(c, a.load(c)));
        });
        for case in cases {
            let params = [
                ("shape", &case.shape[..]),
                ("a_strides", &case.a_strides),
                ("out_strides", &case.out_strides),
            ];
            let err = kernel.check_launch(&params, [4, 12], case.grid).err();
            match (&err, case.error) {
                (Some(err), Some(expected)) => assert!(err.contains(expected), "{err}"),
                _ => assert_eq!(err.is_some(), case.error.is_some(), "{err:?}"),
            }
        }
    }
}
