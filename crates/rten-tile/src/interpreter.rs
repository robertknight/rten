//! Checks the arguments of kernels, and runs them on the CPU for testing.

use crate::ir::{
    Access, Axis, BLOCK, BinaryOp, Coord, ElementType, Extent, Kernel, Kind, Literal, Loads,
    LoopBody, MAX_LANES, MatMul, Matrices, MatrixLayout, Op, ReduceOp, Split, StoreValue, Stride,
    UnaryOp, ValueId,
};
use crate::params::Param;
use crate::size::{Factor, Size};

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

impl LaunchGrid {
    fn is_empty(self) -> bool {
        match self {
            LaunchGrid::Rows(count) => count == 0,
            LaunchGrid::Elements(size) | LaunchGrid::Tiles(size) => size.contains(&0),
        }
    }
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

/// Parameters of a kernel, and the size of the grid it is launched with.
struct LaunchParams<'a> {
    kernel: &'a Kernel,

    /// The bytes of the parameters.
    params: &'a [u8],

    /// Size of each dimension which can be [`Size::LAUNCH`].
    sizes: Vec<(usize, u32)>,
}

fn get_stride(params: &LaunchParams, stride: Stride) -> Result<u32, String> {
    match stride {
        Stride::Contiguous(param) => match get_param(params, param)? {
            1 => Ok(1),
            value => {
                let name = &params.kernel.param_names[param.index()];
                Err(format!("stride {name} should be one, but is {value}"))
            }
        },
        Stride::Param(param) => get_param(params, param),
    }
}

/// Return the bits of a parameter.
fn get_param<T>(params: &LaunchParams, param: Param<T>) -> Result<u32, String> {
    let (values, _) = params.params.as_chunks();
    let bytes = values.get(param.index()).ok_or("missing parameters")?;
    Ok(u32::from_ne_bytes(*bytes))
}

fn get_size(params: &LaunchParams, size: Size) -> Result<u32, String> {
    size.eval(|factor| match factor {
        Factor::Param(param) => get_param(params, param),
        Factor::Launch(dim) => (params.sizes.iter())
            .find(|(launch_dim, _)| Some(*launch_dim) == dim)
            .map(|(_, size)| *size)
            .ok_or_else(|| "size of the launch is unknown".to_string()),
    })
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
    inputs: Vec<(&'a str, InputData<'a>)>,
    output: (&'a str, OutputData<'a>),
}

impl<'a> Buffers<'a> {
    pub fn new(
        inputs: impl IntoIterator<Item = (&'a str, &'a [f32])>,
        output: (&'a str, &'a mut [f32]),
    ) -> Buffers<'a> {
        let inputs = inputs.into_iter();
        Buffers::with_types(
            inputs.map(|(name, data)| (name, InputData::F32(data))),
            (output.0, OutputData::F32(output.1)),
        )
    }

    /// Create buffers which can have different types.
    pub fn with_types(
        inputs: impl IntoIterator<Item = (&'a str, InputData<'a>)>,
        output: (&'a str, OutputData<'a>),
    ) -> Buffers<'a> {
        Buffers {
            inputs: inputs.into_iter().collect(),
            output,
        }
    }

    /// Add an input which contains integers.
    pub fn with_ints(mut self, name: &'a str, data: &'a [i32]) -> Buffers<'a> {
        self.inputs.push((name, InputData::I32(data)));
        self
    }

    fn input(&self, name: &str) -> Result<InputData<'a>, String> {
        self.inputs
            .iter()
            .find(|(input_name, _)| *input_name == name)
            .map(|(_, data)| *data)
            .ok_or_else(|| format!("missing input {name}"))
    }
}

/// Values of a kernel. Entries are `None` if they have not been computed.
type Values = Vec<Option<Literal>>;

impl Kernel {
    /// Check that accesses to buffers are in bounds if the kernel is launched with these
    /// arguments, and that elements of the output are only written once.
    ///
    /// `params` contains the bytes of the kernel's parameters. `buffer_lens` contains the number of
    /// elements in each input, in the order they were declared, and the output.
    pub fn check_launch(
        &self,
        params: &[u8],
        buffer_lens: impl IntoIterator<Item = usize>,
        grid: LaunchGrid,
    ) -> Result<(), String> {
        if grid.is_empty() {
            return Ok(());
        }
        let params = &self.launch_params(params, grid)?;
        let n_rows = self.check_grid(params, grid)?;

        match &self.kind {
            Kind::Rows => {}
            Kind::Grid { splits, .. } => {
                for split in splits {
                    // Adding the first position must not overflow.
                    self.split_end(params, split)?;
                }
            }
            Kind::Matrices(matrices) => self.check_matrices(params, matrices)?,
        }
        for info in &self.loops {
            // Adding the number of lanes to an index must not overflow.
            if let Extent::Row(row_len) = info.extent
                && get_param(params, row_len)? > u32::MAX - MAX_LANES as u32
            {
                return Err("rows are too long".to_string());
            }
        }

        for size in &self.divisors {
            if get_size(params, *size)? == 0 {
                return Err("size used as a divisor is zero".to_string());
            }
        }

        if let Access::Grid { .. } | Access::Block { .. } = &self.output.access {
            check_no_overlap(self.strided_dims(params, &self.output.access)?)?;
        }
        let mut buffer_lens = buffer_lens.into_iter();
        for (index, buffer) in self.inputs.iter().chain([&self.output]).enumerate() {
            let name = buffer.name;
            let available = buffer_lens
                .next()
                .ok_or_else(|| format!("missing buffer {name}"))?;
            if index < self.inputs.len() && buffer.loads == Loads::None {
                continue;
            }
            // Kernels can use empty inputs if they check positions, but don't load anything.
            if (index == self.inputs.len() || buffer.loads == Loads::Checked)
                && let Access::Indexed { .. } | Access::Block { .. } = &buffer.access
                && (self.strided_dims(params, &buffer.access)?.iter()).any(|(size, _)| *size == 0)
            {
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

    /// Check that the sizes of matrices are supported.
    fn check_matrices(&self, params: &LaunchParams, matrices: &Matrices) -> Result<(), String> {
        let matmuls = matrices.matmul.iter().chain(&matrices.scores);
        let depth = matmuls.map(|matmul| matmul.depth);
        for size in [matrices.rows, matrices.cols].into_iter().chain(depth) {
            // Adding the size of a tile to an index must not overflow.
            if get_param(params, size)? > u32::MAX - MAX_LANES as u32 {
                return Err("matrix is too large".to_string());
            }
        }
        if let MatrixLayout::Blocks { whole: true, .. } = matrices.layout {
            self.check_whole_blocks(params, matrices)?;
        }
        Ok(())
    }

    /// Check that matrices can be divided into whole blocks.
    fn check_whole_blocks(&self, params: &LaunchParams, matrices: &Matrices) -> Result<(), String> {
        let size = self.matrix_size(params)?;
        let mut is_whole =
            (size.iter().zip(matrices.layout.tile())).all(|(size, tile)| *size as usize >= tile);
        for matmul in matrices.matmul.iter().chain(&matrices.scores) {
            let depth = get_param(params, matmul.depth)? as usize;
            // The last step of a softmax can overlap the previous one.
            is_whole &= match self.loops[matmul.left].body {
                LoopBody::Softmax { .. } => depth >= matmul.depth_step,
                _ => depth.is_multiple_of(BLOCK),
            };
        }
        if is_whole {
            Ok(())
        } else {
            Err("matrix can't be divided into whole blocks".to_string())
        }
    }

    /// Return parameters which include the size of the launch.
    fn launch_params<'a>(
        &'a self,
        params: &'a [u8],
        grid: LaunchGrid,
    ) -> Result<LaunchParams<'a>, String> {
        let mut params = LaunchParams {
            kernel: self,
            params,
            sizes: Vec::new(),
        };
        if let (Kind::Grid { shape, .. }, LaunchGrid::Elements(size)) = (&self.kind, grid) {
            let to_u32 = |size: usize| u32::try_from(size).map_err(|_| "grid is too large");
            let [width, height, depth] = size;
            // Divide the depth by the size of the other dimensions that it contains.
            let last = shape.len() - 1;
            let mut other_size = 1usize;
            for size in &shape[2..last] {
                other_size = other_size.saturating_mul(get_size(&params, *size)? as usize);
            }
            let last_size = depth.checked_div(other_size).unwrap_or(0);
            params.sizes = vec![
                (0, to_u32(width)?),
                (1, to_u32(height)?),
                (last, to_u32(last_size)?),
            ];
        }
        Ok(params)
    }

    /// Return the end of the range of positions that a grid dimension contains.
    fn split_end(&self, params: &LaunchParams, split: &Split) -> Result<u32, String> {
        let len = get_size(params, self.grid_shape()[split.dim])?;
        get_param(params, split.first)?
            .checked_add(len)
            .ok_or_else(|| "position in grid is too large".to_string())
    }

    /// Return the number of values that a coordinate can have.
    fn coord_len(&self, params: &LaunchParams, coord: Coord) -> Result<u64, String> {
        match coord {
            Coord::Grid(dim) => get_size(params, self.grid_shape()[dim]).map(u64::from),
            Coord::Part { split, part } => {
                let Kind::Grid { splits, .. } = &self.kind else {
                    unreachable!("kernel doesn't compute a grid");
                };
                let split = &splits[split];
                if let Some(size) = split.shape.get(part) {
                    return get_param(params, *size).map(u64::from);
                }
                let mut len = u64::from(self.split_end(params, split)?);
                for size in &split.shape {
                    let size = u64::from(get_param(params, *size)?);
                    // The caller has checked that divisors are not zero.
                    len = len.div_ceil(size);
                }
                Ok(len)
            }
        }
    }

    /// Return the size and stride of each dimension of a buffer which is used by a grid kernel.
    ///
    /// Fails if the threads don't store every element of a block output.
    fn strided_dims(
        &self,
        params: &LaunchParams,
        access: &Access,
    ) -> Result<Vec<(u64, u64)>, String> {
        let outer_dims = |outer: &[(Coord, Size)]| {
            (outer.iter())
                .map(|(coord, stride)| {
                    let stride = u64::from(get_size(params, *stride)?);
                    Ok((self.coord_len(params, *coord)?, stride))
                })
                .collect::<Result<Vec<_>, String>>()
        };
        match access {
            Access::Grid { strides } => std::iter::zip(self.grid_shape(), strides)
                .map(|(size, stride)| {
                    let [size, stride] = [size, stride].map(|x| get_size(params, *x));
                    Ok((u64::from(size?), u64::from(stride?)))
                })
                .collect(),
            Access::Indexed { outer, batch, dims } => {
                let mut result = outer_dims(outer)?;
                for dim in batch {
                    let [size, stride] = dim.map(|x| get_param(params, x));
                    result.push((u64::from(size?), u64::from(stride?)));
                }
                for dim in dims {
                    let [size, stride] = dim.map(|x| get_size(params, x));
                    result.push((u64::from(size?), u64::from(stride?)));
                }
                Ok(result)
            }
            Access::Block { outer, block } => {
                let mut result = outer_dims(outer)?;
                for dim in block {
                    let size = u64::from(get_size(params, dim.size)?);
                    if let Some(coord) = dim.coord {
                        let n_tiles = self.coord_len(params, coord)?;
                        if n_tiles * u64::from(dim.len) < size {
                            return Err("grid doesn't cover the output".to_string());
                        }
                    }
                    result.push((size, u64::from(get_size(params, dim.stride)?)));
                }
                Ok(result)
            }
            _ => unreachable!("buffer is not used by a grid kernel"),
        }
    }

    /// Check that a grid matches the parameters, and return the number of rows or matrices.
    fn check_grid(&self, params: &LaunchParams, grid: LaunchGrid) -> Result<u32, String> {
        match (&self.kind, grid) {
            (Kind::Rows, LaunchGrid::Rows(count)) => {
                u32::try_from(count).map_err(|_| "too many rows".to_string())
            }
            (Kind::Grid { shape, .. }, LaunchGrid::Elements(size)) => {
                let mut expected = [1u64; 3];
                for (dim, param) in shape.iter().enumerate() {
                    let expected = &mut expected[dim.min(2)];
                    *expected = expected
                        .checked_mul(u64::from(get_size(params, *param)?))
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
            (Kind::Matrices(matrices), LaunchGrid::Tiles(size)) => {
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
        params: &LaunchParams,
        access: &Access,
        n_rows: u32,
    ) -> Result<Option<u64>, String> {
        let to_dims = |dims: &mut dyn Iterator<Item = (Param<u32>, Param<u32>)>| {
            dims.map(|(size, stride)| {
                let [size, stride] = [size, stride].map(|x| get_param(params, x));
                Ok((u64::from(size?), u64::from(stride?)))
            })
            .collect::<Result<Vec<_>, String>>()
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
            Access::Vector(axis) => Ok(Some(u64::from(get_param(params, self.axis_size(*axis))?))),
            Access::Operand {
                axes,
                strides,
                batch,
                ..
            } => {
                let sizes = axes.map(|axis| self.axis_size(axis));
                for size in sizes {
                    // Nothing is loaded if the depth is zero.
                    if get_param(params, size)? == 0 {
                        return Ok(Some(0));
                    }
                }
                let mut dims = to_dims(&mut batch.iter().map(|[size, stride]| (*size, *stride)))?;
                for (size, stride) in sizes.into_iter().zip(strides) {
                    let size = get_param(params, size)?;
                    dims.push((u64::from(size), u64::from(get_stride(params, *stride)?)));
                }
                strided_len(&dims)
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
                strided_len(&to_dims(&mut outer.chain([(*row_len, *stride)]))?)
            }
            Access::Grid { .. } | Access::Indexed { .. } | Access::Block { .. } => {
                strided_len(&self.strided_dims(params, access)?)
            }
        }
    }

    /// Return the size of a dimension of a matrix.
    pub(crate) fn axis_size(&self, axis: Axis) -> Param<u32> {
        let matrices = self.matrices();
        match axis {
            Axis::Row => matrices.rows,
            Axis::Column => matrices.cols,
            Axis::Depth(size) | Axis::ScoreDepth(size) => size,
        }
    }

    /// Return the number of rows and columns in each output matrix.
    fn matrix_size(&self, params: &LaunchParams) -> Result<[u32; 2], String> {
        let matrices = self.matrices();
        Ok([
            get_param(params, matrices.rows)?,
            get_param(params, matrices.cols)?,
        ])
    }

    /// Run the kernel on the CPU, using tiles with a given number of lanes. This does nothing if
    /// the grid is empty.
    ///
    /// `params` contains the bytes of the kernel's parameters.
    pub fn run(
        &self,
        params: &[u8],
        buffers: &mut Buffers,
        grid: LaunchGrid,
        lanes: usize,
    ) -> Result<(), String> {
        assert!((1..=MAX_LANES).contains(&lanes));
        let inputs = (self.inputs.iter())
            .map(|input| {
                let data = buffers.input(input.name)?;
                match (data, input.element) {
                    (InputData::F32(_), ElementType::F32)
                    | (InputData::I32(_), ElementType::I32) => Ok(data),
                    _ => Err(format!("input {} has wrong type", input.name)),
                }
            })
            .collect::<Result<Vec<_>, String>>()?;
        let output = &mut buffers.output.1;
        match (&output, self.output.element) {
            (OutputData::F32(_), ElementType::F32) | (OutputData::I32(_), ElementType::I32) => {}
            _ => return Err(format!("output {} has wrong type", self.output.name)),
        }
        let buffer_lens = inputs.iter().map(|data| data.len()).chain([output.len()]);
        self.check_launch(params, buffer_lens, grid)?;
        if grid.is_empty() {
            return Ok(());
        }
        let params = &self.launch_params(params, grid)?;
        let n_rows = match grid {
            LaunchGrid::Rows(count) => count,
            LaunchGrid::Elements(_) => 1,
            LaunchGrid::Tiles([.., matrices]) => matrices,
        };
        let mut interpreter = Interpreter::new(self, params, inputs, lanes)?;
        for row in 0..n_rows {
            interpreter.run_row(output, row as u32);
        }
        Ok(())
    }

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

/// Runs a kernel with specific arguments.
///
/// Everything that depends on parameters is evaluated when this is created, so that running the
/// kernel can't fail.
struct Interpreter<'a> {
    kernel: &'a Kernel,
    inputs: Vec<InputData<'a>>,
    lanes: usize,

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
        lanes: usize,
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
                Extent::Grid => Ok(grid.iter().product()),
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
        for (id, value) in kernel.values.iter().enumerate() {
            match value.op {
                Op::Literal(literal) => values[id] = Some(literal),
                Op::Size(ref size) => values[id] = Some(Literal::U32(get_size(params, **size)?)),
                Op::FloatParam(param) => {
                    let bits = get_param(params, param)?;
                    values[id] = Some(Literal::F32(f32::from_bits(bits)));
                }
                _ => match value.parent {
                    Some(parent) => loop_values[parent].push(id),
                    None => row_values.push(id),
                },
            }
        }
        Ok(Interpreter {
            kernel,
            inputs,
            lanes,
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
            self.values[id] = Some(match self.kernel.values[id].op {
                Op::Row | Op::Matrix => Literal::U32(row),
                Op::Reduce(index) => self.run_loop(index, output),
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
        // Reductions were computed above, so only loops which store tiles remain.
        for (index, info) in self.kernel.loops.iter().enumerate() {
            if let LoopBody::Store(_) = info.body {
                self.run_loop(index, output);
            }
        }
        if let Some(id) = self.kernel.row_value {
            output.store(row as usize, self.values[id].unwrap());
        }
    }

    /// Run a loop and return its result, which is not meaningful if it doesn't have one.
    fn run_loop(&mut self, index: usize, output: &mut OutputData) -> Literal {
        let kernel = self.kernel;
        let info = &kernel.loops[index];
        // The result of loops which aren't reductions is not used.
        let op = match info.body {
            LoopBody::Reduce(op, _) => op,
            _ => ReduceOp::Sum,
        };
        let mut results = vec![op.identity(); self.lanes];
        for i in 0..self.loop_lens[index] {
            let mut position = Position {
                index: i,
                ..Default::default()
            };
            if info.extent == Extent::MatrixTile {
                let [_, cols] = self.matrix_size;
                (position.row, position.col) = (i / cols, i % cols);
            }
            self.eval_loop(index, position);
            let values = &self.values;
            let result = &mut results[i as usize % self.lanes];
            match &info.body {
                LoopBody::Reduce(op, id) => *result = op.combine(*result, values[*id].unwrap()),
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
                        output.store(index, values[*value].unwrap());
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
    fn eval_loop(&mut self, index: usize, position: Position) {
        for i in 0..self.loop_values[index].len() {
            let id = self.loop_values[index][i];
            self.values[id] = Some(self.eval(id, position));
        }
    }

    /// Return the result of a loop over a range.
    fn eval_range(&mut self, index: usize, position: Position) -> Literal {
        let info = &self.kernel.loops[index];
        let (Extent::Range(count), &LoopBody::Reduce(op, id)) = (info.extent, &info.body) else {
            unreachable!("loop is not a reduction over a range");
        };
        let mut result = op.identity();
        for range in 0..u32_value(&self.values, count) {
            self.eval_loop(index, Position { range, ..position });
            result = op.combine(result, self.values[id].unwrap());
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
        if let LoopBody::Softmax { flush_nans, .. } = self.kernel.loops[matmul.left].body {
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
    fn eval_operand(&mut self, index: usize, [rows, cols]: [u32; 2]) -> Vec<f32> {
        let info = &self.kernel.loops[index];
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
                self.eval_loop(index, position);
                elements.push(f32_value(&self.values, value));
            }
        }
        elements
    }

    /// Compute a value for one element of a row, grid or matrix.
    fn eval(&mut self, id: ValueId, position: Position) -> Literal {
        let kernel = self.kernel;
        let op = &kernel.values[id].op;
        match *op {
            Op::Position(dim) => return Literal::U32(self.grid_position(dim, position.index)),
            Op::ReduceRange(index) => return self.eval_range(index, position),
            Op::AxisPosition(axis) => return Literal::U32(position.axis(axis)),
            Op::Product => return Literal::F32(self.product[position.index as usize]),
            Op::Scores => {
                let index = position.row * self.depth + position.k;
                return Literal::F32(self.scores[index as usize]);
            }
            _ => {}
        }
        let values = &self.values;
        match *op {
            Op::Literal(_) | Op::Size(_) | Op::FloatParam(_) => {
                unreachable!("constants are evaluated in advance")
            }
            Op::Position(_)
            | Op::AxisPosition(_)
            | Op::ReduceRange(_)
            | Op::Product
            | Op::Scores => unreachable!("handled above"),
            Op::RangeIndex(_) => Literal::U32(position.range),
            Op::RowPosition => Literal::U32(position.index),
            Op::LoadAt {
                otherwise: Some((condition, value)),
                ..
            } if !bool_value(values, condition) => values[value].unwrap(),
            Op::LoadAt { input, index, .. } => self.load(input, u32_value(values, index) as usize),
            Op::Row | Op::Matrix | Op::Reduce(_) => {
                unreachable!("these are computed for each row, not inside loops")
            }
            Op::Unary(UnaryOp::ToFloat, x) => Literal::F32(match values[x] {
                Some(Literal::I32(x)) => x as f32,
                _ => u32_value(values, x) as f32,
            }),
            Op::Unary(UnaryOp::ToUint, x) => Literal::U32(match values[x] {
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
            } => match values[condition].unwrap() {
                Literal::Bool(true) => values[if_true].unwrap(),
                _ => values[if_false].unwrap(),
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

/// Return the minimum length of a buffer with dimensions that have these sizes and strides, or
/// `None` if it is too large to represent.
fn strided_len(dims: &[(u64, u64)]) -> Result<Option<u64>, String> {
    let mut len = Some(1u64);
    for (size, stride) in dims {
        let max_index = size.checked_sub(1).ok_or("has a size of zero")?;
        let offset = max_index.checked_mul(*stride);
        len = len.and_then(|len| len.checked_add(offset?));
    }
    Ok(len)
}

/// Check that elements with different positions have different indices, given the size and stride
/// of each dimension.
fn check_no_overlap(dims: Vec<(u64, u64)>) -> Result<(), String> {
    let mut dims: Vec<_> = (dims.into_iter())
        .filter(|(size, _)| *size > 1)
        .map(|(size, stride)| (stride, size))
        .collect();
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

fn bool_value(values: &Values, id: ValueId) -> bool {
    match values[id] {
        Some(Literal::Bool(value)) => value,
        value => unreachable!("expected a bool, got {value:?}"),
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
    use super::{Buffers, InputData, LaunchGrid, OutputData};
    use crate::{Kernel, Params, Size, params};

    #[test]
    fn test_int_output() {
        let kernel = Kernel::record::<[u32; 0]>(|k, _| {
            let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
            let a = grid.input("a", [1, 0, 0]);
            let out = grid.output("result", [1, 0, 0]);
            out.store(|c| a.load(c).gt(0.0).select(1, -1))
        });
        let run = |output: OutputData| {
            let inputs = [("a", InputData::F32(&[1., -2., 3.]))];
            let mut buffers = Buffers::with_types(inputs, ("result", output));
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
    fn test_check_grid_launch() {
        params! {
            struct GridParams {
                shape: [u32; 4],
                a_strides: [u32; 4],
                out_strides: [u32; 4],
            }
        }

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
        let kernel = Kernel::record::<GridParams>(|k, p| {
            let grid = k.grid(p.shape);
            let a = grid.input::<f32>("a", p.a_strides);
            let out = grid.output("result", p.out_strides);
            out.store(|c| a.load(c))
        });
        for case in cases {
            let params = GridParams {
                shape: case.shape,
                a_strides: case.a_strides,
                out_strides: case.out_strides,
            };
            let result = kernel.check_launch(params.as_bytes(), [4, 12], case.grid);
            let err = result.err();
            match (&err, case.error) {
                (Some(err), Some(expected)) => assert!(err.contains(expected), "{err}"),
                _ => assert_eq!(err.is_some(), case.error.is_some(), "{err:?}"),
            }
        }
    }
}
