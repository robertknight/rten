//! Checks the arguments of kernels when they are launched.

use crate::ir::{
    Access, Axis, BLOCK, Coord, Extent, Kernel, Kind, Loads, LoopBody, MAX_LANES, Matrices,
    MatrixLayout, Split, Stride,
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
    pub(crate) fn is_empty(self) -> bool {
        match self {
            LaunchGrid::Rows(count) => count == 0,
            LaunchGrid::Elements(size) | LaunchGrid::Tiles(size) => size.contains(&0),
        }
    }
}

/// Parameters of a kernel, and the size of the grid it is launched with.
pub(crate) struct LaunchParams<'a> {
    kernel: &'a Kernel,

    /// The bytes of the parameters.
    params: &'a [u8],

    /// Size of each dimension which can be [`Size::LAUNCH`].
    sizes: Vec<(usize, u32)>,
}

pub(crate) fn get_stride(params: &LaunchParams, stride: Stride) -> Result<u32, String> {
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
pub(crate) fn get_param<T>(params: &LaunchParams, param: Param<T>) -> Result<u32, String> {
    let (values, _) = params.params.as_chunks();
    let bytes = values.get(param.index()).ok_or("missing parameters")?;
    Ok(u32::from_ne_bytes(*bytes))
}

pub(crate) fn get_size(params: &LaunchParams, size: Size) -> Result<u32, String> {
    size.eval(|factor| match factor {
        Factor::Param(param) => get_param(params, param),
        Factor::Launch(dim) => (params.sizes.iter())
            .find(|(launch_dim, _)| Some(*launch_dim) == dim)
            .map(|(_, size)| *size)
            .ok_or_else(|| "size of the launch is unknown".to_string()),
    })
}

impl Kernel {
    /// Check that accesses to buffers are in bounds if the kernel is launched with these
    /// arguments, and that elements of the output are only written once.
    ///
    /// Elements of an [`IndexedOutput`](crate::IndexedOutput) can be written several times. Each
    /// store checks that its position is in bounds.
    ///
    /// `params` contains the bytes of the kernel's parameters. `buffer_lens` contains the number of
    /// elements in each input, in the order that the kernel's arguments have, and the output.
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
        for buffer in self.inputs.iter().chain([&self.output]) {
            let name = buffer.name;
            let available = buffer_lens
                .next()
                .ok_or_else(|| format!("missing buffer {name}"))?;
            // Kernels can use empty inputs if they check positions, but don't load anything.
            if buffer.loads != Some(Loads::Always)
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
    pub(crate) fn launch_params<'a>(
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
    pub(crate) fn matrix_size(&self, params: &LaunchParams) -> Result<[u32; 2], String> {
        let matrices = self.matrices();
        Ok([
            get_param(params, matrices.rows)?,
            get_param(params, matrices.cols)?,
        ])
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

#[cfg(test)]
mod tests {
    use super::LaunchGrid;
    use crate::{Kernel, Params, inputs, params};

    inputs! {
        struct TestInputs<T> {
            a: T,
        }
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
        let kernel = Kernel::record::<TestInputs, GridParams>(|k, inputs, p| {
            let grid = k.grid(p.shape);
            let a = grid.input::<f32>(inputs.a, p.a_strides);
            let out = grid.output(p.out_strides);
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
