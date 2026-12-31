//! Operations which generate tensors from their arguments, and [`triangle`](OpEncoder::triangle),
//! which uses diagonals in the same way.

use rten_gpu::{GpuError, Grid, Tensor};
use rten_gpu_kernel::NoInputs;

use crate::kernels::elementwise::{Fill, FillParams, UnaryInputs};
use crate::kernels::positions::{
    DiagonalParams, DiagonalPart, FillDiagonal, OneHot, OneHotInputs, OneHotParams, Range,
    RangeParams, Triangle,
};
use crate::op_encoder::OpEncoder;
use crate::shape::{split_last_dims, to_u32};

impl DiagonalParams {
    /// Return parameters for the diagonal which starts at column `k` of the first row, or at row
    /// `-k` of the first column.
    fn new([rows, cols]: [usize; 2], k: i32, value: f32) -> Result<DiagonalParams, GpuError> {
        let [rows, cols] = [to_u32(rows)?, to_u32(cols)?];
        let end = rows
            .checked_add(cols)
            .ok_or(GpuError::Unsupported("tensor is too large"))?;
        // All diagonals outside of the matrix are equivalent.
        let offset = (i64::from(rows) + i64::from(k)).clamp(0, i64::from(end));
        Ok(DiagonalParams {
            rows,
            cols,
            offset: offset as u32,
            value,
        })
    }
}

impl OpEncoder<'_> {
    /// Create a tensor where every element is `value`.
    pub(crate) fn fill(&mut self, shape: &[usize], value: f32) -> Result<Tensor, GpuError> {
        let out = self.alloc(shape)?;
        self.dispatch(
            &Fill,
            NoInputs,
            &out,
            &FillParams { value },
            Grid::Elements([out.len(), 1, 1]),
        )?;
        Ok(out)
    }

    /// Create a vector whose elements are `start + i * step`.
    pub fn range(&mut self, start: f32, step: f32, len: usize) -> Result<Tensor, GpuError> {
        let out = self.alloc(&[len])?;
        let params = RangeParams { start, step };
        self.dispatch(&Range, NoInputs, &out, &params, Grid::Elements([len, 1, 1]))?;
        Ok(out)
    }

    /// Create a vector of length `depth` for each index, which contains `on_value` at that
    /// position and `off_value` elsewhere.
    ///
    /// The vectors are the last dimension of the output. Negative indices are relative to the end.
    /// Vectors for indices which are out of range only contain `off_value`.
    pub fn one_hot(
        &mut self,
        indices: &Tensor,
        depth: usize,
        on_value: f32,
        off_value: f32,
    ) -> Result<Tensor, GpuError> {
        let indices = self.contiguous(indices)?;
        let out = self.alloc(&[indices.shape(), &[depth]].concat())?;
        let params = OneHotParams {
            depth: to_u32(depth)?,
            on_value,
            off_value,
        };
        let grid = Grid::Elements([depth, indices.len(), 1]);
        self.dispatch(
            &OneHot,
            OneHotInputs { indices: &indices },
            &out,
            &params,
            grid,
        )?;
        Ok(out)
    }

    /// Create a matrix which is one on a diagonal and zero elsewhere.
    ///
    /// `k` is described by [`triangle`](Self::triangle).
    pub fn eye(&mut self, shape: [usize; 2], k: i32) -> Result<Tensor, GpuError> {
        self.fill_diagonal(DiagonalPart::On, shape, k, 1.)
    }

    /// Copy the elements of matrices in the last two dimensions that are on or below a diagonal,
    /// or on or above it if `upper` is true. Other elements are set to `fill`.
    ///
    /// `k` is the offset of the diagonal from the main one. Positive offsets are above it.
    pub fn triangle(
        &mut self,
        a: &Tensor,
        k: i32,
        upper: bool,
        fill: f32,
    ) -> Result<Tensor, GpuError> {
        let (outer_shape, matrix_shape) = split_last_dims(a.shape(), 2)?;
        let [rows, cols] = [matrix_shape[0], matrix_shape[1]];
        let params = DiagonalParams::new([rows, cols], k, fill)?;
        let grid = Grid::Elements([cols, rows, outer_shape.iter().product()]);
        let a = self.contiguous(a)?;
        let out = self.alloc(a.shape())?;
        self.dispatch(
            &Triangle { upper },
            UnaryInputs { a: &a },
            &out,
            &params,
            grid,
        )?;
        Ok(out)
    }

    /// Create a matrix which is `value` on or below a diagonal, or on or above it if `upper` is
    /// true, and zero elsewhere.
    ///
    /// `k` is described by [`triangle`](Self::triangle).
    pub fn fill_triangle(
        &mut self,
        shape: [usize; 2],
        k: i32,
        upper: bool,
        value: f32,
    ) -> Result<Tensor, GpuError> {
        let part = if upper {
            DiagonalPart::Above
        } else {
            DiagonalPart::Below
        };
        self.fill_diagonal(part, shape, k, value)
    }

    fn fill_diagonal(
        &mut self,
        part: DiagonalPart,
        shape: [usize; 2],
        k: i32,
        value: f32,
    ) -> Result<Tensor, GpuError> {
        let params = DiagonalParams::new(shape, k, value)?;
        let out = self.alloc(&shape)?;
        let [rows, cols] = shape;
        let grid = Grid::Elements([cols, rows, 1]);
        self.dispatch(&FillDiagonal { part }, NoInputs, &out, &params, grid)?;
        Ok(out)
    }
}
