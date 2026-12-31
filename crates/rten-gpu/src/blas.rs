//! Matrix multiplication using a BLAS library, which backends can support.

use crate::GpuError;

/// Describes how a matrix is stored, in the way that BLAS libraries use.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BlasLayout {
    /// If true, the elements of each column are contiguous. Otherwise those of each row are.
    pub transposed: bool,

    /// Offset between rows, or columns if `transposed` is true. This is at least the
    /// number of elements in each, and is not zero.
    pub leading_dim: usize,
}

/// Describes the location of an input of a [`BlasMatMul`] in its buffer. Offsets are in units of
/// elements.
#[derive(Copy, Clone, Debug)]
pub struct BlasMatrix {
    /// Offset of the first matrix.
    pub offset: usize,
    pub layout: BlasLayout,

    /// Offset between matrices in the batch.
    pub batch_stride: usize,
}

/// A batch of matrix multiplications which compute `out = a @ b * alpha`.
///
/// The output is written contiguously, and is filled with zeros if the depth is zero. Other
/// sizes are not zero.
#[derive(Copy, Clone, Debug)]
pub struct BlasMatMul {
    pub a: BlasMatrix,
    pub b: BlasMatrix,

    /// Offset of the first element of the output, in units of elements.
    pub out_offset: usize,
    pub alpha: f32,
    pub rows: usize,
    pub cols: usize,
    pub depth: usize,
    pub batch: usize,

    /// Allow inputs to be rounded to the TF32 format, if this is faster.
    pub tf32: bool,
}

impl BlasMatMul {
    /// Return the lengths that the buffers for `a`, `b` and the output must have, in elements.
    ///
    /// Fails if a size is zero, other than the depth, or a layout is invalid.
    pub(crate) fn min_lens(&self) -> Result<[usize; 3], GpuError> {
        const ERROR: GpuError = GpuError::InvalidArgument("invalid BLAS matmul");
        let &BlasMatMul {
            rows,
            cols,
            depth,
            batch,
            ..
        } = self;
        if [rows, cols, batch].contains(&0) {
            return Err(ERROR);
        }
        // Return the end of a range which starts at `offset`, and ends after the last of `count`
        // items with length `len`.
        let end = |offset: usize, count: usize, stride: usize, len: usize| {
            (count - 1)
                .checked_mul(stride)?
                .checked_add(len)?
                .checked_add(offset)
        };
        let input_len = |matrix: &BlasMatrix, rows: usize, cols: usize| {
            let BlasLayout {
                transposed,
                leading_dim,
            } = matrix.layout;
            let [major, minor] = if transposed {
                [cols, rows]
            } else {
                [rows, cols]
            };
            if leading_dim < minor.max(1) {
                return None;
            }
            if major == 0 || minor == 0 {
                return Some(0);
            }
            let matrix_len = end(0, major, leading_dim, minor)?;
            end(matrix.offset, batch, matrix.batch_stride, matrix_len)
        };
        let out_len = || {
            let matrix_len = rows.checked_mul(cols)?;
            end(self.out_offset, batch, matrix_len, matrix_len)
        };
        Ok([
            input_len(&self.a, rows, depth).ok_or(ERROR)?,
            input_len(&self.b, depth, cols).ok_or(ERROR)?,
            out_len().ok_or(ERROR)?,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::{BlasLayout, BlasMatMul, BlasMatrix};

    #[test]
    fn test_blas_matmul_min_lens() {
        let matrix = |offset, transposed, leading_dim, batch_stride| BlasMatrix {
            offset,
            layout: BlasLayout {
                transposed,
                leading_dim,
            },
            batch_stride,
        };
        let op = BlasMatMul {
            a: matrix(1, false, 6, 20),
            b: matrix(0, true, 5, 0),
            out_offset: 10,
            alpha: 1.,
            rows: 2,
            cols: 3,
            depth: 5,
            batch: 2,
            tf32: false,
        };
        // The last element of `a` is at 1 + 20 + 6 + 4.
        assert_eq!(op.min_lens(), Ok([32, 15, 22]));
        assert_eq!(BlasMatMul { depth: 0, ..op }.min_lens(), Ok([0, 0, 22]));

        let invalid = [
            BlasMatMul { rows: 0, ..op },
            // The leading dimension is less than the depth.
            BlasMatMul {
                a: matrix(0, false, 4, 0),
                ..op
            },
            BlasMatMul {
                a: matrix(0, false, 5, usize::MAX),
                ..op
            },
            BlasMatMul {
                a: matrix(usize::MAX, false, 5, 0),
                ..op
            },
        ];
        for op in invalid {
            assert!(op.min_lens().is_err());
        }
    }
}
