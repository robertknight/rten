use std::mem::MaybeUninit;
use std::ops::Range;

use rten_base::byte_cast::{AsBytes, cast_uninit_mut_slice};
use rten_simd::ops::{BitOps, MaskOps, NumOps};
use rten_simd::{Isa, Mask, Simd};
use rten_tensor::storage::IntoStorage;
use rten_tensor::{Layout, NdTensorView, Storage};

use super::packing::int8::{PackedBMeta, shift_cast_i8_u8};
use crate::errors::GemmError;

/// Maps rows of an [`Im2Col`] matrix to locations in the source image.
///
/// For efficiency when packing the image, the locations are premultiplied by
/// the corresponding stride.
pub struct RowOffsets {
    /// Map of row index to `channel * channel_stride`.
    pub chan: Vec<i32>,

    /// Map of row index to `kernel_y * dilation_y * row_stride`.
    pub y: Vec<i32>,

    /// Map of row index to `kernel_x * dilation_x * col_stride`.
    pub x: Vec<i32>,
}

/// Maps columns of an [`Im2Col`] matrix to locations in the source image.
///
/// For efficiency when packing the image, the locations are premultiplied by
/// the corresponding stride.
pub struct ColOffsets {
    /// Map of column index to `row * row_stride` where `row` is the top Y
    /// coordinate of the patch in the source image.
    pub y: Vec<i32>,

    /// Map of column index to `col * col_stride` where `col` is the left X
    /// coordinate of the patch in the source image.
    pub x: Vec<i32>,
}

/// A matrix formed by unrolling patches of an image into columns.
///
/// Each column of the matrix corresponds to a different spatial patch of the
/// image, and each row is a different location within the patch. The matrix
/// can be used as the right-hand input of a matrix multiplication in order
/// to perform a convolution.
///
/// The input image has shape [C, H, W] and is transformed into a matrix with
/// shape [C * Kh * kW, Oh * Ow] where Kh/Kw are convolution kernel sizes and
/// Oh/Ow are the number of patches in the Y and X directions. Given a weight
/// matrix W of shape `[M, C * Kh * kW]` the matrix multiplication `W @
/// im2col(image)` produces an output of shape `[M, Oh * Ow]` which can be
/// reshaped into the convolution output `[M, Oh, Ow]`.
///
/// The matrix is _virtual_ as it is not materialized fully in memory. Instead
/// blocks of the matrix are materialized during computation.
///
/// An `Im2Col` combines an image with [`Im2ColOffsets`] that map rows and
/// columns of the matrix to elements of the image.
pub struct Im2Col<'a, T> {
    image: NdTensorView<'a, T, 3>,

    /// Offsets of matrix elements in `image`.
    ///
    /// In addition to the invariants of `Im2ColOffsets`, [`Im2Col::new`]
    /// ensures that for rows `< n_rows`, every non-padding offset is a valid
    /// offset into the image's storage. Packing relies on this to avoid
    /// out-of-bounds reads.
    offsets: &'a Im2ColOffsets,
}

impl<'a, T> Im2Col<'a, T> {
    /// Create an im2col matrix from an image and compatible offsets.
    ///
    /// Returns an error if the offsets are incompatible with the image.
    pub fn new(
        image: NdTensorView<'a, T, 3>,
        offsets: &'a Im2ColOffsets,
    ) -> Result<Self, GemmError> {
        if image.shape() != offsets.image_shape || image.strides() != offsets.image_strides {
            return Err(GemmError::InvalidIm2Col);
        }
        if offsets
            .max_offset
            .is_some_and(|max_offset| max_offset >= image.storage().len())
        {
            return Err(GemmError::InvalidIm2Col);
        }
        Ok(Im2Col { image, offsets })
    }

    /// Return the number of rows in the im2col matrix.
    pub fn rows(&self) -> usize {
        self.offsets.n_rows
    }

    /// Return the number of columns in the im2col matrix.
    pub fn cols(&self) -> usize {
        self.offsets.n_cols
    }
}

/// Offsets of elements in an image that form the rows and columns of an
/// [`Im2Col`] matrix.
///
/// The same offsets can be combined with any image that has the shape and
/// strides used to create them.
pub struct Im2ColOffsets {
    /// Shape of images these offsets can be used with.
    image_shape: [usize; 3],

    /// Strides of images these offsets can be used with.
    image_strides: [usize; 3],

    /// Map of im2col row index to position within image patch (channel,
    /// kernel_y, kernel_x) pre-multiplied by corresponding stride.
    ///
    /// The arrays may be padded to a multiple of a step size specified by the
    /// GEMM kernel. `n_rows` contains the actual number of rows in the virtual
    /// matrix. The arrays have at least `n_rows` entries.
    row_offsets: RowOffsets,

    /// Map of im2col column index to (y, x) coordinate of top-level corner of
    /// patch in image, pre-multiplied by corresponding stride.
    ///
    /// The arrays may be padded to a multiple of a step size specified by the
    /// GEMM kernel. `n_cols` contains the actual number of columns in the
    /// virtual matrix. The arrays have at least `n_cols` entries.
    col_offsets: ColOffsets,

    /// Number of columns in the im2col matrix.
    n_cols: usize,

    /// Number of rows in the im2col matrix.
    n_rows: usize,

    /// Maximum valid sum of `row_offsets.y + col_offsets.y`. Values above this
    /// correspond to the padding region.
    max_y_offset: i32,

    /// Maximum valid sum of `row_offsets.x + col_offsets.x`. Values above this
    /// correspond to the padding region.
    max_x_offset: i32,

    /// Maximum offset of an element loaded from the image, or `None` if
    /// every position is padding.
    ///
    /// For rows `< n_rows`, `chan + y + x` is in `[0, max_offset]`, where
    /// `chan` is the row's channel offset and `y` and `x` are in `[0,
    /// max_y_offset]` and `[0, max_x_offset]`. `max_offset` does not exceed
    /// `i32::MAX`.
    max_offset: Option<usize>,
}

impl Im2ColOffsets {
    /// Create im2col offsets with `n_rows` rows and `n_cols` columns, for
    /// images with a given shape and strides.
    ///
    /// The arrays in `row_offsets` and `col_offsets` must be padded to a
    /// multiple of
    /// [`im2col_row_count_step`](crate::GemmExecutor::im2col_row_count_step)
    /// and [`im2col_col_count_step`](crate::GemmExecutor::im2col_col_count_step)
    /// respectively for the GEMM executor that will use the matrix, otherwise
    /// the GEMM operation will panic.
    ///
    /// Positions where the sum of the row and column Y offsets is outside
    /// `[0, (height - 1) * row_stride]`, or the sum of X offsets is outside
    /// `[0, (width - 1) * col_stride]`, are treated as padding.
    ///
    /// Returns an error if the offsets are incompatible with the image or the
    /// image is too large.
    pub fn new(
        image_shape: [usize; 3],
        image_strides: [usize; 3],
        row_offsets: RowOffsets,
        col_offsets: ColOffsets,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<Self, GemmError> {
        let rows_ok = [&row_offsets.chan, &row_offsets.y, &row_offsets.x]
            .iter()
            .all(|offsets| offsets.len() >= n_rows);
        let cols_ok = [&col_offsets.y, &col_offsets.x]
            .iter()
            .all(|offsets| offsets.len() >= n_cols);
        if !rows_ok || !cols_ok {
            return Err(GemmError::InvalidIm2Col);
        }

        let [_chans, h, w] = image_shape;
        let max_offset = |size: usize, stride: usize| -> Result<i32, GemmError> {
            match size.checked_sub(1) {
                Some(max_index) => max_index
                    .checked_mul(stride)
                    .and_then(|offset| i32::try_from(offset).ok())
                    .ok_or(GemmError::InvalidIm2Col),
                // Treat every position along an empty axis as padding.
                None => Ok(-1),
            }
        };
        let max_y_offset = max_offset(h, image_strides[1])?;
        let max_x_offset = max_offset(w, image_strides[2])?;

        // `max_offset` is the largest offset of a non-padding element. This is
        // the sum of the largest channel offset in the first `n_rows` rows and
        // the max valid Y and X offsets. Packing computes offsets using `i32`
        // arithmetic, so this must fit in an `i32`.
        let mut max_offset = None;
        if max_y_offset >= 0 && max_x_offset >= 0 && n_rows > 0 {
            let (min_chan, max_chan) = row_offsets.chan[..n_rows]
                .iter()
                .fold((i32::MAX, i32::MIN), |(min, max), &chan| {
                    (min.min(chan), max.max(chan))
                });
            let max_sum = max_chan as i64 + max_y_offset as i64 + max_x_offset as i64;
            if min_chan < 0 || max_sum > i32::MAX as i64 {
                return Err(GemmError::InvalidIm2Col);
            }
            max_offset = Some(max_sum as usize);
        }

        Ok(Im2ColOffsets {
            image_shape,
            image_strides,
            row_offsets,
            col_offsets,
            n_cols,
            n_rows,
            max_y_offset,
            max_x_offset,
            max_offset,
        })
    }

    /// Create an im2col matrix by combining these offsets with an image.
    ///
    /// See [`Im2Col::new`].
    pub fn bind_to_image<'a, T>(
        &'a self,
        image: NdTensorView<'a, T, 3>,
    ) -> Result<Im2Col<'a, T>, GemmError> {
        Im2Col::new(image, self)
    }
}

impl<T: Copy + Default> Im2Col<'_, T> {
    /// Pack part of an image into a packing buffer.
    ///
    /// This method is for use by kernels using the "standard" packing buffer
    /// layout for the B / RHS input.
    ///
    /// `NR_REGS` specifies the width of each column panel as a multiple of
    /// `S::LEN` elements. In other words, `panel_width` must exactly equal
    /// `NR_REGS * S::LEN`.
    #[inline(always)]
    pub(super) fn pack_block<I: Isa, const NR_REGS: usize>(
        &self,
        isa: I,
        out: &mut [MaybeUninit<T>],
        panel_width: usize,
        rows: Range<usize>,
        cols: Range<usize>,
    ) {
        let ops = isa.i32();
        let mask_ops = isa.m32();

        assert_eq!(panel_width, ops.len() * NR_REGS);

        let col_range = cols.start..cols.end.next_multiple_of(panel_width);
        let used_size = rows.len() * col_range.len();
        assert_eq!(out.len(), used_size);

        let col_y_offsets = &self.offsets.col_offsets.y[col_range.clone()];
        let col_x_offsets = &self.offsets.col_offsets.x[col_range.clone()];
        let row_chan_offsets = &self.offsets.row_offsets.chan[rows.clone()];
        let row_y_offsets = &self.offsets.row_offsets.y[rows.clone()];
        let row_x_offsets = &self.offsets.row_offsets.x[rows.clone()];

        let empty_data = [T::default()];
        let img_data = if self.image.storage().len() > 0 {
            self.image.storage()
        } else {
            // If the storage is empty, substitute a single-element buffer.
            // The copying loop below avoids conditional loads by loading an
            // unused value from offset zero.
            empty_data.as_slice().into_storage()
        };

        // Compute max valid image buffer offset. Used to clamp generated offsets
        // as a form of bounds check.
        let max_img_offset = ops.splat((img_data.len() - 1).min(i32::MAX as usize) as i32);

        // Loop over column panels, then rows, then SIMD-wide column groups
        // within each panel.
        let mut out_offset = 0;

        for start_col in (0..col_y_offsets.len()).step_by(ops.len() * NR_REGS) {
            let col_y_offset: [I::I32; NR_REGS] =
                std::array::from_fn(|i| ops.load(&col_y_offsets[start_col + ops.len() * i..]));
            let col_x_offset: [I::I32; NR_REGS] =
                std::array::from_fn(|i| ops.load(&col_x_offsets[start_col + ops.len() * i..]));
            let max_x_offset = ops.splat(self.offsets.max_x_offset);
            let max_y_offset = ops.splat(self.offsets.max_y_offset);

            for ((&row_chan_offset, &row_y_offset), &row_x_offset) in row_chan_offsets
                .iter()
                .zip(row_y_offsets.iter())
                .zip(row_x_offsets.iter())
            {
                let row_chan_offset = ops.splat(row_chan_offset);
                let row_y_offset = ops.splat(row_y_offset);
                let row_x_offset = ops.splat(row_x_offset);

                for i in 0..NR_REGS {
                    let y_offset = ops.add(col_y_offset[i], row_y_offset);
                    let x_offset = ops.add(col_x_offset[i], row_x_offset);

                    let offsets = ops.add(ops.add(row_chan_offset, y_offset), x_offset);

                    // Ensure offsets cannot be out of bounds even if row /
                    // column offsets were calculated incorrectly.
                    let offsets = ops.min(ops.max(offsets, ops.zero()), max_img_offset);

                    // Create mask to specify offsets which are valid. Others
                    // correspond to the padding region.
                    let zero = ops.zero();

                    let y_valid =
                        mask_ops.and(ops.ge(y_offset, zero), ops.le(y_offset, max_y_offset));
                    let x_valid =
                        mask_ops.and(ops.ge(x_offset, zero), ops.le(x_offset, max_x_offset));
                    let pad_mask = mask_ops.and(y_valid, x_valid);

                    // Set offsets to zero for padding elements. We require
                    // this offset is always valid.
                    let offsets_array = ops.select(offsets, zero, pad_mask).to_array();
                    let pad_mask_array = pad_mask.to_array();

                    // Gather elements and store in packing buffer.
                    for idx in 0..ops.len() {
                        // Safety: Offsets are clamped to `[0, max_img_offset]`.
                        let src_elem =
                            unsafe { *img_data.get_unchecked(offsets_array[idx] as usize) };

                        // This should be compiled to a conditional move.
                        let elem = if pad_mask_array[idx] {
                            src_elem
                        } else {
                            T::default()
                        };

                        // Safety: `out_offset + i` is valid for `i < ops.len()`.
                        let out_el = unsafe { out.get_unchecked_mut(out_offset + idx) };
                        out_el.write(elem);
                    }

                    out_offset += ops.len();
                }
            }
        }

        // Check we initialized as many elements as used.
        assert_eq!(out_offset, used_size);
    }
}

impl Im2Col<'_, i8> {
    /// Pack part of an image into a packing buffer.
    ///
    /// The packing buffer contains panels of size `KC * NR`, where `NR` is
    /// `NR_REGS` times the i32 SIMD width.
    ///
    /// This method is for use by kernels using int8 dot product instructions
    /// to compute `S::LEN x i32` dot products from two input vectors each
    /// containing `S::LEN x 4 x i8` (or u8) inputs.
    #[inline(always)]
    #[allow(unused)] // Some architectures only
    pub(super) fn pack_block_i8_dot<
        I: Isa,
        const NR: usize,
        const NR_REGS: usize,
        const K_TILE: usize,
    >(
        &self,
        isa: I,
        out: &mut [MaybeUninit<i8>],
        rows: Range<usize>,
        cols: Range<usize>,
        zero_point: i8,
    ) {
        self.pack_block_int8::<_, NR, NR_REGS, K_TILE, false>(isa, out, rows, cols, zero_point);
    }

    /// Variant of [`pack_block_i8_dot`](Self::pack_block_i8_dot) which shifts
    /// i8 values to u8 by adding 128.
    #[inline(always)]
    #[allow(unused)] // Some architectures only
    pub(super) fn pack_block_i8_dot_cast_u8<
        I: Isa,
        const NR: usize,
        const NR_REGS: usize,
        const K_TILE: usize,
    >(
        &self,
        isa: I,
        out: &mut [MaybeUninit<u8>],
        rows: Range<usize>,
        cols: Range<usize>,
        zero_point: i8,
    ) {
        let out = cast_uninit_mut_slice(out).unwrap();
        self.pack_block_int8::<_, NR, NR_REGS, K_TILE, true>(isa, out, rows, cols, zero_point);
    }

    #[inline(always)]
    fn pack_block_int8<
        I: Isa,
        const NR: usize,
        const NR_REGS: usize,
        const K_TILE: usize,
        const CAST_B_U8: bool,
    >(
        &self,
        isa: I,
        out: &mut [MaybeUninit<i8>],
        rows: Range<usize>,
        cols: Range<usize>,
        zero_point: i8,
    ) {
        let ops = isa.i32();
        assert_eq!(ops.len() * NR_REGS, NR);

        let mask_ops = isa.m32();

        debug_assert!(rows.end <= self.rows());
        debug_assert!(cols.end <= self.cols());

        let max_x_offset = ops.splat(self.offsets.max_x_offset);
        let max_y_offset = ops.splat(self.offsets.max_y_offset);

        let col_x_offsets = &self.offsets.col_offsets.x;
        debug_assert_eq!(col_x_offsets.len() % ops.len(), 0);

        let col_y_offsets = &self.offsets.col_offsets.y;
        debug_assert_eq!(col_y_offsets.len() % ops.len(), 0);

        let row_x_offsets = &self.offsets.row_offsets.x;
        debug_assert_eq!(row_x_offsets.len() % K_TILE, 0);

        let row_y_offsets = &self.offsets.row_offsets.y;
        debug_assert_eq!(row_y_offsets.len() % K_TILE, 0);

        let row_chan_offsets = &self.offsets.row_offsets.chan;
        debug_assert_eq!(row_chan_offsets.len() % K_TILE, 0);

        let empty_data = [0i8];
        let img_data = if self.image.storage().len() > 0 {
            self.image.storage()
        } else {
            // If the storage is empty, substitute a single-element buffer.
            // The copying loop below avoids conditional loads by loading an
            // unused value from offset zero.
            empty_data.as_slice().into_storage()
        };

        let mut out_offset = 0;

        for start_col in cols.step_by(ops.len() * NR_REGS) {
            let col_y_offset: [I::I32; NR_REGS] =
                std::array::from_fn(|i| ops.load(&col_y_offsets[start_col + i * ops.len()..]));
            let col_x_offset: [I::I32; NR_REGS] =
                std::array::from_fn(|i| ops.load(&col_x_offsets[start_col + i * ops.len()..]));
            let zero = ops.zero();

            let mut col_sums = [ops.zero().to_array(); NR_REGS];

            for start_row in rows.clone().step_by(K_TILE) {
                for i in 0..K_TILE {
                    let k = start_row + i;

                    // Rows added to round K up to a multiple of `K_TILE` are
                    // filled with zero, so they don't contribute to the column
                    // sums.
                    if k >= self.offsets.n_rows {
                        for col in 0..NR {
                            let out_elem =
                                unsafe { out.get_unchecked_mut(out_offset + col * K_TILE + i) };
                            out_elem.write(0);
                        }
                        continue;
                    }

                    // Safety: `k < n_rows` and row offset arrays have at least
                    // `n_rows` entries.
                    let row_x_offset = ops.splat(unsafe { *row_x_offsets.get_unchecked(k) });
                    let row_y_offset = ops.splat(unsafe { *row_y_offsets.get_unchecked(k) });
                    let row_chan_offset = ops.splat(unsafe { *row_chan_offsets.get_unchecked(k) });

                    for c_block in 0..NR_REGS {
                        let x_offsets = ops.add(row_x_offset, col_x_offset[c_block]);
                        let y_offsets = ops.add(row_y_offset, col_y_offset[c_block]);
                        let offsets = ops.add(ops.add(x_offsets, y_offsets), row_chan_offset);

                        let y_valid =
                            mask_ops.and(ops.ge(y_offsets, zero), ops.le(y_offsets, max_y_offset));
                        let x_valid =
                            mask_ops.and(ops.ge(x_offsets, zero), ops.le(x_offsets, max_x_offset));
                        let pad_mask = mask_ops.and(y_valid, x_valid);
                        let pad_mask_array = pad_mask.to_array();

                        // Set offsets to zero for padding elements. We require
                        // this offset is always valid.
                        let offsets_array = ops.select(offsets, zero, pad_mask).to_array();

                        for idx in 0..ops.len() {
                            let out_elem = unsafe {
                                out.get_unchecked_mut(
                                    out_offset + (c_block * ops.len() + idx) * K_TILE + i,
                                )
                            };
                            // Safety: Offsets are zero for padding elements,
                            // and valid for other elements per the invariants
                            // ensured by `Im2ColOffsets::new` and `Im2Col::new`.
                            let src_elem =
                                unsafe { *img_data.get_unchecked(offsets_array[idx] as usize) };

                            let elem = if pad_mask_array[idx] {
                                src_elem
                            } else {
                                zero_point
                            };

                            if CAST_B_U8 {
                                let elem = shift_cast_i8_u8(elem);
                                col_sums[c_block][idx] += elem as i32;
                                out_elem.write(elem as i8);
                            } else {
                                col_sums[c_block][idx] += elem as i32;
                                out_elem.write(elem);
                            }
                        }
                    }
                }
                out_offset += ops.len() * NR_REGS * K_TILE;
            }

            // Store column sums and zero points at end of each panel.
            let meta = PackedBMeta::<NR> {
                // Safety: col_sums is `[i32_vec_len; NR_REGS]` and we checked
                // `i32_vec_len * NR_REGS == NR`.
                col_sums: *unsafe {
                    std::mem::transmute::<&[<I::I32 as Simd>::Array; NR_REGS], &[i32; NR]>(
                        &col_sums,
                    )
                },
                zero_points: if CAST_B_U8 {
                    [shift_cast_i8_u8(zero_point) as i32; NR]
                } else {
                    [zero_point as i32; NR]
                },
            };
            let meta_bytes = meta.as_bytes();
            for (i, byte) in meta_bytes.iter().enumerate() {
                out[out_offset + i].write(*byte as i8);
            }
            out_offset += meta_bytes.len();
        }

        // Sanity check
        assert_eq!(out_offset, out.len());
    }
}

#[cfg(test)]
mod tests {
    use rten_tensor::NdTensor;
    use rten_tensor::prelude::*;
    use rten_testing::TestCases;

    use super::{ColOffsets, Im2Col, Im2ColOffsets, RowOffsets};
    use crate::errors::GemmError;

    #[test]
    fn test_im2col_new() {
        #[derive(Debug)]
        struct Case {
            shape: [usize; 3],
            chan_offsets: Vec<i32>,
            n_rows: usize,
            n_cols: usize,
            expected: Result<(), GemmError>,
        }

        let cases = [
            // Offsets of all valid elements are in bounds.
            Case {
                shape: [2, 2, 2],
                chan_offsets: vec![0, 4],
                n_rows: 2,
                n_cols: 1,
                expected: Ok(()),
            },
            // Channel offsets in padding rows are not used.
            Case {
                shape: [2, 2, 2],
                chan_offsets: vec![0, 4, i32::MAX],
                n_rows: 2,
                n_cols: 1,
                expected: Ok(()),
            },
            // Channel offset plus max Y and X offsets is outside the image's
            // storage.
            Case {
                shape: [2, 2, 2],
                chan_offsets: vec![0, 5],
                n_rows: 2,
                n_cols: 1,
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Negative channel offset.
            Case {
                shape: [2, 2, 2],
                chan_offsets: vec![-1, 4],
                n_rows: 2,
                n_cols: 1,
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Channel offset plus max Y and X offsets overflows `i32`.
            Case {
                shape: [2, 2, 2],
                chan_offsets: vec![0, i32::MAX],
                n_rows: 2,
                n_cols: 1,
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Every position is padding in an empty image.
            Case {
                shape: [2, 0, 2],
                chan_offsets: vec![0, i32::MAX],
                n_rows: 2,
                n_cols: 1,
                expected: Ok(()),
            },
            // Fewer row offsets than rows.
            Case {
                shape: [2, 2, 2],
                chan_offsets: vec![0, 4],
                n_rows: 3,
                n_cols: 1,
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Fewer column offsets than columns.
            Case {
                shape: [2, 2, 2],
                chan_offsets: vec![0, 4],
                n_rows: 2,
                n_cols: 2,
                expected: Err(GemmError::InvalidIm2Col),
            },
        ];

        cases.test_each(|case| {
            let image = NdTensor::<f32, 3>::zeros(case.shape);
            let n_offsets = case.chan_offsets.len();
            let row_offsets = RowOffsets {
                chan: case.chan_offsets.clone(),
                y: vec![0; n_offsets],
                x: vec![0; n_offsets],
            };
            let col_offsets = ColOffsets {
                y: vec![0],
                x: vec![0],
            };
            let result = Im2ColOffsets::new(
                image.shape(),
                image.strides(),
                row_offsets,
                col_offsets,
                case.n_rows,
                case.n_cols,
            )
            .and_then(|offsets| Im2Col::new(image.view(), &offsets).map(|_| ()));
            assert_eq!(result, case.expected);
        })
    }

    #[test]
    fn test_im2col_new_image_mismatch() {
        let image = NdTensor::<f32, 3>::zeros([2, 2, 2]);
        let offsets = Im2ColOffsets::new(
            image.shape(),
            image.strides(),
            RowOffsets {
                chan: vec![0, 4],
                y: vec![0; 2],
                x: vec![0; 2],
            },
            ColOffsets {
                y: vec![0],
                x: vec![0],
            },
            2,
            1,
        )
        .unwrap();

        // Image with the shape and strides the offsets were built for.
        assert!(Im2Col::new(image.view(), &offsets).is_ok());

        // Images with a different shape or strides.
        let other_shape = NdTensor::<f32, 3>::zeros([2, 2, 3]);
        assert_eq!(
            Im2Col::new(other_shape.view(), &offsets).err(),
            Some(GemmError::InvalidIm2Col)
        );
        let transposed = image.permuted([0, 2, 1]);
        assert_eq!(
            Im2Col::new(transposed, &offsets).err(),
            Some(GemmError::InvalidIm2Col)
        );
    }
}
