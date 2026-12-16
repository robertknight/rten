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
struct RowOffsets {
    /// Map of row index to `channel * channel_stride`.
    chan: Vec<i32>,

    /// Map of row index to `kernel_y * dilation_y * row_stride`.
    y: Vec<i32>,

    /// Map of row index to `kernel_x * dilation_x * col_stride`.
    x: Vec<i32>,
}

/// Maps columns of an [`Im2Col`] matrix to locations in the source image.
///
/// For efficiency when packing the image, the locations are premultiplied by
/// the corresponding stride.
struct ColOffsets {
    /// Map of column index to `row * row_stride` where `row` is the top Y
    /// coordinate of the patch in the source image.
    y: Vec<i32>,

    /// Map of column index to `col * col_stride` where `col` is the left X
    /// coordinate of the patch in the source image.
    x: Vec<i32>,
}

/// Parameters of a 2D convolution, used to create an [`Im2ColPlan`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Conv2dParams {
    /// Kernel size as `[height, width]`.
    pub kernel: [usize; 2],

    /// Padding as `[top, left, bottom, right]`.
    pub padding: [usize; 4],

    /// Strides as `[y, x]`.
    pub strides: [usize; 2],

    /// Dilations as `[y, x]`.
    pub dilations: [usize; 2],
}

/// Parameters of a 2D convolution along one spatial axis of an image.
struct ConvAxis {
    image_size: usize,
    image_stride: usize,

    /// Number of patches along the axis.
    out_size: usize,
    stride: usize,
    dilation: usize,
    pad_start: usize,
}

impl ConvAxis {
    /// Return the parameters of a convolution along an axis of size
    /// `image_size` with stride `image_stride`.
    ///
    /// Returns `None` if the parameters are invalid or the offsets of
    /// positions in the padded axis do not fit in an `i32`.
    fn new(
        image_size: usize,
        image_stride: usize,
        kernel: usize,
        stride: usize,
        dilation: usize,
        [pad_start, pad_end]: [usize; 2],
    ) -> Option<Self> {
        if stride == 0 || dilation == 0 {
            return None;
        }
        let dilated_kernel = kernel
            .checked_sub(1)?
            .checked_mul(dilation)?
            .checked_add(1)?;
        let padded_size = image_size.checked_add(pad_start)?.checked_add(pad_end)?;
        let out_size = padded_size.checked_sub(dilated_kernel)? / stride + 1;

        // Patches cover positions in `[0, padded_size)` of the padded axis.
        // Require that the offsets of these positions relative to the start
        // of the padded and unpadded axis fit in an `i32`.
        let max = i32::MAX as usize;
        if (padded_size - 1).checked_mul(image_stride)? > max
            || pad_start.checked_mul(image_stride)? > max
        {
            return None;
        }

        Some(ConvAxis {
            image_size,
            image_stride,
            out_size,
            stride,
            dilation,
            pad_start,
        })
    }

    /// Return the offset of the last position in the unpadded axis, or `None`
    /// if the axis is empty.
    fn max_offset(&self) -> Option<i32> {
        self.image_size
            .checked_sub(1)
            .map(|max| (max * self.image_stride) as i32)
    }

    /// Return the offset of kernel position `k` relative to the start of a
    /// patch.
    ///
    /// `k` must be less than the kernel size.
    fn kernel_offset(&self, k: usize) -> i32 {
        (k * self.dilation * self.image_stride) as i32
    }

    /// Return the offset of the start of patch `patch` relative to the start
    /// of the image.
    ///
    /// `patch` must be less than `out_size`.
    fn patch_offset(&self, patch: usize) -> i32 {
        (patch * self.stride * self.image_stride) as i32
            - (self.pad_start * self.image_stride) as i32
    }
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
/// To create an `Im2Col`, first create an [`Im2ColPlan`] from the image's
/// shape and strides and the convolution parameters using
/// [`GemmExecutor::plan_im2col`](crate::GemmExecutor::plan_im2col), then
/// combine it with the image using [`Im2ColPlan::bind_to_image`].
pub struct Im2Col<'a, T> {
    image: NdTensorView<'a, T, 3>,

    /// Plan used to pack `image`.
    ///
    /// [`Im2ColPlan::bind_to_image`] ensures that `image` has the shape and
    /// strides the plan was created for. Combined with the invariants of
    /// `Im2ColPlan`, this means that for rows `< n_rows`, every non-padding
    /// offset is a valid offset into the image's storage.
    plan: &'a Im2ColPlan,
}

impl<'a, T> Im2Col<'a, T> {
    /// Return the number of rows in the im2col matrix.
    pub fn rows(&self) -> usize {
        self.plan.n_rows
    }

    /// Return the number of columns in the im2col matrix.
    pub fn cols(&self) -> usize {
        self.plan.n_cols()
    }

    /// Return the `[col, row]` step sizes the plan was created with.
    pub(crate) fn count_steps(&self) -> [usize; 2] {
        self.plan.count_steps
    }
}

/// Precomputed data that accelerates packing of an [`Im2Col`] matrix during
/// matrix multiplication.
///
/// A plan is created once, using
/// [`GemmExecutor::plan_im2col`](crate::GemmExecutor::plan_im2col), for the
/// shape and strides of an image and the parameters of an operation such as a
/// convolution. It can then be combined with any image that has the same shape
/// and strides using [`bind_to_image`](Self::bind_to_image).
pub struct Im2ColPlan {
    /// Shape of images this plan can be used with.
    image_shape: [usize; 3],

    /// Strides of images this plan can be used with.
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
    /// GEMM kernel. The arrays have at least as many entries as there are
    /// columns in the virtual matrix.
    col_offsets: ColOffsets,

    /// Number of patches in the Y and X directions. The im2col matrix has
    /// one column per patch.
    output_size: [usize; 2],

    /// Number of rows in the im2col matrix.
    n_rows: usize,

    /// Maximum valid sum of `row_offsets.y + col_offsets.y`. Values above this
    /// correspond to the padding region.
    max_y_offset: i32,

    /// Maximum valid sum of `row_offsets.x + col_offsets.x`. Values above this
    /// correspond to the padding region.
    max_x_offset: i32,

    /// Step sizes that the column and row counts were padded to. These must
    /// match the kernel that packs the matrix.
    count_steps: [usize; 2],
}

impl Im2ColPlan {
    /// Create a plan for the im2col matrix of a 2D convolution, for images
    /// with a given shape and strides.
    ///
    /// The column and row offsets are padded to multiples of `col_count_step`
    /// and `row_count_step`. These must match
    /// [`Kernel::im2col_col_count_step`](crate::kernels::Kernel::im2col_col_count_step)
    /// and [`Kernel::im2col_row_count_step`](crate::kernels::Kernel::im2col_row_count_step)
    /// for the kernel that will pack the matrix.
    ///
    /// Returns an error if the convolution parameters are invalid for the
    /// image or the image is too large.
    pub(crate) fn new(
        image_shape: [usize; 3],
        image_strides: [usize; 3],
        params: Conv2dParams,
        col_count_step: usize,
        row_count_step: usize,
    ) -> Result<Self, GemmError> {
        let chans = image_shape[0];
        let im_stride_c = image_strides[0];
        let [k_h, k_w] = params.kernel;

        let max_image_offset = image_shape.iter().zip(image_strides).try_fold(
            0usize,
            |max_offset, (&size, stride)| {
                size.saturating_sub(1)
                    .checked_mul(stride)
                    .and_then(|offset| max_offset.checked_add(offset))
            },
        );

        // Packing computes offsets of image elements using `i32` arithmetic,
        // so the offset of the last element must fit in an `i32`.
        if max_image_offset.is_none_or(|offset| offset > i32::MAX as usize) {
            return Err(GemmError::InvalidIm2Col);
        }

        // Zero spatial strides (eg. from broadcasting) are currently
        // unsupported in non-empty images.
        if !image_shape.contains(&0) && image_strides[1..].contains(&0) {
            return Err(GemmError::InvalidIm2Col);
        }

        // Get the convolution parameters along spatial axis `i` (0 for Y, 1
        // for X).
        let conv_axis = |i: usize| {
            ConvAxis::new(
                image_shape[i + 1],
                image_strides[i + 1],
                params.kernel[i],
                params.strides[i],
                params.dilations[i],
                [params.padding[i], params.padding[i + 2]],
            )
            .ok_or(GemmError::InvalidIm2Col)
        };
        let y_axis = conv_axis(0)?;
        let x_axis = conv_axis(1)?;

        // Build lookup table of row index in the virtual im2col matrix to
        // offsets in the image.
        let n_rows = chans
            .checked_mul(k_h)
            .and_then(|n| n.checked_mul(k_w))
            .ok_or(GemmError::InvalidIm2Col)?;
        let n_rows_padded = n_rows.next_multiple_of(row_count_step);

        let mut row_chan_offsets = Vec::<i32>::with_capacity(n_rows_padded);
        let mut row_y_offsets = Vec::<i32>::with_capacity(n_rows_padded);
        let mut row_x_offsets = Vec::<i32>::with_capacity(n_rows_padded);
        for chan in 0..chans {
            row_chan_offsets.extend(std::iter::repeat_n((chan * im_stride_c) as i32, k_h * k_w));
            for k_y in 0..k_h {
                row_y_offsets.extend(std::iter::repeat_n(y_axis.kernel_offset(k_y), k_w));
                row_x_offsets.extend((0..k_w).map(|k_x| x_axis.kernel_offset(k_x)));
            }
        }

        // Extend offsets from `n_rows` up to `n_rows_padded`. Packing writes
        // zeros for rows beyond `n_rows`, so the value used here does not
        // matter.
        row_chan_offsets.resize(n_rows_padded, 0);
        row_y_offsets.resize(n_rows_padded, 0);
        row_x_offsets.resize(n_rows_padded, 0);

        // Build lookup table of column index in the virtual im2col matrix to
        // offsets in the image.
        let n_cols = y_axis
            .out_size
            .checked_mul(x_axis.out_size)
            .ok_or(GemmError::InvalidIm2Col)?;
        let n_cols_padded = n_cols.next_multiple_of(col_count_step);

        let mut col_y_offsets = Vec::with_capacity(n_cols_padded);
        let mut col_x_offsets = Vec::with_capacity(n_cols_padded);
        for patch_y in 0..y_axis.out_size {
            col_y_offsets.extend(std::iter::repeat_n(
                y_axis.patch_offset(patch_y),
                x_axis.out_size,
            ));
            col_x_offsets.extend((0..x_axis.out_size).map(|patch_x| x_axis.patch_offset(patch_x)));
        }

        // Extend offsets from `n_cols` up to `n_cols_padded`. The value used
        // here does not matter.
        col_y_offsets.resize(n_cols_padded, 0);
        col_x_offsets.resize(n_cols_padded, 0);

        Ok(Im2ColPlan {
            image_shape,
            image_strides,
            row_offsets: RowOffsets {
                chan: row_chan_offsets,
                y: row_y_offsets,
                x: row_x_offsets,
            },
            col_offsets: ColOffsets {
                y: col_y_offsets,
                x: col_x_offsets,
            },
            output_size: [y_axis.out_size, x_axis.out_size],
            n_rows,
            // Use -1 if axis is empty to treat every position as padding.
            max_y_offset: y_axis.max_offset().unwrap_or(-1),
            max_x_offset: x_axis.max_offset().unwrap_or(-1),
            count_steps: [col_count_step, row_count_step],
        })
    }

    /// Return the number of patches in the Y and X directions.
    ///
    /// For a convolution this is the `[height, width]` of the output. The
    /// im2col matrix has one column per patch.
    pub fn output_size(&self) -> [usize; 2] {
        self.output_size
    }

    /// Return the number of columns in the im2col matrix.
    fn n_cols(&self) -> usize {
        let [h, w] = self.output_size;
        h * w
    }

    /// Create an im2col matrix by combining this plan with an image.
    ///
    /// Returns an error if the image's shape or strides do not match those
    /// the plan was created for.
    pub fn bind_to_image<'a, T>(
        &'a self,
        image: NdTensorView<'a, T, 3>,
    ) -> Result<Im2Col<'a, T>, GemmError> {
        if image.shape() != self.image_shape || image.strides() != self.image_strides {
            return Err(GemmError::InvalidIm2Col);
        }
        Ok(Im2Col { image, plan: self })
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

        let col_y_offsets = &self.plan.col_offsets.y[col_range.clone()];
        let col_x_offsets = &self.plan.col_offsets.x[col_range.clone()];
        let row_chan_offsets = &self.plan.row_offsets.chan[rows.clone()];
        let row_y_offsets = &self.plan.row_offsets.y[rows.clone()];
        let row_x_offsets = &self.plan.row_offsets.x[rows.clone()];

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
            let max_x_offset = ops.splat(self.plan.max_x_offset);
            let max_y_offset = ops.splat(self.plan.max_y_offset);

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

        let max_x_offset = ops.splat(self.plan.max_x_offset);
        let max_y_offset = ops.splat(self.plan.max_y_offset);

        let col_x_offsets = &self.plan.col_offsets.x;
        debug_assert_eq!(col_x_offsets.len() % ops.len(), 0);

        let col_y_offsets = &self.plan.col_offsets.y;
        debug_assert_eq!(col_y_offsets.len() % ops.len(), 0);

        let row_x_offsets = &self.plan.row_offsets.x;
        debug_assert_eq!(row_x_offsets.len() % K_TILE, 0);

        let row_y_offsets = &self.plan.row_offsets.y;
        debug_assert_eq!(row_y_offsets.len() % K_TILE, 0);

        let row_chan_offsets = &self.plan.row_offsets.chan;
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
                    if k >= self.plan.n_rows {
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
                            // of `Im2Col::plan`.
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

/// Parameters of a 1x1 convolution with no padding, unit strides and unit
/// dilations.
#[cfg(test)]
pub(crate) const POINTWISE_CONV: Conv2dParams = Conv2dParams {
    kernel: [1, 1],
    padding: [0; 4],
    strides: [1, 1],
    dilations: [1, 1],
};

#[cfg(test)]
mod tests {
    use rten_tensor::NdTensor;
    use rten_tensor::prelude::*;
    use rten_testing::TestCases;

    use super::{Conv2dParams, Im2ColPlan, POINTWISE_CONV};
    use crate::errors::GemmError;

    #[test]
    fn test_im2col_plan_output_size() {
        #[derive(Debug)]
        struct Case {
            params: Conv2dParams,
            expected: [usize; 2],
        }

        let params = Conv2dParams {
            kernel: [3, 3],
            ..POINTWISE_CONV
        };
        let cases = [
            Case {
                params,
                expected: [3, 5],
            },
            // Padding on all sides.
            Case {
                params: Conv2dParams {
                    padding: [1, 1, 1, 1],
                    ..params
                },
                expected: [5, 7],
            },
            // Asymmetric padding.
            Case {
                params: Conv2dParams {
                    padding: [1, 0, 0, 2],
                    ..params
                },
                expected: [4, 7],
            },
            // Strides with padding.
            Case {
                params: Conv2dParams {
                    padding: [1, 1, 1, 1],
                    strides: [2, 2],
                    ..params
                },
                expected: [3, 4],
            },
            // Dilations.
            Case {
                params: Conv2dParams {
                    dilations: [2, 2],
                    ..params
                },
                expected: [1, 3],
            },
        ];

        cases.test_each(|case| {
            let image = NdTensor::<f32, 3>::zeros([2, 5, 7]);
            let plan = Im2ColPlan::new(image.shape(), image.strides(), case.params, 1, 1).unwrap();
            assert_eq!(plan.output_size(), case.expected);

            let im2col = plan.bind_to_image(image.view()).unwrap();
            assert_eq!(im2col.cols(), case.expected[0] * case.expected[1]);
        })
    }

    #[test]
    fn test_im2col_plan_bind_to_image() {
        let image = NdTensor::<f32, 3>::zeros([2, 2, 2]);
        let plan = Im2ColPlan::new(image.shape(), image.strides(), POINTWISE_CONV, 1, 1).unwrap();

        // Image with the shape and strides the plan was created for.
        assert!(plan.bind_to_image(image.view()).is_ok());

        // Images with a different shape or strides.
        let other_shape = NdTensor::<f32, 3>::zeros([2, 2, 3]);
        assert_eq!(
            plan.bind_to_image(other_shape.view()).err(),
            Some(GemmError::InvalidIm2Col)
        );
        let transposed = image.permuted([0, 2, 1]);
        assert_eq!(
            plan.bind_to_image(transposed).err(),
            Some(GemmError::InvalidIm2Col)
        );
    }

    #[test]
    fn test_im2col_plan_new() {
        #[derive(Debug)]
        struct Case {
            shape: [usize; 3],
            strides: Option<[usize; 3]>,
            params: Conv2dParams,
            expected: Result<(), GemmError>,
        }

        let max = i32::MAX as usize;
        let params = POINTWISE_CONV;

        let cases = [
            // Offset of last element is `i32::MAX`.
            Case {
                shape: [2, 1, 1],
                strides: Some([max, 1, 1]),
                params,
                expected: Ok(()),
            },
            // Offset of last element exceeds `i32::MAX`.
            Case {
                shape: [3, 1, 1],
                strides: Some([1 << 30, 1, 1]),
                params,
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Offset of last element overflows `usize`.
            Case {
                shape: [2, 2, 2],
                strides: Some([usize::MAX, 2, 1]),
                params,
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Stride of a size-1 dim is not used.
            Case {
                shape: [1, 2, 2],
                strides: Some([max + 1, 2, 1]),
                params,
                expected: Ok(()),
            },
            // Offset of padding start exceeds `i32::MAX`.
            Case {
                shape: [1, 1, 0],
                strides: None,
                params: Conv2dParams {
                    padding: [0, max + 1, 0, 0],
                    ..params
                },
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Offset of padding end exceeds `i32::MAX`.
            Case {
                shape: [1, 1, 2],
                strides: None,
                params: Conv2dParams {
                    padding: [0, 0, 0, max],
                    ..params
                },
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Dilated kernel size overflows `usize`.
            Case {
                shape: [1, 1, 2],
                strides: None,
                params: Conv2dParams {
                    kernel: [1, 3],
                    dilations: [1, usize::MAX],
                    ..params
                },
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Kernel larger than padded image.
            Case {
                shape: [1, 2, 2],
                strides: None,
                params: Conv2dParams {
                    kernel: [3, 3],
                    padding: [0, 0, 0, 1],
                    ..params
                },
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Every position is padding in an empty image.
            Case {
                shape: [2, 0, 2],
                strides: None,
                params: Conv2dParams {
                    padding: [1, 0, 0, 0],
                    ..params
                },
                expected: Ok(()),
            },
            // Zero spatial stride in a non-empty image.
            Case {
                shape: [1, 2, 2],
                strides: Some([4, 2, 0]),
                params,
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Zero spatial stride in an empty image.
            Case {
                shape: [1, 2, 0],
                strides: None,
                params: Conv2dParams {
                    padding: [1, 1, 1, 1],
                    ..params
                },
                expected: Ok(()),
            },
            // Zero-sized kernel.
            Case {
                shape: [1, 2, 2],
                strides: None,
                params: Conv2dParams {
                    kernel: [0, 1],
                    ..params
                },
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Zero stride.
            Case {
                shape: [1, 2, 2],
                strides: None,
                params: Conv2dParams {
                    strides: [1, 0],
                    ..params
                },
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Zero dilation.
            Case {
                shape: [1, 2, 2],
                strides: None,
                params: Conv2dParams {
                    dilations: [0, 1],
                    ..params
                },
                expected: Err(GemmError::InvalidIm2Col),
            },
        ];

        cases.test_each(|case| {
            let [_, h, w] = case.shape;
            let strides = case.strides.unwrap_or([h * w, w, 1]);
            let result = Im2ColPlan::new(case.shape, strides, case.params, 1, 1).map(|_| ());
            assert_eq!(result, case.expected);
        })
    }
}
