use rten_gemm::{ColOffsets, GemmError, Im2ColOffsets, RowOffsets};

use crate::ops::Padding;
use crate::ops::pooling::{RoundMode, calc_output_size_and_padding};

/// Build offsets for a virtual [`Im2Col`](rten_gemm::Im2Col) matrix from the
/// shape and strides of an image and convolution parameters.
///
/// The number of columns and rows in the matrix are padded to multiples of
/// `col_count_step` and `row_count_step` respectively.
///
/// Returns an error if the image's strides or element offsets do not fit in an
/// `i32`.
pub fn build_im2col_offsets(
    image_shape: [usize; 3],
    image_strides: [usize; 3],
    kernel: [usize; 2],
    padding: [usize; 4],
    strides: [usize; 2],
    dilations: [usize; 2],
    col_count_step: usize,
    row_count_step: usize,
) -> Result<Im2ColOffsets, GemmError> {
    let [chans, h, w] = image_shape;

    // Check that the strides and offsets of all elements in the image fit in
    // an `i32`. Strides are checked separately, as strides of size 0 or 1 dims
    // don't contribute to the max offset.
    let max_image_offset =
        image_shape
            .iter()
            .zip(image_strides)
            .try_fold(0usize, |max_offset, (&size, stride)| {
                size.saturating_sub(1)
                    .checked_mul(stride)
                    .and_then(|offset| max_offset.checked_add(offset))
            });
    let max = i32::MAX as usize;
    if max_image_offset.is_none_or(|offset| offset > max)
        || image_strides.iter().any(|&stride| stride > max)
    {
        return Err(GemmError::InvalidIm2Col);
    }
    let [im_stride_c, im_stride_h, im_stride_w] = image_strides.map(|stride| stride as i32);

    let [k_h, k_w] = kernel;
    let [stride_h, stride_w] = strides;
    let [dilation_y, dilation_x] = dilations;
    let [pad_top, pad_left, _pad_bottom, _pad_right] = padding;
    let (y_patches, x_patches, _) = calc_output_size_and_padding(
        (h, w),
        (k_h, k_w),
        (stride_h, stride_w),
        Padding::Fixed(padding.into()),
        Some((dilation_y, dilation_x)),
        RoundMode::default(),
    )
    .expect("invalid im2col params");

    // Build lookup table of row index in the virtual im2col matrix to
    // offsets in the image.
    let n_rows = chans * k_h * k_w;
    let n_rows_padded = n_rows.next_multiple_of(row_count_step);

    let mut row_chan_offsets = Vec::<i32>::with_capacity(n_rows_padded);
    let mut row_y_offsets = Vec::<i32>::with_capacity(n_rows_padded);
    let mut row_x_offsets = Vec::<i32>::with_capacity(n_rows_padded);
    for chan in 0..chans {
        // Offset to image channel
        row_chan_offsets.extend(std::iter::repeat_n(chan as i32 * im_stride_c, k_h * k_w));

        for k_y in 0..k_h {
            // Offset from top-left corner of patch
            row_y_offsets.extend(std::iter::repeat_n(
                im_stride_h * k_y as i32 * dilation_y as i32,
                k_w,
            ));
            row_x_offsets.extend(
                (0..k_w as i32)
                    .map(|k_x| im_stride_w * k_x * dilation_x as i32)
                    .take(k_w),
            );
        }
    }

    // Extend offsets from `n_rows` up to `n_rows_padded`. Packing writes zeros
    // for rows beyond `n_rows`, so the value used here does not matter.
    row_chan_offsets.resize(n_rows_padded, 0);
    row_x_offsets.resize(n_rows_padded, 0);
    row_y_offsets.resize(n_rows_padded, 0);

    // Build lookup table of column index in the virtual im2col matrix to
    // offsets in the image.
    let n_cols = x_patches * y_patches;
    let n_cols_padded = n_cols.next_multiple_of(col_count_step);

    // Main loop for the used columns.
    let mut col_y_offsets = Vec::with_capacity(n_cols_padded);
    let mut col_x_offsets = Vec::with_capacity(n_cols_padded);
    for patch_y in 0..y_patches {
        let img_y = (patch_y as i32 * stride_h as i32) - pad_top as i32;
        col_y_offsets.extend(std::iter::repeat_n(img_y * im_stride_h, x_patches));
        col_x_offsets.extend((0..x_patches).map(|patch_x| {
            let img_x = (patch_x as i32 * stride_w as i32) - pad_left as i32;
            img_x * im_stride_w
        }));
    }

    // Remainder loop for columns added to pad count to a multiple of
    // `col_count_step`. This is slower as it uses divisions.
    for col in n_cols..n_cols_padded {
        let patch_y = col as i32 / x_patches as i32;
        let patch_x = col as i32 % x_patches as i32;
        let img_x = (patch_x * stride_w as i32) - pad_left as i32;
        let img_y = (patch_y * stride_h as i32) - pad_top as i32;
        col_y_offsets.push(img_y * im_stride_h);
        col_x_offsets.push(img_x * im_stride_w);
    }

    let row_offsets = RowOffsets {
        chan: row_chan_offsets,
        y: row_y_offsets,
        x: row_x_offsets,
    };
    let col_offsets = ColOffsets {
        y: col_y_offsets,
        x: col_x_offsets,
    };
    Im2ColOffsets::new(
        image_shape,
        image_strides,
        row_offsets,
        col_offsets,
        n_rows,
        n_cols,
    )
}

#[cfg(test)]
mod tests {
    use rten_gemm::GemmError;
    use rten_testing::TestCases;

    use super::build_im2col_offsets;

    #[test]
    fn test_build_im2col_offsets_large_image() {
        #[derive(Debug)]
        struct Case {
            shape: [usize; 3],
            strides: [usize; 3],
            expected: Result<(), GemmError>,
        }

        let max = i32::MAX as usize;
        let cases = [
            // Offset of last element is `i32::MAX`.
            Case {
                shape: [2, 1, 1],
                strides: [max, 1, 1],
                expected: Ok(()),
            },
            // Offset of last element exceeds `i32::MAX`.
            Case {
                shape: [3, 1, 1],
                strides: [1 << 30, 1, 1],
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Offset of last element overflows `usize`.
            Case {
                shape: [2, 2, 2],
                strides: [usize::MAX, 2, 1],
                expected: Err(GemmError::InvalidIm2Col),
            },
            // Stride of a size-1 dim exceeds `i32::MAX`.
            Case {
                shape: [1, 2, 2],
                strides: [max + 1, 2, 1],
                expected: Err(GemmError::InvalidIm2Col),
            },
        ];

        cases.test_each(|case| {
            let result = build_im2col_offsets(
                case.shape,
                case.strides,
                [1, 1],       /* kernel */
                [0, 0, 0, 0], /* padding */
                [1, 1],       /* strides */
                [1, 1],       /* dilations */
                1,            /* col_count_step */
                1,            /* row_count_step */
            )
            .map(|_| ());
            assert_eq!(result, case.expected);
        })
    }
}
