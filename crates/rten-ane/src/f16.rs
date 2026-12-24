//! Conversion between single and half precision.
//!
//! Half precision values are represented by their bits, because the `f16` type is
//! unstable.

use std::arch::aarch64::{
    vcvt_f16_f32, vcvt_f32_f16, vld1_u16, vld1q_f32, vreinterpret_f16_u16, vreinterpret_u16_f16,
    vst1_u16, vst1q_f32,
};

/// Convert `src` to half precision, rounding to the nearest value.
///
/// Values which are too large become infinite.
///
/// Panics if the slices have different lengths.
pub fn f32_to_f16(src: &[f32], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    let convert = |src: &[f32; 4], dst: &mut [u16; 4]| {
        // Safety: The pointers are valid for four elements. All Arm CPUs that run macOS
        // support these instructions.
        unsafe {
            let x = vcvt_f16_f32(vld1q_f32(src.as_ptr()));
            vst1_u16(dst.as_mut_ptr(), vreinterpret_u16_f16(x));
        }
    };
    let (src_chunks, src_tail) = src.as_chunks::<4>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    for (src, dst) in src_chunks.iter().zip(dst_chunks) {
        convert(src, dst);
    }
    let (mut src, mut dst) = ([0.; 4], [0; 4]);
    src[..src_tail.len()].copy_from_slice(src_tail);
    convert(&src, &mut dst);
    dst_tail.copy_from_slice(&dst[..src_tail.len()]);
}

/// Convert `src` to single precision.
///
/// Panics if the slices have different lengths.
pub fn f16_to_f32(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    let convert = |src: &[u16; 4], dst: &mut [f32; 4]| {
        // Safety: As for `f32_to_f16`.
        unsafe {
            let x = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src.as_ptr())));
            vst1q_f32(dst.as_mut_ptr(), x);
        }
    };
    let (src_chunks, src_tail) = src.as_chunks::<4>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    for (src, dst) in src_chunks.iter().zip(dst_chunks) {
        convert(src, dst);
    }
    let (mut src, mut dst) = ([0; 4], [0.; 4]);
    src[..src_tail.len()].copy_from_slice(src_tail);
    convert(&src, &mut dst);
    dst_tail.copy_from_slice(&dst[..src_tail.len()]);
}

#[cfg(test)]
mod tests {
    use super::{f16_to_f32, f32_to_f16};

    #[test]
    fn test_convert() {
        let values = [
            (0f32, 0u16),
            (1., 0x3c00),
            (-2.5, 0xc100),
            (65504., 0x7bff),
            (1e6, 0x7c00),
            (f32::NEG_INFINITY, 0xfc00),
            (2f32.powi(-24), 1),
        ];
        // Test each number of trailing elements.
        for len in 0..=values.len() {
            let (floats, expected): (Vec<f32>, Vec<u16>) = values[..len].iter().copied().unzip();
            let mut halves = vec![0; len];
            f32_to_f16(&floats, &mut halves);
            assert_eq!(halves, expected);

            let mut restored = vec![0.; len];
            f16_to_f32(&halves, &mut restored);
            let expected: Vec<f32> = floats
                .iter()
                .map(|x| if *x == 1e6 { f32::INFINITY } else { *x })
                .collect();
            assert_eq!(restored, expected);
        }
    }
}
