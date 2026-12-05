use rten_fft::{Direction, Fft};
use rten_shape_inference::ops as shape_ops;
use rten_tensor::prelude::*;
use rten_tensor::{NdTensor, NdTensorView, Tensor, TensorView};

use crate::buffer_pool::{AutoReturn, BufferPool};
use crate::infer_shapes::{InferShapes, impl_infer_shapes};
use crate::operator::{
    IntoOpResult, OpError, OpRunContext, Operator, OutputList, OutputType, OutputTypeList,
    OutputTypesContext,
};
use crate::ops::resolve_axis;

enum FftType {
    /// FFT with real input signal.
    Real,
    /// FFT with complex input signal.
    Complex,
}

pub fn stft(
    pool: &BufferPool,
    signal: TensorView<f32>,
    frame_step: i32,
    window: Option<NdTensorView<f32, 1>>,
    frame_length: Option<i32>,
    onesided: bool,
) -> Result<NdTensor<f32, 4>, OpError> {
    let signal: NdTensorView<f32, 3> = match signal.ndim() {
        2 => {
            // Spec says signal must be 3D, but ORT accepts 2D for real inputs.
            // See https://github.com/onnx/onnx/issues/7277.
            let mut signal = signal;
            signal.insert_axis(2);
            signal.nd_view()
        }
        3 => signal.nd_view(),
        _ => {
            return Err(OpError::invalid_value("signal must have 2 or 3 dims"));
        }
    };

    let [batch, signal_len, n_components] = signal.shape();

    let frame_length = frame_length
        .map(|fl| {
            if fl >= 1 && fl as usize <= signal_len {
                Ok(fl as usize)
            } else {
                Err(OpError::invalid_value(
                    "frame_length must be in range [1, signal_length]",
                ))
            }
        })
        .transpose()?;

    let frame_step = if frame_step > 0 {
        frame_step as usize
    } else {
        return Err(OpError::invalid_value("frame_step must be > 0"));
    };

    // If both `frame_length` and `window` are set, their sizes must match.
    if let (Some(frame_length), Some(window)) = (frame_length, window)
        && frame_length != window.size(0)
    {
        return Err(OpError::invalid_value(
            "window length must equal frame_length",
        ));
    }

    let n_fft = if let Some(len) = frame_length {
        len
    } else if let Some(w) = window {
        let window_len = w.size(0);
        if window_len < 1 || window_len > signal_len {
            return Err(OpError::invalid_value(
                "window length must be in range [1, signal_length]",
            ));
        }
        window_len
    } else {
        return Err(OpError::invalid_value(
            "Either frame_length or window must be set",
        ));
    };

    let fft_type = match n_components {
        1 => FftType::Real,
        2 => FftType::Complex,
        _ => {
            return Err(OpError::invalid_value(
                "Last dimension of signal must have size 1 or 2",
            ));
        }
    };

    if matches!(fft_type, FftType::Complex) && onesided {
        return Err(OpError::invalid_value(
            "FFT cannot be one-sided if input is complex",
        ));
    }

    // The ONNX STFT documentation does not specify an expression for
    // `n_frames`. See the `torch.stft` docs instead:
    // https://docs.pytorch.org/docs/stable/generated/torch.stft.html.
    let n_frames = (signal_len - n_fft) / frame_step + 1;
    let dft_unique_bins = if onesided { n_fft / 2 + 1 } else { n_fft };
    let mut output = NdTensor::zeros_in(pool, [batch, n_frames, dft_unique_bins, 2]);

    let fft = Fft::new(n_fft, Direction::Forward);
    let batch_size = fft.batch_size();

    // Batched FFTs are only used for full groups of frames.
    let max_group_size = if n_frames >= batch_size {
        batch_size
    } else {
        1
    };
    let mut scratch = vec![0.; fft.scratch_len() * max_group_size];

    // FFT input and output for a group of frames, as separate real and
    // imaginary parts in `[n_fft][group_size]` layout.
    let mut tmp_re = vec![0.; n_fft * max_group_size];
    let mut tmp_im = vec![0.; n_fft * max_group_size];

    for (signal_batch, mut out_batch) in signal.axis_iter(0).zip(output.axis_iter_mut(0)) {
        let mut frame = 0;
        while frame < n_frames {
            let group_size = if n_frames - frame >= batch_size {
                batch_size
            } else {
                1
            };
            let tmp_re = &mut tmp_re[..n_fft * group_size];
            let tmp_im = &mut tmp_im[..n_fft * group_size];

            for k in 0..n_fft {
                let weight = window.as_ref().map(|win| win[[k]]).unwrap_or(1.);
                for b in 0..group_size {
                    let offset = (frame + b) * frame_step + k;
                    tmp_re[k * group_size + b] = weight * signal_batch[[offset, 0]];
                    tmp_im[k * group_size + b] = match fft_type {
                        FftType::Real => 0.,
                        FftType::Complex => weight * signal_batch[[offset, 1]],
                    };
                }
            }

            if group_size == 1 {
                fft.process(tmp_re, tmp_im, &mut scratch[..fft.scratch_len()]);
            } else {
                fft.process_batch(tmp_re, tmp_im, &mut scratch);
            }

            for b in 0..group_size {
                let mut out_frame = out_batch.slice_mut(frame + b);
                for bin in 0..dft_unique_bins {
                    out_frame[[bin, 0]] = tmp_re[bin * group_size + b];
                    out_frame[[bin, 1]] = tmp_im[bin * group_size + b];
                }
            }

            frame += group_size;
        }
    }

    Ok(output)
}

#[allow(clippy::upper_case_acronyms)]
#[derive(Debug)]
pub struct STFT {
    pub onesided: bool,
}

impl Operator for STFT {
    fn name(&self) -> &str {
        "STFT"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(4)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let signal = ctx.inputs().require_as(0)?;
        let frame_step = ctx.inputs().require_as(1)?;

        // This is not documented, but least one of the `window` or
        // `frame_length` inputs must be set. See
        // https://github.com/onnx/onnx/issues/4464.
        let window = ctx.inputs().get_as(2)?;
        let frame_length = ctx.inputs().get_as(3)?;

        stft(
            ctx.pool(),
            signal,
            frame_step,
            window,
            frame_length,
            self.onesided,
        )
        .into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::CopyFromInput(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(self)
    }
}

impl_infer_shapes!(
    STFT,
    op,
    shape_ops::STFT {
        onesided: op.onesided,
    }
);

/// Compute the Discrete Fourier Transform of `input` along `axis`.
///
/// `input` has shape `[...][n_signal][n_components]` where the DFT is performed
/// along the dimension given by `axis` and the final dimension contains either
/// the real values (size 1) or interleaved real and imaginary values (size 2)
/// of a complex signal.
///
/// With `onesided` set, a forward transform (RFFT) returns the non-redundant
/// half of the conjugate-symmetric spectrum, and an inverse transform (IRFFT)
/// reconstructs the full real signal from such a half spectrum.
///
/// See <https://onnx.ai/onnx/operators/onnx__DFT.html>.
pub fn dft(
    pool: &BufferPool,
    input: TensorView<f32>,
    dft_length: Option<i32>,
    axis: isize,
    inverse: bool,
    onesided: bool,
) -> Result<Tensor<f32>, OpError> {
    let ndim = input.ndim();
    if ndim < 2 {
        return Err(OpError::invalid_value(
            "DFT input must have at least 2 dims",
        ));
    }

    let complex_dim = ndim - 1;
    let n_components = input.size(complex_dim);
    if n_components != 1 && n_components != 2 {
        return Err(OpError::invalid_value(
            "Last dimension of DFT input must have size 1 or 2",
        ));
    }

    // A one-sided inverse transform (IRFFT) reconstructs a real signal from a
    // conjugate-symmetric half spectrum, so it requires complex input. A
    // one-sided forward transform (RFFT) produces such a spectrum from a real
    // signal, so it requires real input.
    let irfft = inverse && onesided;
    if irfft && n_components != 2 {
        return Err(OpError::invalid_value(
            "Inverse one-sided DFT (IRFFT) requires complex input",
        ));
    }
    if onesided && !inverse && n_components == 2 {
        return Err(OpError::invalid_value(
            "DFT cannot be one-sided if input is complex",
        ));
    }

    // Resolve the signal axis. Per the spec the accepted range is
    // `[-r, -2] ∪ [0, r-2]`, ie. the final (complex) dimension is excluded.
    let dft_axis = resolve_axis(ndim, axis)?;
    if dft_axis == complex_dim {
        return Err(OpError::invalid_value(
            "DFT axis cannot be the complex dimension",
        ));
    }

    let signal_len = input.size(dft_axis);

    // The length (`N`) of the DFT, ie. the length of the real signal. The input
    // signal is zero-padded or truncated to this length along the DFT axis.
    //
    // For IRFFT the input is the half spectrum of length `floor(N/2) + 1`, so
    // the default `N` is `2 * (signal_len - 1)`. Matches NumPy's `irfft`.
    let n_fft = match dft_length {
        Some(len) if len >= 1 => len as usize,
        Some(_) => return Err(OpError::invalid_value("dft_length must be >= 1")),
        None if irfft => 2 * signal_len.saturating_sub(1),
        None => signal_len,
    };
    if n_fft == 0 {
        return Err(OpError::invalid_value("DFT signal length must be > 0"));
    }

    // Number of output values along the DFT axis. RFFT returns only the unique
    // half of the conjugate-symmetric spectrum.
    let out_len = if onesided && !inverse {
        n_fft / 2 + 1
    } else {
        n_fft
    };

    // IRFFT returns a real signal, all other cases return complex.
    let out_components = if irfft { 1 } else { 2 };

    // Permute the input so the DFT axis and complex dimension are the last two,
    // leaving lanes of shape `[n_fft][n_components]` that are contiguous in
    // memory.
    let perm: Vec<usize> = (0..ndim)
        .filter(|&d| d != dft_axis && d != complex_dim)
        .chain([dft_axis, complex_dim])
        .collect();
    let input = input.permuted(perm.as_slice());
    let input = input.to_contiguous_in(pool).auto_return(pool);
    let in_data = input.data();
    let num_lanes: usize = input.shape()[..ndim - 2].iter().product();

    let mut out_shape: Vec<usize> = input.shape().to_vec();
    out_shape[ndim - 2] = out_len;
    out_shape[ndim - 1] = out_components;
    let mut output = Tensor::zeros_in(pool, out_shape.as_slice());
    let out_data = output.data_mut().unwrap();

    let direction = if inverse {
        Direction::Inverse
    } else {
        Direction::Forward
    };
    let fft = Fft::new(n_fft, direction);
    // ONNX defines the inverse transform with a `1/N` normalization factor,
    // which the transform itself does not apply.
    let scale = if inverse { 1.0 / n_fft as f32 } else { 1.0 };

    let batch_size = fft.batch_size();

    // Batched FFTs are only used for full groups of lanes.
    let max_group_size = if num_lanes >= batch_size {
        batch_size
    } else {
        1
    };
    let mut scratch = vec![0.; fft.scratch_len() * max_group_size];

    // FFT input and output for a group of lanes, as separate real and
    // imaginary parts in `[n_fft][group_size]` layout.
    let mut buf_re = vec![0.; n_fft * max_group_size];
    let mut buf_im = vec![0.; n_fft * max_group_size];

    let get = |base: usize, i: usize| {
        let re = in_data[base + i * n_components];
        let im = if n_components == 2 {
            in_data[base + i * n_components + 1]
        } else {
            0.
        };
        (re, im)
    };

    let n_in = signal_len.min(n_fft);
    let mut lane = 0;
    while lane < num_lanes {
        let group_size = if num_lanes - lane >= batch_size {
            batch_size
        } else {
            1
        };
        let buf_re = &mut buf_re[..n_fft * group_size];
        let buf_im = &mut buf_im[..n_fft * group_size];

        // Zero the padding. The first `n_in` elements of each signal are
        // written below.
        buf_re[n_in * group_size..].fill(0.);
        buf_im[n_in * group_size..].fill(0.);

        for b in 0..group_size {
            let in_base = (lane + b) * signal_len * n_components;

            // Zero-pad or truncate the signal to `n_fft` values.
            for k in 0..n_in {
                (buf_re[k * group_size + b], buf_im[k * group_size + b]) = get(in_base, k);
            }

            if irfft {
                // Reconstruct the full conjugate-symmetric spectrum from the
                // half spectrum: `X[N-k] = conj(X[k])`. For even `N` the
                // Nyquist bin (`k == N/2`) is its own mirror and is left as
                // the input value.
                let conj_end = if n_fft % 2 == 0 {
                    n_in.saturating_sub(1)
                } else {
                    n_in
                };
                for k in 1..conj_end {
                    let (re, im) = get(in_base, k);
                    buf_re[(n_fft - k) * group_size + b] = re;
                    buf_im[(n_fft - k) * group_size + b] = -im;
                }
            }
        }

        if group_size == 1 {
            fft.process(buf_re, buf_im, &mut scratch[..fft.scratch_len()]);
        } else {
            fft.process_batch(buf_re, buf_im, &mut scratch);
        }

        for b in 0..group_size {
            let out_base = (lane + b) * out_len * out_components;
            if irfft {
                // IRFFT discards the imaginary part, which is zero up to
                // rounding.
                for i in 0..out_len {
                    out_data[out_base + i] = buf_re[i * group_size + b] * scale;
                }
            } else {
                for i in 0..out_len {
                    out_data[out_base + i * 2] = buf_re[i * group_size + b] * scale;
                    out_data[out_base + i * 2 + 1] = buf_im[i * group_size + b] * scale;
                }
            }
        }

        lane += group_size;
    }

    // If the DFT axis was already the second-from-last dimension, `perm` is
    // the identity and the output needs no further reordering.
    if dft_axis == ndim - 2 {
        return Ok(output);
    }

    // Restore the original axis order.
    let output = output.auto_return(pool);
    let mut inv_perm = vec![0usize; ndim];
    for (new_pos, &old_dim) in perm.iter().enumerate() {
        inv_perm[old_dim] = new_pos;
    }
    Ok(output.permuted(inv_perm.as_slice()).to_tensor_in(pool))
}

/// Default signal axis for the [`DFT`] operator.
///
/// This is the second-from-last axis, ie. the last axis excluding the complex
/// component dimension. It matches the default of the `axis` input added in
/// opset 20.
const DFT_DEFAULT_AXIS: i32 = -2;

#[allow(clippy::upper_case_acronyms)]
#[derive(Debug)]
pub struct DFT {
    /// Whether to perform the inverse transform.
    pub inverse: bool,
    /// Whether to return only the non-redundant half of a conjugate-symmetric
    /// spectrum.
    pub onesided: bool,
}

impl Operator for DFT {
    fn name(&self) -> &str {
        "DFT"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(3)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let input = ctx.inputs().require_as(0)?;
        let dft_length = ctx.inputs().get_as(1)?;
        let axis = ctx.inputs().get_as::<i32>(2)?.unwrap_or(DFT_DEFAULT_AXIS) as isize;

        dft(
            ctx.pool(),
            input,
            dft_length,
            axis,
            self.inverse,
            self.onesided,
        )
        .into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::CopyFromInput(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(self)
    }
}

impl_infer_shapes!(
    DFT,
    op,
    shape_ops::DFT {
        inverse: op.inverse,
        onesided: op.onesided,
    }
);

#[cfg(test)]
mod tests {
    use rten_tensor::prelude::*;
    use rten_tensor::{NdTensor, Tensor};
    use rten_testing::TestCases;

    use rten_tensor::rng::XorShiftRng;

    use super::{DFT, STFT, dft, stft};
    use crate::buffer_pool::BufferPool;
    use crate::operator::{InputList, OpError, OperatorExt};
    use crate::ops::tests::{IntoNDim, expect_eq_1e4};

    #[test]
    fn test_stft() {
        // Reference results are computed using PyTorch with:
        //
        // ```
        // y = torch.stft(signal, return_complex=True, center=False)
        // y = y.permute((1, 0)) # (freq, frame) => (frame, freq)
        // torch.view_as_real(y) # (frame, freq) => (frame, freq, component)
        // ```

        let real_signal = Tensor::from([[
            0.9753, 0.6473, 0.8170, 0.6239, 0.8245, 0.8314, 0.4374, 0.8641,
        ]]);

        // Generated with `torch.rand([8], dtype=torch.complex64)`
        let complex_signal = Tensor::from([[
            [0.0161, 0.5205],
            [0.0405, 0.2422],
            [0.7515, 0.5957],
            [0.4097, 0.0244],
            [0.9038, 0.2969],
            [0.3779, 0.5801],
            [0.0117, 0.8315],
            [0.5308, 0.0854],
        ]]);

        #[derive(Debug)]
        struct Case {
            signal: Tensor, // (batch, signal) or (batch, signal, component)
            frame_step: i32,
            window: Option<NdTensor<f32, 1>>,
            frame_length: Option<i32>,
            onesided: bool,
            expected: Result<NdTensor<f32, 4>, OpError>,
        }

        impl Default for Case {
            fn default() -> Case {
                Case {
                    signal: Tensor::from(0.),
                    frame_step: 0,
                    window: None,
                    frame_length: None,
                    onesided: true,
                    expected: Err(OpError::invalid_value("Invalid expectation")),
                }
            }
        }

        let cases = [
            // One-sided real-to-complex (2D signal)
            Case {
                signal: real_signal.clone(),
                frame_step: 4,
                frame_length: Some(4),
                expected: Ok(NdTensor::from([
                    [[3.0635, 0.0000], [0.1583, -0.0234], [0.5211, 0.0000]],
                    [[2.9574, 0.0000], [0.3871, 0.0327], [-0.4336, 0.0000]],
                ])
                .into_ndim()),
                ..Default::default()
            },
            // One-sided real-to-complex (3D signal)
            Case {
                signal: real_signal
                    .clone()
                    .into_shape([real_signal.size(0), real_signal.size(1), 1])
                    .into_dyn(),
                frame_step: 4,
                frame_length: Some(4),
                expected: Ok(NdTensor::from([
                    [[3.0635, 0.0000], [0.1583, -0.0234], [0.5211, 0.0000]],
                    [[2.9574, 0.0000], [0.3871, 0.0327], [-0.4336, 0.0000]],
                ])
                .into_ndim()),
                ..Default::default()
            },
            // One-sided real-to-complex with a window
            Case {
                signal: real_signal.clone(),
                frame_step: 4,
                frame_length: Some(4),
                // torch.hann_window(4)
                window: Some([0., 0.5, 1.0, 0.5].into()),
                expected: Ok(NdTensor::from([
                    [[1.4526, 0.0000], [-0.8170, -0.0117], [0.1814, 0.0000]],
                    [[1.2851, 0.0000], [-0.4374, 0.0164], [-0.4103, 0.0000]],
                ])
                .into_ndim()),
                ..Default::default()
            },
            // Two-sided real-to-complex
            Case {
                signal: real_signal.clone(),
                frame_step: 4,
                frame_length: Some(4),
                onesided: false,
                expected: Ok(NdTensor::from([
                    [
                        [3.0635, 0.0000],
                        [0.1583, -0.0234],
                        [0.5211, 0.0000],
                        [0.1583, 0.0234],
                    ],
                    [
                        [2.9574, 0.0000],
                        [0.3871, 0.0327],
                        [-0.4336, 0.0000],
                        [0.3871, -0.0327],
                    ],
                ])
                .into_ndim()),
                ..Default::default()
            },
            // Complex-to-complex
            Case {
                signal: complex_signal.clone(),
                frame_step: 4,
                frame_length: Some(4),
                onesided: false,
                expected: Ok(NdTensor::from([
                    [
                        [1.2178, 1.3828],
                        [-0.5176, 0.2939],
                        [0.3174, 0.8496],
                        [-0.9532, -0.4444],
                    ],
                    [
                        [1.8242, 1.7939],
                        [1.3868, -0.3818],
                        [0.0068, 0.4629],
                        [0.3975, -0.6875],
                    ],
                ])
                .into_ndim()),
                ..Default::default()
            },
            // Invalid frame_length
            Case {
                signal: real_signal.clone(),
                frame_step: 4,
                frame_length: Some(0),
                expected: Err(OpError::invalid_value(
                    "frame_length must be in range [1, signal_length]",
                )),
                ..Default::default()
            },
            Case {
                signal: real_signal.clone(),
                frame_step: 4,
                frame_length: Some(real_signal.size(1) as i32 + 1),
                expected: Err(OpError::invalid_value(
                    "frame_length must be in range [1, signal_length]",
                )),
                ..Default::default()
            },
            // Invalid frame_step
            Case {
                signal: real_signal.clone(),
                frame_step: 0,
                frame_length: Some(4),
                expected: Err(OpError::invalid_value("frame_step must be > 0")),
                ..Default::default()
            },
            // Missing window and frame_length
            Case {
                signal: real_signal.clone(),
                frame_step: 4,
                expected: Err(OpError::invalid_value(
                    "Either frame_length or window must be set",
                )),
                ..Default::default()
            },
            // Conflicting frame_length and window sizes (window shorter)
            Case {
                signal: real_signal.clone(),
                frame_step: 4,
                frame_length: Some(4),
                window: Some([0., 0.5].into()),
                expected: Err(OpError::invalid_value(
                    "window length must equal frame_length",
                )),
                ..Default::default()
            },
            // Window longer than signal, without frame_length
            Case {
                signal: real_signal.clone(),
                frame_step: 4,
                window: Some(NdTensor::full([real_signal.size(1) + 1], 1.)),
                expected: Err(OpError::invalid_value(
                    "window length must be in range [1, signal_length]",
                )),
                ..Default::default()
            },
            // Empty window, without frame_length
            Case {
                signal: real_signal.clone(),
                frame_step: 4,
                window: Some(NdTensor::zeros([0])),
                expected: Err(OpError::invalid_value(
                    "window length must be in range [1, signal_length]",
                )),
                ..Default::default()
            },
            // One-sided output with complex input
            Case {
                signal: complex_signal.clone(),
                frame_step: 4,
                frame_length: Some(4),
                onesided: true,
                expected: Err(OpError::invalid_value(
                    "FFT cannot be one-sided if input is complex",
                )),
                ..Default::default()
            },
        ];

        cases.test_each(|case| {
            let frame_step = NdTensor::from(case.frame_step);
            let frame_length = case.frame_length.map(NdTensor::from);

            let inputs = InputList::from_iter([
                Some(case.signal.view().into()),
                Some(frame_step.view().into()),
                case.window.as_ref().map(|w| w.view().into()),
                frame_length.as_ref().map(|fl| fl.view().into()),
            ]);
            let result: Result<NdTensor<f32, 4>, _> = STFT {
                onesided: case.onesided,
            }
            .run_simple(inputs);

            match (&result, &case.expected) {
                (Ok(result), Ok(expected)) => {
                    expect_eq_1e4(result, expected).unwrap();
                }
                _ => assert_eq!(result, case.expected),
            }
        });
    }

    #[test]
    fn test_dft() {
        // Reference results are computed with NumPy's `np.fft` module.
        #[derive(Debug)]
        struct Case {
            // Input of shape `[batch, signal, component]` (or higher rank).
            input: Tensor,
            dft_length: Option<i32>,
            axis: i32,
            inverse: bool,
            onesided: bool,
            expected: Result<Tensor, OpError>,
        }

        impl Default for Case {
            fn default() -> Case {
                Case {
                    input: Tensor::from(0.),
                    dft_length: None,
                    axis: -2,
                    inverse: false,
                    onesided: false,
                    expected: Err(OpError::invalid_value("Invalid expectation")),
                }
            }
        }

        // Real signal `[1, 2, 3, 4]` with shape `[1, 4, 1]`.
        let real_signal = Tensor::from([[[1.], [2.], [3.], [4.]]]);

        // Complex signal `[1, 2+1j, 3-1j, 4+2j]` with shape `[1, 4, 2]`.
        let complex_signal = Tensor::from([[[1., 0.], [2., 1.], [3., -1.], [4., 2.]]]);

        let cases = [
            // One-sided real-to-complex (`np.fft.rfft`).
            Case {
                input: real_signal.clone(),
                onesided: true,
                expected: Ok(Tensor::from([[[10., 0.], [-2., 2.], [-2., 0.]]])),
                ..Default::default()
            },
            // Two-sided real-to-complex (`np.fft.fft`).
            Case {
                input: real_signal.clone(),
                expected: Ok(Tensor::from([[
                    [10., 0.],
                    [-2., 2.],
                    [-2., 0.],
                    [-2., -2.],
                ]])),
                ..Default::default()
            },
            // Complex-to-complex (`np.fft.fft`).
            Case {
                input: complex_signal.clone(),
                expected: Ok(Tensor::from([[
                    [10., 2.],
                    [-3., 3.],
                    [-2., -4.],
                    [-1., -1.],
                ]])),
                ..Default::default()
            },
            // Inverse complex-to-complex (`np.fft.ifft`).
            Case {
                input: complex_signal.clone(),
                inverse: true,
                expected: Ok(Tensor::from([[
                    [2.5, 0.5],
                    [-0.25, -0.25],
                    [-0.5, -1.],
                    [-0.75, 0.75],
                ]])),
                ..Default::default()
            },
            // Inverse one-sided real-to-complex (`np.fft.irfft`). The half
            // spectrum is `rfft([1, 2, 3, 4])` and the default `dft_length`
            // reconstructs the original length-4 signal.
            Case {
                input: Tensor::from([[[10., 0.], [-2., 2.], [-2., 0.]]]),
                inverse: true,
                onesided: true,
                expected: Ok(Tensor::from([[[1.], [2.], [3.], [4.]]])),
                ..Default::default()
            },
            // Inverse one-sided with an explicit odd `dft_length`
            // (`np.fft.irfft(rfft([1, 2, 3]), n=3)`).
            Case {
                input: Tensor::from([[[6., 0.], [-1.5, 0.8660254]]]),
                dft_length: Some(3),
                inverse: true,
                onesided: true,
                expected: Ok(Tensor::from([[[1.], [2.], [3.]]])),
                ..Default::default()
            },
            // IRFFT requires complex input.
            Case {
                input: real_signal.clone(),
                inverse: true,
                onesided: true,
                expected: Err(OpError::invalid_value(
                    "Inverse one-sided DFT (IRFFT) requires complex input",
                )),
                ..Default::default()
            },
            // One-sided transform of a complex input is disallowed, as the
            // spectrum is not conjugate-symmetric.
            Case {
                input: complex_signal.clone(),
                onesided: true,
                expected: Err(OpError::invalid_value(
                    "DFT cannot be one-sided if input is complex",
                )),
                ..Default::default()
            },
            // Zero-padding via `dft_length` (`np.fft.rfft(x, n=6)`).
            Case {
                input: real_signal.clone(),
                dft_length: Some(6),
                onesided: true,
                expected: Ok(Tensor::from([[
                    [10., 0.],
                    [-3.5, -4.330127],
                    [2.5, 0.866025],
                    [-2., 0.],
                ]])),
                ..Default::default()
            },
            // Truncation via `dft_length` (`np.fft.rfft(x, n=2)`).
            Case {
                input: real_signal.clone(),
                dft_length: Some(2),
                onesided: true,
                expected: Ok(Tensor::from([[[3., 0.], [-1., 0.]]])),
                ..Default::default()
            },
            // Transform along a non-default axis of a higher-rank input. The
            // size-2 dimension is a "feature" axis with the DFT performed along
            // the size-4 axis. This exercises the axis permutation.
            //
            // Feature 0 is `rfft([1, 2, 3, 4])` and feature 1 is
            // `rfft([4, 3, 2, 1])`.
            Case {
                // Shape `[1, 4, 2, 1]`: `[batch, signal, feature, component]`.
                input: Tensor::from_data(&[1, 4, 2, 1], vec![1., 4., 2., 3., 3., 2., 4., 1.]),
                axis: 1,
                onesided: true,
                // Shape `[1, 3, 2, 2]`: `[batch, freq, feature, component]`.
                expected: Ok(Tensor::from_data(
                    &[1, 3, 2, 2],
                    vec![10., 0., 10., 0., -2., 2., 2., -2., -2., 0., 2., 0.],
                )),
                ..Default::default()
            },
            // Two-sided transform of an empty signal.
            Case {
                input: Tensor::zeros(&[2, 0, 1]),
                expected: Err(OpError::invalid_value("DFT signal length must be > 0")),
                ..Default::default()
            },
            // One-sided transform of an empty signal.
            Case {
                input: Tensor::zeros(&[2, 0, 1]),
                onesided: true,
                expected: Err(OpError::invalid_value("DFT signal length must be > 0")),
                ..Default::default()
            },
            // Inverse one-sided transform of a single-bin spectrum, which
            // implies an empty output signal.
            Case {
                input: Tensor::zeros(&[2, 1, 2]),
                inverse: true,
                onesided: true,
                expected: Err(OpError::invalid_value("DFT signal length must be > 0")),
                ..Default::default()
            },
            // Invalid component count.
            Case {
                input: Tensor::from([[[1., 2., 3.]]]),
                expected: Err(OpError::invalid_value(
                    "Last dimension of DFT input must have size 1 or 2",
                )),
                ..Default::default()
            },
            // Invalid `dft_length`.
            Case {
                input: real_signal.clone(),
                dft_length: Some(0),
                expected: Err(OpError::invalid_value("dft_length must be >= 1")),
                ..Default::default()
            },
        ];

        cases.test_each(|case| {
            let dft_length = case.dft_length.map(Tensor::from);
            let axis = Tensor::from(case.axis);
            let inputs = InputList::from_iter([
                Some(case.input.view().into()),
                dft_length.as_ref().map(|d| d.view().into()),
                Some(axis.view().into()),
            ]);
            let result: Result<Tensor, _> = DFT {
                inverse: case.inverse,
                onesided: case.onesided,
            }
            .run_simple(inputs);

            match (&result, &case.expected) {
                (Ok(result), Ok(expected)) => {
                    expect_eq_1e4(result, expected).unwrap();
                }
                _ => assert_eq!(result, case.expected),
            }
        });
    }

    /// Test that transforming many signals at once, which uses batched FFTs
    /// for full groups of signals and single FFTs for the remainder, matches
    /// transforming each signal separately.
    #[test]
    fn test_dft_many_lanes() {
        #[derive(Debug)]
        struct Case {
            signal_len: usize,
            n_components: usize,
            dft_length: Option<i32>,
            inverse: bool,
            onesided: bool,
        }

        impl Default for Case {
            fn default() -> Case {
                Case {
                    signal_len: 20,
                    n_components: 2,
                    dft_length: None,
                    inverse: false,
                    onesided: false,
                }
            }
        }

        let cases = [
            // One-sided real-to-complex
            Case {
                n_components: 1,
                onesided: true,
                ..Default::default()
            },
            // Complex-to-complex
            Case::default(),
            // Inverse complex-to-complex
            Case {
                inverse: true,
                ..Default::default()
            },
            // Length with a prime factor other than 2, 3 or 5
            Case {
                signal_len: 28,
                n_components: 1,
                onesided: true,
                ..Default::default()
            },
            // Large prime length
            Case {
                signal_len: 67,
                ..Default::default()
            },
            // IRFFT with even output length
            Case {
                signal_len: 17,
                inverse: true,
                onesided: true,
                ..Default::default()
            },
            // IRFFT with odd output length
            Case {
                signal_len: 11,
                dft_length: Some(21),
                inverse: true,
                onesided: true,
                ..Default::default()
            },
            // IRFFT with zero-padded half spectrum
            Case {
                signal_len: 9,
                dft_length: Some(20),
                inverse: true,
                onesided: true,
                ..Default::default()
            },
        ];

        cases.test_each(|case| {
            let pool = BufferPool::new();
            let mut rng = XorShiftRng::new(1234);

            // Enough lanes for several full batches plus a remainder, on any
            // SIMD vector width.
            let n_lanes = 35;
            let input = Tensor::rand(&[n_lanes, case.signal_len, case.n_components], &mut rng);

            let batched = dft(
                &pool,
                input.view(),
                case.dft_length,
                1,
                case.inverse,
                case.onesided,
            )
            .unwrap();

            for lane in 0..n_lanes {
                let single = dft(
                    &pool,
                    input.slice(lane..lane + 1),
                    case.dft_length,
                    1,
                    case.inverse,
                    case.onesided,
                )
                .unwrap();
                expect_eq_1e4(&batched.slice(lane..lane + 1), &single.view()).unwrap();
            }
        });
    }

    /// Test that an STFT with many frames matches the STFT of each frame's
    /// samples on its own.
    #[test]
    fn test_stft_many_frames() {
        let pool = BufferPool::new();
        let mut rng = XorShiftRng::new(1234);

        let (n_fft, frame_step) = (20, 8);
        // Enough frames for several full batches plus a remainder, on any
        // SIMD vector width.
        let n_frames = 35;
        let signal_len = (n_frames - 1) * frame_step + n_fft;
        let signal = Tensor::rand(&[1, signal_len, 1], &mut rng);
        let window = NdTensor::rand([n_fft], &mut rng);

        let batched = stft(
            &pool,
            signal.view(),
            frame_step as i32,
            Some(window.view()),
            None,
            true, /* onesided */
        )
        .unwrap();
        assert_eq!(batched.size(1), n_frames);

        for frame in 0..n_frames {
            let start = frame * frame_step;
            let single = stft(
                &pool,
                signal.slice((.., start..start + n_fft)),
                frame_step as i32,
                Some(window.view()),
                None,
                true, /* onesided */
            )
            .unwrap();
            assert_eq!(single.size(1), 1);
            expect_eq_1e4(&batched.slice((.., frame..frame + 1)), &single.view()).unwrap();
        }
    }
}
