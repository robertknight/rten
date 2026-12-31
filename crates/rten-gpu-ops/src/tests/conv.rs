//! Tests for convolutions.

use rten_gpu::{GpuError, Tensor};

use super::{
    check_values, conv_reference, device, eval, for_each_parallel, matmul_methods, max_diff, pairs,
    set_matmul_method, values,
};
use crate::{UnaryOp, Window};

/// Test convolutions which are not depthwise.
#[test]
fn test_conv() {
    let device = device();
    #[derive(Copy, Clone, Debug)]
    struct Case {
        in_shape: [usize; 4],
        out_channels: usize,
        kernel: [usize; 2],
        strides: [usize; 2],
        dilations: [usize; 2],
        pad: [usize; 2],
        groups: usize,
    }

    let default = Case {
        in_shape: [1, 16, 9, 9],
        out_channels: 24,
        kernel: [3, 3],
        strides: [1, 1],
        dilations: [1, 1],
        pad: [1, 1],
        groups: 1,
    };
    let cases = [
        // More than one tile of the output.
        Case {
            in_shape: [2, 16, 12, 11],
            out_channels: 40,
            ..default
        },
        // Fewer than 8 channels or positions.
        Case {
            in_shape: [2, 3, 20, 20],
            out_channels: 5,
            ..default
        },
        Case {
            in_shape: [1, 40, 2, 3],
            ..default
        },
        Case {
            in_shape: [2, 3, 15, 14],
            kernel: [7, 7],
            strides: [2, 2],
            pad: [3, 3],
            ..default
        },
        Case {
            strides: [2, 1],
            dilations: [1, 2],
            pad: [0, 2],
            ..default
        },
        // 1D convolution.
        Case {
            in_shape: [1, 16, 1, 50],
            kernel: [1, 11],
            pad: [0, 5],
            ..default
        },
        // Large output with many channels. This uses `im2col`, even if the method can compute convolutions directly.
        Case {
            in_shape: [1, 4, 1, 1200],
            out_channels: 512,
            kernel: [1, 3],
            strides: [1, 2],
            pad: [0, 1],
            ..default
        },
        // Pointwise convolutions, with and without strides.
        Case {
            in_shape: [2, 16, 7, 7],
            kernel: [1, 1],
            pad: [0, 0],
            ..default
        },
        Case {
            out_channels: 3,
            kernel: [1, 1],
            pad: [0, 0],
            ..default
        },
        Case {
            kernel: [1, 1],
            strides: [2, 2],
            pad: [0, 0],
            ..default
        },
        Case {
            in_shape: [2, 16, 9, 9],
            groups: 2,
            ..default
        },
        Case {
            in_shape: [2, 16, 9, 9],
            kernel: [1, 1],
            pad: [0, 0],
            groups: 4,
            ..default
        },
    ];

    for_each_parallel(pairs(&cases, &[false, true]), |(case, use_bias)| {
        let [batch, channels, in_h, in_w] = case.in_shape;
        let [kernel_h, kernel_w] = case.kernel;
        let out_channels = case.out_channels;
        let group_in = channels / case.groups;
        let out_size = |in_size: usize, dim: usize| {
            let extent = case.dilations[dim] * (case.kernel[dim] - 1) + 1;
            (in_size + 2 * case.pad[dim] - extent) / case.strides[dim] + 1
        };
        let window = Window {
            strides: case.strides,
            dilations: case.dilations,
            pad_start: case.pad,
            out_size: [out_size(in_h, 0), out_size(in_w, 1)],
        };

        let x_data = values(batch * channels * in_h * in_w, 1);
        let weights_shape = [out_channels, group_in, kernel_h, kernel_w];
        let weights_data = values(weights_shape.iter().product(), 2);
        let bias_data = values(out_channels, 3);
        let x = device.tensor(&x_data, &case.in_shape).unwrap();
        let weights = device.tensor(&weights_data, &weights_shape).unwrap();
        let bias = device.tensor(&bias_data, &[out_channels]).unwrap();

        let bias_data = use_bias.then_some(bias_data.as_slice());
        let expected = conv_reference(
            &x_data,
            case.in_shape,
            &weights_data,
            weights_shape,
            bias_data,
            &window,
        );
        for method in matmul_methods() {
            let result = eval(device, |enc| {
                set_matmul_method(enc, method);
                let bias = use_bias.then_some(&bias);
                enc.conv(&x, &weights, bias, case.groups, &window)
            });
            let diff = max_diff(&result.unwrap(), &expected);
            assert!(diff < 1e-4, "{case:?} {method:?} bias {use_bias}: {diff}");
        }
    });

    // The bias must have an element for each output channel.
    let x = device.tensor(&[1f32; 4], &[1, 1, 2, 2]).unwrap();
    let weights = device.tensor(&[1f32; 2], &[2, 1, 1, 1]).unwrap();
    let bias = device.tensor(&[1f32; 3], &[3]).unwrap();
    let window = Window {
        strides: [1, 1],
        dilations: [1, 1],
        pad_start: [0, 0],
        out_size: [2, 2],
    };
    let result = eval(device, |enc| {
        enc.conv(&x, &weights, Some(&bias), 1, &window)
    });
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

/// Test convolutions with 3x3 kernels, which can use a different algorithm to other sizes.
#[test]
fn test_conv_3x3() {
    let device = device();
    #[derive(Clone)]
    struct Case {
        in_shape: [usize; 4],
        out_channels: usize,
        pad: [usize; 2],
        out_size: [usize; 2],
    }

    let cases = [
        // This is large enough that tiles are processed in several chunks.
        Case {
            in_shape: [2, 32, 53, 50],
            out_channels: 48,
            pad: [1, 1],
            out_size: [53, 50],
        },
        Case {
            in_shape: [1, 64, 60, 61],
            out_channels: 40,
            pad: [0, 0],
            out_size: [58, 59],
        },
        // The padding is larger than the kernel, and different at the end.
        Case {
            in_shape: [3, 40, 30, 31],
            out_channels: 64,
            pad: [5, 0],
            out_size: [34, 32],
        },
    ];
    let options = [
        (false, UnaryOp::Identity),
        (true, UnaryOp::Identity),
        (true, UnaryOp::LeakyRelu { alpha: 0.1 }),
    ];
    for_each_parallel(pairs(&cases, &options), |(case, (use_bias, activation))| {
        let Case {
            in_shape,
            out_channels,
            pad,
            out_size,
        } = case;
        let in_channels = in_shape[1];
        let x = device
            .tensor(&values(in_shape.iter().product(), 1), &in_shape)
            .unwrap();
        let weights_data = values(out_channels * in_channels * 9, 2);
        let weights = device
            .tensor(&weights_data, &[out_channels, in_channels, 3, 3])
            .unwrap();
        let bias = device
            .tensor(&values(out_channels, 3), &[out_channels])
            .unwrap();
        // Add a column of zeros to the kernels, so that they have a different size but
        // produce the same result.
        let wide_data: Vec<f32> = weights_data
            .chunks(3)
            .flat_map(|row| [row[0], row[1], row[2], 0.])
            .collect();
        let wide_weights = device
            .tensor(&wide_data, &[out_channels, in_channels, 3, 4])
            .unwrap();
        let window = Window {
            strides: [1, 1],
            dilations: [1, 1],
            pad_start: pad,
            out_size,
        };
        let bias = use_bias.then_some(&bias);
        let conv = |weights: &Tensor| {
            let result = eval(device, |enc| {
                let y = enc.conv(&x, weights, bias, 1, &window)?;
                enc.unary_overwrite(activation, &y)
            });
            result.unwrap()
        };
        let diff = max_diff(&conv(&weights), &conv(&wide_weights));
        assert!(diff < 1e-3, "{in_shape:?} {activation:?}: {diff}");
    });
}

/// Test depthwise convolutions with a bias and activation.
#[test]
fn test_conv_depthwise() {
    let device = device();
    let (batch, channels) = (2, 5);
    // Kernel size, stride, padding and input size.
    for [kernel, stride, pad, in_h, in_w] in [
        [1, 1, 0, 4, 8],
        [3, 1, 1, 9, 14],
        [3, 1, 0, 3, 3],
        [3, 1, 4, 2, 5],
        [5, 1, 2, 11, 10],
        [7, 1, 3, 8, 9],
        [9, 1, 4, 10, 10],
        [3, 2, 1, 9, 10],
    ] {
        let x_data = values(batch * channels * in_h * in_w, 1);
        let weights_data = values(channels * kernel * kernel, 2);
        let bias_data = values(channels, 3);
        let x = device
            .tensor(&x_data, &[batch, channels, in_h, in_w])
            .unwrap();
        let weights = device
            .tensor(&weights_data, &[channels, 1, kernel, kernel])
            .unwrap();
        let bias = device.tensor(&bias_data, &[channels]).unwrap();
        let out_size = [in_h, in_w].map(|size| (size + 2 * pad - kernel) / stride + 1);
        let window = Window {
            strides: [stride; 2],
            dilations: [1, 1],
            pad_start: [pad; 2],
            out_size,
        };

        let mut expected = conv_reference(
            &x_data,
            [batch, channels, in_h, in_w],
            &weights_data,
            [channels, 1, kernel, kernel],
            Some(&bias_data),
            &window,
        );
        for x in expected.iter_mut().filter(|x| **x < 0.) {
            *x *= 0.1;
        }
        let result = eval(device, |enc| {
            let y = enc.conv(&x, &weights, Some(&bias), channels, &window)?;
            enc.unary_overwrite(UnaryOp::LeakyRelu { alpha: 0.1 }, &y)
        });
        check_values(
            &format!("depthwise {kernel} stride {stride}"),
            &result.unwrap(),
            &expected,
        );
    }
}

/// Test transposed convolutions.
#[test]
fn test_conv_transpose() {
    let device = device();
    #[derive(Clone)]
    struct Case {
        in_shape: [usize; 4],
        out_channels: usize,
        kernel: [usize; 2],
        strides: [usize; 2],
        pad: [usize; 2],
        /// Number of rows and columns to add to the end of the output.
        extra: [usize; 2],
    }
    let cases = [
        Case {
            in_shape: [2, 3, 5, 4],
            out_channels: 4,
            kernel: [3, 2],
            strides: [2, 1],
            pad: [1, 0],
            extra: [0, 0],
        },
        // The stride is larger than the kernel, and rows at the end have no inputs.
        Case {
            in_shape: [1, 2, 3, 3],
            out_channels: 3,
            kernel: [2, 1],
            strides: [3, 2],
            pad: [0, 0],
            extra: [5, 1],
        },
        Case {
            in_shape: [2, 4, 90, 50],
            out_channels: 16,
            kernel: [3, 3],
            strides: [2, 2],
            pad: [1, 1],
            extra: [1, 1],
        },
        Case {
            in_shape: [1, 3, 80, 40],
            out_channels: 12,
            kernel: [7, 4],
            strides: [1, 4],
            pad: [2, 0],
            extra: [0, 0],
        },
    ];
    for_each_parallel(pairs(&cases, &[false, true]), |(case, use_bias)| {
        let Case {
            in_shape,
            out_channels,
            kernel,
            strides,
            pad,
            extra,
        } = case;
        let [batch, in_channels, in_h, in_w] = in_shape;
        let out_size = [0, 1].map(|dim| {
            (in_shape[dim + 2] - 1) * strides[dim] + kernel[dim] - 2 * pad[dim] + extra[dim]
        });
        let window = Window {
            strides,
            dilations: [1, 1],
            pad_start: pad,
            out_size,
        };
        let weights_shape = [in_channels, out_channels, kernel[0], kernel[1]];
        let x_data = values(in_shape.iter().product(), 1);
        let weights_data = values(weights_shape.iter().product(), 2);
        let bias_data = values(out_channels, 3);
        let x = device.tensor(&x_data, &in_shape).unwrap();
        let weights = device.tensor(&weights_data, &weights_shape).unwrap();
        let bias = device.tensor(&bias_data, &[out_channels]).unwrap();

        let out_len = out_size[0] * out_size[1];
        let mut expected = vec![0.; batch * out_channels * out_len];
        if use_bias {
            for (i, x) in expected.iter_mut().enumerate() {
                *x = bias_data[i / out_len % out_channels];
            }
        }
        for (i, value) in x_data.iter().enumerate() {
            let (in_x, in_y) = (i % in_w, i / in_w % in_h);
            let (in_c, n) = (i / (in_h * in_w) % in_channels, i / (x_data.len() / batch));
            for k in 0..out_channels * kernel[0] * kernel[1] {
                let (kx, ky) = (k % kernel[1], k / kernel[1] % kernel[0]);
                let out_c = k / (kernel[0] * kernel[1]);
                let out_y = (in_y * strides[0] + ky).wrapping_sub(pad[0]);
                let out_x = (in_x * strides[1] + kx).wrapping_sub(pad[1]);
                if out_y < out_size[0] && out_x < out_size[1] {
                    let weight = weights_data[in_c * weights_data.len() / in_channels + k];
                    let image = n * out_channels + out_c;
                    expected[image * out_len + out_y * out_size[1] + out_x] += value * weight;
                }
            }
        }
        let result = eval(device, |enc| {
            enc.conv_transpose(&x, &weights, use_bias.then_some(&bias), &window)
        });
        let name = format!("conv_transpose {in_shape:?} bias {use_bias}");
        check_values(&name, &result.unwrap(), &expected);
    });
}
