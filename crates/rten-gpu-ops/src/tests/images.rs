//! Tests for sliding windows and resampling of images.

use rten_gpu::GpuError;

use super::{check_values, device, eval, values};
use crate::{Interpolation, PoolOp, ResizeAxis, Window};

/// Test operations which apply a sliding window to an image.
#[test]
fn test_windows() {
    let device = device();
    let (batch, channels, in_h, in_w) = (2, 3, 9, 11);
    let data = values(batch * channels * in_h * in_w, 1);
    let a = device
        .tensor(&data, &[batch, channels, in_h, in_w])
        .unwrap();
    let pixel = |image: usize, y: isize, x: isize| {
        let is_inside = (0..in_h as isize).contains(&y) && (0..in_w as isize).contains(&x);
        is_inside.then(|| data[(image * in_h + y as usize) * in_w + x as usize])
    };

    // Computes an output element, given its image's index and the indices and values
    // of the elements in the window.
    type ComputeOutput<'a> = dyn Fn(usize, &[(usize, f32)]) -> f32 + 'a;

    struct Case {
        kernel: [usize; 2],
        strides: [usize; 2],
        dilations: [usize; 2],
        pad: usize,
    }
    let cases = [
        Case {
            kernel: [1, 1],
            strides: [1, 1],
            dilations: [1, 1],
            pad: 0,
        },
        Case {
            kernel: [3, 2],
            strides: [2, 1],
            dilations: [1, 1],
            pad: 1,
        },
        Case {
            kernel: [2, 3],
            strides: [1, 2],
            dilations: [3, 2],
            pad: 2,
        },
    ];
    for case in cases {
        let Case {
            kernel,
            strides,
            dilations,
            pad,
        } = case;
        let out_size = |in_size: usize, dim: usize| {
            (in_size + 2 * pad - dilations[dim] * (kernel[dim] - 1) - 1) / strides[dim] + 1
        };
        let window = Window {
            strides,
            dilations,
            pad_start: [pad; 2],
            out_size: [out_size(in_h, 0), out_size(in_w, 1)],
        };

        // Call `compute` for each output, with the elements of the window that are
        // inside the input and their indices in the kernel.
        let expected = |images: Vec<usize>, compute: &ComputeOutput| {
            let mut result = Vec::new();
            for (out_index, image) in images.into_iter().enumerate() {
                for out_y in 0..window.out_size[0] {
                    for out_x in 0..window.out_size[1] {
                        let mut elements = Vec::new();
                        for k in 0..kernel[0] * kernel[1] {
                            let y = out_y * strides[0] + k / kernel[1] * dilations[0];
                            let x = out_x * strides[1] + k % kernel[1] * dilations[1];
                            let (y, x) = (y as isize - pad as isize, x as isize - pad as isize);
                            elements.extend(pixel(image, y, x).map(|value| (k, value)));
                        }
                        result.push(compute(out_index, &elements));
                    }
                }
            }
            result
        };

        if dilations == [1, 1] {
            let images: Vec<usize> = (0..batch * channels).collect();
            for op in PoolOp::ALL {
                let result = eval(device, |enc| enc.pool(op, &a, kernel, &window)).unwrap();
                let expected = expected(images.clone(), &|_, elements| {
                    let values = elements.iter().map(|(_, value)| *value);
                    match op {
                        PoolOp::Max => values.fold(f32::NEG_INFINITY, f32::max),
                        PoolOp::Average => values.sum::<f32>() / elements.len() as f32,
                        PoolOp::AverageWithPadding => {
                            values.sum::<f32>() / (kernel[0] * kernel[1]) as f32
                        }
                    }
                });
                check_values(&format!("{op:?} {kernel:?}"), &result, &expected);
            }
        }

        // Depthwise convolution with two outputs for each input channel.
        let out_channels = channels * 2;
        let kernel_len = kernel[0] * kernel[1];
        let weights_data = values(out_channels * kernel_len, 2);
        let weights = device
            .tensor(&weights_data, &[out_channels, 1, kernel[0], kernel[1]])
            .unwrap();
        let result = eval(device, |enc| {
            enc.conv(&a, &weights, None, channels, &window)
        })
        .unwrap();
        let images = (0..batch * out_channels).map(|i| i / 2).collect();
        let expected = expected(images, &|out_index, elements| {
            let weights = &weights_data[out_index % out_channels * kernel_len..];
            elements.iter().map(|(k, value)| weights[*k] * value).sum()
        });
        check_values(&format!("depthwise {kernel:?}"), &result, &expected);
    }
}

/// Test sampling images at positions which are given by a grid.
#[test]
fn test_grid_sample() {
    let device = device();
    let [batch, channels, in_h, in_w] = [2, 3, 6, 9];
    let [out_h, out_w] = [7, 5];
    let x_data = values(batch * channels * in_h * in_w, 1);
    // Include coordinates that are partly or completely outside the image.
    let mut coords_data: Vec<f32> = values(batch * out_h * out_w * 2, 2)
        .into_iter()
        .map(|x| x * 1.5)
        .collect();
    let special = [-1., 1., 0., -1e30, 1e30, f32::INFINITY, f32::NEG_INFINITY];
    for (i, value) in special.into_iter().enumerate() {
        coords_data[i * 3] = value;
    }
    let x = device
        .tensor(&x_data, &[batch, channels, in_h, in_w])
        .unwrap();
    let coords = device
        .tensor(&coords_data, &[batch, out_h, out_w, 2])
        .unwrap();

    for align_corners in [false, true] {
        let result = eval(device, |enc| enc.grid_sample(&x, &coords, align_corners)).unwrap();
        let mut expected = Vec::new();
        for image in 0..batch * channels {
            let pixel = |y: f32, x: f32| {
                let is_inside = (0. ..in_h as f32).contains(&y) && (0. ..in_w as f32).contains(&x);
                let index = (image * in_h + y as usize) * in_w + x as usize;
                if is_inside { x_data[index] } else { 0. }
            };
            for i in 0..out_h * out_w {
                let coord = (image / channels * out_h * out_w + i) * 2;
                let position = |coord: f32, size: usize| {
                    let position = if align_corners {
                        (coord + 1.) / 2. * (size - 1) as f32
                    } else {
                        (coord + 1.) / 2. * size as f32 - 0.5
                    };
                    position.clamp(-10., 100.)
                };
                let x = position(coords_data[coord], in_w);
                let y = position(coords_data[coord + 1], in_h);
                let (x0, y0) = (x.floor(), y.floor());
                let (weight_x, weight_y) = (x - x0, y - y0);
                let row = |y| pixel(y, x0) * (1. - weight_x) + pixel(y, x0 + 1.) * weight_x;
                expected.push(row(y0) * (1. - weight_y) + row(y0 + 1.) * weight_y);
            }
        }
        check_values(
            &format!("align_corners {align_corners}"),
            &result,
            &expected,
        );
    }

    // The result for NaNs is not specified, but this must not read outside the input.
    let nans = device
        .tensor(&[f32::NAN; 2 * 4 * 2], &[2, 1, 4, 2])
        .unwrap();
    eval(device, |enc| enc.grid_sample(&x, &nans, false)).unwrap();

    // All pixels are outside an empty image.
    let empty = device.tensor::<f32>(&[], &[2, 1, 0, 3]).unwrap();
    let result = eval(device, |enc| enc.grid_sample(&empty, &coords, true)).unwrap();
    assert_eq!(result, vec![0.; batch * out_h * out_w]);

    let result = eval(device, |enc| enc.grid_sample(&x, &x, false));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

#[test]
fn test_resize() {
    let device = device();
    let axis = |out_size, scale, offset| ResizeAxis {
        out_size,
        scale,
        offset,
    };
    let cases = [
        // Enlarge, with coordinates that are clamped at both ends.
        ([5, 7], [axis(10, 0.5, -0.25), axis(21, 1. / 3., -1. / 3.)]),
        // Shrink one dimension and enlarge the other.
        ([9, 4], [axis(3, 3., 1.), axis(7, 0.5, 0.)]),
        ([1, 1], [axis(3, 1., -2.), axis(2, 1., 0.)]),
        ([3, 2], [axis(0, 1., 0.), axis(2, 1., 0.)]),
    ];
    let [batch, channels] = [2, 3];
    for ([in_h, in_w], axes) in cases {
        let data = values(batch * channels * in_h * in_w, 1);
        // Transpose the input to test one that isn't contiguous.
        let x = device
            .tensor(&data, &[channels, batch, in_h, in_w])
            .and_then(|x| x.permute(&[1, 0, 2, 3]))
            .unwrap();

        // Return the indices of the elements to combine, and their weights.
        let linear = |axis: ResizeAxis, i: usize, in_size: usize| {
            let coord = (i as f32 * axis.scale + axis.offset).clamp(0., (in_size - 1) as f32);
            let start = coord as usize;
            let end = (start + 1).min(in_size - 1);
            vec![(start, 1. - coord.fract()), (end, coord.fract())]
        };
        let coeff = -0.6;
        let cubic = |axis: ResizeAxis, i: usize, in_size: usize| {
            let coord = i as f32 * axis.scale + axis.offset;
            let start = coord.floor() as i32;
            (start - 1..=start + 2)
                .map(|pos| {
                    let dist = (coord - pos as f32).abs();
                    let weight = if dist <= 1. {
                        (coeff + 2.) * dist.powi(3) - (coeff + 3.) * dist.powi(2) + 1.
                    } else {
                        coeff * (dist.powi(3) - 5. * dist.powi(2) + 8. * dist - 4.)
                    };
                    (pos.clamp(0, in_size as i32 - 1) as usize, weight)
                })
                .collect()
        };
        type Samples<'a> = &'a dyn Fn(ResizeAxis, usize, usize) -> Vec<(usize, f32)>;
        let modes: [(Interpolation, Samples); 2] = [
            (Interpolation::Linear, &linear),
            (Interpolation::Cubic { coeff }, &cubic),
        ];
        for (interpolation, samples) in modes {
            let result = eval(device, |enc| enc.resize(&x, axes, interpolation)).unwrap();
            let mut expected = Vec::new();
            for image in 0..batch * channels {
                let image = image % channels * batch + image / channels;
                for y in 0..axes[0].out_size {
                    for x in 0..axes[1].out_size {
                        let mut sum = 0.;
                        for (in_y, weight_y) in samples(axes[0], y, in_h) {
                            for (in_x, weight_x) in samples(axes[1], x, in_w) {
                                let value = data[(image * in_h + in_y) * in_w + in_x];
                                sum += value * weight_y * weight_x;
                            }
                        }
                        expected.push(sum);
                    }
                }
            }
            let name = format!("{in_h}x{in_w} {axes:?} {interpolation:?}");
            check_values(&name, &result, &expected);
        }
    }

    let x = device.tensor(&[1f32; 4], &[1, 1, 2, 2]).unwrap();
    let empty = device.tensor::<f32>(&[], &[1, 1, 0, 2]).unwrap();
    let valid = axis(2, 1., 0.);
    for (x, axes) in [
        (&x, [axis(2, f32::NAN, 0.), valid]),
        (&x, [valid, axis(2, 1., f32::INFINITY)]),
        (&empty, [valid, valid]),
    ] {
        let result = eval(device, |enc| enc.resize(x, axes, Interpolation::Linear));
        assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
    }
}
