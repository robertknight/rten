//! Tests for reductions and cumulative sums.

use rten_gpu::{DataType, GpuError};

use super::{device, eval, eval_with_type, for_each_parallel, values};

#[test]
fn test_arg_max() {
    let device = device();
    // The last length uses several subgroups.
    for len in [1, 31, 70, 600, 3000] {
        // Each row contains its highest value twice, except for the last one.
        let positions = [0, len / 3, len / 2, len - 1];
        let mut data = values(positions.len() * len, 1);
        for (row, position) in data.chunks_exact_mut(len).zip(positions) {
            row[position] = 2.;
            row[(position + len / 4).min(len - 1)] = 2.;
        }
        // Rows which contain negative infinities.
        let mut masked = vec![f32::NEG_INFINITY; len * 2];
        masked[len - 1] = -5.;
        data.extend(masked);
        let n_rows = positions.len() + 2;

        let a = device.tensor(&data, &[n_rows, len]).unwrap();
        let result: Vec<i32> = eval_with_type(device, |enc| {
            let result = enc.arg_max(&a, false)?;
            assert_eq!(result.dtype(), DataType::Int32);
            assert_eq!(result.shape(), [n_rows]);
            Ok(result)
        })
        .unwrap();
        let expected = positions.into_iter().chain([len - 1, 0]);
        let expected: Vec<i32> = expected.map(|position| position as i32).collect();
        assert_eq!(result, expected, "length {len}");

        let negated: Vec<f32> = data.iter().map(|x| -x).collect();
        let a = device.tensor(&negated, &[n_rows, len]).unwrap();
        let result: Vec<i32> = eval_with_type(device, |enc| enc.arg_max(&a, true)).unwrap();
        assert_eq!(result, expected, "minimum, length {len}");
    }

    for shape in [&[2, 0][..], &[]] {
        let a = device
            .tensor(&vec![0.; shape.iter().product()], shape)
            .unwrap();
        let result = eval_with_type::<i32>(device, |enc| enc.arg_max(&a, false));
        assert!(result.is_err(), "{shape:?}");
    }
}

#[test]
fn test_cum_sum() {
    let device = device();
    // These need different numbers of steps.
    let lens = [1, 2, 16, 17, 256, 257];
    let cases = lens.into_iter().flat_map(|len| {
        [[2, 3, len], [2, len, 3], [len, 2, 3]]
            .into_iter()
            .enumerate()
            .map(move |(i, shape)| (shape, 2 - i))
    });
    for_each_parallel(cases, |(shape, dim)| {
        // Use integers so that the order of additions doesn't affect the result.
        let n_elements = shape.iter().product();
        let data: Vec<f32> = (0..n_elements).map(|i| (i * 7 % 11) as f32 - 4.).collect();
        let a = device.tensor(&data, &shape).unwrap();
        let (len, stride) = (shape[dim], shape[dim + 1..].iter().product::<usize>());

        for exclusive in [false, true] {
            for reverse in [false, true] {
                let result = eval(device, |enc| enc.cum_sum(&a, dim, exclusive, reverse)).unwrap();
                let expected: Vec<f32> = (0..n_elements)
                    .map(|i| {
                        let position = i / stride % len;
                        let start = i - position * stride;
                        (0..len)
                            .filter(|&other| {
                                let is_before = if reverse {
                                    other > position
                                } else {
                                    other < position
                                };
                                is_before || (other == position && !exclusive)
                            })
                            .map(|other| data[start + other * stride])
                            .sum()
                    })
                    .collect();
                assert_eq!(
                    result, expected,
                    "shape {shape:?} dim {dim} exclusive {exclusive} reverse {reverse}"
                );
            }
        }
    });

    // Input which is not contiguous.
    let a = device.tensor(&[1f32, 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let transposed = a.permute(&[1, 0]).unwrap();
    let result = eval(device, |enc| enc.cum_sum(&transposed, 0, false, false)).unwrap();
    assert_eq!(result, [1., 4., 3., 9., 6., 15.]);

    let empty = device.tensor::<f32>(&[], &[2, 0]).unwrap();
    let result = eval(device, |enc| enc.cum_sum(&empty, 1, false, false)).unwrap();
    assert_eq!(result, []);

    let result = eval(device, |enc| enc.cum_sum(&a, 2, false, false));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}
