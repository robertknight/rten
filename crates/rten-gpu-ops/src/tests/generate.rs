//! Tests for operations which generate tensors.

use super::{device, eval, values};

#[test]
fn test_triangle_and_eye() {
    let device = device();
    let shape = [2, 3, 4];
    let data = values(24, 1);
    let a = device.tensor(&data, &shape).unwrap();
    for k in [i32::MIN, -3, -2, -1, 0, 1, 3, 4, i32::MAX] {
        let distance = |i: usize| (i % 4) as i64 - (i / 4 % 3) as i64 - i64::from(k);
        for upper in [false, true] {
            let result = eval(device, |enc| enc.triangle(&a, k, upper, 0.5)).unwrap();
            let keep = |i| {
                if upper {
                    distance(i) >= 0
                } else {
                    distance(i) <= 0
                }
            };
            let expected: Vec<f32> = (0..data.len())
                .map(|i| if keep(i) { data[i] } else { 0.5 })
                .collect();
            assert_eq!(result, expected, "k {k} upper {upper}");

            let value = f32::NEG_INFINITY;
            let result = eval(device, |enc| enc.fill_triangle([3, 4], k, upper, value)).unwrap();
            let expected: Vec<f32> = (0..12).map(|i| if keep(i) { value } else { 0. }).collect();
            assert_eq!(result, expected, "k {k} upper {upper}");
        }
        let result = eval(device, |enc| enc.eye([3, 4], k)).unwrap();
        let expected: Vec<f32> = (0..12).map(|i| f32::from(distance(i) == 0)).collect();
        assert_eq!(result, expected, "k {k}");
    }
}

#[test]
fn test_range() {
    let result = eval(device(), |enc| enc.range(1.5, -0.25, 1000)).unwrap();
    let expected: Vec<f32> = (0..1000).map(|i| 1.5 - i as f32 * 0.25).collect();
    assert_eq!(result, expected);
}

#[test]
fn test_one_hot() {
    let device = device();
    let indices = device.tensor(&[0, 2, -1, 3, -4], &[5]).unwrap();
    let result = eval(device, |enc| enc.one_hot(&indices, 3, 5., -1.)).unwrap();
    let expected = [
        [5., -1., -1.],
        [-1., -1., 5.],
        [-1., -1., 5.],
        [-1., -1., -1.],
        [-1., -1., -1.],
    ];
    assert_eq!(result, expected.as_flattened());
}
