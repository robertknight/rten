//! Tests for sorting.

use super::{device, eval, eval_with_type, for_each_parallel, values};

/// Test finding the largest or smallest elements.
#[test]
fn test_top_k() {
    let device = device();
    let sizes = [(1, 1), (2, 1), (3, 3), (8, 5), (13, 13), (100, 7)];
    let cases = sizes
        .into_iter()
        .flat_map(|(size, k)| [false, true].map(|largest| (size, k, largest)));
    for_each_parallel(cases, |(size, k, largest)| {
        let rows = 3;
        // Round values so that some are equal. Adding zero removes negative zeros.
        let mut data = values(rows * size, 1);
        data.iter_mut().for_each(|x| *x = (*x * 4.).round() + 0.);
        // Use an input which is not contiguous.
        let transposed: Vec<f32> = (0..rows * size)
            .map(|i| data[(i % rows) * size + i / rows])
            .collect();
        let a = device.tensor(&transposed, &[size, rows]).unwrap();
        let a = a.permute(&[1, 0]).unwrap();

        let values = eval(device, |enc| Ok(enc.top_k(&a, k, largest)?[0].clone())).unwrap();
        let indices =
            eval_with_type::<i32>(device, |enc| Ok(enc.top_k(&a, k, largest)?[1].clone())).unwrap();

        let mut expected_indices = Vec::new();
        for row in data.chunks(size) {
            let mut order: Vec<usize> = (0..size).collect();
            // This is a stable sort, so equal elements are sorted by their index.
            order.sort_by(|&i, &j| {
                let order = row[i].total_cmp(&row[j]);
                if largest { order.reverse() } else { order }
            });
            expected_indices.extend(order[..k].iter().map(|i| *i as i32));
        }
        let expected: Vec<f32> = expected_indices
            .iter()
            .enumerate()
            .map(|(i, index)| data[i / k * size + *index as usize])
            .collect();
        assert_eq!(
            indices, expected_indices,
            "size {size} k {k} largest {largest}"
        );
        assert_eq!(values, expected, "size {size} k {k} largest {largest}");
    });
}
