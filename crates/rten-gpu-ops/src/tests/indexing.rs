//! Tests for indexing, and for joining tensors.

use rten_gpu::GpuError;

use super::{device, eval, values};
use crate::UnaryOp;

/// Test operations on rows and columns.
#[test]
fn test_gather_and_concat() {
    let device = device();
    let a = device.tensor(&[0f32, 1., 2., 3., 4., 5.], &[3, 2]).unwrap();
    let result = eval(device, |enc| {
        let rows = enc.gather(&a, 0, &[2, 0], &[2])?;
        let negated = enc.unary(UnaryOp::Neg, &rows)?;
        enc.concat(&[rows, negated], 1)
    });
    assert_eq!(result.unwrap(), [4., 5., -4., -5., 0., 1., 0., -1.]);

    // Joining one tensor with empty ones returns its elements.
    let empty = a.slice(0, 0, 0).unwrap();
    let result = eval(device, |enc| enc.concat(&[empty, a.clone()], 0));
    assert_eq!(result.unwrap(), [0., 1., 2., 3., 4., 5.]);

    let shape = [2, 3, 4];
    let data = values(24, 1);
    let a = device.tensor(&data, &shape).unwrap();
    for dim in 0..3 {
        let last = shape[dim] as i32 - 1;
        let indices = [last, 0, 1, last];
        let result = eval(device, |enc| {
            let result = enc.gather(&a, dim, &indices, &[2, 2])?;
            assert_eq!(result.ndim(), 4);
            Ok(result)
        });
        let outer: usize = shape[..dim].iter().product();
        let inner: usize = shape[dim + 1..].iter().product();
        let mut expected = Vec::new();
        for i in 0..outer {
            for index in indices {
                let start = (i * shape[dim] + index as usize) * inner;
                expected.extend(&data[start..start + inner]);
            }
        }
        assert_eq!(result.unwrap(), expected, "dim {dim}");
    }

    // Nothing can be selected from an empty dimension.
    let empty = a.slice(1, 0, 0).unwrap();
    let result = eval(device, |enc| enc.gather(&empty, 1, &[], &[0]));
    assert_eq!(result.unwrap(), []);

    for index in [2, -1] {
        let result = eval(device, |enc| enc.gather(&a, 0, &[0, index], &[2]));
        assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
    }
}

#[test]
fn test_gather_elements() {
    let device = device();
    let shape = [4, 5, 6];
    let data = values(120, 1);
    let a = device.tensor(&data, &shape).unwrap();
    // The indices are smaller than the input in the other dimensions.
    let index_shape = [3, 4, 5];
    for dim in 0..3 {
        let size = shape[dim] as i32;
        let indices: Vec<i32> = (0..60).map(|i| i * 7 % (size * 2) - size).collect();
        let index_tensor = device.tensor(&indices, &index_shape).unwrap();
        let result = eval(device, |enc| enc.gather_elements(&a, &index_tensor, dim)).unwrap();
        let expected: Vec<f32> = (0..60)
            .map(|i| {
                let mut position = [i / 20, i / 5 % 4, i % 5];
                position[dim] = indices[i].rem_euclid(size) as usize;
                data[(position[0] * 5 + position[1]) * 6 + position[2]]
            })
            .collect();
        assert_eq!(result, expected, "dimension {dim}");
    }

    let indices = device.tensor(&[0], &[1, 1, 1]).unwrap();
    let empty = a.slice(1, 0, 0).unwrap();
    let result = eval(device, |enc| enc.gather_elements(&empty, &indices, 1));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

#[test]
fn test_scatter_elements() {
    let device = device();
    let shape = [4, 5, 6];
    let data = values(120, 1);
    let a = device.tensor(&data, &shape).unwrap();
    // The indices are smaller than the input in the other dimensions.
    let index_shape = [3, 4, 5];
    let updates = values(60, 2);
    let update_tensor = device.tensor(&updates, &index_shape).unwrap();
    for dim in 0..3 {
        let size = shape[dim] as i32;
        // Some indices are negative or out of range.
        let indices: Vec<i32> = (0..60)
            .map(|i| {
                let position = [i / 20, i / 5 % 4, i % 5];
                let index = (position[dim] * 2 + position[(dim + 1) % 3]) % (size + 1);
                if i % 2 == 0 { index } else { index - size - 1 }
            })
            .collect();
        let index_tensor = device.tensor(&indices, &index_shape).unwrap();
        let result = eval(device, |enc| {
            enc.scatter_elements(&a, &index_tensor, &update_tensor, dim)
        })
        .unwrap();

        // Several updates can have the same index, so the result can be any of them.
        let mut expected: Vec<Vec<f32>> = vec![Vec::new(); data.len()];
        for (i, (&index, &update)) in indices.iter().zip(&updates).enumerate() {
            let index = if index < 0 { index + size } else { index };
            if (0..size).contains(&index) {
                let mut position = [i / 20, i / 5 % 4, i % 5];
                position[dim] = index as usize;
                expected[(position[0] * 5 + position[1]) * 6 + position[2]].push(update);
            }
        }
        for (i, (value, updates)) in result.iter().zip(&expected).enumerate() {
            let is_expected = if updates.is_empty() {
                *value == data[i]
            } else {
                updates.contains(value)
            };
            assert!(is_expected, "dimension {dim} index {i}: {value}");
        }
    }

    // Inputs which are not contiguous.
    let a = device.tensor(&[1f32, 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let a = a.permute(&[1, 0]).unwrap();
    let indices = device.tensor(&[1, 0, 0, 1], &[2, 2]).unwrap();
    let indices = indices.permute(&[1, 0]).unwrap();
    let updates = device.tensor(&[10f32, 20., 30., 40.], &[2, 2]).unwrap();
    let updates = updates.permute(&[1, 0]).unwrap();
    let result = eval(device, |enc| {
        enc.scatter_elements(&a, &indices, &updates, 1)
    })
    .unwrap();
    assert_eq!(result, [30., 10., 20., 40., 3., 6.]);

    // There are no updates.
    let [no_indices, no_updates] = [&indices, &updates].map(|x| x.slice(0, 0, 0).unwrap());
    let result = eval(device, |enc| {
        enc.scatter_elements(&a, &no_indices, &no_updates, 1)
    })
    .unwrap();
    assert_eq!(result, [1., 4., 2., 5., 3., 6.]);

    // The indices are larger than the input, the dimension is invalid, or the shapes of the indices
    // and updates are different.
    for (a, updates, dim) in [
        (&a.slice(0, 0, 1).unwrap(), &updates, 1),
        (&a, &updates, 2),
        (&a, &no_updates, 1),
    ] {
        let result = eval(device, |enc| {
            enc.scatter_elements(a, &indices, updates, dim)
        });
        assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
    }
}

#[test]
fn test_scatter_nd() {
    let device = device();
    let shape = [3, 4, 5];
    let data = values(60, 1);
    let a = device.tensor(&data, &shape).unwrap();

    struct Case<'a> {
        /// Outer dimensions of the indices.
        outer_shape: &'a [usize],
        index_len: usize,
        indices: &'a [i32],
    }
    let cases = [
        Case {
            outer_shape: &[2],
            index_len: 1,
            indices: &[2, -3],
        },
        Case {
            outer_shape: &[2, 2],
            index_len: 2,
            indices: &[0, 1, 2, -1, -2, 0, 1, 3],
        },
        Case {
            outer_shape: &[3],
            index_len: 3,
            indices: &[0, 0, 0, 1, -1, 2, 2, 3, 4],
        },
        // Indices where one position is out of range.
        Case {
            outer_shape: &[5],
            index_len: 2,
            indices: &[3, 0, 0, 4, -4, 0, 0, -5, 1, 1],
        },
        Case {
            outer_shape: &[],
            index_len: 1,
            indices: &[1],
        },
        Case {
            outer_shape: &[0],
            index_len: 2,
            indices: &[],
        },
    ];
    for Case {
        outer_shape,
        index_len,
        indices,
    } in cases
    {
        let index_shape = [outer_shape, &[index_len]].concat();
        let index_tensor = device.tensor(indices, &index_shape).unwrap();
        let update_shape = [outer_shape, &shape[index_len..]].concat();
        let updates = values(update_shape.iter().product(), 2);
        let update_tensor = device.tensor(&updates, &update_shape).unwrap();
        let result = eval(device, |enc| {
            enc.scatter_nd(&a, &index_tensor, &update_tensor)
        })
        .unwrap();

        let mut expected = data.clone();
        let slice_len: usize = shape[index_len..].iter().product();
        for (i, index) in indices.chunks(index_len).enumerate() {
            let mut start = Some(0);
            for (index, size) in index.iter().zip(shape) {
                let size = size as i32;
                let position = if *index < 0 { index + size } else { *index };
                start = start
                    .filter(|_| (0..size).contains(&position))
                    .map(|start| start * size as usize + position as usize);
            }
            if let Some(start) = start {
                expected[start * slice_len..][..slice_len]
                    .copy_from_slice(&updates[i * slice_len..][..slice_len]);
            }
        }
        assert_eq!(result, expected, "indices {indices:?}");
    }

    // Inputs which are not contiguous.
    let a = device.tensor(&[1f32, 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let a = a.permute(&[1, 0]).unwrap();
    let indices = device.tensor(&[2, 0], &[2, 1]).unwrap();
    let updates = device.tensor(&[10f32, 20., 30., 40.], &[2, 2]).unwrap();
    let updates = updates.permute(&[1, 0]).unwrap();
    let result = eval(device, |enc| enc.scatter_nd(&a, &indices, &updates)).unwrap();
    assert_eq!(result, [20., 40., 2., 5., 10., 30.]);

    // Several threads store to the same elements.
    let n_updates = 10_000;
    let a = device.tensor(&[0f32; 4], &[4]).unwrap();
    let indices: Vec<i32> = (0..n_updates).map(|i| i % 2).collect();
    let indices = device.tensor(&indices, &[n_updates as usize, 1]).unwrap();
    let updates: Vec<f32> = (0..n_updates).map(|i| (i + 1) as f32).collect();
    let updates = device.tensor(&updates, &[n_updates as usize]).unwrap();
    let result = eval(device, |enc| enc.scatter_nd(&a, &indices, &updates)).unwrap();
    let is_update = |value: f32, remainder: f32| {
        (1.0..=n_updates as f32).contains(&value) && value % 2. == remainder
    };
    assert!(
        is_update(result[0], 1.) && is_update(result[1], 0.),
        "{result:?}"
    );
    assert_eq!(result[2..], [0.; 2]);

    // The shape of the updates doesn't match.
    let result = eval(device, |enc| enc.scatter_nd(&a, &indices, &a));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

#[test]
fn test_reverse_sequence() {
    let device = device();
    let (batch, seq_len, item_len) = (3, 4, 2);
    let data = values(batch * seq_len * item_len, 1);
    let lengths = [0, 3, 4];
    for transpose in [false, true] {
        let shape = if transpose {
            [seq_len, batch, item_len]
        } else {
            [batch, seq_len, item_len]
        };
        let mut a = device.tensor(&data, &shape).unwrap();
        if transpose {
            a = a.permute(&[1, 0, 2]).unwrap();
        }
        let result = eval(device, |enc| enc.reverse_sequence(&a, &lengths)).unwrap();
        let expected: Vec<f32> = (0..data.len())
            .map(|i| {
                let (item, time, element) = (i / 8, i / 2 % 4, i % 2);
                let len = lengths[item] as usize;
                let time = if time < len { len - 1 - time } else { time };
                let row = if transpose {
                    time * batch + item
                } else {
                    item * seq_len + time
                };
                data[row * item_len + element]
            })
            .collect();
        assert_eq!(result, expected, "transpose {transpose}");
    }
    let a = device.tensor(&data, &[batch, seq_len, item_len]).unwrap();
    let result = eval(device, |enc| enc.reverse_sequence(&a, &[1, 2, 5]));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}
