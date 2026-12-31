//! Tests for recurrent neural networks.

use std::sync::Mutex;

use rten_gpu::Tensor;

use super::{device, eval, for_each_parallel, max_diff, values};
use crate::{BinaryOp, Direction, RecurrentInputs};

/// Test recurrent operations.
#[test]
fn test_recurrent() {
    let device = device();
    let (seq_len, batch, input_size, hidden_size) = (6, 3, 5, 70);
    let input = values(seq_len * batch * input_size, 1);
    let x = device
        .tensor(&input, &[seq_len, batch, input_size])
        .unwrap();

    let cases = [false, true].into_iter().flat_map(|lstm| {
        [
            (Direction::Forward, &[false][..], false, false),
            (Direction::Forward, &[false], true, true),
            (Direction::Reverse, &[true], true, false),
            (Direction::Bidirectional, &[false, true], true, true),
        ]
        .map(|case| (lstm, case))
    });
    for_each_parallel(
        cases,
        |(lstm, (direction, reverse, use_bias, use_initial))| {
            let n_gates = if lstm { 4 } else { 3 };
            let n_dirs = reverse.len();
            // Weights are scaled so that gates aren't saturated.
            let param = |shape: &[usize], seed| {
                let mut data = values(shape.iter().product(), seed);
                data.iter_mut().for_each(|x| *x *= 0.1);
                let tensor = device.tensor(&data, shape).unwrap();
                (data, tensor)
            };
            let (w_data, w) = param(&[n_dirs, n_gates * hidden_size, input_size], 2);
            let (r_data, r) = param(&[n_dirs, n_gates * hidden_size, hidden_size], 3);
            let (b_data, b) = param(&[n_dirs, 2 * n_gates * hidden_size], 4);
            let (h_data, h) = param(&[n_dirs, batch, hidden_size], 5);
            let (c_data, c) = param(&[n_dirs, batch, hidden_size], 6);
            let last_cell = Mutex::new(Vec::new());
            let result = eval(device, |enc| {
                let inputs = RecurrentInputs {
                    direction,
                    input: &x,
                    weights: &w,
                    recurrent_weights: &r,
                    bias: use_bias.then_some(&b),
                    initial_hidden: use_initial.then_some(&h),
                };
                let [hidden_seq, last_hidden] = if lstm {
                    let [hidden_seq, last_hidden, cell] =
                        enc.lstm(inputs, use_initial.then_some(&c))?;
                    enc.read(&cell, &mut last_cell.lock().unwrap())?;
                    [hidden_seq, last_hidden]
                } else {
                    enc.gru(inputs)?
                };
                // Check that the last state matches the sequence.
                let last: Vec<Tensor> = reverse
                    .iter()
                    .enumerate()
                    .map(|(dir, reverse)| {
                        let step = if *reverse { 0 } else { seq_len - 1 };
                        let state = hidden_seq.slice(0, step, step + 1)?.squeeze(0)?;
                        state.slice(0, dir, dir + 1)
                    })
                    .collect::<Result<_, _>>()?;
                let last = enc.concat(&last, 0)?;
                let diff = enc.binary(BinaryOp::Sub, &last, &last_hidden)?;
                let mut diffs: Vec<f32> = Vec::new();
                enc.read(&diff, &mut diffs)?;
                assert_eq!(diffs, vec![0.; last_hidden.len()]);
                Ok(hidden_seq)
            })
            .unwrap();

            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            let sigmoid = |x: f32| 1. / (1. + (-x).exp());
            let mut expected_cell = Vec::new();
            let mut expected = vec![0.; seq_len * n_dirs * batch * hidden_size];
            for (dir, reverse) in reverse.iter().enumerate() {
                for item in 0..batch {
                    let mut state = vec![0.; hidden_size];
                    let mut cell = vec![0.; hidden_size];
                    if use_initial {
                        let start = (dir * batch + item) * hidden_size;
                        state.copy_from_slice(&h_data[start..][..hidden_size]);
                        cell.copy_from_slice(&c_data[start..][..hidden_size]);
                    }
                    for step in 0..seq_len {
                        let time = if *reverse { seq_len - 1 - step } else { step };
                        let x = &input[(time * batch + item) * input_size..][..input_size];
                        let next = (0..hidden_size).map(|i| {
                            // Compute the terms from the input and previous state.
                            let gate = |gate: usize| {
                                let row = (dir * n_gates + gate) * hidden_size + i;
                                let mut from_x = dot(x, &w_data[row * input_size..]);
                                let mut from_state = dot(&state, &r_data[row * hidden_size..]);
                                if use_bias {
                                    let row = (dir * 2 * n_gates + gate) * hidden_size + i;
                                    from_x += b_data[row];
                                    from_state += b_data[row + n_gates * hidden_size];
                                }
                                (from_x, from_state)
                            };
                            if lstm {
                                let [input, output, forget, candidate] =
                                    [0, 1, 2, 3].map(|index| {
                                        let (from_x, from_state) = gate(index);
                                        from_x + from_state
                                    });
                                let next_cell =
                                    sigmoid(forget) * cell[i] + sigmoid(input) * candidate.tanh();
                                return (sigmoid(output) * next_cell.tanh(), next_cell);
                            }
                            let update = gate(0);
                            let update = sigmoid(update.0 + update.1);
                            let reset = gate(1);
                            let reset = sigmoid(reset.0 + reset.1);
                            let candidate = gate(2);
                            let candidate = (candidate.0 + reset * candidate.1).tanh();
                            ((1. - update) * candidate + update * state[i], 0.)
                        });
                        (state, cell) = next.collect();
                        let start = ((time * n_dirs + dir) * batch + item) * hidden_size;
                        expected[start..][..hidden_size].copy_from_slice(&state);
                    }
                    expected_cell.extend(cell);
                }
            }
            assert!(max_diff(&result, &expected) < 1e-5);
            if lstm {
                assert!(max_diff(&last_cell.into_inner().unwrap(), &expected_cell) < 1e-5);
            }
        },
    );
}
