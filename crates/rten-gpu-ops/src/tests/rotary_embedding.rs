//! Tests for rotary position embeddings.

use super::{check_values, device, eval, values};

#[test]
fn test_rotary_embedding() {
    let device = device();
    let (batch, seq_len, heads, size) = (2, 3, 4, 10);
    let data = values(batch * seq_len * heads * size, 1);
    // The heads are before the sequence in memory.
    let a = device
        .tensor(&data, &[batch, heads, seq_len, size])
        .unwrap()
        .permute(&[0, 2, 1, 3])
        .unwrap();
    // Some elements are not rotated, and the angles are the same for all batches.
    let pairs = 4;
    let angles = [2, 3].map(|seed| values(seq_len * pairs, seed));
    let [cos, sin] = [0, 1].map(|i| device.tensor(&angles[i], &[1, seq_len, pairs]).unwrap());

    for interleaved in [false, true] {
        let result = eval(device, |enc| {
            enc.rotary_embedding(&a, &cos, &sin, interleaved)
        });
        let mut expected = Vec::new();
        for i in 0..batch * seq_len * heads {
            let (item, step, head) = (i / (seq_len * heads), i / heads % seq_len, i % heads);
            let row = (item * heads + head) * seq_len + step;
            let mut row = data[row * size..][..size].to_vec();
            for pair in 0..pairs {
                let [first, second] = if interleaved {
                    [pair * 2, pair * 2 + 1]
                } else {
                    [pair, pair + pairs]
                };
                let [cos, sin] = [0, 1].map(|i| angles[i][step * pairs + pair]);
                let [x, y] = [row[first], row[second]];
                row[first] = x * cos - y * sin;
                row[second] = x * sin + y * cos;
            }
            expected.extend(row);
        }
        check_values("rotary_embedding", &result.unwrap(), &expected);
    }
}
