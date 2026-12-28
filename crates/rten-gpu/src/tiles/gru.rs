//! Gated Recurrent Units.

use rten_tile::{Group, IndexedInput, Size, Tile};

use super::elementwise::{sigmoid, tanh};

/// Number of gates that a GRU has weights for.
const N_GATES: u32 = 3;

/// Compute the next state, given the products of the inputs and state with the weights.
///
/// See [`Encoder::gru`](crate::Encoder::gru).
pub fn gru_step<'g>(g: &'g Group, has_bias: bool) {
    let [size, batch, seq_len] = ["hidden_size", "batch", "seq_len"].map(|name| g.param(name));
    let grid = g.grid([size.into(), batch.into(), Size::LAUNCH]);
    let [unit, item, direction] = grid.coords();

    // Each row contains the values for all gates. The rows for the bias follow those for the
    // sequence.
    let n_inputs = seq_len * batch;
    let n_rows = if has_bias { n_inputs + 2 } else { n_inputs };
    let row_len = size * N_GATES;
    let gates = [N_GATES.into(), size.into()];
    let from_input = grid.indexed_input(
        "from_input",
        &[(unit, 1.into()), (direction, n_rows * row_len)],
        [[n_rows, row_len], gates],
    );
    let from_state: IndexedInput<f32, 1> = grid.indexed_input(
        "from_state",
        &[
            (unit, 1.into()),
            (item, row_len),
            (direction, batch * row_len),
        ],
        [gates],
    );
    let strides = [1.into(), size.into(), batch * size];
    let state = grid.input("state", strides);
    let out = grid.output("result", strides);

    grid.for_each(|c| {
        let step = g.size_value(g.param("step")).to_tile();
        // Bit `i` is set if direction `i` is reversed. There are at most two directions.
        let reverse_dirs = g.size_value(g.param("reverse_dirs")).to_tile();
        let is_first = direction.position(g).eq(0);
        let is_reversed = is_first
            .select::<u32>(reverse_dirs % 2, reverse_dirs / 2 % 2)
            .eq(1);
        let reversed_step = g.size_value(seq_len) - g.constant(1) - step;
        let time = is_reversed.select::<u32>(reversed_step, step);
        let row = time * g.size_value(batch) + item.position(g);

        let load = |row: Tile<'g, _>, gate: u32| {
            from_input.load_clamped([row, g.constant(gate).to_tile()])
        };
        let bias =
            |index: u32, gate| load(g.size_value(n_inputs) + (g.constant(index)).to_tile(), gate);
        let load_input = |gate| {
            let value = load(row, gate);
            if has_bias {
                value + bias(0, gate)
            } else {
                value
            }
        };
        let load_state = |gate: u32| {
            let value = from_state.load_clamped([g.constant(gate).to_tile()]);
            if has_bias {
                value + bias(1, gate)
            } else {
                value
            }
        };
        let update = sigmoid(load_input(0) + load_state(0));
        let reset = sigmoid(load_input(1) + load_state(1));
        let hidden = tanh(load_input(2) + reset * load_state(2));
        out.store(c, (1.0 - update) * hidden + update * state.load(c));
    });
}
