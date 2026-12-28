//! Gated Recurrent Units.

use rten_gpu::{TileOp, params};
use rten_tile::{IndexedInput, Recorder, Size, Tile};

use super::elementwise::sigmoid;

params! {
    /// Parameters for one time step of a GRU.
    pub(crate) struct GruParams {
        pub seq_len: u32,
        pub batch: u32,
        pub hidden_size: u32,

        /// Number of steps before this one.
        pub step: u32,

        /// Bit `i` is set if direction `i` processes the sequence in reverse.
        pub reverse_dirs: u32,
    }
}

/// Number of gates that a GRU has weights for.
const N_GATES: u32 = 3;

/// Compute the next state, given the products of the inputs and state with the weights.
///
/// See [`OpEncoder::gru`](crate::OpEncoder::gru).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GruStep {
    pub has_bias: bool,
}

impl TileOp for GruStep {
    const NAME: &'static str = "gru_step";
    type Params = GruParams;

    fn record<'r>(&self, r: &'r Recorder) {
        let [size, batch, seq_len] = ["hidden_size", "batch", "seq_len"].map(|name| r.param(name));
        let grid = r.grid([size.into(), batch.into(), Size::LAUNCH]);
        let [unit, item, direction] = grid.coords();

        // Each row contains the values for all gates. The rows for the bias follow those for the
        // sequence.
        let n_inputs = seq_len * batch;
        let n_rows = if self.has_bias {
            n_inputs + 2
        } else {
            n_inputs
        };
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
            let step = r.size_value(r.param("step")).to_tile();
            // Bit `i` is set if direction `i` is reversed. There are at most two directions.
            let reverse_dirs = r.size_value(r.param("reverse_dirs")).to_tile();
            let is_first = direction.position(r).eq(0);
            let is_reversed = is_first
                .select::<u32>(reverse_dirs % 2, reverse_dirs / 2 % 2)
                .eq(1);
            let reversed_step = r.size_value(seq_len) - r.constant(1) - step;
            let time = is_reversed.select::<u32>(reversed_step, step);
            let row = time * r.size_value(batch) + item.position(r);

            let load = |row: Tile<'r, _>, gate: u32| {
                from_input.load_clamped([row, r.constant(gate).to_tile()])
            };
            let bias = |index: u32, gate| {
                load(r.size_value(n_inputs) + (r.constant(index)).to_tile(), gate)
            };
            let load_input = |gate| {
                let value = load(row, gate);
                if self.has_bias {
                    value + bias(0, gate)
                } else {
                    value
                }
            };
            let load_state = |gate: u32| {
                let value = from_state.load_clamped([r.constant(gate).to_tile()]);
                if self.has_bias {
                    value + bias(1, gate)
                } else {
                    value
                }
            };
            let update = sigmoid(load_input(0) + load_state(0));
            let reset = sigmoid(load_input(1) + load_state(1));
            let hidden = (load_input(2) + reset * load_state(2)).tanh();
            out.store(c, (1.0 - update) * hidden + update * state.load(c));
        });
    }
}
