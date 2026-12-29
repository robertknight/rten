//! Recurrent neural networks.

use rten_gpu::{TileOp, params};
use rten_tile::{Coord, Grid, IndexedInput, KernelBuilder, Param, Recorder, Size, Stored, Tile};

use super::elementwise::sigmoid;

params! {
    /// Parameters for one time step of a recurrent operation.
    pub(crate) struct RecurrentParams {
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
pub(crate) const GRU_GATES: u32 = 3;

/// Number of gates that an LSTM has weights for.
pub(crate) const LSTM_GATES: u32 = 4;

/// Products of the inputs and state with the weights, for each gate.
struct Gates<'r> {
    r: &'r Recorder,
    from_input: IndexedInput<'r, f32, 2>,
    from_state: IndexedInput<'r, f32, 1>,
    has_bias: bool,

    seq_len: Param,
    batch: Param,
    item: Coord,
    direction: Coord,
}

impl<'r> Gates<'r> {
    /// Declare the inputs of a kernel whose grid has dimensions for the hidden units, batch and
    /// directions.
    ///
    /// Each row of these inputs contains the values for all gates.
    fn new(r: &'r Recorder, grid: Grid<'r, 3>, n_gates: u32, has_bias: bool) -> Gates<'r> {
        let [size, batch, seq_len] = ["hidden_size", "batch", "seq_len"].map(|name| r.param(name));
        let [unit, item, direction] = grid.coords();

        // The rows for the bias follow those for the sequence.
        let n_inputs = seq_len * batch;
        let n_rows = if has_bias { n_inputs + 2 } else { n_inputs };
        let row_len = size * n_gates;
        let gates = [n_gates.into(), size.into()];
        let from_input = grid.indexed_input(
            "from_input",
            &[(unit, 1.into()), (direction, n_rows * row_len)],
            [[n_rows, row_len], gates],
        );
        let from_state = grid.indexed_input(
            "from_state",
            &[
                (unit, 1.into()),
                (item, row_len),
                (direction, batch * row_len),
            ],
            [gates],
        );
        Gates {
            r,
            from_input,
            from_state,
            has_bias,
            seq_len,
            batch,
            item,
            direction,
        }
    }

    /// Return the row of `from_input` for the current time step.
    fn row(&self) -> Tile<'r, u32> {
        let r = self.r;
        let step = r.size_value(r.param("step")).to_tile();
        // Bit `i` is set if direction `i` is reversed. There are at most two directions.
        let reverse_dirs = r.size_value(r.param("reverse_dirs")).to_tile();
        let is_first = self.direction.position(r).eq(0);
        let is_reversed = is_first
            .select::<u32>(reverse_dirs % 2, reverse_dirs / 2 % 2)
            .eq(1);
        let reversed_step = r.size_value(self.seq_len) - r.constant(1) - step;
        let time = is_reversed.select::<u32>(reversed_step, step);
        time * r.size_value(self.batch) + self.item.position(r)
    }

    fn load(&self, row: Tile<'r, u32>, gate: u32) -> Tile<'r, f32> {
        self.from_input
            .load_clamped([row, self.r.constant(gate).to_tile()])
    }

    fn bias(&self, index: u32, gate: u32) -> Tile<'r, f32> {
        let row = self.r.size_value(self.seq_len * self.batch) + self.r.constant(index).to_tile();
        self.load(row, gate)
    }

    /// Load the product of the input and weights for a gate, given the result of
    /// [`row`](Self::row).
    fn load_input(&self, row: Tile<'r, u32>, gate: u32) -> Tile<'r, f32> {
        let value = self.load(row, gate);
        if self.has_bias {
            value + self.bias(0, gate)
        } else {
            value
        }
    }

    /// Load the product of the state and weights for a gate.
    fn load_state(&self, gate: u32) -> Tile<'r, f32> {
        let value = self
            .from_state
            .load_clamped([self.r.constant(gate).to_tile()]);
        if self.has_bias {
            value + self.bias(1, gate)
        } else {
            value
        }
    }
}

/// Return the grid for a kernel that computes a state, and the strides of the state.
fn state_grid(k: KernelBuilder<'_>) -> (Grid<'_, 3>, [Size; 3]) {
    let r = k.recorder();
    let [size, batch] = ["hidden_size", "batch"].map(|name| r.param(name));
    let grid = k.grid([size.into(), batch.into(), Size::LAUNCH]);
    (grid, [1.into(), size.into(), batch * size])
}

/// Compute the next state, given the products of the inputs and state with the weights.
///
/// See [`OpEncoder::gru`](crate::OpEncoder::gru).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GruStep {
    pub has_bias: bool,
}

impl TileOp for GruStep {
    const NAME: &'static str = "gru_step";
    type Params = RecurrentParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let (grid, strides) = state_grid(k);
        let gates = Gates::new(r, grid, GRU_GATES, self.has_bias);
        let state = grid.input("state", strides);
        let out = grid.output("result", strides);

        out.store(|c| {
            let row = gates.row();
            let load_input = |gate| gates.load_input(row, gate);
            let load_state = |gate| gates.load_state(gate);
            let update = sigmoid(load_input(0) + load_state(0));
            let reset = sigmoid(load_input(1) + load_state(1));
            let hidden = (load_input(2) + reset * load_state(2)).tanh();
            (1.0 - update) * hidden + update * state.load(c)
        })
    }
}

/// Compute part of the next state of an LSTM, given the products of the inputs and state with the
/// weights.
///
/// See [`OpEncoder::lstm`](crate::OpEncoder::lstm).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LstmStep {
    pub has_bias: bool,

    /// Compute the hidden state from the next cell state, instead of the next cell state from the
    /// previous one.
    pub hidden: bool,
}

impl TileOp for LstmStep {
    const NAME: &'static str = "lstm_step";
    type Params = RecurrentParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        const INPUT: u32 = 0;
        const OUTPUT: u32 = 1;
        const FORGET: u32 = 2;
        const CELL: u32 = 3;

        let (grid, strides) = state_grid(k);
        let gates = Gates::new(r, grid, LSTM_GATES, self.has_bias);
        let cell = grid.input("cell", strides);
        let out = grid.output("result", strides);

        out.store(|c| {
            let row = gates.row();
            let gate = |gate| gates.load_input(row, gate) + gates.load_state(gate);
            let cell = cell.load(c);
            if self.hidden {
                sigmoid(gate(OUTPUT)) * cell.tanh()
            } else {
                sigmoid(gate(FORGET)) * cell + sigmoid(gate(INPUT)) * gate(CELL).tanh()
            }
        })
    }
}
