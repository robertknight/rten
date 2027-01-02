//! Recurrent neural networks, using kernels which are written using [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Expr, Fields, Input, KernelTemplate, Slots, inputs, params};

inputs! {
    /// Inputs of [`GruStep`].
    pub(crate) struct GruInputs<T> {
        pub from_input: T,
        pub from_state: T,
        pub state: T,
    }

    /// Inputs of [`LstmStep`].
    pub(crate) struct LstmInputs<T> {
        pub from_input: T,
        pub from_state: T,
        pub cell: T,
    }
}

params! {
    /// Parameters for one time step of a recurrent operation.
    pub(crate) struct RecurrentParams {
        pub seq_len: u32,
        pub batch: u32,
        pub hidden_size: u32,

        /// Position in the sequence that each direction processes in this step.
        pub times: [u32; 2],
    }
}

/// Number of gates that a GRU has weights for.
pub(crate) const GRU_GATES: u32 = 3;

/// Number of gates that an LSTM has weights for.
pub(crate) const LSTM_GATES: u32 = 4;

/// Products of the inputs and state with the weights, for each gate.
///
/// Each row contains the values for all gates.
struct Gates<'k> {
    k: Builder<'k>,
    from_input: Input<'k>,
    from_state: Input<'k>,

    /// Positions of the current unit's value for the first gate in `from_input` and `from_state`.
    input_start: Expr<'k, u32>,
    state_start: Expr<'k, u32>,

    /// Positions of the biases to add to each of these, which are also in `from_input`.
    bias_starts: Option<[Expr<'k, u32>; 2]>,
    hidden_size: Expr<'k, u32>,
}

impl<'k> Gates<'k> {
    fn new(
        k: Builder<'k>,
        [from_input, from_state]: [Input<'k>; 2],
        p: Fields<'k, RecurrentParams>,
        [unit, item, direction]: [Expr<'k, u32>; 3],
        n_gates: u32,
        has_bias: bool,
    ) -> Gates<'k> {
        let row_len = p.hidden_size * n_gates;
        let times = p.times.map(|time| time.to_i32());
        let time = direction.equals(0).select::<i32>(times[0], times[1]);
        let time = k.let_("time", time.clamp_index(p.seq_len));

        // The rows for the biases follow those for the sequence.
        let n_inputs = p.seq_len * p.batch;
        let n_rows = if has_bias { n_inputs + 2 } else { n_inputs };
        let start = |name, row| k.let_(name, (direction * n_rows + row) * row_len + unit);
        Gates {
            k,
            from_input,
            from_state,
            input_start: start("input_start", time * p.batch + item),
            state_start: k.let_("state_start", (direction * p.batch + item) * row_len + unit),
            bias_starts: has_bias.then(|| {
                [
                    start("input_bias_start", n_inputs),
                    start("state_bias_start", n_inputs + 1),
                ]
            }),
            hidden_size: p.hidden_size,
        }
    }

    /// Load the product of the input and weights for a gate, and add the bias.
    fn load_input(&self, gate: u32) -> Expr<'k, f32> {
        let name = format!("input_{gate}");
        let bias_start = self.bias_starts.map(|[start, _]| start);
        self.load(&name, self.from_input, self.input_start, bias_start, gate)
    }

    /// Load the product of the state and weights for a gate, and add the bias.
    fn load_state(&self, gate: u32) -> Expr<'k, f32> {
        let name = format!("state_{gate}");
        let bias_start = self.bias_starts.map(|[_, start]| start);
        self.load(&name, self.from_state, self.state_start, bias_start, gate)
    }

    fn load(
        &self,
        name: &str,
        products: Input<'k>,
        start: Expr<'k, u32>,
        bias_start: Option<Expr<'k, u32>>,
        gate: u32,
    ) -> Expr<'k, f32> {
        let offset = self.hidden_size * gate;
        let product = self.k.let_(name, products.load(start + offset));
        match bias_start {
            Some(start) => {
                let bias = self.from_input.load(start + offset);
                product + self.k.let_(&format!("{name}_bias"), bias)
            }
            None => product,
        }
    }
}

fn sigmoid(x: Expr<f32>) -> Expr<f32> {
    1.0 / (1.0 + (-x).exp())
}

/// Return the index of an element in a state, given the thread's position.
fn state_index<'k>(
    k: Builder<'k>,
    p: Fields<'k, RecurrentParams>,
    [unit, item, direction]: [Expr<'k, u32>; 3],
) -> Expr<'k, u32> {
    k.let_("index", (direction * p.batch + item) * p.hidden_size + unit)
}

/// Compute the next state, given the products of the inputs and state with the weights.
///
/// See [`OpEncoder::gru`](crate::OpEncoder::gru).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GruStep {
    pub has_bias: bool,
}

impl KernelTemplate for GruStep {
    const NAME: &'static str = "gru_step";
    type Inputs = GruInputs;
    type Params = RecurrentParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<GruInputs>, p: Fields<'k, RecurrentParams>) {
        let products = [inputs.from_input, inputs.from_state].map(|slot| k.input(slot));
        let state = k.input(inputs.state);
        let output = k.output();
        let position = k.thread_position(["unit", "item", "direction"]);
        let gates = Gates::new(k, products, p, position, GRU_GATES, self.has_bias);
        let index = state_index(k, p, position);

        let gate = |gate| sigmoid(gates.load_input(gate) + gates.load_state(gate));
        let update = k.let_("update", gate(0));
        let reset = k.let_("reset", gate(1));
        let hidden = (gates.load_input(2) + reset * gates.load_state(2)).tanh();
        let state = k.let_("previous", state.load(index));
        output.store(index, (1.0 - update) * hidden + update * state);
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

impl KernelTemplate for LstmStep {
    const NAME: &'static str = "lstm_step";
    type Inputs = LstmInputs;
    type Params = RecurrentParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<LstmInputs>,
        p: Fields<'k, RecurrentParams>,
    ) {
        const INPUT: u32 = 0;
        const OUTPUT: u32 = 1;
        const FORGET: u32 = 2;
        const CELL: u32 = 3;

        let products = [inputs.from_input, inputs.from_state].map(|slot| k.input(slot));
        let cell = k.input(inputs.cell);
        let output = k.output();
        let position = k.thread_position(["unit", "item", "direction"]);
        let gates = Gates::new(k, products, p, position, LSTM_GATES, self.has_bias);
        let index = state_index(k, p, position);

        let gate = |gate| gates.load_input(gate) + gates.load_state(gate);
        let cell = k.let_("cell_value", cell.load(index));
        let result = if self.hidden {
            sigmoid(gate(OUTPUT)) * cell.tanh()
        } else {
            sigmoid(gate(FORGET)) * cell + sigmoid(gate(INPUT)) * gate(CELL).tanh()
        };
        output.store(index, result);
    }
}
