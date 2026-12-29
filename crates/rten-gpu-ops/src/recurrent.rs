//! Methods of [`OpEncoder`] for recurrent neural networks.

use rten_gpu::{GpuError, Grid, Tensor};

use crate::kernels::to_u32;
use crate::op_encoder::OpEncoder;
use crate::tiles::{
    GRU_GATES, GruInputs, GruStep, LSTM_GATES, LstmInputs, LstmStep, RecurrentParams,
};

/// Order in which a recurrent operation processes a sequence.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Direction {
    Forward,
    Reverse,
    Bidirectional,
}

impl Direction {
    fn count(self) -> usize {
        match self {
            Direction::Forward | Direction::Reverse => 1,
            Direction::Bidirectional => 2,
        }
    }
}

/// Inputs which are the same for all recurrent operations.
#[derive(Copy, Clone)]
pub struct RecurrentInputs<'a> {
    pub direction: Direction,

    /// Tensor with shape `[T, N, I]`, where `T` is the sequence length and `N` is the batch size.
    pub input: &'a Tensor,

    /// Tensor with shape `[D, G * H, I]`, where `D` is the number of directions, `G` is the number
    /// of gates and `H` is the hidden size.
    pub weights: &'a Tensor,

    /// Tensor with shape `[D, G * H, H]`.
    pub recurrent_weights: &'a Tensor,

    /// Tensor with shape `[D, 2 * G * H]`. This contains the biases for the input, followed by the
    /// recurrent ones.
    pub bias: Option<&'a Tensor>,

    /// Tensor with shape `[D, N, H]`. This is zero by default.
    pub initial_hidden: Option<&'a Tensor>,
}

/// Values used by each step of a recurrent operation.
struct Recurrent {
    params: RecurrentParams,
    grid: Grid,

    /// Products of the inputs and weights, for all steps. These are followed by the biases.
    from_input: Tensor,

    /// Weights which have been transposed.
    recurrent_weights: Tensor,

    /// The products of the current state and weights.
    from_state: Tensor,
    initial_hidden: Tensor,

    /// Hidden states with shape `[T, D, N, H]`, in the order that they are computed. This is the
    /// reverse of the output's order for one of the directions.
    states: Tensor,
}

impl OpEncoder<'_> {
    fn start_recurrent(
        &mut self,
        inputs: RecurrentInputs,
        n_gates: u32,
    ) -> Result<Recurrent, GpuError> {
        let RecurrentInputs {
            direction,
            input,
            weights,
            recurrent_weights,
            bias,
            initial_hidden,
        } = inputs;
        let (&[seq_len, batch, input_size], &[n_dirs, gates_size, hidden_size]) =
            (input.shape(), recurrent_weights.shape())
        else {
            return Err(GpuError::InvalidArgument("inputs are not 3D"));
        };
        if n_dirs != direction.count()
            || gates_size != hidden_size * n_gates as usize
            || weights.shape() != [n_dirs, gates_size, input_size]
            || bias.is_some_and(|bias| bias.shape() != [n_dirs, gates_size * 2])
            || initial_hidden.is_some_and(|hidden| hidden.shape() != [n_dirs, batch, hidden_size])
        {
            return Err(GpuError::InvalidArgument("shapes of inputs don't match"));
        }
        if seq_len == 0 {
            return Err(GpuError::Unsupported("sequence is empty"));
        }

        // Multiply the inputs for all steps by the weights.
        let input = self.reshape(input, &[1, seq_len * batch, input_size])?;
        let mut from_input = self.matmul(&input, &weights.permute(&[0, 2, 1])?, 1.)?;
        if let Some(bias) = bias {
            let bias = bias.split_dim(1, &[2, gates_size])?;
            from_input = self.concat(&[from_input, bias], 1)?;
        }

        Ok(Recurrent {
            params: RecurrentParams {
                seq_len: to_u32(seq_len)?,
                batch: to_u32(batch)?,
                hidden_size: to_u32(hidden_size)?,
                step: 0,
                reverse_dirs: match direction {
                    Direction::Forward => 0b0,
                    Direction::Reverse => 0b1,
                    Direction::Bidirectional => 0b10,
                },
            },
            grid: Grid::Elements([hidden_size, batch, n_dirs]),
            from_input,
            recurrent_weights: self.contiguous(&recurrent_weights.permute(&[0, 2, 1])?)?,
            from_state: self.alloc(&[n_dirs, batch, gates_size])?,
            initial_hidden: self.initial_state(initial_hidden, &[n_dirs, batch, hidden_size])?,
            states: self.alloc(&[seq_len, n_dirs, batch, hidden_size])?,
        })
    }

    /// Return a state as a contiguous tensor, which is zero by default.
    fn initial_state(
        &mut self,
        state: Option<&Tensor>,
        shape: &[usize],
    ) -> Result<Tensor, GpuError> {
        match state {
            Some(state) => self.contiguous(state),
            None => self.fill(shape, 0.),
        }
    }

    /// Reorder the steps for directions which process the sequence in reverse.
    fn order_states(&mut self, states: Tensor, direction: Direction) -> Result<Tensor, GpuError> {
        let seq_len = i32::try_from(states.shape()[0])
            .map_err(|_| GpuError::Unsupported("sequence is too long"))?;
        let lengths = match direction {
            Direction::Forward => return Ok(states),
            Direction::Reverse => &[seq_len][..],
            Direction::Bidirectional => &[0, seq_len],
        };
        // Swap the dimensions for steps and directions.
        let perm = [1, 0, 2, 3];
        let states = self.reverse_sequence(&states.permute(&perm)?, lengths)?;
        states.permute(&perm)
    }

    /// Process a sequence using Gated Recurrent Units.
    ///
    /// Returns the hidden states for all steps, with shape `[T, D, N, H]`, and the last ones, with
    /// shape `[D, N, H]`.
    ///
    /// The weights are for the update, reset and hidden gates. The reset gate is applied after
    /// multiplying by the recurrent weights. This is the same as ONNX's `GRU` operator when
    /// `linear_before_reset` is true.
    pub fn gru(&mut self, inputs: RecurrentInputs) -> Result<[Tensor; 2], GpuError> {
        let run = self.start_recurrent(inputs, GRU_GATES)?;
        let op = GruStep {
            has_bias: inputs.bias.is_some(),
        };
        let mut state = run.initial_hidden;
        for step in 0..run.params.seq_len {
            self.matmul_into(&state, &run.recurrent_weights, &run.from_state, 1., None)?;
            let next_state = run.states.slice(0, step as usize, step as usize + 1)?;
            let next_state = next_state.squeeze(0)?;
            let params = RecurrentParams { step, ..run.params };
            let op_inputs = GruInputs {
                from_input: &run.from_input,
                from_state: &run.from_state,
                state: &state,
            };
            self.dispatch(&op, op_inputs, &next_state, &params, run.grid)?;
            state = next_state;
        }
        Ok([self.order_states(run.states, inputs.direction)?, state])
    }

    /// Process a sequence using Long Short-Term Memory units.
    ///
    /// Returns the hidden states for all steps, with shape `[T, D, N, H]`, and the last hidden and
    /// cell states, with shape `[D, N, H]`. `initial_cell` also has this shape, and is zero by
    /// default.
    ///
    /// The weights are for the input, output, forget and cell gates.
    pub fn lstm(
        &mut self,
        inputs: RecurrentInputs,
        initial_cell: Option<&Tensor>,
    ) -> Result<[Tensor; 3], GpuError> {
        let run = self.start_recurrent(inputs, LSTM_GATES)?;
        let state_shape = run.initial_hidden.shape();
        if initial_cell.is_some_and(|cell| cell.shape() != state_shape) {
            return Err(GpuError::InvalidArgument("shapes of inputs don't match"));
        }
        let [cell_op, hidden_op] = [false, true].map(|hidden| LstmStep {
            has_bias: inputs.bias.is_some(),
            hidden,
        });

        let mut cell = self.initial_state(initial_cell, state_shape)?;
        // Buffers for the next cell state and the one after that. The initial state can be an
        // input, so it isn't overwritten.
        let mut next_cells = [self.alloc(state_shape)?, self.alloc(state_shape)?];
        let mut state = run.initial_hidden.clone();
        for step in 0..run.params.seq_len {
            self.matmul_into(&state, &run.recurrent_weights, &run.from_state, 1., None)?;
            let params = RecurrentParams { step, ..run.params };

            let op_inputs = LstmInputs {
                from_input: &run.from_input,
                from_state: &run.from_state,
                cell: &cell,
            };
            self.dispatch(&cell_op, op_inputs, &next_cells[0], &params, run.grid)?;
            cell = next_cells[0].clone();
            next_cells.swap(0, 1);

            let next_state = run.states.slice(0, step as usize, step as usize + 1)?;
            let next_state = next_state.squeeze(0)?;
            let op_inputs = LstmInputs {
                from_input: &run.from_input,
                from_state: &run.from_state,
                cell: &cell,
            };
            self.dispatch(&hidden_op, op_inputs, &next_state, &params, run.grid)?;
            state = next_state;
        }
        let states = self.order_states(run.states, inputs.direction)?;
        Ok([states, state, cell])
    }
}
