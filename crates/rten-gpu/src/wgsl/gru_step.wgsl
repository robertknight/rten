// Update the state of a GRU for one time step.
//
// `VARIANT` is `GRU_HAS_BIAS` or zero.
//
// `from_input` and `from_state` contain the products of the weights with the inputs for
// all steps, and with the previous state. Their shapes are
// `[n_dirs, seq_len, batch, 3 * hidden_size]` and `[n_dirs, batch, 3 * hidden_size]`. The
// last dimension contains values for the update, reset and hidden gates.
//
// If there is a bias, the matrix for each direction in `from_input` has two more rows,
// which contain the input and recurrent biases. They are not in a separate buffer because
// some Vulkan devices only support four.
//
// `state` and `result` are the previous and new state, with shape
// `[n_dirs, batch, hidden_size]`.
//
// The grid's size is `[hidden_size, batch, n_dirs]`.

@group(0) @binding(0) var<storage, read> from_input: array<f32>;
@group(0) @binding(1) var<storage, read> from_state: array<f32>;
@group(0) @binding(2) var<storage, read> state: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: GruParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn gru_step(@builtin(global_invocation_id) pos: vec3<u32>) {
    let size = params.hidden_size;
    var time = params.step;
    if ((params.reverse_dirs >> pos.z) & 1u) != 0u {
        time = params.seq_len - 1u - time;
    }

    let n_inputs = params.seq_len * params.batch;
    var n_rows = n_inputs;
    if (VARIANT & GRU_HAS_BIAS) != 0 {
        n_rows += 2u;
    }
    let first_row = pos.z * n_rows;
    let x = (first_row + time * params.batch + pos.y) * 3u * size + pos.x;
    let row = pos.z * params.batch + pos.y;
    let s = row * 3u * size + pos.x;
    var update = from_input[x] + from_state[s];
    var reset = from_input[x + size] + from_state[s + size];
    var hidden_input = from_input[x + 2u * size];
    var hidden_state = from_state[s + 2u * size];
    if (VARIANT & GRU_HAS_BIAS) != 0 {
        let b = (first_row + n_inputs) * 3u * size + pos.x;
        update += from_input[b] + from_input[b + 3u * size];
        reset += from_input[b + size] + from_input[b + 4u * size];
        hidden_input += from_input[b + 2u * size];
        hidden_state += from_input[b + 5u * size];
    }
    update = 1.0 / (1.0 + exp(-update));
    reset = 1.0 / (1.0 + exp(-reset));
    // Limit the input to `tanh`, as some GPUs return NaN for large values.
    let hidden = tanh(min(max(hidden_input + reset * hidden_state, -20.0), 20.0));

    let index = row * size + pos.x;
    result[index] = (1.0 - update) * hidden + update * state[index];
}
