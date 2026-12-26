// Compute `softmax(a + bias)`, or its logarithm, over each row. Each workgroup processes one row.
//
// `VARIANT` is a combination of `SOFTMAX_*` flags.
//
// Elements of `a` and `bias` can be negative infinity, as this is used in attention
// masks.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: SoftmaxParams;

// Return the input for an element, given the indices of the start of the row.
fn load_input(i: u32, row_start: u32, bias_start: u32) -> f32 {
    var x = a[row_start + i];
    if (VARIANT & SOFTMAX_HAS_BIAS) != 0 {
        x += bias[bias_start + i * params.bias_stride];
    }
    return x;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn softmax(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
    @builtin(subgroup_id) subgroup: u32,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(num_subgroups) n_subgroups: u32,
) {
    let row_start = workgroup.x * params.row_len;
    var bias_start = 0u;
    var index = workgroup.x;
    for (var dim = 0u; dim < MAX_DIMS - 1u; dim++) {
        bias_start += index % params.outer_shape[dim] * params.bias_outer_strides[dim];
        index /= params.outer_shape[dim];
    }

    // This is finite even if all elements are negative infinity.
    var highest = LOWEST;
    for (var i = thread; i < params.row_len; i += WORKGROUP_SIZE) {
        highest = max(highest, load_input(i, row_start, bias_start));
    }
    highest = group_max(highest, subgroup, lane, n_subgroups);

    // Exponentials are computed twice, as that is faster than writing them to the
    // output and reading them back.
    var sum = 0.0;
    for (var i = thread; i < params.row_len; i += WORKGROUP_SIZE) {
        sum += exp(load_input(i, row_start, bias_start) - highest);
    }
    sum = group_sum(sum, subgroup, lane, n_subgroups);

    if (VARIANT & SOFTMAX_LOG) != 0 {
        let log_sum = log(sum);
        for (var i = thread; i < params.row_len; i += WORKGROUP_SIZE) {
            result[row_start + i] = load_input(i, row_start, bias_start) - highest - log_sum;
        }
        return;
    }

    // The sum is zero if all elements are negative infinity.
    var scale = 0.0;
    if (sum > 0.0) | ((VARIANT & SOFTMAX_FLUSH_NANS) == 0) {
        scale = 1.0 / sum;
    }
    for (var i = thread; i < params.row_len; i += WORKGROUP_SIZE) {
        result[row_start + i] = exp(load_input(i, row_start, bias_start) - highest) * scale;
    }
}
