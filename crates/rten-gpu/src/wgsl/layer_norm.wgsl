// Normalize each row. Each workgroup processes one row, which is a channel for instance
// normalization.
//
// `VARIANT` is a combination of `LAYER_NORM_*` flags.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: LayerNormParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn layer_norm(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
    @builtin(subgroup_id) subgroup: u32,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(num_subgroups) n_subgroups: u32,
) {
    let row_start = workgroup.x * params.row_len;
    let row_len = f32(params.row_len);

    var mean = 0.0;
    if (VARIANT & LAYER_NORM_RMS) == 0 {
        for (var i = thread; i < params.row_len; i += WORKGROUP_SIZE) {
            mean += a[row_start + i];
        }
        mean = group_sum(mean, subgroup, lane, n_subgroups) / row_len;
    }

    var variance = 0.0;
    for (var i = thread; i < params.row_len; i += WORKGROUP_SIZE) {
        let x = a[row_start + i] - mean;
        variance += x * x;
    }
    variance = group_sum(variance, subgroup, lane, n_subgroups) / row_len;

    var channel = 0u;
    if (VARIANT & LAYER_NORM_IS_INSTANCE_NORM) != 0 {
        channel = workgroup.x % params.channels;
    }
    let multiplier = 1.0 / sqrt(variance + params.epsilon);
    for (var i = thread; i < params.row_len; i += WORKGROUP_SIZE) {
        var x = (a[row_start + i] - mean) * multiplier;
        var index = i;
        if (VARIANT & LAYER_NORM_IS_INSTANCE_NORM) != 0 {
            index = channel;
        }
        if (VARIANT & LAYER_NORM_HAS_SCALE) != 0 {
            x *= scale[index];
        }
        if (VARIANT & LAYER_NORM_HAS_BIAS) != 0 {
            x += bias[index];
        }
        result[row_start + i] = x;
    }
}
