// Reduce each row to one value. Each workgroup processes one row.
//
// `VARIANT` is a `ReduceOp`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: ReduceParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn reduce(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
    @builtin(subgroup_id) subgroup: u32,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(num_subgroups) n_subgroups: u32,
) {
    let row_start = workgroup.x * params.row_len;
    var value: f32;
    if VARIANT == REDUCE_MAX {
        value = LOWEST;
        for (var i = thread; i < params.row_len; i += WORKGROUP_SIZE) {
            value = max(value, a[row_start + i]);
        }
        value = group_max(value, subgroup, lane, n_subgroups);
    } else {
        for (var i = thread; i < params.row_len; i += WORKGROUP_SIZE) {
            let x = a[row_start + i];
            value += select(x, x * x, VARIANT == REDUCE_L2);
        }
        value = group_sum(value, subgroup, lane, n_subgroups);
    }

    if thread == 0u {
        if VARIANT == REDUCE_MEAN {
            value /= f32(params.row_len);
        } else if VARIANT == REDUCE_L2 {
            value = sqrt(value);
        }
        result[workgroup.x] = value;
    }
}
