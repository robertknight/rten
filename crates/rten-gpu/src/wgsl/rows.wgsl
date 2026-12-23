// Partial results from each subgroup.
var<workgroup> partial: array<f32, MAX_SUBGROUPS>;

// Return the sum of a value from each thread in a workgroup.
fn group_sum(value: f32, subgroup: u32, lane: u32, n_subgroups: u32) -> f32 {
    var sum = subgroupAdd(value);
    if n_subgroups > 1u {
        if lane == 0u {
            partial[subgroup] = sum;
        }
        workgroupBarrier();
        sum = 0.0;
        for (var i = 0u; i < n_subgroups; i++) {
            sum += partial[i];
        }
        // Finish reading before `partial` is used again.
        workgroupBarrier();
    }
    return sum;
}

// Return the maximum of a value from each thread in a workgroup.
fn group_max(value: f32, subgroup: u32, lane: u32, n_subgroups: u32) -> f32 {
    var highest = subgroupMax(value);
    if n_subgroups > 1u {
        if lane == 0u {
            partial[subgroup] = highest;
        }
        workgroupBarrier();
        highest = LOWEST;
        for (var i = 0u; i < n_subgroups; i++) {
            highest = max(highest, partial[i]);
        }
        workgroupBarrier();
    }
    return highest;
}

