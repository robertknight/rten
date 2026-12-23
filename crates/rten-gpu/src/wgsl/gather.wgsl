// Copy the rows of `a` that are chosen by `indices`.
//
// The grid's size is `[row_len, n_indices, 1]`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<i32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: GatherParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn gather(@builtin(global_invocation_id) pos: vec3<u32>) {
    let row = u32(indices[pos.y]);
    result[pos.y * params.row_len + pos.x] = a[row * params.row_len + pos.x];
}
