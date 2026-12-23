// Set all elements to the same value.

@group(0) @binding(0) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: FillParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn fill(@builtin(global_invocation_id) pos: vec3<u32>) {
    result[pos.x] = params.value;
}
