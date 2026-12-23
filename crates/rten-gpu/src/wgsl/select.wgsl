// Select elements from `a` where `cond` is non-zero, or `b` otherwise.

@group(0) @binding(0) var<storage, read> cond: array<i32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: SelectParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn select(@builtin(global_invocation_id) pos: vec3<u32>) {
    var value: f32;
    if cond[element_index(pos, params.shape, params.cond_strides)] != 0 {
        value = a[element_index(pos, params.shape, params.a_strides)];
    } else {
        value = b[element_index(pos, params.shape, params.b_strides)];
    }
    result[element_index(pos, params.shape, params.out_strides)] = value;
}
