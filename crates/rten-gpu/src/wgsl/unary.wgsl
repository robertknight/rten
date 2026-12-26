// Apply an operation to each element.
//
// `VARIANT` is a `UnaryOp`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: ElementwiseParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn unary(@builtin(global_invocation_id) pos: vec3<u32>) {
    let x = a[element_index(pos, params.shape, params.a_strides)];
    result[element_index(pos, params.shape, params.out_strides)] = apply_unary(VARIANT, x, params.args[0], params.args[1]);
}
