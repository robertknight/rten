// Transform `[O, I, 3, 3]` weights for a Winograd convolution.
//
// This produces a `[36, O, I]` tensor.

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: WinogradParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn winograd_weights(@builtin(global_invocation_id) pos: vec3<u32>) {
    let index = pos.y * params.in_channels + pos.x;
    let start = index * 9;

    // Transform columns.
    var temp: array<f32, 18>;
    for (var x = 0u; x < 3; x++) {
        let a = weights[start + x];
        let b = weights[start + 3 + x];
        let c = weights[start + 6 + x];
        let even = a / 24.0 + c / 6.0;
        temp[x] = a / 4.0;
        temp[3 + x] = -(a + b + c) / 6.0;
        temp[6 + x] = -(a - b + c) / 6.0;
        temp[9 + x] = even + b / 12.0;
        temp[12 + x] = even - b / 12.0;
        temp[15 + x] = c;
    }

    // Transform rows.
    let stride = params.out_channels * params.in_channels;
    for (var y = 0u; y < SIZE; y++) {
        let a = temp[y * 3];
        let b = temp[y * 3 + 1];
        let c = temp[y * 3 + 2];
        let even = a / 24.0 + c / 6.0;
        let out_start = index + y * SIZE * stride;
        result[out_start] = a / 4.0;
        result[out_start + stride] = -(a + b + c) / 6.0;
        result[out_start + stride * 2] = -(a - b + c) / 6.0;
        result[out_start + stride * 3] = even + b / 12.0;
        result[out_start + stride * 4] = even - b / 12.0;
        result[out_start + stride * 5] = c;
    }
}
