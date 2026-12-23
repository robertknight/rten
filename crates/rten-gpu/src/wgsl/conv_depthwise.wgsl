// Compute a convolution where each output channel depends on one input channel.
//
// The grid's size is `[out_w, out_h, batch * out_channels]`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: WindowParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn conv_depthwise(@builtin(global_invocation_id) pos: vec3<u32>) {
    let batch = pos.z / params.out_channels;
    let channel = pos.z % params.out_channels;
    let in_channel = channel / (params.out_channels / params.in_channels);
    let image = (batch * params.in_channels + in_channel) * params.in_h * params.in_w;
    let kernel = channel * params.kernel_h * params.kernel_w;

    var sum = 0.0;
    for (var ky = 0u; ky < params.kernel_h; ky++) {
        // If the position is negative this wraps to a large value.
        let y = pos.y * params.stride_y + ky * params.dilation_y - params.pad_top;
        if y >= params.in_h {
            continue;
        }
        for (var kx = 0u; kx < params.kernel_w; kx++) {
            let x = pos.x * params.stride_x + kx * params.dilation_x - params.pad_left;
            if x < params.in_w {
                sum += a[image + y * params.in_w + x] * weights[kernel + ky * params.kernel_w + kx];
            }
        }
    }
    result[(pos.z * params.out_h + pos.y) * params.out_w + pos.x] = sum;
}
