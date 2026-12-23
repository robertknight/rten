// Compute a transposed convolution with one group and no dilation.
//
// The grid's size is `[out_w, out_h, batch * out_channels]`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: WindowParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn conv_transpose(@builtin(global_invocation_id) pos: vec3<u32>) {
    let batch = pos.z / params.out_channels;
    let channel = pos.z % params.out_channels;
    let image_len = params.in_h * params.in_w;
    let kernel_len = params.kernel_h * params.kernel_w;

    // Find kernel elements which align with an input element.
    let y = pos.y + params.pad_top;
    let x = pos.x + params.pad_left;
    let ky_end = min(params.kernel_h, y + 1u);
    let kx_end = min(params.kernel_w, x + 1u);
    var sum = 0.0;
    for (var c = 0u; c < params.in_channels; c++) {
        let image = (batch * params.in_channels + c) * image_len;
        let kernel = (c * params.out_channels + channel) * kernel_len;
        for (var ky = y % params.stride_y; ky < ky_end; ky += params.stride_y) {
            let in_y = (y - ky) / params.stride_y;
            if in_y >= params.in_h {
                continue;
            }
            for (var kx = x % params.stride_x; kx < kx_end; kx += params.stride_x) {
                let in_x = (x - kx) / params.stride_x;
                if in_x < params.in_w {
                    sum += a[image + in_y * params.in_w + in_x]
                        * weights[kernel + ky * params.kernel_w + kx];
                }
            }
        }
    }
    result[(pos.z * params.out_h + pos.y) * params.out_w + pos.x] = sum;
}
