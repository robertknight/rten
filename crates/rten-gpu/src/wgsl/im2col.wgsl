// Convert images to matrices with a column for each output position of a
// convolution, containing the input elements for that position.
//
// The grid's size is `[out_h * out_w, kernel_h * kernel_w, n_images]`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: WindowParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn im2col(@builtin(global_invocation_id) pos: vec3<u32>) {
    let image = pos.z * params.in_h * params.in_w;
    let ky = pos.y / params.kernel_w;
    let kx = pos.y % params.kernel_w;
    // If the position is negative this wraps to a large value.
    let y = pos.x / params.out_w * params.stride_y + ky * params.dilation_y - params.pad_top;
    let x = pos.x % params.out_w * params.stride_x + kx * params.dilation_x - params.pad_left;

    var value = 0.0;
    if (y < params.in_h) & (x < params.in_w) {
        value = a[image + y * params.in_w + x];
    }
    let kernel_len = params.kernel_h * params.kernel_w;
    let n_cols = params.out_h * params.out_w;
    result[(pos.z * kernel_len + pos.y) * n_cols + pos.x] = value;
}
