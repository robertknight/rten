// Combine the columns of a matrix to compute a transposed convolution, and add a bias.
//
// Each column contains the products of one input position and the kernel. `a` contains a
// matrix for each output channel, with a row for each kernel element and a column for each
// input position. Dilation is not supported.
//
// `VARIANT` is `COL2IM_HAS_BIAS` or zero. The grid's size is
// `[out_w, out_h, batch * out_channels]`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: WindowParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn col2im(@builtin(global_invocation_id) pos: vec3<u32>) {
    let n_cols = params.in_h * params.in_w;
    let matrix = pos.z * params.kernel_h * params.kernel_w;

    // Find the last input element, and the first kernel element, which contribute to this
    // position. Later kernel elements are multiplied by earlier input elements.
    let y = pos.y + params.pad_top;
    let x = pos.x + params.pad_left;
    let last_y = y / params.stride_y;
    let last_x = x / params.stride_x;
    let first_ky = y - last_y * params.stride_y;
    let first_kx = x - last_x * params.stride_x;

    var sum = 0.0;
    if (VARIANT & COL2IM_HAS_BIAS) != 0 {
        sum = bias[pos.z % params.out_channels];
    }
    // If the input position is negative this wraps to a large value.
    var in_y = last_y;
    for (var ky = first_ky; ky < params.kernel_h; ky += params.stride_y) {
        if in_y < params.in_h {
            var in_x = last_x;
            for (var kx = first_kx; kx < params.kernel_w; kx += params.stride_x) {
                if in_x < params.in_w {
                    let row = matrix + ky * params.kernel_w + kx;
                    sum += a[row * n_cols + in_y * params.in_w + in_x];
                }
                in_x -= 1u;
            }
        }
        in_y -= 1u;
    }
    result[(pos.z * params.out_h + pos.y) * params.out_w + pos.x] = sum;
}
