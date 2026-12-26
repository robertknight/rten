// Compute a convolution where each output channel depends on one input channel, and apply a
// bias and activation.
//
// `VARIANT` contains these values, starting from the lowest bit:
//
// - The height and width of the kernel, if the stride and dilation are one and the kernel is
//   square and small. Otherwise this is zero. (4 bits)
// - `DEPTHWISE_HAS_BIAS`
// - A `UnaryOp`, starting from bit 8.
//
// If the kernel's size is part of `VARIANT` then each thread computes a tile of the output,
// so that it can use input elements for several outputs. The grid's size is
// `[tiles_w, tiles_h, batch * out_channels]`. Otherwise it is
// `[out_w, out_h, batch * out_channels]`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: WindowParams;

const TILE_H: u32 = DEPTHWISE_TILE_H;
const TILE_W: u32 = DEPTHWISE_TILE_W;

// Maximum number of input elements in each row that a tile depends on.
const MAX_ROW_LEN: u32 = TILE_W + DEPTHWISE_MAX_TILED_KERNEL - 1;

fn finish(sum: f32) -> f32 {
    return apply_unary(VARIANT >> 8, sum, params.args[0], params.args[1]);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn conv_depthwise(@builtin(global_invocation_id) pos: vec3<u32>) {
    let batch = pos.z / params.out_channels;
    let channel = pos.z % params.out_channels;
    let in_channel = channel / (params.out_channels / params.in_channels);
    let image = (batch * params.in_channels + in_channel) * params.in_h * params.in_w;
    let kernel = channel * params.kernel_h * params.kernel_w;
    let out_image = pos.z * params.out_h * params.out_w;
    var offset = 0.0;
    if (VARIANT & DEPTHWISE_HAS_BIAS) != 0 {
        offset = bias[channel];
    }

    if (VARIANT & 0xf) == 0 {
        var sum = offset;
        for (var ky = 0u; ky < params.kernel_h; ky++) {
            // If the position is negative this wraps to a large value.
            let y = pos.y * params.stride_y + ky * params.dilation_y - params.pad_top;
            if y >= params.in_h {
                continue;
            }
            for (var kx = 0u; kx < params.kernel_w; kx++) {
                let x = pos.x * params.stride_x + kx * params.dilation_x - params.pad_left;
                if x < params.in_w {
                    let weight = weights[kernel + ky * params.kernel_w + kx];
                    sum += a[image + y * params.in_w + x] * weight;
                }
            }
        }
        result[out_image + pos.y * params.out_w + pos.x] = finish(sum);
        return;
    }

    let size = u32(VARIANT & 0xf);
    let out_y = pos.y * TILE_H;
    let out_x = pos.x * TILE_W;
    let first_y = out_y - params.pad_top;
    let first_x = out_x - params.pad_left;
    // True if all columns that the tile depends on are inside the image.
    let is_inside = (first_x < params.in_w) & (first_x + TILE_W + size - 1 <= params.in_w);

    var sums: array<f32, DEPTHWISE_TILE_LEN>;
    for (var i = 0u; i < DEPTHWISE_TILE_LEN; i++) {
        sums[i] = offset;
    }
    var row: array<f32, MAX_ROW_LEN>;
    for (var in_y = 0u; in_y < TILE_H + size - 1; in_y++) {
        let y = first_y + in_y;
        if y >= params.in_h {
            continue;
        }
        let row_start = image + y * params.in_w;
        for (var i = 0u; i < TILE_W + size - 1; i++) {
            let x = first_x + i;
            if is_inside {
                row[i] = a[row_start + x];
            } else if x < params.in_w {
                row[i] = a[row_start + x];
            } else {
                row[i] = 0.0;
            }
        }
        for (var ty = 0u; ty < TILE_H; ty++) {
            let ky = in_y - ty;
            if ky < size {
                for (var kx = 0u; kx < size; kx++) {
                    let weight = weights[kernel + ky * size + kx];
                    for (var tx = 0u; tx < TILE_W; tx++) {
                        sums[ty * TILE_W + tx] += row[tx + kx] * weight;
                    }
                }
            }
        }
    }
    for (var ty = 0u; ty < TILE_H; ty++) {
        if out_y + ty >= params.out_h {
            break;
        }
        for (var tx = 0u; tx < TILE_W; tx++) {
            if out_x + tx < params.out_w {
                result[out_image + (out_y + ty) * params.out_w + out_x + tx] =
                    finish(sums[ty * TILE_W + tx]);
            }
        }
    }
}
