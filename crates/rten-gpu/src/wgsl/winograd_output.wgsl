// Transform the products of a Winograd convolution into tiles of the `[N, C, H, W]`
// output, add a bias and another tensor, and apply an activation.
//
// `products` is a `[36, C, n_tiles]` tensor. `VARIANT` contains `WINOGRAD_*` flags in the low
// 8 bits, and a `UnaryOp` in the others. `addend` has the same shape as the output.

@group(0) @binding(0) var<storage, read> products: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read> addend: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: WinogradParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn winograd_output(@builtin(global_invocation_id) pos: vec3<u32>) {
    // Transform columns.
    let start = pos.y * params.n_tiles + pos.x;
    let stride = params.out_channels * params.n_tiles;
    var temp: array<f32, 24>;
    for (var x = 0u; x < SIZE; x++) {
        let column = start + x * stride;
        let m0 = products[column];
        let m1 = products[column + stride * SIZE];
        let m2 = products[column + stride * SIZE * 2];
        let m3 = products[column + stride * SIZE * 3];
        let m4 = products[column + stride * SIZE * 4];
        let m5 = products[column + stride * SIZE * 5];
        let a = m1 + m2;
        let b = m1 - m2;
        let c = m3 + m4;
        let d = m3 - m4;
        temp[x] = m0 + a + c;
        temp[SIZE + x] = b + 2.0 * d;
        temp[SIZE * 2 + x] = a + 4.0 * c;
        temp[SIZE * 3 + x] = b + 8.0 * d + m5;
    }

    let tile = params.first_tile + pos.x;
    let out_x = tile % params.tiles_w * OUT_SIZE;
    let out_y = tile / params.tiles_w % params.tiles_h * OUT_SIZE;
    let batch = tile / (params.tiles_w * params.tiles_h);
    let image_start = (batch * params.out_channels + pos.y) * params.out_h * params.out_w;
    var offset = 0.0;
    if (VARIANT & WINOGRAD_HAS_BIAS) != 0 {
        offset = bias[pos.y];
    }

    // Transform rows.
    var row: array<f32, 4>;
    for (var y = 0u; y < OUT_SIZE; y++) {
        if out_y + y >= params.out_h {
            break;
        }
        let m0 = temp[y * SIZE];
        let m1 = temp[y * SIZE + 1];
        let m2 = temp[y * SIZE + 2];
        let m3 = temp[y * SIZE + 3];
        let m4 = temp[y * SIZE + 4];
        let m5 = temp[y * SIZE + 5];
        let a = m1 + m2;
        let b = m1 - m2;
        let c = m3 + m4;
        let d = m3 - m4;
        row[0] = m0 + a + c;
        row[1] = b + 2.0 * d;
        row[2] = a + 4.0 * c;
        row[3] = b + 8.0 * d + m5;
        let out_start = image_start + (out_y + y) * params.out_w + out_x;
        for (var x = 0u; x < OUT_SIZE; x++) {
            if out_x + x < params.out_w {
                var value = row[x] + offset;
                if (VARIANT & WINOGRAD_HAS_ADDEND) != 0 {
                    value += addend[out_start + x];
                }
                result[out_start + x] =
                    apply_unary(VARIANT >> 8, value, params.args[0], params.args[1]);
            }
        }
    }
}
