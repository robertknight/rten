// Transform tiles of an `[N, C, H, W]` input for a Winograd convolution.
//
// This produces a `[36, C, n_tiles]` tensor.

@group(0) @binding(0) var<storage, read> image: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: WinogradParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn winograd_input(@builtin(global_invocation_id) pos: vec3<u32>) {
    let tile = params.first_tile + pos.x;
    let tile_x = tile % params.tiles_w;
    let tile_y = tile / params.tiles_w % params.tiles_h;
    let batch = tile / (params.tiles_w * params.tiles_h);
    let image_start = (batch * params.in_channels + pos.y) * params.in_h * params.in_w;

    // Load the tile. If a position is negative, it wraps to a large value.
    let start_y = tile_y * OUT_SIZE - params.pad_top;
    let start_x = tile_x * OUT_SIZE - params.pad_left;
    var temp: array<f32, 36>;
    for (var i = 0u; i < SIZE * SIZE; i++) {
        let y = start_y + i / SIZE;
        let x = start_x + i % SIZE;
        if (y < params.in_h) & (x < params.in_w) {
            temp[i] = image[image_start + y * params.in_w + x];
        } else {
            temp[i] = 0.0;
        }
    }

    // Transform columns.
    for (var x = 0u; x < SIZE; x++) {
        let d0 = temp[x];
        let d1 = temp[SIZE + x];
        let d2 = temp[SIZE * 2 + x];
        let d3 = temp[SIZE * 3 + x];
        let d4 = temp[SIZE * 4 + x];
        let d5 = temp[SIZE * 5 + x];
        let a = d4 - 4.0 * d2;
        let b = d3 - 4.0 * d1;
        let c = d4 - d2;
        let d = 2.0 * (d3 - d1);
        temp[x] = 4.0 * d0 - 5.0 * d2 + d4;
        temp[SIZE + x] = a + b;
        temp[SIZE * 2 + x] = a - b;
        temp[SIZE * 3 + x] = c + d;
        temp[SIZE * 4 + x] = c - d;
        temp[SIZE * 5 + x] = 4.0 * d1 - 5.0 * d3 + d5;
    }

    // Transform rows.
    let start = pos.y * params.n_tiles + pos.x;
    let stride = params.in_channels * params.n_tiles;
    for (var y = 0u; y < SIZE; y++) {
        let d0 = temp[y * SIZE];
        let d1 = temp[y * SIZE + 1];
        let d2 = temp[y * SIZE + 2];
        let d3 = temp[y * SIZE + 3];
        let d4 = temp[y * SIZE + 4];
        let d5 = temp[y * SIZE + 5];
        let a = d4 - 4.0 * d2;
        let b = d3 - 4.0 * d1;
        let c = d4 - d2;
        let d = 2.0 * (d3 - d1);
        let out_start = start + y * SIZE * stride;
        result[out_start] = 4.0 * d0 - 5.0 * d2 + d4;
        result[out_start + stride] = a + b;
        result[out_start + stride * 2] = a - b;
        result[out_start + stride * 3] = c + d;
        result[out_start + stride * 4] = c - d;
        result[out_start + stride * 5] = 4.0 * d1 - 5.0 * d3 + d5;
    }
}
