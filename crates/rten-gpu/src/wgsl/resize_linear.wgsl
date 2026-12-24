// Resize images using bilinear interpolation.
//
// The grid's size is `[out_w, out_h, n_images]`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: ResizeParams;

fn lerp(a: f32, b: f32, weight: f32) -> f32 {
    return a * (1.0 - weight) + b * weight;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn resize_linear(@builtin(global_invocation_id) pos: vec3<u32>) {
    let max_y = params.in_h - 1u;
    let max_x = params.in_w - 1u;
    let y = min(max(f32(pos.y) * params.scale_y + params.offset_y, 0.0), f32(max_y));
    let x = min(max(f32(pos.x) * params.scale_x + params.offset_x, 0.0), f32(max_x));

    // Limit the integer coordinates too, as converting the maximum to a float can round
    // it up.
    let y0 = min(u32(y), max_y);
    let x0 = min(u32(x), max_x);
    let y1 = min(y0 + 1u, max_y);
    let x1 = min(x0 + 1u, max_x);

    let image = pos.z * params.in_h * params.in_w;
    let row0 = image + y0 * params.in_w;
    let row1 = image + y1 * params.in_w;
    let weight_x = x - f32(x0);
    let top = lerp(a[row0 + x0], a[row0 + x1], weight_x);
    let bottom = lerp(a[row1 + x0], a[row1 + x1], weight_x);
    result[(pos.z * params.out_h + pos.y) * params.out_w + pos.x] =
        lerp(top, bottom, y - f32(y0));
}
