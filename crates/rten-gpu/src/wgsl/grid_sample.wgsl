// Sample images at positions given by a grid, using bilinear interpolation. Pixels outside
// the image are zero.
//
// `coords` has shape `[batch, out_h, out_w, 2]` and contains the X and Y coordinate for each
// output, where the image covers the range `[-1, 1]`.
//
// The grid's size is `[out_w, out_h, batch * channels]`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> coords: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: GridSampleParams;

// Convert a coordinate to a position in pixels.
//
// This limits the result to a pixel outside the image, so that it can be converted to an
// integer.
fn pixel_position(coord: f32, scale: f32, size: u32) -> f32 {
    let position = (coord + 1.0) * 0.5 * scale + params.offset;
    return min(max(position, -2.0), f32(size) + 1.0);
}

// Return an element of the image which starts at `image`, or zero if the position is outside.
fn load_pixel(image: u32, y: i32, x: i32) -> f32 {
    // Negative positions wrap to a large value. This must check the integers, as the
    // coordinates can be NaN.
    if (u32(y) < params.in_h) & (u32(x) < params.in_w) {
        return a[image + u32(y) * params.in_w + u32(x)];
    }
    return 0.0;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn grid_sample(@builtin(global_invocation_id) pos: vec3<u32>) {
    let batch = pos.z / params.channels;
    let coord_index = ((batch * params.out_h + pos.y) * params.out_w + pos.x) * 2;
    let x = pixel_position(coords[coord_index], params.scale_x, params.in_w);
    let y = pixel_position(coords[coord_index + 1], params.scale_y, params.in_h);
    let x0 = i32(floor(x));
    let y0 = i32(floor(y));
    let weight_x = x - floor(x);
    let weight_y = y - floor(y);

    let image = pos.z * params.in_h * params.in_w;
    let top_left = load_pixel(image, y0, x0);
    let top_right = load_pixel(image, y0, x0 + 1);
    let bottom_left = load_pixel(image, y0 + 1, x0);
    let bottom_right = load_pixel(image, y0 + 1, x0 + 1);
    let top = top_left + (top_right - top_left) * weight_x;
    let bottom = bottom_left + (bottom_right - bottom_left) * weight_x;
    result[(pos.z * params.out_h + pos.y) * params.out_w + pos.x] =
        top + (bottom - top) * weight_y;
}
