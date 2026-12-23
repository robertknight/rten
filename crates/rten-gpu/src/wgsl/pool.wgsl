// Apply max or average pooling to each channel.
//
// `VARIANT` is a `PoolOp`. The grid's size is `[out_w, out_h, batch * channels]`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: WindowParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn pool(@builtin(global_invocation_id) pos: vec3<u32>) {
    let is_max = VARIANT == POOL_MAX;
    let image = pos.z * params.in_h * params.in_w;

    var acc = select(0.0, LOWEST, is_max);
    var count = 0u;
    for (var ky = 0u; ky < params.kernel_h; ky++) {
        // If the position is negative this wraps to a large value.
        let y = pos.y * params.stride_y + ky - params.pad_top;
        if y >= params.in_h {
            continue;
        }
        for (var kx = 0u; kx < params.kernel_w; kx++) {
            let x = pos.x * params.stride_x + kx - params.pad_left;
            if x < params.in_w {
                let value = a[image + y * params.in_w + x];
                acc = select(acc + value, max(acc, value), is_max);
                count++;
            }
        }
    }
    if VARIANT == POOL_AVERAGE {
        acc /= f32(count);
    } else if VARIANT == POOL_AVERAGE_WITH_PADDING {
        acc /= f32(params.kernel_h * params.kernel_w);
    }
    result[(pos.z * params.out_h + pos.y) * params.out_w + pos.x] = acc;
}
