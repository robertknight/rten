// Return the index of a position in a tensor. The grid's width and height are the
// first two dimensions and its depth is the rest.
fn element_index(pos: vec3<u32>, shape: Dims, strides: Dims) -> u32 {
    let inner = pos.x * strides.dims[0] + pos.y * strides.dims[1];
    let dim2 = pos.z % shape.dims[2];
    let rest = pos.z / shape.dims[2];
    let dim3 = rest % shape.dims[3];
    let dim4 = rest / shape.dims[3];
    return inner + dim2 * strides.dims[2] + dim3 * strides.dims[3] + dim4 * strides.dims[4];
}

