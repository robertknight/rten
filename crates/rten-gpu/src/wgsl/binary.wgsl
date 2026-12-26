// Apply an operation to pairs of elements, followed by a unary operation.
//
// `VARIANT` contains a `BinaryOp` in the low 8 bits and a `UnaryOp` in the others.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: ElementwiseParams;

// Compute `x` to the power `y`. The built-in function doesn't support negative bases.
fn power(x: f32, y: f32) -> f32 {
    if y == 0.0 {
        return 1.0;
    }
    if y == 2.0 {
        return x * x;
    }
    // If `y` is not an integer, there is no result for negative bases.
    let is_integer = floor(y) == y;
    let is_odd = floor(y * 0.5) != y * 0.5;
    let value = pow(select(x, abs(x), is_integer), y);
    return select(value, -value, (x < 0.0) & is_odd);
}

fn apply(x: f32, y: f32) -> f32 {
    switch VARIANT & 0xff {
        case BINARY_SUB: { return x - y; }
        case BINARY_MUL: { return x * y; }
        case BINARY_DIV: { return x / y; }
        case BINARY_POW: { return power(x, y); }
        case BINARY_MIN: { return min(x, y); }
        case BINARY_MAX: { return max(x, y); }
        // `BINARY_ADD`
        default: { return x + y; }
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn binary(@builtin(global_invocation_id) pos: vec3<u32>) {
    let x = a[element_index(pos, params.shape, params.a_strides)];
    let y = b[element_index(pos, params.shape, params.b_strides)];
    let value = apply_unary(VARIANT >> 8, apply(x, y), params.args[0], params.args[1]);
    result[element_index(pos, params.shape, params.out_strides)] = value;
}
