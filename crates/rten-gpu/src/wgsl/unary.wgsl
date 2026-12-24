// Apply an operation to each element.
//
// `VARIANT` is a `UnaryOp`.

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: ElementwiseParams;

const FRAC_1_SQRT_2: f32 = 0.70710678;
const FRAC_2_PI: f32 = 0.63661977;
const FRAC_2_SQRT_PI: f32 = 1.1283792;

// Compute the error function.
//
// Based on <https://stackoverflow.com/a/35148199>. Error is less than 1 ULP.
fn erf(x: f32) -> f32 {
    let x_abs = abs(x);
    let square = x * x;
    if x_abs > 0.927734375 {
        let high = fma(x_abs, -1.72853470e-5, 3.83197126e-4);
        let low = fma(x_abs, -3.88396438e-3, 2.42546219e-2);
        var y = fma(high, square, low);
        y = fma(y, x_abs, -1.06777877e-1);
        y = fma(y, x_abs, -6.34846687e-1);
        y = fma(y, x_abs, -1.28717512e-1);
        y = 1.0 - exp(fma(y, x_abs, -x_abs));
        return select(y, -y, x < 0.0);
    }
    var y = fma(square, -5.96761703e-4, 4.99119423e-3);
    y = fma(y, square, -2.67681349e-2);
    y = fma(y, square, 1.12819925e-1);
    y = fma(y, square, -3.76125336e-1);
    y = fma(y, square, 1.28379166e-1);
    return fma(y, x, x);
}

// Compute `sin(x + quadrant * pi / 2)`.
//
// This is used instead of built-in functions because the error that Vulkan allows
// for those is too large for rotary position embeddings.
fn sin_cos(x: f32, quadrant: f32) -> f32 {
    // Subtract a multiple of `pi / 2`. This is split into parts with few enough
    // bits that the larger products are exact for `|x| < 8192`, even if `fma`
    // rounds the product.
    let n = round(x * FRAC_2_PI);
    var r = fma(n, -1.5703125, x);
    r = fma(n, -4.837512969970703125e-4, r);
    r = fma(n, -7.54978995489188216e-8, r);
    let square = r * r;

    var s = fma(square, 2.86567956e-6, -1.98559923e-4);
    s = fma(s, square, 8.33338592e-3);
    s = fma(s, square, -1.66666672e-1);
    s = fma(s, square * r, r);

    var c = fma(square, 2.44677067e-5, -1.38877297e-3);
    c = fma(c, square, 4.16666567e-2);
    c = fma(c, square, -0.5);
    c = fma(c, square, 1.0);

    let sum = n + quadrant;
    let q = sum - 4.0 * floor(sum * 0.25);
    let is_even = floor(q * 0.5) == q * 0.5;
    let value = select(c, s, is_even);
    return select(-value, value, q < 2.0);
}

// Compute `tanh(x)`. Some GPUs return NaN for large inputs to the built-in function.
fn safe_tanh(x: f32) -> f32 {
    return tanh(min(max(x, -20.0), 20.0));
}

fn apply(x: f32) -> f32 {
    let arg0 = params.args[0];
    let arg1 = params.args[1];
    switch VARIANT {
        case UNARY_ERF: { return erf(x); }
        case UNARY_EXP: { return exp(x); }
        case UNARY_GELU: { return x * 0.5 * (1.0 + erf(x * FRAC_1_SQRT_2)); }
        case UNARY_APPROX_GELU: {
            let y = FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * (x + 0.044715 * x * x * x);
            return 0.5 * x * (1.0 + safe_tanh(y));
        }
        case UNARY_NEG: { return -x; }
        case UNARY_RELU: { return max(x, 0.0); }
        case UNARY_SIGMOID: { return 1.0 / (1.0 + exp(-x)); }
        case UNARY_SILU: { return x / (1.0 + exp(-x)); }
        case UNARY_SQRT: { return sqrt(x); }
        case UNARY_TANH: { return safe_tanh(x); }
        case UNARY_ABS: { return abs(x); }
        case UNARY_COS: { return sin_cos(x, 1.0); }
        case UNARY_SIN: { return sin_cos(x, 0.0); }
        case UNARY_LOG: { return log(x); }
        case UNARY_RECIPROCAL: { return 1.0 / x; }
        case UNARY_CEIL: { return ceil(x); }
        case UNARY_FLOOR: { return floor(x); }
        // This avoids overflow for large inputs.
        case UNARY_SOFTPLUS: { return max(x, 0.0) + log(1.0 + exp(-abs(x))); }
        case UNARY_HARD_SWISH: { return x * min(max(x / 6.0 + 0.5, 0.0), 1.0); }
        case UNARY_LEAKY_RELU: { return select(x, x * arg0, x < 0.0); }
        case UNARY_CLIP: { return min(max(x, arg0), arg1); }
        case UNARY_HARD_SIGMOID: { return min(max(x * arg0 + arg1, 0.0), 1.0); }
        case UNARY_ELU: { return select(x, arg0 * (exp(x) - 1.0), x < 0.0); }
        case UNARY_SWISH: { return x / (1.0 + exp(-arg0 * x)); }
        // `UNARY_IDENTITY`
        default: { return x; }
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn unary(@builtin(global_invocation_id) pos: vec3<u32>) {
    let x = a[element_index(pos, params.shape, params.a_strides)];
    result[element_index(pos, params.shape, params.out_strides)] = apply(x);
}
