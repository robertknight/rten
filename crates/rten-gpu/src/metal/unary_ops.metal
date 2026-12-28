// Activations that matmul kernels apply to their output.
//
// These compute the same results as the `unary` kernel in rten-gpu.

// Compute the error function.
//
// Based on <https://stackoverflow.com/a/35148199>. Error is less than 1 ULP.
static float erf(float x) {
    float x_abs = abs(x);
    float square = x * x;
    if (x_abs > 0.927734375f) {
        float high = fma(x_abs, -1.72853470e-5f, 3.83197126e-4f);
        float low = fma(x_abs, -3.88396438e-3f, 2.42546219e-2f);
        float y = fma(high, square, low);
        y = fma(y, x_abs, -1.06777877e-1f);
        y = fma(y, x_abs, -6.34846687e-1f);
        y = fma(y, x_abs, -1.28717512e-1f);
        y = 1.0f - exp(fma(y, x_abs, -x_abs));
        return x < 0.0f ? -y : y;
    }
    float y = fma(square, -5.96761703e-4f, 4.99119423e-3f);
    y = fma(y, square, -2.67681349e-2f);
    y = fma(y, square, 1.12819925e-1f);
    y = fma(y, square, -3.76125336e-1f);
    y = fma(y, square, 1.28379166e-1f);
    return fma(y, x, x);
}

// Compute `sin(x + quadrant * pi / 2)`.
static float sin_cos(float x, float quadrant) {
    // Subtract a multiple of `pi / 2`. This is split into parts with few enough
    // bits that the larger products are exact for `|x| < 8192`.
    float n = rint(x * M_2_PI_F);
    float r = fma(n, -1.5703125f, x);
    r = fma(n, -4.837512969970703125e-4f, r);
    r = fma(n, -7.54978995489188216e-8f, r);
    float square = r * r;

    float s = fma(square, 2.86567956e-6f, -1.98559923e-4f);
    s = fma(s, square, 8.33338592e-3f);
    s = fma(s, square, -1.66666672e-1f);
    s = fma(s, square * r, r);

    float c = fma(square, 2.44677067e-5f, -1.38877297e-3f);
    c = fma(c, square, 4.16666567e-2f);
    c = fma(c, square, -0.5f);
    c = fma(c, square, 1.0f);

    float sum = n + quadrant;
    float q = sum - 4.0f * floor(sum * 0.25f);
    bool is_even = floor(q * 0.5f) == q * 0.5f;
    float value = is_even ? s : c;
    return q < 2.0f ? value : -value;
}

// Compute `tanh(x)`. The built-in function returns NaN for large inputs.
static float safe_tanh(float x) {
    return tanh(clamp(x, -20.0f, 20.0f));
}

// Apply a `UnaryOp`.
static float apply_unary(int op, float x, float arg0, float arg1) {
    switch (op) {
        case UNARY_ERF: return erf(x);
        case UNARY_EXP: return exp(x);
        case UNARY_GELU: return x * 0.5f * (1.0f + erf(x * M_SQRT1_2_F));
        case UNARY_APPROX_GELU: {
            float y = M_2_SQRTPI_F * M_SQRT1_2_F * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + safe_tanh(y));
        }
        case UNARY_NEG: return -x;
        case UNARY_RELU: return max(x, 0.0f);
        case UNARY_SIGMOID: return 1.0f / (1.0f + exp(-x));
        case UNARY_SILU: return x / (1.0f + exp(-x));
        case UNARY_SQRT: return sqrt(x);
        case UNARY_TANH: return safe_tanh(x);
        case UNARY_ABS: return abs(x);
        case UNARY_COS: return sin_cos(x, 1.0f);
        case UNARY_SIN: return sin_cos(x, 0.0f);
        case UNARY_LOG: return log(x);
        case UNARY_RECIPROCAL: return 1.0f / x;
        case UNARY_CEIL: return ceil(x);
        case UNARY_FLOOR: return floor(x);
        // This avoids overflow for large inputs.
        case UNARY_SOFTPLUS: return max(x, 0.0f) + log(1.0f + exp(-abs(x)));
        case UNARY_HARD_SWISH: return x * min(max(x / 6.0f + 0.5f, 0.0f), 1.0f);
        case UNARY_LEAKY_RELU: return x < 0.0f ? x * arg0 : x;
        case UNARY_CLIP: return min(max(x, arg0), arg1);
        case UNARY_HARD_SIGMOID: return min(max(x * arg0 + arg1, 0.0f), 1.0f);
        case UNARY_ELU: return x < 0.0f ? arg0 * (exp(x) - 1.0f) : x;
        case UNARY_SWISH: return x / (1.0f + exp(-arg0 * x));
        // `UNARY_IDENTITY`
        default: return x;
    }
}
