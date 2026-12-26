// Add a bias and another tensor to the output of a matrix multiplication, and apply an
// activation.
//
// `VARIANT` contains `MATMUL_*` flags in the low 8 bits, and a `UnaryOp` in the others.
// `result` can use the same memory as `products`.

@group(0) @binding(0) var<storage, read> products: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read> addend: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@group(1) @binding(0) var<storage, read> params: MatMulOutputParams;

@compute @workgroup_size(WORKGROUP_SIZE)
fn matmul_output(@builtin(global_invocation_id) pos: vec3<u32>) {
    let index = (pos.z * params.rows + pos.y) * params.cols + pos.x;
    var value = products[index];
    if (VARIANT & MATMUL_HAS_ROW_BIAS) != 0 {
        value += bias[pos.y];
    }
    if (VARIANT & MATMUL_HAS_COLUMN_BIAS) != 0 {
        value += bias[pos.x];
    }
    if (VARIANT & MATMUL_HAS_ADDEND) != 0 {
        value += addend[index];
    }
    result[index] = apply_unary(VARIANT >> 8, value, params.args[0], params.args[1]);
}
