//! Converts einsums to matrix multiplications.

use rten_shape_inference::einsum_parser::EinsumExpr;

/// A two-input einsum converted to a matrix multiplication.
pub struct EinsumMatMul {
    /// Order of the first input's dimensions for the matmul. This is batch
    /// dimensions, followed by row dimensions and then summed dimensions.
    pub a_perm: Vec<usize>,

    /// Order of the second input's dimensions. This is batch dimensions,
    /// followed by summed dimensions and then column dimensions.
    pub b_perm: Vec<usize>,

    pub n_batch: usize,
    pub n_sum: usize,

    /// Permutation of `[batch, row, column]` dimensions to the output order.
    pub out_perm: Vec<usize>,
}

impl EinsumMatMul {
    /// Return the matmul for an equation, or `None` if it is unsupported.
    pub fn new(equation: &str) -> Option<EinsumMatMul> {
        let expr = EinsumExpr::parse(equation).ok()?;
        let [a, b] = expr.inputs.as_slice() else {
            return None;
        };
        let out = &expr.output;
        // Repeated labels and `...` are not supported.
        let is_term = |term: &str| {
            term.chars()
                .enumerate()
                .all(|(i, c)| c.is_ascii_alphabetic() && term.find(c) == Some(i))
        };
        if !is_term(a) || !is_term(b) {
            return None;
        }

        let select = |term: &str, in_other: bool, in_out: bool, other: &str| -> Vec<char> {
            term.chars()
                .filter(|&c| other.contains(c) == in_other && out.contains(c) == in_out)
                .collect()
        };
        let batch = select(a, true, true, b);
        let sum = select(a, true, false, b);
        let rows = select(a, false, true, b);
        let cols = select(b, false, true, a);
        if batch.len() + sum.len() + rows.len() != a.len()
            || batch.len() + sum.len() + cols.len() != b.len()
            || batch.len() + rows.len() + cols.len() != out.len()
        {
            return None;
        }

        let perm = |term: &str, dims: [&[char]; 3]| -> Vec<usize> {
            dims.concat()
                .iter()
                .map(|&c| term.find(c).expect("should contain label"))
                .collect()
        };
        let result_dims: String = batch.iter().chain(&rows).chain(&cols).collect();
        Some(EinsumMatMul {
            a_perm: perm(a, [&batch, &rows, &sum]),
            b_perm: perm(b, [&batch, &sum, &cols]),
            n_batch: batch.len(),
            n_sum: sum.len(),
            out_perm: out
                .chars()
                .map(|c| result_dims.find(c).expect("should contain label"))
                .collect(),
        })
    }
}
