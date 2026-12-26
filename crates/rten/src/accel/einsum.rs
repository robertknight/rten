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

/// Shapes of the matrices for an [`EinsumMatMul`], with one batch dimension.
pub struct EinsumShapes {
    /// Shape of the first input, after permuting and reshaping it.
    pub a: [usize; 3],

    /// Shape of the second input, after permuting and reshaping it.
    pub b: [usize; 3],

    /// Shape of the output before permuting it, with all of its dimensions.
    pub out: Vec<usize>,
}

impl EinsumMatMul {
    /// Return the shapes of the matrices for given input shapes, or `None` if the inputs
    /// don't match the equation.
    pub fn shapes(&self, a_shape: &[usize], b_shape: &[usize]) -> Option<EinsumShapes> {
        if a_shape.len() != self.a_perm.len() || b_shape.len() != self.b_perm.len() {
            return None;
        }
        let permute = |shape: &[usize], perm: &[usize]| -> Vec<usize> {
            perm.iter().map(|dim| shape[*dim]).collect()
        };
        let a_shape = permute(a_shape, &self.a_perm);
        let b_shape = permute(b_shape, &self.b_perm);
        let (batch, a_dims) = a_shape.split_at(self.n_batch);
        let (rows, a_sum) = a_dims.split_at(a_dims.len() - self.n_sum);
        let (b_batch, b_dims) = b_shape.split_at(self.n_batch);
        let (b_sum, cols) = b_dims.split_at(self.n_sum);
        if batch != b_batch || a_sum != b_sum {
            return None;
        }
        let len = |dims: &[usize]| dims.iter().product::<usize>();
        Some(EinsumShapes {
            a: [len(batch), len(rows), len(a_sum)],
            b: [len(batch), len(a_sum), len(cols)],
            out: [batch, rows, cols].concat(),
        })
    }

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
