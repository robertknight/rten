//! Operations that compute each element independently, using a kernel which is written using
//! [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Expr, Fields, KernelTemplate, Slots, inputs, params};

use super::dims::{element_index, tensor_position};
use super::math::{apply_binary, apply_unary};
use crate::fusion::expression::{MAX_ARGS, MAX_INPUTS, Operand, Step};
use crate::shape::MAX_DIMS;

inputs! {
    /// Inputs of [`Elementwise`].
    pub(crate) struct ElementwiseInputs<T> {
        pub a: Option<T>,
        pub b: Option<T>,
        pub c: Option<T>,
        pub d: Option<T>,
        pub e: Option<T>,
    }
}

params! {
    /// Shapes and strides are innermost first. Shapes are padded at the end with ones.
    pub(crate) struct ElementwiseParams {
        pub shape: [u32; MAX_DIMS],
        pub out_strides: [u32; MAX_DIMS],

        /// Strides of each input, followed by those of the next one.
        pub input_strides: [u32; MAX_INPUTS * MAX_DIMS],

        /// Arguments of the steps which have any, in order.
        pub args: [f32; MAX_ARGS],
    }
}

/// Apply a sequence of operations to each group of corresponding elements in the inputs.
///
/// The result is the value of the last step.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Elementwise {
    pub n_inputs: usize,
    pub steps: Vec<Step<()>>,
}

impl KernelTemplate for Elementwise {
    const NAME: &'static str = "elementwise";
    type Inputs = ElementwiseInputs;
    type Params = ElementwiseParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<ElementwiseInputs>,
        p: Fields<'k, ElementwiseParams>,
    ) {
        let slots = [inputs.a, inputs.b, inputs.c, inputs.d, inputs.e];
        let inputs: Vec<_> = (slots.into_iter().take(self.n_inputs))
            .map(|slot| k.input(slot))
            .collect();
        let output = k.output();
        let position = tensor_position(k, p.shape);

        let (input_strides, _) = p.input_strides.as_chunks();
        let inputs: Vec<Expr<f32>> = (inputs.iter().zip(input_strides).enumerate())
            .map(|(i, (input, strides))| {
                let index = element_index(position, *strides);
                k.let_(&format!("input{i}"), input.load(index))
            })
            .collect();

        let mut args = p.args.into_iter();
        let mut results: Vec<Expr<f32>> = Vec::new();
        for (i, step) in self.steps.iter().enumerate() {
            let value = |operand| match operand {
                Operand::Input(index) => inputs[index],
                Operand::Step(index) => results[index],
            };
            let result = match step.map(|()| {
                args.next()
                    .expect("should have a parameter for each argument")
            }) {
                Step::Unary(op, x) => apply_unary(k, op, value(x)),
                Step::Binary(op, x, y) => apply_binary(k, op, value(x), value(y)),
            };
            results.push(k.let_(&format!("step{i}"), result));
        }
        let result = *results.last().expect("should have at least one step");
        output.store(element_index(position, p.out_strides), result);
    }
}

#[cfg(test)]
mod tests {
    use rten_gpu_kernel_ng::args::Params;
    use rten_gpu_kernel_ng::{Grid, Kernel};

    use super::{Elementwise, ElementwiseParams};
    use crate::fusion::expression::{MAX_ARGS, MAX_INPUTS, Operand, Step};
    use crate::options::{BinaryOp, UnaryOp};
    use crate::shape::MAX_DIMS;

    /// Return strides for inputs, padded with zeros.
    fn input_strides(strides: &[[u32; MAX_DIMS]]) -> [u32; MAX_INPUTS * MAX_DIMS] {
        let mut result = [0; MAX_INPUTS * MAX_DIMS];
        result[..strides.len() * MAX_DIMS].copy_from_slice(strides.as_flattened());
        result
    }

    #[test]
    fn test_binary_strides() {
        // `a` is transposed and `b` is broadcast.
        let a = vec![1., 2., 3., 4., 5., 6.];
        let b = vec![10., 20.];
        let params = ElementwiseParams {
            shape: [3, 2, 1, 1, 1, 1],
            input_strides: input_strides(&[[2, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]]),
            out_strides: [1, 3, 0, 0, 0, 0],
            args: [0.; MAX_ARGS],
        };
        let op = Elementwise {
            n_inputs: 2,
            steps: vec![
                Step::Binary(BinaryOp::Sub, Operand::Input(0), Operand::Input(1)),
                Step::Unary(UnaryOp::Neg, Operand::Step(0)),
            ],
        };
        let kernel = Kernel::from_template(&op);
        let mut buffers = [a, b, vec![0.; 6]];
        let grid = Grid::Threads(&[3, 2, 1]);
        kernel.run(grid, &params.values(), &mut buffers).unwrap();
        assert_eq!(buffers[2], [9., 7., 5., 18., 16., 14.]);
    }

    #[test]
    fn test_pow() {
        let nan = f32::NAN;
        let cases = [
            (3., 2., 9.),
            (-3., 2., 9.),
            (-2., 3., -8.),
            (-2., 4., 16.),
            (-2., -1., -0.5),
            (-2., 0.5, nan),
            (4., 0.5, 2.),
            (0., 0., 1.),
        ];
        let a = cases.map(|(x, _, _)| x);
        let b = cases.map(|(_, y, _)| y);
        let strides = [1, 0, 0, 0, 0, 0];
        let params = ElementwiseParams {
            shape: [8, 1, 1, 1, 1, 1],
            input_strides: input_strides(&[strides; 2]),
            out_strides: strides,
            args: [0.; MAX_ARGS],
        };
        let op = Elementwise {
            n_inputs: 2,
            steps: vec![Step::Binary(
                BinaryOp::Pow,
                Operand::Input(0),
                Operand::Input(1),
            )],
        };
        let kernel = Kernel::from_template(&op);
        let mut buffers = [a.to_vec(), b.to_vec(), vec![0.; 8]];
        let grid = Grid::Threads(&[8, 1, 1]);
        kernel.run(grid, &params.values(), &mut buffers).unwrap();
        for ((x, y, expected), actual) in cases.into_iter().zip(&buffers[2]) {
            let is_equal = (actual - expected).abs() < 1e-5 || expected.is_nan() && actual.is_nan();
            assert!(is_equal, "{x} ** {y} = {actual}");
        }
    }
}
