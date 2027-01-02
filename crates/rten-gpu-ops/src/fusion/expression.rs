//! Combinations of elementwise operations, which run as a single kernel.

use rten_gpu::{DimVec, GpuError, Grid, KernelCall, Tensor};

use crate::kernels::elementwise::{Elementwise, ElementwiseInputs, ElementwiseParams};
use crate::options::{BinaryOp, UnaryOp};
use crate::shape::{MAX_DIMS, elementwise_grid, merge_dims};

/// Maximum number of tensors that an expression can read.
///
/// This is limited by the Vulkan backend, where kernels can use 6 buffers including the output.
pub(crate) const MAX_INPUTS: usize = 5;

/// Maximum number of arguments for all the unary operations in an expression.
pub(crate) const MAX_ARGS: usize = 12;

// The Vulkan backend has 256 bytes for the parameters, the offset of each buffer and the size of
// the grid.
const _: () = {
    let offsets_size = (MAX_INPUTS + 1) * size_of::<u32>();
    let grid_size = 3 * size_of::<u32>();
    assert!(size_of::<ElementwiseParams>() + offsets_size + grid_size <= 256);
};

/// Maximum number of operations in an expression.
const MAX_STEPS: usize = 32;

/// A value that is used by a [`Step`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Operand {
    /// An element of the input with this index.
    Input(usize),

    /// The result of the step with this index.
    Step(usize),
}

/// An operation in an [`Expression`]. `T` is the type of arguments. See [`UnaryOp`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Step<T = f32> {
    Unary(UnaryOp<T>, Operand),
    Binary(BinaryOp, Operand, Operand),
}

impl<T> Step<T> {
    /// Replace each argument with the result of a function.
    pub fn map<U>(self, f: impl FnMut(T) -> U) -> Step<U> {
        match self {
            Step::Unary(op, x) => Step::Unary(op.map(f), x),
            Step::Binary(op, x, y) => Step::Binary(op, x, y),
        }
    }

    /// Replace each operand with the result of a function.
    fn map_operands(self, f: impl Fn(Operand) -> Operand) -> Step<T> {
        match self {
            Step::Unary(op, x) => Step::Unary(op, f(x)),
            Step::Binary(op, x, y) => Step::Binary(op, f(x), f(y)),
        }
    }
}

/// A sequence of elementwise operations on some tensors.
///
/// The result is the value of the last step. There is always at least one step.
#[derive(Clone)]
pub(crate) struct Expression {
    steps: Vec<Step>,

    /// Tensors that the steps use, which have been broadcast to the shape of the output.
    inputs: Vec<Tensor>,

    /// Parameters for the kernel, except for the arguments of steps.
    params: ElementwiseParams,
    grid: Grid,
}

impl Expression {
    /// Create an expression which applies an operation to a tensor.
    ///
    /// The result will be written to a tensor with the same layout as `out`. This must have the
    /// same shape as `x`.
    ///
    /// Fails if `x` and `out` have too many dimensions with different layouts.
    pub fn unary(op: UnaryOp, x: &Tensor, out: &Tensor) -> Result<Expression, GpuError> {
        let steps = vec![Step::Unary(op, Operand::Input(0))];
        Self::new(steps, vec![x.clone()], out)
    }

    /// Create an expression which combines two values.
    ///
    /// Each value is either a tensor which is broadcast to the shape of `out`, or the result of
    /// another expression for an output with this shape. See [`unary`](Self::unary) for how `out`
    /// is used.
    ///
    /// Fails if the expression would be too large for a kernel, or the inputs and `out` have too
    /// many dimensions with different layouts.
    pub fn binary(op: BinaryOp, x: Value, y: Value, out: &Tensor) -> Result<Expression, GpuError> {
        let (mut steps, mut inputs) = (Vec::new(), Vec::new());
        let x = x.append_to(&mut steps, &mut inputs, out)?;
        let y = y.append_to(&mut steps, &mut inputs, out)?;
        steps.push(Step::Binary(op, x, y));
        Self::new(steps, inputs, out)
    }

    fn new(steps: Vec<Step>, inputs: Vec<Tensor>, out: &Tensor) -> Result<Expression, GpuError> {
        if inputs.len() > MAX_INPUTS || !can_run_steps(&steps) {
            return Err(GpuError::Unsupported("expression is too large"));
        }
        let no_strides = DimVec::from_iter(std::iter::repeat_n(0, out.ndim()));
        let mut strides = [no_strides.as_slice(); MAX_INPUTS + 1];
        strides[0] = out.strides();
        for (strides, input) in strides[1..].iter_mut().zip(&inputs) {
            *strides = input.strides();
        }
        let (shape, [out_strides, input_strides @ ..]) = merge_dims(out.shape(), strides)?;
        let mut flat_strides = [0; MAX_INPUTS * MAX_DIMS];
        flat_strides.copy_from_slice(input_strides.as_flattened());
        Ok(Expression {
            steps,
            inputs,
            params: ElementwiseParams {
                shape,
                out_strides,
                input_strides: flat_strides,
                args: [0.; MAX_ARGS],
            },
            grid: elementwise_grid(&shape),
        })
    }

    /// Apply an operation to the result. Returns false if the expression would be too large for a
    /// kernel.
    pub fn push_unary(&mut self, op: UnaryOp) -> bool {
        self.steps.push(Step::Unary(op, last_step(&self.steps)));
        let is_supported = can_run_steps(&self.steps);
        if !is_supported {
            self.steps.pop();
        }
        is_supported
    }

    pub fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }

    /// Call a function with the kernel that writes the result to an output, and its grid.
    pub fn with_kernel(
        &self,
        f: impl FnOnce(&KernelCall, Grid) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let mut params = self.params;
        for (param, arg) in params.args.iter_mut().zip(step_args(&self.steps)) {
            *param = arg;
        }
        let kernel = Elementwise {
            n_inputs: self.inputs.len(),
            steps: self.steps.iter().map(|step| step.map(|_| ())).collect(),
        };
        let input = |index| self.inputs.get(index);
        let inputs = ElementwiseInputs {
            a: input(0),
            b: input(1),
            c: input(2),
            d: input(3),
            e: input(4),
        };
        f(&KernelCall::from_ng(&kernel, inputs, &params), self.grid)
    }
}

/// Return the operand for the result of the last step.
fn last_step(steps: &[Step]) -> Operand {
    Operand::Step(steps.len() - 1)
}

/// Return the arguments of all steps.
fn step_args(steps: &[Step]) -> Vec<f32> {
    let mut args = Vec::new();
    for step in steps {
        step.map(|arg| args.push(arg));
    }
    args
}

/// Return true if a kernel can run this many steps with their arguments.
fn can_run_steps(steps: &[Step]) -> bool {
    steps.len() <= MAX_STEPS && step_args(steps).len() <= MAX_ARGS
}

/// A value to use in an [`Expression`].
#[derive(Copy, Clone)]
pub(crate) enum Value<'a> {
    Tensor(&'a Tensor),
    Expression(&'a Expression),
}

impl Value<'_> {
    /// Append the steps and inputs which compute this value to those of another expression, and
    /// return the operand for the result.
    ///
    /// Tensors are broadcast to the shape of `out`.
    fn append_to(
        self,
        steps: &mut Vec<Step>,
        inputs: &mut Vec<Tensor>,
        out: &Tensor,
    ) -> Result<Operand, GpuError> {
        // Return the operand for an input, after adding it if it is new.
        let mut add_input = |tensor: Tensor| {
            let index = inputs.iter().position(|input| input.is_same(&tensor));
            Operand::Input(index.unwrap_or_else(|| {
                inputs.push(tensor);
                inputs.len() - 1
            }))
        };
        match self {
            Value::Tensor(tensor) => Ok(add_input(tensor.broadcast(out.shape())?)),
            Value::Expression(expr) => {
                let inputs: Vec<Operand> = expr.inputs.iter().cloned().map(add_input).collect();
                let first_step = steps.len();
                steps.extend(expr.steps.iter().map(|step| {
                    step.map_operands(|operand| match operand {
                        Operand::Input(index) => inputs[index],
                        Operand::Step(index) => Operand::Step(first_step + index),
                    })
                }));
                Ok(last_step(steps))
            }
        }
    }
}
