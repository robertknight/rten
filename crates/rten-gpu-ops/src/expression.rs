//! Combinations of elementwise operations, which run as a single kernel.

use rten_gpu::{Encoder, GpuError, Grid, KernelCall, Tensor};

use crate::elementwise::{BinaryOp, UnaryOp};
use crate::kernels::{Elementwise, ElementwiseInputs, ElementwiseParams};
use crate::ops::{elementwise_grid, merge_dims};

/// Maximum number of tensors that an expression can read.
///
/// This is limited by the Vulkan backend, where kernels can use 6 buffers including the output. The
/// parameters, with 4 bytes for each buffer and 12 bytes for the size of the grid, must also fit in
/// 256 bytes. This limits [`MAX_ARGS`].
pub(crate) const MAX_INPUTS: usize = 5;

/// Maximum number of arguments for all the unary operations in an expression.
pub(crate) const MAX_ARGS: usize = 12;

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
}

impl Expression {
    /// Create an expression which applies an operation to a tensor.
    pub fn unary(op: UnaryOp, x: &Tensor) -> Expression {
        Expression {
            steps: vec![Step::Unary(op, Operand::Input(0))],
            inputs: vec![x.clone()],
        }
    }

    /// Create an expression which combines two tensors with the same shape.
    pub fn tensors(op: BinaryOp, x: &Tensor, y: &Tensor) -> Expression {
        Self::binary(op, Value::Tensor(x), Value::Tensor(y)).unwrap()
    }

    /// Create an expression which combines two values.
    ///
    /// Each value is either a tensor which has been broadcast to the shape of the output, or the
    /// result of another expression for an output with this shape.
    ///
    /// Returns `None` if the expression would be too large for a kernel.
    pub fn binary(op: BinaryOp, x: Value, y: Value) -> Option<Expression> {
        let mut expr = Expression {
            steps: Vec::new(),
            inputs: Vec::new(),
        };
        let x = expr.add_value(x);
        let y = expr.add_value(y);
        expr.steps.push(Step::Binary(op, x, y));
        expr.is_supported().then_some(expr)
    }

    /// Apply an operation to the result. Returns false if the expression would be too large for a
    /// kernel.
    pub fn push_unary(&mut self, op: UnaryOp) -> bool {
        self.steps.push(Step::Unary(op, self.result()));
        let is_supported = self.is_supported();
        if !is_supported {
            self.steps.pop();
        }
        is_supported
    }

    pub fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }

    /// Return the operand for the value of the last step.
    fn result(&self) -> Operand {
        Operand::Step(self.steps.len() - 1)
    }

    fn add_value(&mut self, value: Value) -> Operand {
        match value {
            Value::Tensor(tensor) => self.add_input(tensor),
            Value::Expression(other) => {
                let inputs: Vec<Operand> = (other.inputs.iter())
                    .map(|input| self.add_input(input))
                    .collect();
                let first_step = self.steps.len();
                let steps = other.steps.iter().map(|step| {
                    step.map_operands(|operand| match operand {
                        Operand::Input(index) => inputs[index],
                        Operand::Step(index) => Operand::Step(first_step + index),
                    })
                });
                self.steps.extend(steps);
                self.result()
            }
        }
    }

    /// Return the operand for an input, after adding it if it is new.
    fn add_input(&mut self, tensor: &Tensor) -> Operand {
        let index = self.inputs.iter().position(|input| input.is_same(tensor));
        Operand::Input(index.unwrap_or_else(|| {
            self.inputs.push(tensor.clone());
            self.inputs.len() - 1
        }))
    }

    fn is_supported(&self) -> bool {
        self.steps.len() <= MAX_STEPS
            && self.inputs.len() <= MAX_INPUTS
            && self.args().count() <= MAX_ARGS
    }

    /// Return the arguments of all steps.
    fn args(&self) -> impl Iterator<Item = f32> {
        self.steps.iter().flat_map(|step| {
            let mut args = Vec::new();
            step.map(|arg| args.push(arg));
            args
        })
    }

    /// Return the parameters and grid for a kernel that writes the result to `out`.
    ///
    /// Fails if the inputs and output have too many different layouts for a kernel to iterate over.
    fn params(&self, out: &Tensor) -> Result<(ElementwiseParams, Grid), GpuError> {
        let no_strides = vec![0; out.ndim()];
        let mut strides = [no_strides.as_slice(); MAX_INPUTS + 1];
        strides[0] = out.strides();
        for (strides, input) in strides[1..].iter_mut().zip(&self.inputs) {
            *strides = input.strides();
        }
        let (shape, [out_strides, input_strides @ ..]) = merge_dims(out.shape(), strides)?;
        let mut args = [0.; MAX_ARGS];
        for (param, arg) in args.iter_mut().zip(self.args()) {
            *param = arg;
        }
        let params = ElementwiseParams {
            shape,
            out_strides,
            input_strides,
            args,
        };
        Ok((params, elementwise_grid(&shape)))
    }

    /// Check that a kernel can write the result to `out`. See [`params`](Self::params).
    pub fn check_output(&self, out: &Tensor) -> Result<(), GpuError> {
        self.params(out).map(|_| ())
    }

    /// Call a function with the kernel that writes the result to `out`, and its grid.
    pub fn with_kernel(
        &self,
        out: &Tensor,
        f: impl FnOnce(&KernelCall, Grid) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let (params, grid) = self.params(out)?;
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
        f(&KernelCall::new(&kernel, inputs, &params), grid)
    }

    /// Record a kernel that writes the result to `out`.
    pub fn record(&self, enc: &mut Encoder, out: &Tensor) -> Result<(), GpuError> {
        self.with_kernel(out, |call, grid| enc.dispatch(call, out, grid))
    }
}

/// A value to use in an [`Expression`].
#[derive(Copy, Clone)]
pub(crate) enum Value<'a> {
    Tensor(&'a Tensor),
    Expression(&'a Expression),
}
