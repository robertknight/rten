//! Operations on each element, or on pairs of elements.

use rten_gpu::{DataType, GpuError, Grid, KernelCall, Tensor};
use rten_gpu_kernel::KernelTemplate;

use crate::fusion::expression::{Expression, Value};
use crate::fusion::pending::{Computation, PendingOp};
use crate::kernels::convert::{Compare, Convert, Logical};
use crate::kernels::elementwise::{BinaryInputs, BinaryParams, UnaryInputs};
use crate::kernels::select::{Select, SelectInputs, SelectParams};
use crate::op_encoder::OpEncoder;
use crate::options::{BinaryOp, CompareOp, LogicalOp, UnaryOp};
use crate::shape::{broadcast_shapes, elementwise_grid, merge_dims};

/// Return the parameters and grid for an operation on pairs of elements from `a` and `b`,
/// which are broadcast to the shape of `out`.
fn binary_params(out: &Tensor, a: &Tensor, b: &Tensor) -> Result<(BinaryParams, Grid), GpuError> {
    let (shape, [out_strides, a_strides, b_strides]) = merge_dims(
        out.shape(),
        [
            out.strides(),
            &a.broadcast_strides(out.shape())?,
            &b.broadcast_strides(out.shape())?,
        ],
    )?;
    let params = BinaryParams {
        shape,
        out_strides,
        a_strides,
        b_strides,
    };
    Ok((params, elementwise_grid(&shape)))
}

impl OpEncoder<'_> {
    /// Apply an operation to each element of a tensor.
    pub fn unary(&mut self, op: UnaryOp, a: &Tensor) -> Result<Tensor, GpuError> {
        let out = self.alloc(a.shape())?;
        let expr = Expression::unary(op, a, &out)?;
        self.defer(Computation::Elementwise(expr), &out)?;
        Ok(out)
    }

    /// Apply an operation to each element of a tensor whose content is not needed
    /// afterwards.
    ///
    /// This is the same as [`unary`](Self::unary), except that it can overwrite `a` and
    /// any tensors which share its buffer. It is faster if it can be combined with the
    /// operation that computes `a`. This requires that no other operations have used `a`,
    /// and few were recorded in between.
    pub fn unary_overwrite(&mut self, op: UnaryOp, a: &Tensor) -> Result<Tensor, GpuError> {
        let is_combined = self
            .pending
            .iter_mut()
            .any(|pending| pending.set_activation(op, a));
        if is_combined {
            return Ok(a.clone());
        }
        self.unary(op, a)
    }

    pub(super) fn unary_into(
        &mut self,
        op: UnaryOp,
        a: &Tensor,
        out: &Tensor,
    ) -> Result<(), GpuError> {
        Expression::unary(op, a, out)?.with_kernel(|call, grid| self.dispatch_call(call, out, grid))
    }

    /// Apply an operation to pairs of elements from two tensors, which are
    /// broadcast together.
    pub fn binary(&mut self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor, GpuError> {
        let out_shape = broadcast_shapes(a.shape(), b.shape())?;
        let out = self.alloc(&out_shape)?;
        let expr = Expression::binary(op, Value::Tensor(a), Value::Tensor(b), &out)?;
        self.defer(Computation::Elementwise(expr), &out)?;
        Ok(out)
    }

    /// Compute [`binary`](Self::binary) where the content of inputs may not be needed
    /// afterwards.
    ///
    /// This can overwrite an input if its entry in `can_overwrite` is true, and any tensors
    /// which share its buffer. It is faster if this can be combined with the operation that
    /// computes this input. That is possible if it is an elementwise operation, or for some
    /// additions.
    pub fn binary_overwrite(
        &mut self,
        op: BinaryOp,
        a: &Tensor,
        b: &Tensor,
        can_overwrite: [bool; 2],
    ) -> Result<Tensor, GpuError> {
        if op == BinaryOp::Add {
            // If both inputs have been deferred, combine this with the later one.
            let combined = self
                .pending
                .iter_mut()
                .enumerate()
                .rev()
                .find_map(|(index, op)| {
                    [(a, b), (b, a)]
                        .into_iter()
                        .zip(can_overwrite)
                        .find(|((out, other), can_overwrite)| {
                            *can_overwrite && (op.set_addend(other, out) || op.set_mask(other, out))
                        })
                        .map(|((out, _), _)| (index, out))
                });
            if let Some((index, out)) = combined {
                // The other input can be computed by an operation which was deferred after
                // this one, so record that first.
                let pending = self.pending.remove(index);
                self.defer_op(pending)?;
                return Ok(out.clone());
            }
        }
        if let Some(out) = self.combine_elementwise(op, a, b, can_overwrite)? {
            return Ok(out);
        }
        self.binary(op, a, b)
    }

    /// Combine a binary operation with pending elementwise operations that compute its inputs, and
    /// which have the same output shape.
    ///
    /// Returns `None` if this is not possible.
    fn combine_elementwise(
        &mut self,
        op: BinaryOp,
        a: &Tensor,
        b: &Tensor,
        can_overwrite: [bool; 2],
    ) -> Result<Option<Tensor>, GpuError> {
        let out_shape = broadcast_shapes(a.shape(), b.shape())?;
        // An operation can't be combined if its output is also used as a tensor.
        if a.shares_buffer(b) {
            return Ok(None);
        }
        let find_pending = |x: &Tensor, can_overwrite: bool| {
            let is_match = |op: &PendingOp| {
                op.computes(x) && matches!(op.computation, Computation::Elementwise(_))
            };
            if can_overwrite && x.shape() == out_shape {
                self.pending.iter().position(is_match)
            } else {
                None
            }
        };
        let a_op = find_pending(a, can_overwrite[0]);
        let b_op = find_pending(b, can_overwrite[1]);

        // Combine as many operations as possible.
        for (a_op, b_op) in [(a_op, b_op), (a_op, None), (None, b_op)] {
            let Some(first) = a_op.into_iter().chain(b_op).min() else {
                continue;
            };
            let value = |tensor, op: Option<usize>| match op.map(|op| &self.pending[op].computation)
            {
                Some(Computation::Elementwise(expr)) => Value::Expression(expr),
                _ => Value::Tensor(tensor),
            };
            let PendingOp { out, label, .. } = &self.pending[first];
            let (out, label) = (out.clone(), *label);
            let Ok(expr) = Expression::binary(op, value(a, a_op), value(b, b_op), &out) else {
                continue;
            };
            // Remove the later operation first, so that the index of the other is still valid.
            for index in [a_op.max(b_op), a_op.min(b_op)].into_iter().flatten() {
                self.pending.remove(index);
            }
            let computation = Computation::Elementwise(expr);
            self.defer_op(PendingOp::new(computation, out.clone(), label))?;
            return Ok(Some(out));
        }
        Ok(None)
    }

    /// Convert each element of a tensor.
    pub(super) fn convert(&mut self, op: Convert, a: &Tensor) -> Result<Tensor, GpuError> {
        let out = self.alloc_with_type(op.output_type(), a.shape())?;
        let (params, grid) = binary_params(&out, a, a)?;
        self.dispatch(&op, UnaryInputs { a }, &out, &params, grid)?;
        Ok(out)
    }

    /// Convert the elements of a tensor to a different type.
    ///
    /// Floats are rounded towards zero. The result is unspecified for floats which don't fit in an
    /// integer.
    pub fn cast(&mut self, a: &Tensor, dtype: DataType) -> Result<Tensor, GpuError> {
        match (a.dtype(), dtype) {
            (DataType::Float32, DataType::Int32) => self.convert(Convert::FloatToInt, a),
            (DataType::Int32, DataType::Float32) => self.convert(Convert::IntToFloat, a),
            (DataType::Float32, DataType::Float32) | (DataType::Int32, DataType::Int32) => {
                Ok(a.clone())
            }
        }
    }

    /// Return integers which are one where an element is NaN, and zero elsewhere.
    pub fn is_nan(&mut self, a: &Tensor) -> Result<Tensor, GpuError> {
        self.convert(Convert::IsNan, a)
    }

    /// Return integers which are one where an element is infinite, and zero elsewhere.
    pub fn is_inf(&mut self, a: &Tensor) -> Result<Tensor, GpuError> {
        self.convert(Convert::IsInf, a)
    }

    /// Return integers which are one where an element of a tensor of integers is zero, and zero
    /// elsewhere.
    pub fn is_zero(&mut self, a: &Tensor) -> Result<Tensor, GpuError> {
        self.convert(Convert::IsZero, a)
    }

    /// Compare pairs of elements from two tensors, which are broadcast together.
    ///
    /// These must have the same type. The result contains integers, which are one where the
    /// comparison is true and zero elsewhere.
    pub fn compare(&mut self, op: CompareOp, a: &Tensor, b: &Tensor) -> Result<Tensor, GpuError> {
        let ints = a.dtype() == DataType::Int32;
        self.binary_int(&Compare { op, ints }, a, b)
    }

    /// Combine pairs of integers from two tensors, which are broadcast together.
    ///
    /// Integers are true if they are not zero. The result contains zeros and ones.
    pub fn logical(&mut self, op: LogicalOp, a: &Tensor, b: &Tensor) -> Result<Tensor, GpuError> {
        self.binary_int(&Logical { op }, a, b)
    }

    /// Apply an operation which returns integers to pairs of elements.
    fn binary_int<K: KernelTemplate<Inputs = BinaryInputs, Params = BinaryParams>>(
        &mut self,
        op: &K,
        a: &Tensor,
        b: &Tensor,
    ) -> Result<Tensor, GpuError> {
        let out_shape = broadcast_shapes(a.shape(), b.shape())?;
        let out = self.alloc_with_type(DataType::Int32, &out_shape)?;
        let (params, grid) = binary_params(&out, a, b)?;
        self.dispatch(op, BinaryInputs { a, b }, &out, &params, grid)?;
        Ok(out)
    }

    /// Select elements from `a` where `cond` is non-zero, or `b` otherwise.
    ///
    /// `cond` must contain integers. The inputs are broadcast together.
    pub fn select(&mut self, cond: &Tensor, a: &Tensor, b: &Tensor) -> Result<Tensor, GpuError> {
        let out_shape = broadcast_shapes(cond.shape(), &broadcast_shapes(a.shape(), b.shape())?)?;
        let out = self.alloc(&out_shape)?;
        // The output is contiguous, so its strides can be calculated from the shape.
        let (shape, [cond_strides, a_strides, b_strides, _]) = merge_dims(
            &out_shape,
            [
                &cond.broadcast_strides(&out_shape)?,
                &a.broadcast_strides(&out_shape)?,
                &b.broadcast_strides(&out_shape)?,
                out.strides(),
            ],
        )?;
        let params = SelectParams {
            shape,
            cond_strides,
            a_strides,
            b_strides,
        };
        let grid = elementwise_grid(&shape);
        let call = KernelCall::from_ng(&Select, SelectInputs { cond, a, b }, &params);
        self.dispatch_call(&call, &out, grid)?;
        Ok(out)
    }
}
