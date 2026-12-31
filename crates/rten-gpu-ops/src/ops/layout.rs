//! Operations which change the shape of tensors, join them or add padding.

use rten_gpu::{DataType, GpuError, Tensor, checked_len};

use crate::kernels::convert::Convert;
use crate::op_encoder::OpEncoder;
use crate::options::UnaryOp;

impl OpEncoder<'_> {
    /// Return a tensor with contiguous elements, copying the input if necessary.
    pub fn contiguous(&mut self, a: &Tensor) -> Result<Tensor, GpuError> {
        if a.is_contiguous() {
            return Ok(a.clone());
        }
        match a.dtype() {
            DataType::Float32 => self.unary(UnaryOp::Identity, a),
            DataType::Int32 => self.convert(Convert::CopyInts, a),
        }
    }

    /// Change the shape of a tensor, copying the input if necessary.
    pub fn reshape(&mut self, a: &Tensor, shape: &[usize]) -> Result<Tensor, GpuError> {
        if Some(a.len()) != checked_len(shape) {
            return Err(GpuError::InvalidArgument("shape has different length"));
        }
        Ok(self.contiguous(a)?.with_shape(shape))
    }

    /// Join tensors along a dimension.
    ///
    /// Fails if there are no inputs or `dim` is out of bounds.
    pub fn concat(&mut self, inputs: &[Tensor], dim: usize) -> Result<Tensor, GpuError> {
        let Some(first) = inputs.first().filter(|first| dim < first.ndim()) else {
            return Err(GpuError::InvalidArgument("invalid concat inputs"));
        };
        let mut out_shape = first.shape().to_vec();
        out_shape[dim] = 0;
        for input in inputs {
            let matches = input.ndim() == out_shape.len()
                && (0..out_shape.len()).all(|i| i == dim || input.shape()[i] == out_shape[i]);
            if !matches {
                return Err(GpuError::InvalidArgument("concat shapes don't match"));
            }
            out_shape[dim] += input.shape()[dim];
        }
        let mut non_empty = inputs.iter().filter(|input| !input.is_empty());
        if let (Some(input), None) = (non_empty.next(), non_empty.next()) {
            return Ok(input.clone());
        }

        let out = self.alloc(&out_shape)?;
        let mut start = 0;
        for input in inputs {
            let end = start + input.shape()[dim];
            self.unary_into(UnaryOp::Identity, input, &out.slice(dim, start, end)?)?;
            start = end;
        }
        Ok(out)
    }

    /// Add elements equal to `value` to the start and end of each dimension.
    ///
    /// Fails if the length of `padding` is not the number of dimensions.
    pub fn pad(
        &mut self,
        a: &Tensor,
        padding: &[(usize, usize)],
        value: f32,
    ) -> Result<Tensor, GpuError> {
        if padding.len() != a.ndim() {
            return Err(GpuError::InvalidArgument("padding has wrong length"));
        }
        if padding.iter().all(|pad| *pad == (0, 0)) {
            return Ok(a.clone());
        }
        let out_shape: Vec<usize> = a
            .shape()
            .iter()
            .zip(padding)
            .map(|(size, (start, end))| start + size + end)
            .collect();
        let out = self.fill(&out_shape, value)?;
        let mut inner = out.clone();
        for (dim, (start, _)) in padding.iter().enumerate() {
            inner = inner.slice(dim, *start, start + a.shape()[dim])?;
        }
        self.unary_into(UnaryOp::Identity, a, &inner)?;
        Ok(out)
    }
}
