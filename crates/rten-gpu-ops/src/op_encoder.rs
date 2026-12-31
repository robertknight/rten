use rten_gpu::{
    BufferPool, DataType, Device, Element, Encoder, GpuError, Grid, InputTensors, KernelCall,
    Tensor,
};
use rten_gpu_kernel::KernelTemplate;

use crate::elementwise::UnaryOp;
use crate::matmul::MatMulOptions;
use crate::pending::{Computation, PendingOp};

/// Maximum number of operations to keep in [`OpEncoder::pending`].
///
/// These keep the buffers for their inputs in use.
const MAX_PENDING_OPS: usize = 8;

/// Records operations to run on the GPU.
///
/// This chooses which kernels to use for each operation, and can combine an operation with later
/// ones. The rules for using the results of operations are the same as for [`Encoder`].
pub struct OpEncoder<'a> {
    encoder: Encoder<'a>,
    pub(crate) matmul_options: MatMulOptions,

    /// Operations which have not been passed to `encoder` yet, so that later operations
    /// can be combined with them.
    ///
    /// These don't depend on each other. They are passed to `encoder` before recording an
    /// operation that depends on them.
    pub(crate) pending: Vec<PendingOp>,

    /// Label for operations which are recorded next.
    label: Option<u32>,
}

impl<'a> OpEncoder<'a> {
    /// Start recording operations.
    ///
    /// Temporary buffers are allocated from `pool`. This can be retrieved for
    /// use by a later encoder with [`take_pool`](Self::take_pool).
    pub fn new(device: &'a dyn Device, pool: BufferPool) -> Result<OpEncoder<'a>, GpuError> {
        Ok(OpEncoder {
            encoder: Encoder::new(device, pool)?,
            matmul_options: MatMulOptions::for_format(device.kernel_format()),
            pending: Vec::new(),
            label: None,
        })
    }

    /// Set whether matrix multiplications can round their inputs to the TF32
    /// format, if this is faster.
    ///
    /// This is disabled by default, and has no effect if the backend doesn't
    /// support it.
    pub fn set_tf32(&mut self, enabled: bool) {
        self.matmul_options.tf32 = enabled;
    }

    /// Create a tensor by copying elements from `data`.
    ///
    /// Panics if the length of `data` does not match the shape.
    pub fn tensor<T: Element>(&mut self, data: &[T], shape: &[usize]) -> Result<Tensor, GpuError> {
        self.encoder.tensor(data, shape)
    }

    /// Allocate a tensor for the output of an operation. See [`Encoder::alloc`].
    pub(crate) fn alloc(&mut self, shape: &[usize]) -> Result<Tensor, GpuError> {
        self.encoder.alloc(shape)
    }

    /// Allocate a tensor for the output of an operation. See [`Encoder::alloc_with_type`].
    pub(crate) fn alloc_with_type(
        &mut self,
        dtype: DataType,
        shape: &[usize],
    ) -> Result<Tensor, GpuError> {
        self.encoder.alloc_with_type(dtype, shape)
    }

    /// Record a kernel, after pending operations that it depends on. See [`Encoder::dispatch`].
    pub(crate) fn dispatch<'t, K: KernelTemplate>(
        &mut self,
        op: &'t K,
        inputs: InputTensors<'t, K>,
        output: &Tensor,
        params: &'t K::Params,
        grid: Grid,
    ) -> Result<(), GpuError> {
        self.dispatch_call(&KernelCall::new(op, inputs, params), output, grid)
    }

    /// Implements [`dispatch`](Self::dispatch), without depending on the type of the kernel.
    pub(crate) fn dispatch_call(
        &mut self,
        call: &KernelCall,
        output: &Tensor,
        grid: Grid,
    ) -> Result<(), GpuError> {
        let inputs: Vec<&Tensor> = call.inputs().collect();
        self.record_dependencies(&inputs, output)?;
        self.encoder.dispatch(call, output, grid)
    }

    /// Record an operation, but wait before passing it to the encoder if it could be
    /// combined with a later one.
    ///
    /// Fails if [`Encoder::check_tensor`] does.
    pub(crate) fn defer(&mut self, computation: Computation, out: &Tensor) -> Result<(), GpuError> {
        self.defer_op(PendingOp::new(computation, out.clone(), self.label))
    }

    /// Record an operation. See [`defer`](Self::defer).
    pub(crate) fn defer_op(&mut self, op: PendingOp) -> Result<(), GpuError> {
        let inputs: Vec<&Tensor> = op.inputs().collect();
        self.record_dependencies(&inputs, &op.out)?;
        for tensor in inputs.into_iter().chain([&op.out]) {
            self.encoder.check_tensor(tensor, DataType::Float32)?;
        }
        if !op.can_combine() {
            return op.record(&mut self.encoder, self.matmul_options);
        }
        self.pending.push(op);
        if self.pending.len() > MAX_PENDING_OPS {
            self.record_pending(|index, _| index == 0)?;
        }
        Ok(())
    }

    /// Pass pending operations to the encoder which must run before an operation that
    /// reads `inputs` and writes to `output`.
    fn record_dependencies(&mut self, inputs: &[&Tensor], output: &Tensor) -> Result<(), GpuError> {
        self.record_pending(|_, op| op.must_run_before(inputs, output))
    }

    /// Pass pending operations to the encoder for which a function returns true, given
    /// their index.
    fn record_pending(
        &mut self,
        mut should_record: impl FnMut(usize, &PendingOp) -> bool,
    ) -> Result<(), GpuError> {
        let mut index = 0;
        let ready = self.pending.extract_if(.., |op| {
            index += 1;
            should_record(index - 1, op)
        });
        for op in ready {
            self.encoder.set_label(op.label);
            op.record(&mut self.encoder, self.matmul_options)
                .map_err(|err| match err {
                    // Callers would think that a later operation is unsupported.
                    GpuError::Unsupported(details) => GpuError::Framework(details.to_string()),
                    err => err,
                })?;
        }
        self.encoder.set_label(self.label);
        Ok(())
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

    /// Set the label for operations recorded after this call.
    ///
    /// If operations are combined, this uses the label of the first one. See
    /// [`Encoder::set_label`].
    pub fn set_label(&mut self, label: Option<u32>) {
        self.label = label;
        self.encoder.set_label(label);
    }

    /// Return the label and GPU time in seconds of labeled operations. See
    /// [`Encoder::take_timings`].
    pub fn take_timings(&mut self) -> Vec<(u32, f64)> {
        self.encoder.take_timings()
    }

    /// Wait for the operations recorded so far to complete. See [`Encoder::finish`].
    pub fn finish(&mut self) -> Result<f64, GpuError> {
        self.record_pending(|_, _| true)?;
        self.encoder.finish()
    }

    /// Append the elements of a tensor to `dest` in row-major order, after waiting for the
    /// operations recorded so far. See [`Encoder::read`].
    ///
    /// Panics if the tensor is not contiguous.
    pub fn read<T: Element>(&mut self, tensor: &Tensor, dest: &mut Vec<T>) -> Result<(), GpuError> {
        self.record_pending(|_, _| true)?;
        self.encoder.read(tensor, dest)
    }

    /// Wait for operations which have been submitted to complete and return the buffer pool.
    /// Other operations may be discarded. See [`Encoder::take_pool`].
    pub fn take_pool(&mut self) -> BufferPool {
        self.pending.clear();
        self.encoder.take_pool()
    }
}
