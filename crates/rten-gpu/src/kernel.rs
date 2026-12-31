//! Calls of kernels, and a cache of the kernels that have been recorded.
//!
//! Kernels are described by a [`KernelTemplate`]. Variants are recorded when they are first used.
//! Backends get the source from a [`CachedKernel`], and compile it.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;
use std::hash::{DefaultHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use rten_gpu_kernel::args::{InputValues, Inputs, Params};
use rten_gpu_kernel::backend::{ElementType, Language, LaunchGrid};
#[cfg(any(test, feature = "testing"))]
use rten_gpu_kernel::interpreter::{InputData, OutputData};
use rten_gpu_kernel::{Kernel, KernelTemplate};
use smallvec::SmallVec;

use crate::GpuError;
use crate::backend::BufferSlice;
use crate::tensor::{DataType, Tensor};

/// A tensor for each input of a kernel.
pub type InputTensors<'t, K> = <<K as KernelTemplate>::Inputs as Inputs>::Values<&'t Tensor>;

/// A kernel, with the inputs and parameters to run it with.
///
/// This doesn't depend on the type of the kernel, so code which uses it is only compiled once.
pub struct KernelCall<'a> {
    pub(crate) template: &'a dyn DynKernelTemplate,

    /// The tensor for each input, or `None` for optional inputs which are missing.
    pub(crate) inputs: SmallVec<Option<&'a Tensor>, 5>,

    /// The bytes of the kernel's parameters.
    pub(crate) params: &'a [u8],
}

impl<'a> KernelCall<'a> {
    pub fn new<K: KernelTemplate>(
        template: &'a K,
        inputs: InputTensors<'a, K>,
        params: &'a K::Params,
    ) -> KernelCall<'a> {
        KernelCall {
            template,
            inputs: inputs.values().collect(),
            params: params.as_bytes(),
        }
    }

    /// Return the tensors that are used as inputs.
    pub fn inputs(&self) -> impl Iterator<Item = &'a Tensor> + '_ {
        self.inputs.iter().copied().flatten()
    }
}

/// Describes how the work done by a kernel is divided.
///
/// A grid is empty if any of its sizes are zero, except for `row_len`. Kernels
/// don't run if the grid is empty, so it must cover everything that they write.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Grid {
    /// Each thread computes one element of a grid with this width, height and
    /// depth.
    Elements([usize; 3]),

    /// A group of threads works together on each row. Rows can have a length of
    /// zero.
    Rows { count: usize, row_len: usize },

    /// A group of threads computes each tile in a batch of matrices.
    ///
    /// This contains the number of tiles in the columns and rows of each matrix, and the
    /// number of matrices. The number of threads is
    /// [`Kernel::tile_threads`](rten_gpu_kernel::Kernel::tile_threads).
    Tiles([usize; 3]),
}

/// Identifies a [`CachedKernel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelId(u64);

impl fmt::Display for KernelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A kernel in the process-wide cache.
///
/// Backends use the [`id`](Self::id) to look up the code that they compiled for it.
pub struct CachedKernel {
    id: KernelId,
    kernel: Kernel,
}

impl fmt::Debug for CachedKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.kernel.description())
    }
}

impl CachedKernel {
    /// Create a `CachedKernel` with a new ID.
    fn new(kernel: Kernel) -> CachedKernel {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);

        CachedKernel {
            id: KernelId(NEXT_ID.fetch_add(1, Ordering::Relaxed)),
            kernel,
        }
    }

    /// Return a value which is different for each kernel and variant.
    pub fn id(&self) -> KernelId {
        self.id
    }

    pub fn kernel(&self) -> &Kernel {
        &self.kernel
    }

    /// Generate the source of the kernel. See [`Kernel::to_source`].
    pub fn to_source(&self, language: Language) -> Result<String, GpuError> {
        (self.kernel.to_source(language)).map_err(|err| self.write_error(err))
    }

    /// Generate the code of a SPIR-V shader which runs the kernel.
    ///
    /// See [`Kernel::to_spirv`] for how to use this. The push constants for the parameters are
    /// the bytes of the kernel's parameter struct.
    #[cfg(feature = "spirv")]
    pub fn to_spirv(&self) -> Result<Vec<u32>, GpuError> {
        (self.kernel.to_spirv()).map_err(|err| self.write_error(err))
    }

    /// Return the type of elements in each input that the kernel loads, and the output.
    pub(crate) fn dtypes(&self) -> impl Iterator<Item = DataType> + '_ {
        let types = (self.kernel.input_types()).chain([self.kernel.output_type()]);
        types.map(|ty| match ty {
            ElementType::F32 => DataType::Float32,
            ElementType::I32 => DataType::Int32,
        })
    }

    /// Check that the kernel only accesses elements which are inside its buffers.
    ///
    /// This fails if the caller calculated the parameters incorrectly.
    pub(crate) fn check_launch(
        &self,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError> {
        let buffer_lens = (buffers.iter()).map(|slice| slice.byte_len / size_of::<f32>());
        self.kernel
            .check_launch(params, buffer_lens, launch_grid(grid))
            .map_err(|err| self.launch_error(err))
    }

    /// Run the kernel on the CPU.
    ///
    /// The inputs and output must have the types returned by [`dtypes`](Self::dtypes).
    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn run(
        &self,
        inputs: Vec<InputData>,
        output: OutputData,
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError> {
        /// Number of threads that compute each row on GPUs.
        const THREADS: usize = 32;

        let mut buffers = rten_gpu_kernel::interpreter::Buffers::from_args(inputs, output);
        self.kernel
            .run(params, &mut buffers, launch_grid(grid), THREADS)
            .map_err(|err| self.launch_error(err))
    }

    fn write_error(&self, details: String) -> GpuError {
        GpuError::Framework(format!("failed to write {self:?}: {details}"))
    }

    fn launch_error(&self, details: String) -> GpuError {
        GpuError::Framework(format!("invalid launch of {self:?}: {details}"))
    }
}

fn launch_grid(grid: Grid) -> LaunchGrid {
    match grid {
        Grid::Elements(size) => LaunchGrid::Elements(size),
        Grid::Rows { count, .. } => LaunchGrid::Rows(count),
        Grid::Tiles(count) => LaunchGrid::Tiles(count),
    }
}

/// The parts of [`KernelTemplate`] which are needed to look up kernels, without the
/// template's type.
///
/// This allows [`cached_kernel`] to be compiled once, instead of for every template.
pub(crate) trait DynKernelTemplate: Any {
    fn hash_value(&self) -> u64;

    /// Return true if `other` has the same type and value.
    fn is_equal(&self, other: &dyn Any) -> bool;

    fn to_key(&self) -> Box<dyn Any + Send>;

    fn to_kernel(&self) -> Kernel;
}

impl<K: KernelTemplate> DynKernelTemplate for K {
    fn hash_value(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.hash(&mut hasher);
        hasher.finish()
    }

    fn is_equal(&self, other: &dyn Any) -> bool {
        other.downcast_ref::<K>() == Some(self)
    }

    fn to_key(&self) -> Box<dyn Any + Send> {
        Box::new(self.clone())
    }

    fn to_kernel(&self) -> Kernel {
        Kernel::from_template(self)
    }
}

/// Return the recorded kernel for a template, after recording it if this is the first use.
pub(crate) fn cached_kernel(template: &dyn DynKernelTemplate) -> Arc<CachedKernel> {
    /// Kernels for each type of template and hash of its value.
    type Cache = HashMap<(TypeId, u64), Vec<(Box<dyn Any + Send>, Arc<CachedKernel>)>>;
    static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);

    let mut cache = CACHE.lock().unwrap();
    let variants = cache
        .entry((template.type_id(), template.hash_value()))
        .or_default();
    if let Some((_, kernel)) = variants.iter().find(|(key, _)| template.is_equal(&**key)) {
        return kernel.clone();
    }
    let kernel = Arc::new(CachedKernel::new(template.to_kernel()));
    variants.push((template.to_key(), kernel.clone()));
    kernel
}

#[cfg(test)]
mod tests {
    use rten_gpu_kernel::args::Params;
    use rten_gpu_kernel::{
        Fields, Kernel, KernelBuilder, KernelTemplate, Slots, Stored, inputs, params,
    };

    use super::{CachedKernel, Grid, cached_kernel};
    use crate::backend::{Buffer, BufferSlice};

    inputs! {
        struct SumInputs<T> {
            a: T,
        }
    }

    params! {
        struct Sizes {
            rows: u32,
            cols: u32,
        }
    }

    /// Computes the sum of each row, multiplied by a constant.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct Sum {
        scale: i8,
    }

    impl KernelTemplate for Sum {
        const NAME: &'static str = "sum";
        type Inputs = SumInputs;
        type Params = Sizes;

        fn record<'r>(
            &self,
            k: KernelBuilder<'r>,
            inputs: Slots<Self::Inputs>,
            p: Fields<Self::Params>,
        ) -> Stored<'r> {
            let rows = k.rows(p.cols);
            let a = rows.input(inputs.a);
            let out = rows.output_value();
            out.store(rows.sum(|c| a.load(c) * f32::from(self.scale)))
        }
    }

    #[derive(Debug)]
    struct TestBuffer;

    impl Buffer for TestBuffer {
        fn byte_len(&self) -> usize {
            40
        }
    }

    fn slice(byte_len: usize) -> BufferSlice<'static> {
        BufferSlice {
            buffer: &TestBuffer,
            byte_offset: 0,
            byte_len,
        }
    }

    #[test]
    fn test_check_launch() {
        struct Case {
            row_len: u32,
            byte_len: usize,
            is_valid: bool,
        }
        let cases = [
            Case {
                row_len: 5,
                byte_len: 40,
                is_valid: true,
            },
            Case {
                row_len: 6,
                byte_len: 40,
                is_valid: false,
            },
            Case {
                row_len: 5,
                byte_len: 36,
                is_valid: false,
            },
        ];
        for Case {
            row_len,
            byte_len,
            is_valid,
        } in cases
        {
            let kernel = CachedKernel::new(Kernel::from_template(&Sum { scale: 1 }));
            let grid = Grid::Rows {
                count: 2,
                row_len: row_len as usize,
            };
            let params = Sizes {
                rows: 2,
                cols: row_len,
            };
            let result = kernel.check_launch(&[slice(byte_len), slice(8)], params.as_bytes(), grid);
            assert_eq!(result.is_ok(), is_valid, "{result:?}");
        }
    }

    #[test]
    fn test_cached_kernel() {
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        struct OtherSum {
            scale: i8,
        }

        impl KernelTemplate for OtherSum {
            const NAME: &'static str = "other_sum";
            type Inputs = SumInputs;
            type Params = Sizes;

            fn record<'r>(
                &self,
                k: KernelBuilder<'r>,
                inputs: Slots<Self::Inputs>,
                p: Fields<Self::Params>,
            ) -> Stored<'r> {
                Sum { scale: self.scale }.record(k, inputs, p)
            }
        }

        let sum = |scale| cached_kernel(&Sum { scale }).id();
        assert_eq!(sum(1), sum(1));
        assert_ne!(sum(1), sum(2));

        // Types of kernel with equal fields are different.
        assert_ne!(cached_kernel(&OtherSum { scale: 1 }).id(), sum(1));
    }
}
