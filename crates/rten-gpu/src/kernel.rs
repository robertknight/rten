//! Kernels that are written using rten-gpu-kernel.
//!
//! Each kernel is described by a type that implements [`KernelTemplate`]. Variants of it are
//! recorded when they are first used. Backends get the source from a [`RecordedKernel`], and compile
//! it.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use rten_gpu_kernel::args::{Identifier, Inputs, ParamStruct, ParamType, Params};
use rten_gpu_kernel::backend::{ElementType, Language, LaunchGrid};
#[cfg(any(test, feature = "testing"))]
use rten_gpu_kernel::interpreter::{InputData, OutputData};
use rten_gpu_kernel::{Fields, KernelBuilder, Slots, Stored};

use crate::GpuError;
use crate::device::{BufferSlice, Grid};
use crate::tensor::DataType;

/// A template for a kernel, which is written using rten-gpu-kernel.
///
/// The fields of the type are the template's arguments. Each combination of values that is used is
/// recorded and compiled separately, so use [`Params`](Self::Params) instead for anything that can
/// be supplied when launching the kernel.
pub trait KernelTemplate: Clone + fmt::Debug + Eq + Hash + Send + 'static {
    /// Name of the function in the kernel's source. This must be a valid [`Identifier`].
    const NAME: &'static str;

    /// Inputs of the kernel. Define these using [`rten_gpu_kernel::inputs!`], or use
    /// [`rten_gpu_kernel::NoInputs`].
    type Inputs: Inputs;

    /// Parameters of the kernel. Define these using [`rten_gpu_kernel::params!`].
    type Params: ParamStruct;

    /// Whether to use more threads for long rows, if the kernel processes rows.
    ///
    /// This reduces the number of rows which are processed at the same time, so that they stay
    /// in the cache if the kernel reads them several times. Backends can ignore this.
    const SPLIT_ROWS: bool = false;

    /// Record the operations in the kernel. `inputs` and `p` contain the kernel's inputs and
    /// parameters.
    ///
    /// If a variant doesn't load an input, a tensor isn't needed for it.
    ///
    /// The kernel should write every element of its output. Any elements not written by the kernel
    /// will have whatever value they had before the kernel ran. This will either be a fixed but
    /// unspecified value, for newly allocated buffers, or the result of some previous operation.
    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r>;
}

/// Identifies a [`RecordedKernel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelId(u64);

impl fmt::Display for KernelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A recorded variant of a kernel.
pub struct RecordedKernel {
    id: KernelId,
    name: Identifier,

    /// Describes the variant, for use in errors.
    description: String,

    params_type: Identifier,

    /// Definition of `params_type` and the types that it uses.
    params_source: String,
    split_rows: bool,

    /// Types of elements in each input that the kernel loads, and the output.
    dtypes: Vec<DataType>,
    kernel: rten_gpu_kernel::Kernel,
}

impl fmt::Debug for RecordedKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.description)
    }
}

impl RecordedKernel {
    fn record<K: KernelTemplate>(template: &K) -> RecordedKernel {
        let kernel = rten_gpu_kernel::Kernel::record::<K::Inputs, K::Params>(|k, inputs, p| {
            template.record(k, inputs, p)
        });
        RecordedKernel::new(
            kernel,
            const { Identifier::new(K::NAME) },
            template,
            K::Params::NAME,
            K::Params::TYPE,
            K::SPLIT_ROWS,
        )
    }

    /// Create a `RecordedKernel` for a recorded kernel.
    ///
    /// This is separate from [`record`](Self::record) so that it is only compiled once.
    fn new(
        kernel: rten_gpu_kernel::Kernel,
        name: Identifier,
        template: &dyn fmt::Debug,
        params_type: Identifier,
        params: ParamType,
        split_rows: bool,
    ) -> RecordedKernel {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);

        let types = kernel.input_types().chain([kernel.output_type()]);
        let dtypes = types.map(|ty| match ty {
            ElementType::F32 => DataType::Float32,
            ElementType::I32 => DataType::Int32,
        });
        let dtypes = dtypes.collect();
        RecordedKernel {
            id: KernelId(NEXT_ID.fetch_add(1, Ordering::Relaxed)),
            name,
            description: format!("{template:?}"),
            params_type,
            params_source: params.definitions(),
            split_rows,
            dtypes,
            kernel,
        }
    }

    /// Return a value which is different for each kernel and variant.
    pub fn id(&self) -> KernelId {
        self.id
    }

    /// Return the name of the function in the kernel's source.
    pub fn name(&self) -> &'static str {
        self.name.as_str()
    }

    /// Return true if using more threads for long rows is expected to be faster, because the
    /// kernel reads them several times.
    pub fn split_rows(&self) -> bool {
        self.split_rows
    }

    /// Return the number of threads which compute each tile, for kernels which are launched
    /// with [`Grid::Tiles`]. This is `None` for other kernels.
    pub fn tile_threads(&self) -> Option<usize> {
        self.kernel.tile_threads()
    }

    /// Return the source of the kernel. See [`Language`] for the definitions it needs.
    pub fn source(&self, language: Language) -> Result<String, GpuError> {
        let kernel = self
            .kernel
            .write(language, self.name, self.params_type)
            .map_err(|err| GpuError::Framework(format!("failed to write {self:?}: {err}")))?;
        Ok(format!("{}{kernel}", self.params_source))
    }

    /// Return the code of a SPIR-V shader which runs the kernel.
    ///
    /// See [`rten_gpu_kernel::Kernel::write_spirv`] for how to use this. The push constants for the
    /// parameters are the bytes of the kernel's parameter struct.
    #[cfg(feature = "spirv")]
    pub fn spirv(&self) -> Result<Vec<u32>, GpuError> {
        self.kernel
            .write_spirv()
            .map_err(|err| GpuError::Framework(format!("failed to write {self:?}: {err}")))
    }

    /// Return the type of elements in each input that the kernel loads, and the output.
    pub(crate) fn dtypes(&self) -> &[DataType] {
        &self.dtypes
    }

    /// Return the values for the inputs that the kernel loads.
    ///
    /// Panics if one of them is missing.
    pub(crate) fn bind_inputs<T: Copy>(&self, inputs: &[Option<T>]) -> impl Iterator<Item = T> {
        self.kernel.bind_inputs(inputs)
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
/// This allows [`recorded_kernel`] to be compiled once, instead of for every template.
pub(crate) trait DynKernelTemplate: Any {
    fn hash_value(&self) -> u64;

    /// Return true if `other` has the same type and value.
    fn is_equal(&self, other: &dyn Any) -> bool;

    fn to_key(&self) -> Box<dyn Any + Send>;

    fn record_kernel(&self) -> RecordedKernel;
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

    fn record_kernel(&self) -> RecordedKernel {
        RecordedKernel::record(self)
    }
}

/// Return the recorded kernel for a template, after recording it if this is the first use.
pub(crate) fn recorded_kernel(template: &dyn DynKernelTemplate) -> Arc<RecordedKernel> {
    /// Kernels for each type of template and hash of its value.
    type Cache = HashMap<(TypeId, u64), Vec<(Box<dyn Any + Send>, Arc<RecordedKernel>)>>;
    static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);

    let mut cache = CACHE.lock().unwrap();
    let variants = cache
        .entry((template.type_id(), template.hash_value()))
        .or_default();
    if let Some((_, kernel)) = variants.iter().find(|(key, _)| template.is_equal(&**key)) {
        return kernel.clone();
    }
    let kernel = Arc::new(template.record_kernel());
    variants.push((template.to_key(), kernel.clone()));
    kernel
}

#[cfg(test)]
mod tests {
    use rten_gpu_kernel::args::Params;
    use rten_gpu_kernel::{Fields, KernelBuilder, Slots, Stored, inputs, params};

    use super::{KernelTemplate, RecordedKernel, recorded_kernel};
    use crate::device::{Buffer, BufferSlice, Grid};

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
            let kernel = RecordedKernel::record(&Sum { scale: 1 });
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
    fn test_recorded_kernel() {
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

        let sum = |scale| recorded_kernel(&Sum { scale }).id();
        assert_eq!(sum(1), sum(1));
        assert_ne!(sum(1), sum(2));

        // Types of kernel with equal fields are different.
        assert_ne!(recorded_kernel(&OtherSum { scale: 1 }).id(), sum(1));
    }
}
