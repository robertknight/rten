//! Calls of kernels, and a cache of the kernels that have been recorded.
//!
//! Kernels are described by a `KernelTemplate`. Variants are recorded when they are first used.
//! Backends get the source from a [`CachedKernel`], and compile it.
//!
//! There are two kinds of kernel while operations are moved from [`rten_gpu_kernel`] to
//! [`rten_gpu_kernel_ng`]. [`CachedKernel`] hides the differences from the rest of this crate and
//! from backends.

use std::any::{Any, TypeId};
use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use rten_gpu_kernel::args::{InputValues, Inputs, Params};
use rten_gpu_kernel::backend::{ElementType, Language, LaunchGrid};
#[cfg(any(test, feature = "testing"))]
use rten_gpu_kernel::interpreter::{InputData, OutputData};
use rten_gpu_kernel::{Kernel, KernelTemplate};
use rten_gpu_kernel_ng as ng;
use smallvec::SmallVec;

use crate::backend::BufferSlice;
use crate::tensor::{DataType, Tensor};
use crate::{Device, GpuError};

/// A tensor for each input of a kernel.
pub type InputTensors<'t, K> = <<K as KernelTemplate>::Inputs as Inputs>::Values<&'t Tensor>;

/// A tensor for each input of a kernel that is written using [`rten_gpu_kernel_ng`].
pub type NgInputTensors<'t, K> =
    <<K as ng::KernelTemplate>::Inputs as ng::args::Inputs>::Values<&'t Tensor>;

/// A kernel, with the inputs and parameters to run it with.
///
/// This doesn't depend on the type of the kernel, so code which uses it is only compiled once.
pub struct KernelCall<'a> {
    pub(crate) template: TemplateRef<'a>,
    pub(crate) inputs: NamedInputs<'a>,

    /// The bytes of the kernel's parameters.
    pub(crate) params: Cow<'a, [u8]>,
}

impl<'a> KernelCall<'a> {
    pub fn new<K: KernelTemplate>(
        template: &'a K,
        inputs: InputTensors<'a, K>,
        params: &'a K::Params,
    ) -> KernelCall<'a> {
        KernelCall {
            template: TemplateRef::new(template),
            inputs: inputs.values().map(|input| ("", input)).collect(),
            params: Cow::Borrowed(params.as_bytes()),
        }
    }

    /// Create a call of a kernel that is written using [`rten_gpu_kernel_ng`].
    pub fn from_ng<K: ng::KernelTemplate>(
        template: &'a K,
        inputs: NgInputTensors<'a, K>,
        params: &K::Params,
    ) -> KernelCall<'a> {
        KernelCall {
            template: TemplateRef::from_ng(template),
            inputs: ng::args::InputValues::values(&inputs).collect(),
            params: (ng::args::Params::values(params).iter())
                .flat_map(|x| x.to_ne_bytes())
                .collect(),
        }
    }

    /// Return the tensors that are used as inputs.
    pub fn inputs(&self) -> impl Iterator<Item = &'a Tensor> + '_ {
        self.inputs.iter().filter_map(|(_, input)| *input)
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
    /// number of matrices. The kernel chooses the number of threads.
    Tiles([usize; 3]),
}

/// The threads that a device launches to run a kernel. This is created from a [`Grid`].
///
/// The grid is empty if any of the sizes are zero.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ThreadGrid {
    /// Number of threads in each dimension. The device chooses how to divide them into groups.
    Threads([usize; 3]),

    /// Groups of threads.
    Groups {
        /// Number of groups in each dimension.
        count: [usize; 3],

        /// Number of threads in each dimension of a group.
        size: [usize; 3],
    },
}

impl ThreadGrid {
    fn is_empty(&self) -> bool {
        let (ThreadGrid::Threads(count) | ThreadGrid::Groups { count, .. }) = self;
        count.contains(&0)
    }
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
    kernel: Recorded,
}

/// A recorded kernel of either kind.
enum Recorded {
    Old(Kernel),
    Ng {
        kernel: ng::Kernel,
        description: String,
    },
}

impl fmt::Debug for CachedKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kernel {
            Recorded::Old(kernel) => f.write_str(kernel.description()),
            Recorded::Ng { description, .. } => f.write_str(description),
        }
    }
}

impl CachedKernel {
    /// Create a `CachedKernel` with a new ID.
    fn new(kernel: Recorded) -> CachedKernel {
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

    /// Return the name of the function in the kernel's code.
    pub fn name(&self) -> &str {
        match &self.kernel {
            Recorded::Old(kernel) => kernel.name(),
            Recorded::Ng { kernel, .. } => kernel.name(),
        }
    }

    /// Return true if the kernel's code has an argument for the parameters.
    pub fn has_params(&self) -> bool {
        match &self.kernel {
            Recorded::Old(_) => true,
            Recorded::Ng { kernel, .. } => kernel.has_params(),
        }
    }

    /// Return the number of threads in each dimension of a group, if the kernel only supports one
    /// size.
    pub fn required_group_size(&self) -> Option<[usize; 3]> {
        match &self.kernel {
            Recorded::Old(kernel) => kernel.tile_threads().map(|threads| [threads, 1, 1]),
            Recorded::Ng { kernel, .. } => {
                let mut size = [1; 3];
                for (size, required) in size.iter_mut().zip(kernel.required_group_size()?) {
                    *size = *required as usize;
                }
                Some(size)
            }
        }
    }

    /// Generate the source of the kernel.
    ///
    /// `prelude` contains the definitions which kernels that are written using [`rten_gpu_kernel`]
    /// need. See [`Kernel::to_source`].
    pub fn to_source(&self, language: Language, prelude: &str) -> Result<String, GpuError> {
        match &self.kernel {
            Recorded::Old(kernel) => {
                let source = (kernel.to_source(language)).map_err(|err| self.write_error(err))?;
                Ok(prelude.to_string() + &source)
            }
            Recorded::Ng { kernel, .. } => Ok(match language {
                Language::Metal => kernel.to_metal(),
                Language::Cuda => kernel.to_cuda(),
            }),
        }
    }

    /// Generate the code of a SPIR-V shader which runs the kernel.
    ///
    /// See [`Kernel::to_spirv`] for how to use this. The push constants for the parameters are
    /// the bytes of the kernel's parameter struct.
    ///
    /// Kernels that are written using [`rten_gpu_kernel_ng`] have the same bindings and push constants.
    /// [`has_linear_groups`](Self::has_linear_groups), [`uses_subgroups`](Self::uses_subgroups) and
    /// [`ng::Kernel::to_spirv`] describe the differences.
    #[cfg(feature = "spirv")]
    pub fn to_spirv(&self) -> Result<Vec<u32>, GpuError> {
        match &self.kernel {
            Recorded::Old(kernel) => kernel.to_spirv().map_err(|err| self.write_error(err)),
            Recorded::Ng { kernel, .. } => Ok(kernel.to_spirv()),
        }
    }

    /// Return true if the kernel's SPIR-V shader numbers groups along the first dimension of the
    /// dispatch and then the second. Otherwise the dispatch has the same dimensions as the grid.
    pub fn has_linear_groups(&self) -> bool {
        match &self.kernel {
            Recorded::Old(kernel) => kernel.tile_threads().is_none(),
            Recorded::Ng { .. } => true,
        }
    }

    /// Return true if each subgroup must be full, and the launch check depends on
    /// [`Device::min_subgroup_size`].
    pub fn uses_subgroups(&self) -> bool {
        match &self.kernel {
            Recorded::Old(_) => false,
            Recorded::Ng { kernel, .. } => kernel.uses_subgroups(),
        }
    }

    /// Return the tensors for the inputs that the kernel loads, in the order that its arguments
    /// have.
    pub(crate) fn bind_inputs<'t>(
        &self,
        inputs: &NamedInputs<'t>,
    ) -> Result<SmallVec<&'t Tensor, 5>, GpuError> {
        match &self.kernel {
            Recorded::Old(kernel) => {
                let inputs: SmallVec<_, 5> = inputs.iter().map(|(_, input)| *input).collect();
                Ok(kernel.bind_inputs(&*inputs).collect())
            }
            Recorded::Ng { kernel, .. } => {
                let inputs = kernel.bind_inputs(inputs.iter().copied());
                Ok(inputs.map_err(|err| self.launch_error(err))?.into())
            }
        }
    }

    /// Return the type of elements in each input that the kernel loads, and the output.
    pub(crate) fn dtypes(&self) -> SmallVec<DataType, 6> {
        match &self.kernel {
            Recorded::Old(kernel) => (kernel.input_types())
                .chain([kernel.output_type()])
                .map(|ty| match ty {
                    ElementType::F32 => DataType::Float32,
                    ElementType::I32 => DataType::Int32,
                })
                .collect(),
            Recorded::Ng { kernel, .. } => (kernel.buffer_types())
                .map(|ty| match ty {
                    ng::ElementType::F32 => DataType::Float32,
                    ng::ElementType::I32 => DataType::Int32,
                })
                .collect(),
        }
    }

    /// Check that the kernel only accesses elements which are inside its buffers, and return the
    /// threads to launch.
    ///
    /// This fails if the caller calculated the parameters incorrectly.
    pub(crate) fn check_launch(
        &self,
        device: &dyn Device,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: Grid,
    ) -> Result<ThreadGrid, GpuError> {
        let threads = match grid {
            Grid::Elements(size) => ThreadGrid::Threads(size),
            Grid::Rows { count, row_len } => ThreadGrid::Groups {
                count: [count, 1, 1],
                size: [device.row_group_size(row_len), 1, 1],
            },
            Grid::Tiles(count) => {
                let error = || self.launch_error("kernel doesn't compute tiles".to_string());
                ThreadGrid::Groups {
                    count,
                    size: self.required_group_size().ok_or_else(error)?,
                }
            }
        };
        let buffer_lens = (buffers.iter()).map(|slice| slice.byte_len / size_of::<f32>());
        let result = match &self.kernel {
            Recorded::Old(kernel) => {
                let grid = match grid {
                    Grid::Elements(size) => LaunchGrid::Elements(size),
                    Grid::Rows { count, .. } => LaunchGrid::Rows(count),
                    Grid::Tiles(count) => LaunchGrid::Tiles(count),
                };
                kernel.check_launch(params, buffer_lens, grid)
            }
            // There are no threads, so the other arguments are not used.
            Recorded::Ng { .. } if threads.is_empty() => Ok(()),
            Recorded::Ng { kernel, .. } => {
                let buffer_lens: SmallVec<usize, 6> = buffer_lens.collect();
                NgGrid::new(kernel, threads, device.min_subgroup_size()).and_then(|grid| {
                    kernel.check_launch(grid.as_grid(), &to_integers(params), &buffer_lens)
                })
            }
        };
        result.map_err(|err| self.launch_error(err))?;
        Ok(threads)
    }

    /// Run the kernel on the CPU.
    ///
    /// The inputs and output must have the types returned by [`dtypes`](Self::dtypes).
    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn run(
        &self,
        min_subgroup_size: usize,
        inputs: Vec<InputData>,
        output: OutputData,
        params: &[u8],
        grid: ThreadGrid,
    ) -> Result<(), GpuError> {
        if grid.is_empty() {
            return Ok(());
        }
        let result = match &self.kernel {
            Recorded::Old(kernel) => {
                let (grid, threads) = match grid {
                    ThreadGrid::Threads(size) => (LaunchGrid::Elements(size), 1),
                    ThreadGrid::Groups { count, size } => {
                        let grid = match kernel.tile_threads() {
                            Some(_) => LaunchGrid::Tiles(count),
                            None => LaunchGrid::Rows(count[0]),
                        };
                        (grid, size[0])
                    }
                };
                let mut buffers = rten_gpu_kernel::interpreter::Buffers::from_args(inputs, output);
                kernel.run(params, &mut buffers, grid, threads)
            }
            Recorded::Ng { kernel, .. } => {
                let to_bits = |data: InputData| -> Vec<u32> {
                    match data {
                        InputData::F32(data) => data.iter().map(|x| x.to_bits()).collect(),
                        InputData::I32(data) => data.iter().map(|x| x.cast_unsigned()).collect(),
                    }
                };
                let output_bits = to_bits(match &output {
                    OutputData::F32(data) => InputData::F32(data),
                    OutputData::I32(data) => InputData::I32(data),
                });
                let mut buffers: Vec<Vec<u32>> = (inputs.into_iter().map(to_bits))
                    .chain([output_bits])
                    .collect();
                NgGrid::new(kernel, grid, min_subgroup_size)
                    .and_then(|grid| {
                        kernel.run_with_bits(grid.as_grid(), &to_integers(params), &mut buffers)
                    })
                    .map(|_| {
                        let bits = buffers.last().unwrap();
                        match output {
                            OutputData::F32(data) => (data.iter_mut().zip(bits))
                                .for_each(|(x, bits)| *x = f32::from_bits(*bits)),
                            OutputData::I32(data) => (data.iter_mut().zip(bits))
                                .for_each(|(x, bits)| *x = bits.cast_signed()),
                        }
                    })
            }
        };
        result.map_err(|err| self.launch_error(err))
    }

    fn write_error(&self, details: String) -> GpuError {
        GpuError::Framework(format!("failed to write {self:?}: {details}"))
    }

    fn launch_error(&self, details: String) -> GpuError {
        GpuError::Framework(format!("invalid launch of {self:?}: {details}"))
    }
}

/// The grid for a kernel that is written using [`rten_gpu_kernel_ng`].
struct NgGrid {
    /// Number of threads or groups in each of the kernel's dimensions.
    count: SmallVec<u32, 3>,

    /// Number of threads in each dimension of a group, if there are groups.
    group_size: Option<SmallVec<u32, 3>>,
    min_subgroup_size: u32,
}

impl NgGrid {
    /// Fails if a size is too large, or is not one in a dimension that the kernel doesn't have.
    fn new(
        kernel: &ng::Kernel,
        grid: ThreadGrid,
        min_subgroup_size: usize,
    ) -> Result<NgGrid, String> {
        let convert = |sizes: [usize; 3], n_dims: usize| {
            if sizes[n_dims..].iter().any(|size| *size != 1) {
                return Err(format!("{sizes:?} has more than {n_dims} dimensions"));
            }
            (sizes[..n_dims].iter())
                .map(|size| u32::try_from(*size).map_err(|_| "grid is too large".to_string()))
                .collect::<Result<_, _>>()
        };
        let (count, group_size) = match grid {
            ThreadGrid::Threads(count) => (count, None),
            ThreadGrid::Groups { count, size } => {
                (count, Some(convert(size, kernel.group_dims())?))
            }
        };
        Ok(NgGrid {
            count: convert(count, kernel.grid_dims())?,
            group_size,
            min_subgroup_size: min_subgroup_size as u32,
        })
    }

    fn as_grid(&self) -> ng::Grid<'_> {
        match &self.group_size {
            Some(size) => ng::Grid::Groups {
                count: &self.count,
                size,
                min_subgroup_size: self.min_subgroup_size,
            },
            None => ng::Grid::Threads(&self.count),
        }
    }
}

/// Return the integers that the parameters of a kernel contain.
fn to_integers(params: &[u8]) -> SmallVec<u32, 16> {
    let (params, rest) = params.as_chunks::<4>();
    assert!(rest.is_empty());
    params.iter().map(|x| u32::from_ne_bytes(*x)).collect()
}

/// The name and tensor for each input of a kernel. The tensor is `None` for optional inputs which
/// are missing.
///
/// Names are empty for kernels that are written using [`rten_gpu_kernel`], where inputs are
/// identified by their position.
pub(crate) type NamedInputs<'t> = SmallVec<(&'static str, Option<&'t Tensor>), 5>;

/// A kernel's template, without its type.
///
/// This allows [`cached_kernel`] to be compiled once, instead of for every template.
pub(crate) struct TemplateRef<'a> {
    key: &'a dyn TemplateKey,

    /// Record the kernel for `key`.
    record: fn(&dyn Any) -> Recorded,
}

impl<'a> TemplateRef<'a> {
    pub(crate) fn new<K: KernelTemplate>(template: &'a K) -> TemplateRef<'a> {
        TemplateRef {
            key: template,
            record: |key| Recorded::Old(Kernel::from_template(key.downcast_ref::<K>().unwrap())),
        }
    }

    pub(crate) fn from_ng<K: ng::KernelTemplate>(template: &'a K) -> TemplateRef<'a> {
        TemplateRef {
            key: template,
            record: |key| {
                let template = key.downcast_ref::<K>().unwrap();
                Recorded::Ng {
                    kernel: ng::Kernel::from_template(template),
                    description: format!("{template:?}"),
                }
            },
        }
    }
}

/// The parts of a template which are needed to look up its kernel.
trait TemplateKey: Any {
    fn hash_value(&self) -> u64;

    /// Return true if `other` has the same type and value.
    fn is_equal(&self, other: &dyn Any) -> bool;

    fn to_key(&self) -> Box<dyn Any + Send>;
}

impl<K: Clone + Eq + Hash + Send + 'static> TemplateKey for K {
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
}

/// Return the recorded kernel for a template, after recording it if this is the first use.
pub(crate) fn cached_kernel(template: &TemplateRef) -> Arc<CachedKernel> {
    /// Kernels for each type of template and hash of its value.
    type Cache = HashMap<(TypeId, u64), Vec<(Box<dyn Any + Send>, Arc<CachedKernel>)>>;
    static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);

    let key = template.key;
    let mut cache = CACHE.lock().unwrap();
    let variants = cache.entry((key.type_id(), key.hash_value())).or_default();
    if let Some((_, kernel)) = (variants.iter()).find(|(existing, _)| key.is_equal(&**existing)) {
        return kernel.clone();
    }
    let kernel = Arc::new(CachedKernel::new((template.record)(key)));
    variants.push((key.to_key(), kernel.clone()));
    kernel
}

#[cfg(test)]
mod tests {
    use rten_gpu_kernel::args::Params;
    use rten_gpu_kernel::{
        Fields, Kernel, KernelBuilder, KernelTemplate, Slots, Stored, inputs, params,
    };

    use super::{CachedKernel, Grid, Recorded, TemplateRef, cached_kernel};
    use crate::backend::{Buffer, BufferSlice};
    use crate::testing::CpuDevice;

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
            let kernel = CachedKernel::new(Recorded::Old(Kernel::from_template(&Sum { scale: 1 })));
            let grid = Grid::Rows {
                count: 2,
                row_len: row_len as usize,
            };
            let params = Sizes {
                rows: 2,
                cols: row_len,
            };
            let result = kernel.check_launch(
                &CpuDevice,
                &[slice(byte_len), slice(8)],
                params.as_bytes(),
                grid,
            );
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

        let sum = |scale| cached_kernel(&TemplateRef::new(&Sum { scale })).id();
        assert_eq!(sum(1), sum(1));
        assert_ne!(sum(1), sum(2));

        // Types of kernel with equal fields are different.
        assert_ne!(
            cached_kernel(&TemplateRef::new(&OtherSum { scale: 1 })).id(),
            sum(1)
        );
    }
}
