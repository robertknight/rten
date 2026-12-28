//! Kernels that are written using rten-tile.
//!
//! Each kernel is a type that implements [`TileOp`]. Kernels are recorded when they are first
//! used. Backends get the source from a [`TileKernel`], and compile it.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use rten_tile::{ElementType, Group, Language, LaunchGrid, Param};

use crate::GpuError;
use crate::device::{BufferSlice, Commands, Grid};
use crate::params::{ParamStruct, Params};
use crate::tensor::DataType;

mod elementwise;
mod gru;
mod images;
mod matmul;
mod rows;
#[cfg(feature = "testing")]
mod variants;
mod winograd;

pub(crate) use elementwise::{
    Binary, ElementwiseParams, Fill, FillParams, Gather, GatherParams, Select, SelectParams, Unary,
};
pub(crate) use gru::{GruParams, GruStep};
pub(crate) use images::{
    Col2Im, DepthwiseConv, GridSample, GridSampleParams, Im2Col, Pool, ResizeLinear, ResizeParams,
};
pub use matmul::TileMatMul;
pub(crate) use matmul::{
    BiasType, MatMulOutput, MatMulOutputParams, TileMatMulParams, TiledMatMul,
};
pub(crate) use rows::{LayerNorm, LayerNormParams, Reduce, ReduceParams, Softmax, SoftmaxParams};
#[cfg(feature = "testing")]
pub use variants::tile_kernel_variants;
pub(crate) use winograd::{WinogradInput, WinogradOutput, WinogradParams, WinogradWeights};

/// A kernel which is written using rten-tile.
///
/// The value describes a variant of the kernel. Each one which is used is recorded and compiled
/// separately, so it should not contain anything that can be a parameter instead.
pub(crate) trait TileOp: Clone + fmt::Debug + Eq + Hash + Send + 'static {
    /// Name of the function in the kernel's source.
    const NAME: &'static str;

    type Params: ParamStruct;

    /// Whether to use more threads for long rows, if the kernel processes rows.
    ///
    /// This reduces the number of rows which are processed at the same time, so that they stay
    /// in the cache if the kernel reads them several times. Backends can ignore this.
    const SPLIT_ROWS: bool = false;

    /// Record the operations in the kernel.
    fn record(&self, g: &Group);
}

/// Identifies a [`TileKernel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelId(u64);

/// A recorded variant of a kernel.
pub struct TileKernel {
    id: KernelId,
    name: &'static str,

    /// Describes the variant, for use in errors.
    description: String,

    params_type: &'static str,

    /// Definition of `params_type` and the types that it uses.
    params_source: String,
    split_rows: bool,

    /// Types of elements in each input and the output.
    dtypes: Vec<DataType>,
    kernel: rten_tile::Kernel,
}

impl fmt::Debug for TileKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.description)
    }
}

impl TileKernel {
    fn record<K: TileOp>(op: &K) -> TileKernel {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);

        let kernel = rten_tile::Kernel::record(|g| op.record(g));
        let inputs = kernel.input_types().map(|ty| match ty {
            ElementType::F32 => DataType::Float32,
            ElementType::I32 => DataType::Int32,
        });
        let dtypes = inputs.chain([DataType::Float32]).collect();
        let mut definitions = Vec::new();
        K::Params::add_definitions(&mut definitions);
        TileKernel {
            id: KernelId(NEXT_ID.fetch_add(1, Ordering::Relaxed)),
            name: K::NAME,
            description: format!("{op:?}"),
            params_type: K::Params::NAME,
            params_source: definitions.concat(),
            split_rows: K::SPLIT_ROWS,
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
        self.name
    }

    /// Return true if using more threads for long rows is expected to be faster, because the
    /// kernel reads them several times.
    pub fn split_rows(&self) -> bool {
        self.split_rows
    }

    /// Return the source of the kernel. See [`Language`] for the definitions it needs.
    pub fn source(&self, language: Language) -> Result<String, GpuError> {
        let kernel = self
            .kernel
            .write(language, self.name, self.params_type)
            .map_err(|err| GpuError::Framework(format!("failed to write {self:?}: {err}")))?;
        Ok(format!("{}{kernel}", self.params_source))
    }

    /// Return the type of elements in each input and the output.
    pub(crate) fn dtypes(&self) -> &[DataType] {
        &self.dtypes
    }

    /// Check that the kernel only accesses elements which are inside its buffers.
    ///
    /// This fails if the caller calculated the parameters incorrectly.
    fn check_launch<P: Params>(
        &self,
        buffers: &[BufferSlice],
        params: &P,
        grid: Grid,
    ) -> Result<(), GpuError> {
        let launch_grid = match grid {
            Grid::Elements(size) => LaunchGrid::Elements(size),
            Grid::Rows { count, .. } => LaunchGrid::Rows(count),
            Grid::Tiles { count, .. } => LaunchGrid::Tiles(count),
        };
        let buffer_lens = buffers.iter().map(|slice| {
            let byte_len = slice.buffer.byte_len();
            byte_len.saturating_sub(slice.byte_offset) / size_of::<f32>()
        });
        self.kernel
            .check_launch(&ParamFields(params), buffer_lens, launch_grid)
            .map_err(|err| GpuError::Framework(format!("invalid launch of {self:?}: {err}")))
    }
}

/// Return the recorded kernel for an operation.
pub(crate) fn tile_kernel<K: TileOp>(op: &K) -> Arc<TileKernel> {
    /// Contains a `HashMap<K, Arc<TileKernel>>` for each type of kernel.
    type Cache = HashMap<TypeId, Box<dyn Any + Send>>;
    static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);

    let mut cache = CACHE.lock().unwrap();
    let variants = cache
        .entry(TypeId::of::<K>())
        .or_insert_with(|| Box::new(HashMap::<K, Arc<TileKernel>>::new()))
        .downcast_mut::<HashMap<K, Arc<TileKernel>>>()
        .expect("entry should have the type for its key");
    if let Some(kernel) = variants.get(op) {
        return kernel.clone();
    }
    let kernel = Arc::new(TileKernel::record(op));
    variants.insert(op.clone(), kernel.clone());
    kernel
}

impl dyn Commands + '_ {
    /// Record a command to run a kernel. This does nothing if the grid is empty.
    ///
    /// `buffers` contains the inputs followed by the output. Fails if the kernel would access
    /// elements outside of them.
    ///
    /// # Safety
    ///
    /// The requirements for using the buffers at the same time as other commands, and for their
    /// types, are the same as for [`Commands::dispatch`].
    pub(crate) unsafe fn dispatch_op<K: TileOp>(
        &mut self,
        op: &K,
        buffers: &[BufferSlice],
        params: &K::Params,
        grid: Grid,
    ) -> Result<(), GpuError> {
        let kernel = tile_kernel(op);
        // `check_launch` ignores extra buffers.
        assert_eq!(buffers.len(), kernel.dtypes.len());
        kernel.check_launch(buffers, params, grid)?;
        // Safety: The parameters have the type that the kernel uses, and accesses were checked.
        // The caller ensures that the buffers can be used.
        unsafe { self.dispatch(&kernel, buffers, params.as_bytes(), grid) }
    }
}

/// Return all combinations of values for some flags.
#[cfg(any(test, feature = "testing"))]
fn all_flags<const N: usize>() -> impl Iterator<Item = [bool; N]> {
    (0..1 << N).map(|bits| std::array::from_fn(|i| bits & (1 << i) != 0))
}

/// Looks up fields of a kernel's parameters.
struct ParamFields<'a, P>(&'a P);

impl<P: Params> rten_tile::Params for ParamFields<'_, P> {
    fn get(&self, param: Param) -> Option<u32> {
        let mut words = P::field_words(param.name)?;
        let word = words.nth(param.index.unwrap_or(0))?;
        let bytes = self.0.as_bytes().get(word * 4..)?.first_chunk()?;
        Some(u32::from_ne_bytes(*bytes))
    }
}

#[cfg(test)]
mod tests {
    use rten_tile::{Param, Params};

    use super::{
        ElementwiseParams, ParamFields, Reduce, ReduceParams, TileKernel, Unary, tile_kernel,
    };
    use crate::device::{Buffer, BufferSlice, Grid};
    use crate::elementwise::{UnaryFn, UnaryOp};
    use crate::kernels::ReduceOp;

    #[test]
    fn test_param_fields() {
        let params = ElementwiseParams {
            out_strides: [1, 2, 3, 4, 5].into(),
            args: [0.5, 1.5],
            ..Default::default()
        };
        let fields = ParamFields(&params);
        let get = |name, index| fields.get(Param { name, index });
        assert_eq!(get("out_strides.dims", Some(3)), Some(4));
        assert_eq!(get("args", Some(1)), Some(1.5f32.to_bits()));
        assert_eq!(get("args", Some(2)), None);
        assert_eq!(get("out_strides.other", None), None);
        assert_eq!(get("other", None), None);
    }

    #[test]
    fn test_check_launch() {
        #[derive(Debug)]
        struct TestBuffer;

        impl Buffer for TestBuffer {
            fn byte_len(&self) -> usize {
                40
            }
        }

        struct Case {
            row_len: u32,
            byte_offset: usize,
            is_valid: bool,
        }
        let cases = [
            Case {
                row_len: 5,
                byte_offset: 0,
                is_valid: true,
            },
            Case {
                row_len: 6,
                byte_offset: 0,
                is_valid: false,
            },
            Case {
                row_len: 5,
                byte_offset: 4,
                is_valid: false,
            },
        ];
        for Case {
            row_len,
            byte_offset,
            is_valid,
        } in cases
        {
            let slice = |byte_offset| BufferSlice {
                buffer: &TestBuffer,
                byte_offset,
            };
            let kernel = TileKernel::record(&Reduce { op: ReduceOp::Sum });
            let grid = Grid::Rows {
                count: 2,
                row_len: row_len as usize,
            };
            let buffers = [slice(byte_offset), slice(0)];
            let result = kernel.check_launch(&buffers, &ReduceParams { row_len }, grid);
            assert_eq!(result.is_ok(), is_valid, "{result:?}");
        }
    }

    #[test]
    fn test_tile_kernel() {
        let unary = |op| tile_kernel(&Unary { op: UnaryFn(op) }).id();
        let clip = |max| UnaryOp::Clip { min: 0., max };
        assert_eq!(unary(clip(1.)), unary(clip(2.)));
        assert_ne!(unary(clip(1.)), unary(UnaryOp::Relu));

        // Types of kernel with equal fields are different.
        let sum = tile_kernel(&Reduce { op: ReduceOp::Sum });
        assert_ne!(sum.id(), unary(UnaryOp::Identity));
    }
}
