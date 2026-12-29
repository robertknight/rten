//! Kernels that are written using rten-tile.
//!
//! Each kernel is a type that implements [`TileOp`]. Kernels are recorded when they are first
//! used. Backends get the source from a [`TileKernel`], and compile it.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use rten_tile::{ElementType, KernelBuilder, Language, LaunchGrid, Param, Stored};
#[cfg(any(test, feature = "testing"))]
use rten_tile::{InputData, OutputData};

use crate::GpuError;
use crate::device::{BufferSlice, Grid};
use crate::params::{ParamStruct, Params};
use crate::tensor::DataType;

/// A kernel which is written using rten-tile.
///
/// The value describes a variant of the kernel. Each one which is used is recorded and compiled
/// separately, so it should not contain anything that can be a parameter instead.
pub trait TileOp: Clone + fmt::Debug + Eq + Hash + Send + 'static {
    /// Name of the function in the kernel's source.
    const NAME: &'static str;

    type Params: ParamStruct;

    /// Whether to use more threads for long rows, if the kernel processes rows.
    ///
    /// This reduces the number of rows which are processed at the same time, so that they stay
    /// in the cache if the kernel reads them several times. Backends can ignore this.
    const SPLIT_ROWS: bool = false;

    /// Record the operations in the kernel.
    ///
    /// The kernel should write every element of its output. Any elements not written by the kernel
    /// will have whatever value they had before the kernel ran. This will either be a fixed but
    /// unspecified value, for newly allocated buffers, or the result of some previous operation.
    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r>;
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

    /// Returns the position of a parameter. See [`Params::field_words`].
    field_words: fn(&str) -> Option<Range<usize>>,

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

        let kernel = rten_tile::Kernel::record(|k| op.record(k));
        let types = kernel.input_types().chain([kernel.output_type()]);
        let dtypes = types.map(|ty| match ty {
            ElementType::F32 => DataType::Float32,
            ElementType::I32 => DataType::Int32,
        });
        let dtypes = dtypes.collect();
        let mut definitions = Vec::new();
        K::Params::add_definitions(&mut definitions);
        TileKernel {
            id: KernelId(NEXT_ID.fetch_add(1, Ordering::Relaxed)),
            name: K::NAME,
            description: format!("{op:?}"),
            params_type: K::Params::NAME,
            params_source: definitions.concat(),
            split_rows: K::SPLIT_ROWS,
            field_words: K::Params::field_words,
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
    /// See [`rten_tile::Kernel::write_spirv`] for how to use this. The push constants for the
    /// parameters are the bytes of the kernel's parameter struct.
    pub fn spirv(&self) -> Result<Vec<u32>, GpuError> {
        let params_len = (self.field_words)("").map_or(0, |words| words.len());
        self.kernel
            .write_spirv(params_len, |param| param_index(self.field_words, param))
            .map_err(|err| GpuError::Framework(format!("failed to write {self:?}: {err}")))
    }

    /// Return the type of elements in each input and the output.
    pub(crate) fn dtypes(&self) -> &[DataType] {
        &self.dtypes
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
            .check_launch(&self.param_fields(params), buffer_lens, launch_grid(grid))
            .map_err(|err| self.launch_error(err))
    }

    /// Run the kernel on the CPU.
    ///
    /// The inputs and output must have the types returned by [`dtypes`](Self::dtypes).
    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn run(
        &self,
        inputs: &[InputData],
        output: OutputData,
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError> {
        /// Number of threads that compute each row on GPUs.
        const LANES: usize = 32;

        let inputs = self.kernel.input_names().zip(inputs.iter().copied());
        let mut buffers = rten_tile::Buffers::with_types(inputs, ("result", output));
        self.kernel
            .run(
                &self.param_fields(params),
                &mut buffers,
                launch_grid(grid),
                LANES,
            )
            .map_err(|err| self.launch_error(err))
    }

    fn param_fields<'a>(&self, params: &'a [u8]) -> ParamFields<'a> {
        ParamFields {
            field_words: self.field_words,
            bytes: params,
        }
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

/// Return the recorded kernel for an operation, after recording it if this is the first use.
pub fn tile_kernel<K: TileOp>(op: &K) -> Arc<TileKernel> {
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

/// Return the position of a parameter, in units of 4 bytes.
fn param_index(field_words: fn(&str) -> Option<Range<usize>>, param: Param) -> Option<usize> {
    field_words(param.name)?.nth(param.index.unwrap_or(0))
}

/// Looks up fields of a kernel's parameters.
struct ParamFields<'a> {
    field_words: fn(&str) -> Option<Range<usize>>,
    bytes: &'a [u8],
}

impl rten_tile::Params for ParamFields<'_> {
    fn get(&self, param: Param) -> Option<u32> {
        let word = param_index(self.field_words, param)?;
        let bytes = self.bytes.get(word * 4..)?.first_chunk()?;
        Some(u32::from_ne_bytes(*bytes))
    }
}

#[cfg(test)]
mod tests {
    use rten_tile::{KernelBuilder, Param, Params as _, Stored};

    use super::{ParamFields, TileKernel, TileOp, tile_kernel};
    use crate::device::{Buffer, BufferSlice, Grid};
    use crate::params;
    use crate::params::Params;

    params! {
        struct Sizes {
            rows: u32,
            cols: u32,
        }

        struct TestParams {
            sizes: Sizes,
            scale: [f32; 2],
        }
    }

    /// Computes the sum of each row, multiplied by a constant.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct Sum {
        scale: i8,
    }

    impl TileOp for Sum {
        const NAME: &'static str = "sum";
        type Params = Sizes;

        fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
            let r = k.recorder();
            let rows = k.rows(r.param("cols"));
            let a = rows.input("a");
            let out = rows.output_value("result");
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
    fn test_param_fields() {
        let params = TestParams {
            sizes: Sizes { rows: 3, cols: 4 },
            scale: [0.5, 1.5],
        };
        let fields = ParamFields {
            field_words: TestParams::field_words,
            bytes: params.as_bytes(),
        };
        let get = |name, index| fields.get(Param { name, index });
        assert_eq!(get("sizes.cols", None), Some(4));
        assert_eq!(get("scale", Some(1)), Some(1.5f32.to_bits()));
        assert_eq!(get("scale", Some(2)), None);
        assert_eq!(get("sizes.other", None), None);
        assert_eq!(get("other", None), None);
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
            let kernel = TileKernel::record(&Sum { scale: 1 });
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
    fn test_tile_kernel() {
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        struct OtherSum {
            scale: i8,
        }

        impl TileOp for OtherSum {
            const NAME: &'static str = "other_sum";
            type Params = Sizes;

            fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
                Sum { scale: self.scale }.record(k)
            }
        }

        let sum = |scale| tile_kernel(&Sum { scale }).id();
        assert_eq!(sum(1), sum(1));
        assert_ne!(sum(1), sum(2));

        // Types of kernel with equal fields are different.
        assert_ne!(tile_kernel(&OtherSum { scale: 1 }).id(), sum(1));
    }
}
