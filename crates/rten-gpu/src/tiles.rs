//! Kernels that are written using rten-tile.
//!
//! Each variant of a kernel is recorded when it is first used. Backends which compile kernels at
//! runtime get its source from [`tile_kernel`]. Launches of these kernels are checked for all
//! backends, including those which use other implementations of them.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use rten_tile::{Language, LaunchGrid, Param};

use crate::GpuError;
use crate::device::{BufferSlice, Grid, Kernel};
use crate::elementwise::{BinaryOp, UnaryOp};
use crate::interface::{
    ElementwiseParams, LayerNormParams, Params, ReduceParams, SoftmaxParams, TileMatMulParams,
};
use crate::rows::{LayerNormOp, ReduceOp, SoftmaxOp};

mod elementwise;
mod matmul;
mod rows;

pub use matmul::TileMatMul;
pub(crate) use matmul::{BiasType, MatMulOp};

/// A recorded variant of a kernel.
pub struct TileKernel {
    name: &'static str,
    params_type: String,
    kernel: rten_tile::Kernel,
}

impl TileKernel {
    fn new<P: Params>(name: &'static str, build: impl FnOnce(&rten_tile::Group)) -> TileKernel {
        TileKernel {
            name,
            params_type: P::wgsl_type(),
            kernel: rten_tile::Kernel::record(build),
        }
    }

    /// Return the source of the kernel. See [`Language`] for the definitions it needs, in
    /// addition to those returned by [`params_source`](crate::params_source).
    pub fn source(&self, language: Language) -> Result<String, GpuError> {
        self.kernel
            .write(language, self.name, &self.params_type)
            .map_err(|err| GpuError::Framework(format!("failed to write {}: {err}", self.name)))
    }
}

/// Return a variant of a kernel, or `None` if the kernel isn't written using rten-tile.
pub fn tile_kernel(kernel: Kernel) -> Option<Arc<TileKernel>> {
    static CACHE: LazyLock<Mutex<HashMap<Kernel, Arc<TileKernel>>>> = LazyLock::new(Mutex::default);

    const NAMES: [&str; 6] = [
        "unary",
        "binary",
        "reduce",
        "layer_norm",
        "softmax",
        "matmul_tiles",
    ];
    if !NAMES.contains(&kernel.name) {
        return None;
    }
    let mut cache = CACHE.lock().unwrap();
    let recorded = cache.entry(kernel).or_insert_with(|| {
        let Kernel { name, variant } = kernel;
        Arc::new(match name {
            "unary" => {
                let op = UnaryOp::ALL[variant as usize];
                TileKernel::new::<ElementwiseParams>(name, |g| elementwise::unary(g, op))
            }
            "binary" => {
                let op = BinaryOp::ALL[(variant & 0xff) as usize];
                let activation = UnaryOp::ALL[(variant >> 8) as usize];
                TileKernel::new::<ElementwiseParams>(name, |g| {
                    elementwise::binary(g, op, activation)
                })
            }
            "reduce" => {
                let op = ReduceOp::ALL[variant as usize];
                TileKernel::new::<ReduceParams>(name, |g| rows::reduce(g, op))
            }
            "layer_norm" => {
                let op = LayerNormOp::from_code(variant);
                TileKernel::new::<LayerNormParams>(name, |g| rows::layer_norm(g, op))
            }
            "softmax" => {
                let op = SoftmaxOp::from_code(variant);
                TileKernel::new::<SoftmaxParams>(name, |g| rows::softmax(g, op))
            }
            "matmul_tiles" => {
                let op = MatMulOp::from_code(variant);
                TileKernel::new::<TileMatMulParams>(name, |g| matmul::matmul(g, op))
            }
            _ => unreachable!("unknown kernel"),
        })
    });
    Some(recorded.clone())
}

/// Return all variants of the kernels that are written using rten-tile.
#[cfg(feature = "testing")]
pub fn tile_kernel_variants() -> Vec<Kernel> {
    let unary = UnaryOp::ALL.map(|op| ("unary", op.code()));
    let binary = BinaryOp::ALL.into_iter().flat_map(|op| {
        UnaryOp::ALL.map(|activation| ("binary", op.code() | (activation.code() << 8)))
    });
    let reduce = ReduceOp::ALL.map(|op| ("reduce", op.code()));
    let layer_norm = (0..16).map(|code| ("layer_norm", code));
    let softmax = SoftmaxOp::all().map(|op| ("softmax", op.code()));
    let matmul = MatMulOp::all().map(|op| ("matmul_tiles", op.code()));
    (unary
        .into_iter()
        .chain(binary)
        .chain(reduce)
        .chain(layer_norm)
        .chain(softmax)
        .chain(matmul))
    .map(|(name, variant)| Kernel { name, variant })
    .collect()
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

/// Check that a kernel only accesses elements which are inside its buffers.
///
/// This does nothing if the kernel isn't written using rten-tile. Otherwise it fails if the
/// caller calculated the parameters incorrectly.
pub(crate) fn check_launch<P: Params>(
    kernel: Kernel,
    buffers: &[BufferSlice],
    params: &P,
    grid: Grid,
) -> Result<(), GpuError> {
    let Some(tile_kernel) = tile_kernel(kernel) else {
        return Ok(());
    };
    let launch_grid = match grid {
        Grid::Elements(size) => LaunchGrid::Elements(size),
        Grid::Rows { count, .. } => LaunchGrid::Rows(count),
        Grid::Tiles { count, .. } => LaunchGrid::Tiles(count),
    };
    let buffer_lens = buffers.iter().map(|slice| {
        let byte_len = slice.buffer.byte_len();
        byte_len.saturating_sub(slice.byte_offset) / size_of::<f32>()
    });
    tile_kernel
        .kernel
        .check_launch(&ParamFields(params), buffer_lens, launch_grid)
        .map_err(|err| {
            GpuError::Framework(format!("invalid launch of {} kernel: {err}", kernel.name))
        })
}

#[cfg(test)]
mod tests {
    use rten_tile::{Param, Params};

    use super::{ParamFields, check_launch, tile_kernel};
    use crate::device::{Buffer, BufferSlice, Grid, Kernel};
    use crate::interface::{ElementwiseParams, ReduceParams};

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
            let kernel = Kernel {
                name: "reduce",
                variant: 0,
            };
            let grid = Grid::Rows {
                count: 2,
                row_len: row_len as usize,
            };
            let buffers = [slice(byte_offset), slice(0)];
            let result = check_launch(kernel, &buffers, &ReduceParams { row_len }, grid);
            assert_eq!(result.is_ok(), is_valid, "{result:?}");
        }
    }

    #[test]
    fn test_other_kernels() {
        let kernel = Kernel {
            name: "fill",
            variant: 0,
        };
        assert!(tile_kernel(kernel).is_none());
    }
}
