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
    ElementwiseParams, FillParams, GatherParams, GridSampleParams, GruParams, LayerNormParams,
    MatMulOutputParams, Params, ReduceParams, ResizeParams, SelectParams, SoftmaxParams,
    TileMatMulParams, WindowParams, WinogradParams,
};
#[cfg(feature = "testing")]
use crate::kernels::DEPTHWISE_MAX_TILED_KERNEL;
use crate::kernels::{COL2IM_HAS_BIAS, DEPTHWISE_HAS_BIAS, GRU_HAS_BIAS, PoolOp};
use crate::rows::{LayerNormOp, ReduceOp, SoftmaxOp};
use crate::util::{MATMUL_HAS_ADDEND, MATMUL_HAS_COLUMN_BIAS, MATMUL_HAS_ROW_BIAS};
use crate::winograd::{WINOGRAD_HAS_ADDEND, WINOGRAD_HAS_BIAS};

mod elementwise;
mod gru;
mod images;
mod matmul;
mod rows;
mod winograd;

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
        let name = match language {
            // The names of kernels can't be the same as built-in functions, such as `select`.
            Language::Wgsl => format!("{}_kernel", self.name),
            Language::Metal | Language::Cuda => self.name.to_string(),
        };
        self.kernel
            .write(language, &name, &self.params_type)
            .map_err(|err| GpuError::Framework(format!("failed to write {}: {err}", self.name)))
    }
}

/// Return a variant of a kernel, or `None` if the kernel isn't written using rten-tile.
pub fn tile_kernel(kernel: Kernel) -> Option<Arc<TileKernel>> {
    static CACHE: LazyLock<Mutex<HashMap<Kernel, Arc<TileKernel>>>> = LazyLock::new(Mutex::default);

    let mut cache = CACHE.lock().unwrap();
    if let Some(recorded) = cache.get(&kernel) {
        return Some(recorded.clone());
    }
    let recorded = Arc::new(record_kernel(kernel)?);
    cache.insert(kernel, recorded.clone());
    Some(recorded)
}

fn record_kernel(Kernel { name, variant }: Kernel) -> Option<TileKernel> {
    let has_flag = |flag| variant & flag != 0;
    // Some kernels apply an activation, which is in the bits after the kernel's flags.
    let activation = || UnaryOp::ALL[(variant >> 8) as usize];
    Some(match name {
        "unary" => {
            let op = UnaryOp::ALL[variant as usize];
            TileKernel::new::<ElementwiseParams>(name, |g| elementwise::unary(g, op))
        }
        "binary" => {
            let op = BinaryOp::ALL[(variant & 0xff) as usize];
            TileKernel::new::<ElementwiseParams>(name, |g| elementwise::binary(g, op, activation()))
        }
        "select" => TileKernel::new::<SelectParams>(name, elementwise::select),
        "fill" => TileKernel::new::<FillParams>(name, elementwise::fill),
        "gather" => TileKernel::new::<GatherParams>(name, elementwise::gather),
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
        "matmul_output" => {
            let bias = if has_flag(MATMUL_HAS_ROW_BIAS) {
                BiasType::Rows
            } else if has_flag(MATMUL_HAS_COLUMN_BIAS) {
                BiasType::Columns
            } else {
                BiasType::None
            };
            TileKernel::new::<MatMulOutputParams>(name, |g| {
                matmul::matmul_output(g, bias, has_flag(MATMUL_HAS_ADDEND), activation())
            })
        }
        "gru_step" => TileKernel::new::<GruParams>(name, |g| {
            gru::gru_step(g, has_flag(GRU_HAS_BIAS));
        }),
        "im2col" => TileKernel::new::<WindowParams>(name, images::im2col),
        "col2im" => TileKernel::new::<WindowParams>(name, |g| {
            images::col2im(g, has_flag(COL2IM_HAS_BIAS));
        }),
        "pool" => {
            let op = PoolOp::ALL[variant as usize];
            TileKernel::new::<WindowParams>(name, |g| images::pool(g, op))
        }
        "conv_depthwise" => {
            let size = (variant & 0xf) as usize;
            let size = (size > 0).then_some(size);
            TileKernel::new::<WindowParams>(name, |g| {
                images::conv_depthwise(g, size, has_flag(DEPTHWISE_HAS_BIAS), activation())
            })
        }
        "resize_linear" => TileKernel::new::<ResizeParams>(name, images::resize_linear),
        "grid_sample" => TileKernel::new::<GridSampleParams>(name, images::grid_sample),
        "winograd_weights" => {
            TileKernel::new::<WinogradParams>(name, winograd::transform_weights_kernel)
        }
        "winograd_input" => {
            TileKernel::new::<WinogradParams>(name, winograd::transform_input_kernel)
        }
        "winograd_output" => TileKernel::new::<WinogradParams>(name, |g| {
            let has_bias = has_flag(WINOGRAD_HAS_BIAS);
            let has_addend = has_flag(WINOGRAD_HAS_ADDEND);
            winograd::transform_output_kernel(g, has_bias, has_addend, activation());
        }),
        _ => return None,
    })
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
    let single = [
        "select",
        "fill",
        "gather",
        "im2col",
        "resize_linear",
        "grid_sample",
        "winograd_weights",
        "winograd_input",
    ]
    .map(|name| (name, 0));
    let with_flags = [("gru_step", 2), ("col2im", 2), ("pool", 3)];
    let with_flags = (with_flags.into_iter()).flat_map(|(name, n)| (0..n).map(move |i| (name, i)));
    // Kernels which support activations, with the number of values of the other bits.
    let with_activation = [
        ("matmul_output", 8),
        ("conv_depthwise", 32),
        ("winograd_output", 4),
    ];
    let with_activation = with_activation.into_iter().flat_map(|(name, n)| {
        let is_valid = move |i: &i32| {
            name != "conv_depthwise" || (i & 0xf) as usize <= DEPTHWISE_MAX_TILED_KERNEL
        };
        let without_activation = (0..n).filter(is_valid);
        (without_activation.chain(UnaryOp::ALL.map(|op| op.code() << 8))).map(move |i| (name, i))
    });
    (unary
        .into_iter()
        .chain(binary)
        .chain(reduce)
        .chain(layer_norm)
        .chain(softmax)
        .chain(matmul)
        .chain(single)
        .chain(with_flags)
        .chain(with_activation))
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
            name: "attention",
            variant: 0,
        };
        assert!(tile_kernel(kernel).is_none());
    }
}
