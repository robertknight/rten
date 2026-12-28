//! Kernels for each operation.

mod elementwise;
mod gru;
mod images;
mod matmul;
mod rows;
#[cfg(all(test, feature = "test-gpu", target_os = "macos"))]
mod variants;
mod winograd;

pub(crate) use elementwise::{
    Binary, ElementwiseParams, Fill, FillParams, Gather, GatherParams, Select, SelectParams, Unary,
};
pub(crate) use gru::{GruParams, GruStep};
pub(crate) use images::{
    Col2Im, DepthwiseConv, DepthwiseConvParams, GridSample, GridSampleParams, Im2Col, Pool,
    ResizeLinear, ResizeParams,
};
pub(crate) use matmul::{
    BiasType, MatMulOutput, MatMulOutputParams, OutputOps, TileConvParams, TileMatMul,
    TileMatMulParams, TileSize, TiledAttention, TiledConv, TiledMatMul,
};
pub(crate) use rows::{LayerNorm, LayerNormParams, Reduce, ReduceParams, Softmax, SoftmaxParams};
#[cfg(all(test, feature = "test-gpu", target_os = "macos"))]
pub(crate) use variants::tile_kernel_variants;
pub(crate) use winograd::{WinogradInput, WinogradOutput, WinogradParams, WinogradWeights};

/// Return all combinations of values for some flags.
#[cfg(test)]
fn all_flags<const N: usize>() -> impl Iterator<Item = [bool; N]> {
    (0..1 << N).map(|bits| std::array::from_fn(|i| bits & (1 << i) != 0))
}
