//! Kernels for each operation.

mod convert;
mod elementwise;
mod images;
mod matmul;
mod positions;
mod recurrent;
mod rows;
mod sort;
#[cfg(test)]
mod variants;
mod winograd;

pub(crate) use convert::{Compare, Convert, Logical};
pub(crate) use elementwise::{
    BatchNorm, BatchNormParams, Binary, ElementwiseParams, Fill, FillParams, Gather, GatherParams,
    Select, SelectParams, Unary,
};
pub(crate) use images::{
    Col2Im, DepthwiseConv, DepthwiseConvParams, GridSample, GridSampleParams, Im2Col, Pool,
    ResizeLinear, ResizeParams,
};
pub(crate) use matmul::{
    BiasType, MatMulOutput, MatMulOutputParams, OutputOps, TileConvParams, TileMatMul,
    TileMatMulParams, TileSize, TiledAttention, TiledConv, TiledMatMul,
};
pub(crate) use positions::{
    DiagonalParams, DiagonalPart, FillDiagonal, GatherElements, GatherElementsParams, OneHot,
    OneHotParams, Range, RangeParams, ReverseSequence, ReverseSequenceParams, RotaryEmbedding,
    RotaryEmbeddingParams, Triangle, WindowSum, WindowSumParams,
};
pub(crate) use recurrent::{GRU_GATES, GruStep, LSTM_GATES, LstmStep, RecurrentParams};
pub(crate) use rows::{
    ArgMax, LayerNorm, LayerNormParams, LpNorm, Reduce, ReduceParams, Softmax, SoftmaxParams,
};
pub(crate) use sort::{Sort, SortParams, SortStep};
#[cfg(test)]
pub(crate) use variants::tile_kernel_variants;
pub(crate) use winograd::{WinogradInput, WinogradOutput, WinogradParams, WinogradWeights};

/// Return all combinations of values for some flags.
#[cfg(test)]
fn all_flags<const N: usize>() -> impl Iterator<Item = [bool; N]> {
    (0..1 << N).map(|bits| std::array::from_fn(|i| bits & (1 << i) != 0))
}
