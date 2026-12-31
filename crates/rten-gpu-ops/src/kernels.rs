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
    BatchNorm, BatchNormInputs, BatchNormParams, BinaryInputs, BinaryParams, Elementwise,
    ElementwiseInputs, ElementwiseParams, Fill, FillParams, Gather, GatherInputs, GatherParams,
    Select, SelectInputs, SelectParams, UnaryInputs,
};
pub(crate) use images::{
    Col2Im, Col2ImInputs, DepthwiseConv, DepthwiseConvInputs, DepthwiseConvParams, GridSample,
    GridSampleInputs, GridSampleParams, Im2Col, Pool, Resize, ResizeParams,
};
pub(crate) use matmul::{
    AttentionInputs, BiasType, MatMulInputs, MatMulOutput, MatMulOutputInputs, MatMulOutputParams,
    OutputOps, TileConvParams, TileMatMul, TileMatMulParams, TileSize, TiledAttention, TiledConv,
    TiledMatMul,
};
pub(crate) use positions::{
    DiagonalParams, DiagonalPart, FillDiagonal, GatherElements, GatherElementsParams, OneHot,
    OneHotInputs, OneHotParams, Range, RangeParams, ReverseSequence, ReverseSequenceInputs,
    ReverseSequenceParams, RotaryEmbedding, RotaryEmbeddingInputs, RotaryEmbeddingParams,
    ScatterNd, ScatterNdInputs, ScatterNdParams, Triangle, WindowSum, WindowSumParams,
};
pub(crate) use recurrent::{
    GRU_GATES, GruInputs, GruStep, LSTM_GATES, LstmInputs, LstmStep, RecurrentParams,
};
pub(crate) use rows::{
    ArgMax, LayerNorm, LayerNormInputs, LayerNormParams, LpNorm, Reduce, ReduceParams, Softmax,
    SoftmaxInputs, SoftmaxParams,
};
pub(crate) use sort::{Sort, SortInputs, SortParams, SortStep};
#[cfg(test)]
pub(crate) use variants::kernel_variants;
pub(crate) use winograd::{
    WinogradInput, WinogradInputInputs, WinogradOutput, WinogradOutputInputs, WinogradParams,
    WinogradWeights, WinogradWeightsInputs,
};

/// Return all combinations of values for some flags.
#[cfg(test)]
fn all_flags<const N: usize>() -> impl Iterator<Item = [bool; N]> {
    (0..1 << N).map(|bits| std::array::from_fn(|i| bits & (1 << i) != 0))
}
