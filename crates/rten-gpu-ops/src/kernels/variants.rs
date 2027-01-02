//! Lists the variants of kernels, for use in tests.

use std::sync::Arc;

use rten_gpu::backend::CachedKernel;
use rten_gpu::testing::{cached_kernel, cached_ng_kernel};
use rten_gpu_kernel::KernelTemplate;

use super::all_flags;
use super::batch_norm::BatchNorm;
use super::convert::{Compare, Convert, Logical};
use super::depthwise_conv::{DEPTHWISE_MAX_TILED_KERNEL, DepthwiseConv};
use super::elementwise::Elementwise;
use super::fill::Fill;
use super::gather::Gather;
use super::images::{Col2Im, GridSample, Im2Col, Pool, Resize};
use super::layer_norm::LayerNorm;
use super::matmul::{
    AttentionTile, BiasType, MatMulOutput, OutputOps, TileMatMul, TileSize, TiledAttention,
    TiledConv, TiledMatMul,
};
use super::positions::{
    DiagonalPart, FillDiagonal, GatherElements, OneHot, Range, ReverseSequence, RotaryEmbedding,
    Triangle, WindowSum,
};
use super::recurrent::{GruStep, LstmStep};
use super::reduce::{ArgMax, LpNorm, Reduce};
use super::scatter::{ScatterElements, ScatterNd};
use super::select::Select;
use super::softmax::Softmax;
use super::sort::Sort;
use super::winograd::{WinogradInput, WinogradOutput, WinogradWeights};
use crate::fusion::expression::{Operand, Step};
use crate::options::{BinaryOp, CompareOp, LogicalOp, PoolOp, ReduceOp, UnaryOp};
use crate::shape::MAX_DIMS;

const BIAS_TYPES: [BiasType; 3] = [BiasType::None, BiasType::Rows, BiasType::Columns];

/// Return the variants of all kernels.
///
/// For kernels which support an activation and other options, this has a variant for each
/// activation and for each combination of the other options, but not all combinations of both.
///
/// `matmuls` and `attention` are the implementations to use for matrix multiplication and
/// attention.
pub(crate) fn kernel_variants(
    matmuls: &[TileMatMul],
    attention: TileMatMul,
) -> Vec<Arc<CachedKernel>> {
    let activations = UnaryOp::ALL.map(UnaryOp::without_args);
    let identity = UnaryOp::Identity;

    let mut kernels = Vec::new();
    let unary = |op| Step::Unary(op, Operand::Input(0));
    let binary = |op| Step::Binary(op, Operand::Input(0), Operand::Input(1));
    let elementwise = |n_inputs, step| Elementwise {
        n_inputs,
        steps: vec![step],
    };
    kernels.extend(activations.map(|op| cached_ng_kernel(&elementwise(1, unary(op)))));
    kernels.extend(BinaryOp::ALL.map(|op| cached_ng_kernel(&elementwise(2, binary(op)))));
    kernels.extend([
        cached_ng_kernel(&Select),
        cached_ng_kernel(&Fill),
        cached_ng_kernel(&Gather),
        cached_ng_kernel(&BatchNorm),
    ]);
    kernels.extend(Convert::ALL.map(|op| cached_ng_kernel(&op)));
    for op in CompareOp::ALL {
        kernels.extend([false, true].map(|ints| cached_ng_kernel(&Compare { op, ints })));
    }
    kernels.extend(LogicalOp::ALL.map(|op| cached_ng_kernel(&Logical { op })));

    kernels.extend([false, true].map(|upper| cached_ng_kernel(&Triangle { upper })));
    kernels.extend(
        [DiagonalPart::On, DiagonalPart::Above, DiagonalPart::Below]
            .map(|part| cached_ng_kernel(&FillDiagonal { part })),
    );
    kernels.extend([
        cached_ng_kernel(&Range),
        cached_ng_kernel(&GatherElements),
        cached_ng_kernel(&OneHot),
        cached_ng_kernel(&ReverseSequence),
    ]);
    kernels.extend([false, true].map(|reverse| cached_ng_kernel(&WindowSum { reverse })));
    kernels.extend(
        [false, true].map(|interleaved| cached_ng_kernel(&RotaryEmbedding { interleaved })),
    );
    kernels.push(cached_ng_kernel(&ScatterElements));
    kernels.extend((1..=MAX_DIMS).map(|index_len| cached_ng_kernel(&ScatterNd { index_len })));

    kernels.extend(ReduceOp::ALL.map(|op| cached_ng_kernel(&Reduce { op })));
    kernels.extend([false, true].map(|min| cached_ng_kernel(&ArgMax { min })));
    kernels.extend([false, true].map(|l1| cached_ng_kernel(&LpNorm { l1 })));
    kernels.extend(LayerNorm::all().map(|op| cached_ng_kernel(&op)));
    kernels.extend(Softmax::all().map(|op| cached_ng_kernel(&op)));
    kernels.extend([false, true].map(|has_bias| cached_ng_kernel(&GruStep { has_bias })));
    let lstm_steps = all_flags().map(|[has_bias, hidden]| LstmStep { has_bias, hidden });
    kernels.extend(lstm_steps.map(|op| cached_ng_kernel(&op)));
    kernels.extend(Sort::all().map(|op| cached_ng_kernel(&op)));

    kernels.push(cached_ng_kernel(&Im2Col));
    kernels.extend([false, true].map(|has_bias| cached_ng_kernel(&Col2Im { has_bias })));
    kernels.extend(PoolOp::ALL.map(|op| cached_ng_kernel(&Pool { op })));
    kernels.extend([false, true].map(|cubic| cached_ng_kernel(&Resize { cubic })));
    kernels.push(cached_ng_kernel(&GridSample));
    let conv = DepthwiseConv {
        tiled_kernel: None,
        has_bias: false,
        activation: identity,
    };
    for has_bias in [false, true] {
        let sizes = (1..=DEPTHWISE_MAX_TILED_KERNEL).map(Some);
        let convs = sizes.chain([None]).map(|tiled_kernel| DepthwiseConv {
            tiled_kernel,
            has_bias,
            ..conv
        });
        kernels.extend(convs.map(|conv| cached_ng_kernel(&conv)));
    }
    let with_activation = |activation| cached_ng_kernel(&DepthwiseConv { activation, ..conv });
    kernels.extend(activations.map(with_activation));

    kernels.push(cached_ng_kernel(&WinogradWeights));
    kernels.push(cached_ng_kernel(&WinogradInput));
    let outputs = all_flags().map(|[has_bias, has_addend]| WinogradOutput {
        has_bias,
        has_addend,
        activation: identity,
    });
    kernels.extend(outputs.map(|output| cached_ng_kernel(&output)));
    let with_activation = |activation| {
        cached_ng_kernel(&WinogradOutput {
            has_bias: false,
            has_addend: false,
            activation,
        })
    };
    kernels.extend(activations.map(with_activation));

    let output_ops = OutputOps {
        bias: BiasType::None,
        has_addend: false,
        activation: identity,
    };
    let matmul = TiledMatMul {
        tile: TileSize::all(matmuls[0])[0],
        a_contiguous: [false; 2],
        b_contiguous: [false; 2],
        output: output_ops.clone(),
    };
    for bias in BIAS_TYPES {
        let outputs = [false, true].map(|has_addend| MatMulOutput {
            output: OutputOps {
                bias,
                has_addend,
                ..output_ops
            },
        });
        add(&mut kernels, outputs);
        for tile in matmuls.iter().flat_map(|matmul| TileSize::all(*matmul)) {
            let matmuls =
                all_flags().map(|[a_cols, a_rows, b_cols, b_rows, has_addend]| TiledMatMul {
                    tile,
                    a_contiguous: [a_cols, a_rows],
                    b_contiguous: [b_cols, b_rows],
                    output: OutputOps {
                        bias,
                        has_addend,
                        ..output_ops
                    },
                });
            add(&mut kernels, matmuls);
            if !matches!(tile, TileSize::SplitDepth { .. }) {
                let convs = [[1, 1], [3, 3]].map(|kernel| TiledConv {
                    tile,
                    kernel,
                    output: OutputOps {
                        bias,
                        ..output_ops.clone()
                    },
                });
                add(&mut kernels, convs);
            }
        }
    }
    let with_activation = |activation| MatMulOutput {
        output: OutputOps {
            activation,
            ..output_ops.clone()
        },
    };
    add(&mut kernels, activations.map(with_activation));
    let with_activation = |activation| TiledMatMul {
        output: OutputOps {
            activation,
            ..output_ops.clone()
        },
        ..matmul.clone()
    };
    add(&mut kernels, activations.map(with_activation));

    for tile in AttentionTile::all(attention) {
        let attention = all_flags().map(|[q_rows, k_rows, v_rows, has_bias, flush_nans]| {
            let contiguous = |rows: bool| [!rows, rows];
            TiledAttention {
                tile,
                q_contiguous: contiguous(q_rows),
                k_contiguous: contiguous(k_rows),
                v_contiguous: contiguous(v_rows),
                has_bias,
                flush_nans,
            }
        });
        add(&mut kernels, attention);
    }
    kernels
}

fn add<K: KernelTemplate>(kernels: &mut Vec<Arc<CachedKernel>>, ops: impl IntoIterator<Item = K>) {
    kernels.extend(ops.into_iter().map(|op| cached_kernel(&op)));
}
