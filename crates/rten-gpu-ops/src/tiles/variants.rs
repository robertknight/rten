//! Lists the variants of kernels, for use in tests.

use std::sync::Arc;

use rten_gpu::{TileKernel, TileOp, tile_kernel};

use super::matmul::TileSize;
use super::{
    BiasType, Binary, Col2Im, DepthwiseConv, Fill, Gather, GridSample, GruStep, Im2Col, LayerNorm,
    MatMulOutput, Pool, Reduce, ResizeLinear, Select, Softmax, TiledMatMul, Unary, WinogradInput,
    WinogradOutput, WinogradWeights, all_flags,
};
use crate::elementwise::{BinaryOp, UnaryFn, UnaryOp};
use crate::kernels::{DEPTHWISE_MAX_TILED_KERNEL, PoolOp, ReduceOp};

const BIAS_TYPES: [BiasType; 3] = [BiasType::None, BiasType::Rows, BiasType::Columns];

/// Return the variants of all kernels that are written using rten-tile.
///
/// For kernels which support an activation and other options, this has a variant for each
/// activation and for each combination of the other options, but not all combinations of both.
pub(crate) fn tile_kernel_variants() -> Vec<Arc<TileKernel>> {
    let activations = UnaryOp::ALL.map(UnaryFn);
    let identity = UnaryFn(UnaryOp::Identity);

    let mut kernels = Vec::new();
    add(&mut kernels, activations.map(|op| Unary { op }));
    for op in BinaryOp::ALL {
        add(
            &mut kernels,
            activations.map(|activation| Binary { op, activation }),
        );
    }
    add(&mut kernels, [Select]);
    add(&mut kernels, [Fill]);
    add(&mut kernels, [Gather]);

    add(&mut kernels, ReduceOp::ALL.map(|op| Reduce { op }));
    add(&mut kernels, LayerNorm::all());
    add(&mut kernels, Softmax::all());
    add(
        &mut kernels,
        [false, true].map(|has_bias| GruStep { has_bias }),
    );

    add(&mut kernels, [Im2Col]);
    add(
        &mut kernels,
        [false, true].map(|has_bias| Col2Im { has_bias }),
    );
    add(&mut kernels, PoolOp::ALL.map(|op| Pool { op }));
    add(&mut kernels, [ResizeLinear]);
    add(&mut kernels, [GridSample]);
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
        add(&mut kernels, convs);
    }
    let with_activation = |activation| DepthwiseConv { activation, ..conv };
    add(&mut kernels, activations.map(with_activation));

    add(&mut kernels, [WinogradWeights]);
    add(&mut kernels, [WinogradInput]);
    let outputs = all_flags().map(|[has_bias, has_addend]| WinogradOutput {
        has_bias,
        has_addend,
        activation: identity,
    });
    add(&mut kernels, outputs);
    let with_activation = |activation| WinogradOutput {
        has_bias: false,
        has_addend: false,
        activation,
    };
    add(&mut kernels, activations.map(with_activation));

    let output = MatMulOutput {
        bias: BiasType::None,
        has_addend: false,
        activation: identity,
    };
    let matmul = TiledMatMul {
        tile: TileSize::Shared { rows: 64 },
        a_contiguous: [false; 2],
        b_contiguous: [false; 2],
        bias: BiasType::None,
        has_addend: false,
        activation: identity,
    };
    for bias in BIAS_TYPES {
        let outputs = [false, true].map(|has_addend| MatMulOutput {
            bias,
            has_addend,
            ..output
        });
        add(&mut kernels, outputs);
        for tile in TileSize::ALL {
            let matmuls =
                all_flags().map(|[a_cols, a_rows, b_cols, b_rows, has_addend]| TiledMatMul {
                    tile,
                    a_contiguous: [a_cols, a_rows],
                    b_contiguous: [b_cols, b_rows],
                    bias,
                    has_addend,
                    ..matmul
                });
            add(&mut kernels, matmuls);
        }
    }
    let with_activation = |activation| MatMulOutput {
        activation,
        ..output
    };
    add(&mut kernels, activations.map(with_activation));
    let with_activation = |activation| TiledMatMul {
        activation,
        ..matmul
    };
    add(&mut kernels, activations.map(with_activation));
    kernels
}

fn add<K: TileOp>(kernels: &mut Vec<Arc<TileKernel>>, ops: impl IntoIterator<Item = K>) {
    kernels.extend(ops.into_iter().map(|op| tile_kernel(&op)));
}
