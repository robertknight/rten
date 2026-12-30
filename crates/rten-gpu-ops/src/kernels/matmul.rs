//! Matrix multiplication.

use rten_gpu::KernelTemplate;
use rten_gpu_kernel::args::InputSlot;
use rten_gpu_kernel::matrix::{MatrixGrid, MatrixLayout, Stride};
use rten_gpu_kernel::{
    Chunk, Fields, Input, KernelBuilder, Param, Recorder, Size, Slots, Stored, Uniform, Varying,
    inputs, params,
};

use super::elementwise::{apply_unary, load_args};
use super::images::{image_dims, window_position, window_x, window_y};
use crate::elementwise::{N_ARGS, UnaryOp};
use crate::params::{AttentionParams, MatMulParams, WindowParams};

inputs! {
    /// Inputs of [`TiledMatMul`] and [`TiledConv`].
    pub(crate) struct MatMulInputs<T> {
        pub a: T,
        pub b: T,
        pub bias: Option<T>,
        pub addend: Option<T>,
    }

    /// Inputs of [`TiledAttention`].
    pub(crate) struct AttentionInputs<T> {
        pub q: T,
        pub k: T,
        pub v: T,
        pub bias: Option<T>,
    }

    /// Inputs of [`MatMulOutput`].
    pub(crate) struct MatMulOutputInputs<T> {
        pub products: T,
        pub bias: Option<T>,
        pub addend: Option<T>,
    }
}

params! {
    /// Parameters for [`TiledMatMul`].
    pub(crate) struct TileMatMulParams {
        pub matmul: MatMulParams,

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }

    /// Parameters for convolutions which are computed as matrix multiplications.
    pub(crate) struct TileConvParams {
        pub matmul: MatMulParams,
        pub window: WindowParams,

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }

    /// Parameters for the operations after a matrix multiplication.
    pub(crate) struct MatMulOutputParams {
        pub rows: u32,
        pub cols: u32,

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }
}

/// Implementations of matrix multiplication for different types of GPU.
///
/// If there are few rows, all of them use [`TileSize::SplitDepth`] instead.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum TileMatMul {
    /// Uses matrix instructions which multiply 8x8 blocks. This is only supported by Metal.
    Blocks,

    /// Copies tiles of the inputs to memory which is shared by a group of threads.
    Shared,

    /// Like [`Shared`](Self::Shared), but using at most 256 threads and 32 KB of shared memory, so
    /// that most GPUs support it.
    SmallShared,
}

/// Number of rows, columns, or part of the depth, in the blocks of [`MatrixLayout::Blocks`].
const BLOCK: usize = 8;

impl TileMatMul {
    /// Return the best size of tile for a matrix multiplication.
    ///
    /// Convolutions whose right operand is loaded from an image have `b_strides` of zero.
    pub(crate) fn tile_size(self, params: &MatMulParams) -> TileSize {
        let [rows, cols] = [params.rows, params.cols].map(|size| size as usize);
        match self {
            _ if use_split_depth(params) => {
                // Use the same number of threads if there are few columns, by dividing the depth
                // into smaller parts.
                let is_transposed = params.b_strides[0] == 1;
                TileSize::SplitDepth {
                    cols: if is_transposed {
                        16
                    } else {
                        cols.next_power_of_two().clamp(4, 128)
                    },
                    is_transposed,
                    threads: self.split_depth_threads(),
                }
            }
            Self::Blocks => Self::block_tile_size(params),
            Self::Shared => {
                // These sizes were chosen by measuring the speed on an NVIDIA GPU. Both use 256
                // threads. Using fewer is slower even if some threads have no rows to compute,
                // because each thread loads more elements, one after another.
                let rows = if rows <= 64 { 64 } else { 128 };
                TileSize::Shared {
                    rows,
                    thread_rows: rows / 16,
                }
            }
            Self::SmallShared => TileSize::Shared {
                rows: 64,
                thread_rows: 8,
            },
        }
    }

    /// Return the number of threads for [`TileSize::SplitDepth`].
    fn split_depth_threads(self) -> usize {
        match self {
            Self::Blocks | Self::Shared => 512,
            Self::SmallShared => 256,
        }
    }

    fn block_tile_size(params: &MatMulParams) -> TileSize {
        // Total number of SIMD groups to use, if possible.
        const TARGET_SIMD_GROUPS: usize = 1024;

        // Minimum part of the depth for each SIMD group in a workgroup, if there are several.
        const MIN_DEPTH: usize = 32;

        // Size of outputs for which there are enough tiles to use larger ones.
        const MIN_LARGE_OUTPUT: usize = 512 * 1024;

        let [rows, cols, depth] =
            [params.rows, params.cols, params.depth].map(|size| size as usize);
        let batch = params.batch_size();

        // Blocks can only be loaded efficiently if the tile is not larger than the output.
        let n_blocks = |size, max| match size {
            0..16 => 1,
            16..32 => 2,
            _ => max,
        };
        let max_rows = if rows * cols * batch >= MIN_LARGE_OUTPUT {
            4
        } else {
            2
        };
        let blocks = [n_blocks(rows, max_rows), n_blocks(cols, 4)];
        let n_tiles = rows.div_ceil(blocks[0] * BLOCK) * cols.div_ceil(blocks[1] * BLOCK) * batch;
        let max_subgroups = TARGET_SIMD_GROUPS
            .div_ceil(n_tiles.max(1))
            .min(depth / MIN_DEPTH);
        let [tile_rows, tile_cols] = blocks.map(|n| n * BLOCK);
        TileSize::Blocks {
            blocks,
            whole: rows >= tile_rows && cols >= tile_cols && depth.is_multiple_of(BLOCK),
            subgroups: match max_subgroups {
                0..=1 => 1,
                2..=3 => 2,
                _ => 4,
            },
        }
    }

    /// Return the best size of tile for attention, or `None` if separate operations are expected
    /// to be faster.
    pub(crate) fn attention_tile_size(self, params: &AttentionParams) -> Option<AttentionTile> {
        let [rows, keys, depth] =
            [params.rows, params.keys, params.depth].map(|size| size as usize);
        match self {
            Self::Blocks => {
                let cols = depth / BLOCK;
                let tile = AttentionTile::Blocks { cols };
                let is_supported = depth.is_multiple_of(BLOCK)
                    && (1..=AttentionTile::MAX_BLOCK_COLS).contains(&cols)
                    && rows >= tile.layout().tile()[0]
                    && keys >= tile.key_step()
                    && params.has_contiguous_inputs();
                is_supported.then_some(tile)
            }
            Self::Shared | Self::SmallShared => {
                // Metal doesn't have enough shared memory for 64 rows.
                let rows = if self == Self::Shared { 64 } else { 32 };
                let tile = AttentionTile::Shared { rows };
                // The scores would be computed several times if there were several columns of tiles.
                (depth <= tile.layout().tile()[1]).then_some(tile)
            }
        }
    }
}

/// Return true if a matrix multiplication is expected to be faster if threads compute parts of the
/// depth, instead of blocks.
fn use_split_depth(params: &MatMulParams) -> bool {
    let &MatMulParams {
        rows,
        cols,
        depth,
        b_strides,
        ..
    } = params;
    if rows as usize >= BLOCK || !b_strides.contains(&1) {
        return false;
    }

    // Using blocks is limited by how fast `b` can be read, as long as the output is large
    // enough. Splitting the depth can read it faster, but its speed is limited by computation if
    // the depth is small. These limits were measured on an M3 Pro.
    let [rows, cols, depth] = [rows, cols, depth].map(u64::from);
    let min_depth_per_row = if b_strides[1] == 1 { 16 } else { 128 };
    let is_read_limited = rows == 1 || rows * min_depth_per_row <= depth;
    let has_small_output = rows * cols <= depth * 32;
    is_read_limited || has_small_output
}

/// Size of the tiles that the output of a matrix multiplication is divided into.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TileSize {
    Blocks {
        /// Number of rows and columns of blocks.
        blocks: [usize; 2],

        /// Number of SIMD groups that the depth is divided between.
        subgroups: usize,

        /// Whether all sizes allow whole blocks to be loaded.
        whole: bool,
    },

    Shared {
        rows: usize,

        /// Number of rows that each thread computes.
        thread_rows: usize,
    },

    /// One row, where the depth is divided between threads.
    SplitDepth {
        cols: usize,

        /// Whether the columns of the right operand are contiguous, instead of the rows.
        is_transposed: bool,
        threads: usize,
    },
}

impl TileSize {
    /// Return all sizes which an implementation uses for some matrix multiplications.
    #[cfg(test)]
    pub fn all(implementation: TileMatMul) -> Vec<TileSize> {
        let shared = |rows, thread_rows| Self::Shared { rows, thread_rows };
        let mut sizes = match implementation {
            TileMatMul::Blocks => Self::all_blocks(),
            TileMatMul::Shared => vec![shared(64, 4), shared(128, 8)],
            TileMatMul::SmallShared => vec![shared(64, 8)],
        };
        let threads = implementation.split_depth_threads();
        sizes.extend([4, 8, 16, 32, 64, 128].map(|cols| Self::SplitDepth {
            cols,
            is_transposed: false,
            threads,
        }));
        sizes.push(Self::SplitDepth {
            cols: 16,
            is_transposed: true,
            threads,
        });
        sizes
    }

    #[cfg(test)]
    fn all_blocks() -> Vec<TileSize> {
        let mut sizes = Vec::new();
        for blocks in [1, 2, 4]
            .map(|rows| [1, 2, 4].map(|cols| [rows, cols]))
            .concat()
        {
            let size = |subgroups, whole| Self::Blocks {
                blocks,
                subgroups,
                whole,
            };
            sizes.extend([size(1, true), size(2, false), size(4, true)]);
        }
        sizes
    }

    /// Return the number of columns of the left operand to process at a time.
    fn depth_step(self) -> usize {
        match self {
            Self::Blocks { .. } => BLOCK,
            Self::Shared { .. } => 32,
            Self::SplitDepth { .. } => 1,
        }
    }

    pub fn layout(self) -> MatrixLayout {
        match self {
            Self::Blocks {
                blocks,
                subgroups,
                whole,
            } => MatrixLayout::Blocks {
                blocks,
                subgroups,
                whole,
            },
            Self::Shared { rows, thread_rows } => MatrixLayout::Threads {
                tile: [rows, 64],
                thread_tile: [thread_rows, 4],
            },
            Self::SplitDepth {
                cols,
                is_transposed,
                threads,
            } => {
                let thread_cols = if is_transposed { 1 } else { 4 };
                MatrixLayout::SplitDepth {
                    cols,
                    thread_cols,
                    parts: threads / (cols / thread_cols),
                }
            }
        }
    }
}

/// Size of the tiles that the output of attention is divided into.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AttentionTile {
    /// Uses blocks, like [`TileMatMul::Blocks`]. `cols` is the number of columns of blocks.
    Blocks { cols: usize },

    /// Uses shared memory, like [`TileMatMul::Shared`].
    Shared { rows: usize },
}

impl AttentionTile {
    const MAX_BLOCK_COLS: usize = 8;

    /// Return sizes which an implementation uses for attention.
    #[cfg(test)]
    pub fn all(implementation: TileMatMul) -> Vec<AttentionTile> {
        match implementation {
            TileMatMul::Blocks => [1, 6, Self::MAX_BLOCK_COLS]
                .map(|cols| Self::Blocks { cols })
                .to_vec(),
            TileMatMul::Shared => vec![Self::Shared { rows: 64 }],
            TileMatMul::SmallShared => vec![Self::Shared { rows: 32 }],
        }
    }

    pub fn layout(self) -> MatrixLayout {
        match self {
            Self::Blocks { cols } => MatrixLayout::Blocks {
                blocks: [2, cols],
                subgroups: 1,
                whole: true,
            },
            // This needs 36 KB of shared memory if there are 64 rows, or 26 KB for 32.
            Self::Shared { rows } => MatrixLayout::Threads {
                tile: [rows, 64],
                thread_tile: [4, 4],
            },
        }
    }

    /// Return the number of keys to process at a time.
    fn key_step(self) -> usize {
        match self {
            Self::Blocks { .. } => 32,
            Self::Shared { .. } => 64,
        }
    }

    /// Return the number of columns of the queries to process at a time.
    fn depth_step(self) -> usize {
        match self {
            Self::Blocks { .. } => BLOCK,
            Self::Shared { .. } => 32,
        }
    }
}

/// Bias which is added to the output of a matrix multiplication.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BiasType {
    None,

    /// Contains an element for each row.
    Rows,

    /// Contains an element for each column.
    Columns,
}

/// Operations to apply to the output of a matrix multiplication.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct OutputOps {
    pub bias: BiasType,
    pub has_addend: bool,
    pub activation: UnaryOp<()>,
}

impl OutputOps {
    /// Declare inputs for the bias and addend, and return a function which applies the operations.
    fn record<'r>(
        &self,
        r: &'r Recorder,
        [bias, addend]: [InputSlot; 2],
        args: [Param<f32>; N_ARGS],
        grid: MatrixGrid<'r>,
    ) -> impl Fn(Chunk, Varying<'r, f32>) -> Varying<'r, f32> {
        let bias = match self.bias {
            BiasType::Rows => grid.row_input(bias),
            BiasType::None | BiasType::Columns => grid.column_input(bias),
        };
        let addend = grid.input(addend);
        let activation = load_args(r, self.activation, args);
        move |c, x| self.apply(c, x, bias, addend, activation)
    }

    /// Apply the operations to a tile of the output.
    fn apply<'r>(
        &self,
        c: Chunk,
        mut x: Varying<'r, f32>,
        bias: Input<'r, f32>,
        addend: Input<'r, f32>,
        activation: UnaryOp<Uniform<'r, f32>>,
    ) -> Varying<'r, f32> {
        if self.bias != BiasType::None {
            x = x + bias.load(c);
        }
        if self.has_addend {
            x = x + addend.load(c);
        }
        apply_unary(activation, x)
    }
}

/// Return the strides of a matrix, given whether elements in each column, and in each row, are
/// contiguous.
fn matrix_strides(params: [Param<u32>; 2], contiguous: [bool; 2]) -> [Stride; 2] {
    [0, 1].map(|dim| match contiguous[dim] {
        true => Stride::Contiguous(params[dim]),
        false => Stride::Param(params[dim]),
    })
}

/// Return the grid for a matrix multiplication.
fn matmul_grid(k: KernelBuilder<'_>, p: Fields<MatMulParams>, tile: TileSize) -> MatrixGrid<'_> {
    k.matrices([p.rows, p.cols], p.batch_shape, tile.layout())
}

/// Compute `activation(a @ b * alpha + bias + addend)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TiledMatMul {
    pub tile: TileSize,

    /// Whether the elements of each column, and of each row, are contiguous in each input.
    pub a_contiguous: [bool; 2],
    pub b_contiguous: [bool; 2],
    pub output: OutputOps,
}

impl KernelTemplate for TiledMatMul {
    const NAME: &'static str = "matmul";
    type Inputs = MatMulInputs;
    type Params = TileMatMulParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let depth = p.matmul.depth;
        let grid = matmul_grid(k, p.matmul, self.tile);
        let a_strides = matrix_strides(p.matmul.a_strides, self.a_contiguous);
        let a = grid.left_input(inputs.a, depth, a_strides, p.matmul.a_batch_strides);
        let b_strides = matrix_strides(p.matmul.b_strides, self.b_contiguous);
        let b = grid.right_input(inputs.b, depth, b_strides, p.matmul.b_batch_strides);
        let apply_output_ops = self
            .output
            .record(r, [inputs.bias, inputs.addend], p.args, grid);
        let out = grid.output();

        let product = grid.depth_steps(depth, self.tile.depth_step()).sum(|step| {
            let a = step.pack_left(|c| a.load(c));
            let b = step.pack_right(|c| b.load(c));
            a.matmul(b)
        });
        let alpha = r.param(p.matmul.alpha);
        out.store(|c| apply_output_ops(c, product.load(c) * alpha))
    }
}

/// Compute a convolution, followed by [`OutputOps`].
///
/// This multiplies the weights by a matrix with a column for each output position, which contains
/// the input elements for that position.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TiledConv {
    pub tile: TileSize,

    /// Height and width of the kernel. These are not parameters because dividing by constants is
    /// faster.
    pub kernel: [u32; 2],
    pub output: OutputOps,
}

impl KernelTemplate for TiledConv {
    const NAME: &'static str = "conv";
    type Inputs = MatMulInputs;
    type Params = TileConvParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let depth = p.matmul.depth;
        let grid = matmul_grid(k, p.matmul, self.tile);
        let a_strides = matrix_strides(p.matmul.a_strides, [false, true]);
        let a = grid.left_input(inputs.a, depth, a_strides, p.matmul.a_batch_strides);
        let in_size = [p.window.in_h, p.window.in_w].map(Size::from);
        let in_channels = p.window.in_channels.into();
        let [y_dim, x_dim] = image_dims(in_size);
        let channel_dim = [in_channels, in_size[0] * in_size[1]];
        let b = grid.indexed_input(
            inputs.b,
            p.matmul.b_batch_strides,
            [channel_dim, y_dim, x_dim],
        );
        let apply_output_ops = self
            .output
            .record(r, [inputs.bias, inputs.addend], p.args, grid);
        let out = grid.output();

        let product = grid.depth_steps(depth, self.tile.depth_step()).sum(|step| {
            let a = step.pack_left(|c| a.load(c));
            let b = step.pack_right(|c| {
                let out_w = r.param(p.window.out_w);
                let [kernel_h, kernel_w] = self.kernel;
                let (row, col) = (step.position(c), grid.column(c));
                let channel = row / (kernel_h * kernel_w);
                let row = row % (kernel_h * kernel_w);
                let y = window_position(r, col / out_w, row / kernel_w, window_y(p.window));
                let x = window_position(r, col % out_w, row % kernel_w, window_x(p.window));
                b.load_or([channel, y, x], 0.0)
            });
            a.matmul(b)
        });
        out.store(|c| apply_output_ops(c, product.load(c)))
    }
}

/// Compute `softmax(q @ k * scale + bias) @ v * out_scale`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TiledAttention {
    pub tile: AttentionTile,

    /// Whether the elements of each column, and of each row, are contiguous in each input.
    pub q_contiguous: [bool; 2],
    pub k_contiguous: [bool; 2],
    pub v_contiguous: [bool; 2],
    pub has_bias: bool,

    /// Return zeros for rows where all scores are negative infinity, instead of NaNs.
    pub flush_nans: bool,
}

impl KernelTemplate for TiledAttention {
    const NAME: &'static str = "attention";
    type Inputs = AttentionInputs;
    type Params = AttentionParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let [rows, keys, depth] = [p.rows, p.keys, p.depth];
        let grid = k.matrices([rows, depth], p.batch_shape, self.tile.layout());

        let score_matrix = grid.scores(keys, depth);
        let q_strides = matrix_strides(p.q_strides, self.q_contiguous);
        let q = score_matrix.left_input(inputs.q, q_strides, p.q_batch_strides);
        let k_strides = matrix_strides(p.k_strides, self.k_contiguous);
        let k = score_matrix.right_input(inputs.k, k_strides, p.k_batch_strides);
        let v_strides = matrix_strides(p.v_strides, self.v_contiguous);
        let v = grid.right_input(inputs.v, keys, v_strides, p.v_batch_strides);
        let bias_strides = matrix_strides(p.bias_strides, [false, false]);
        let bias = grid.left_input(inputs.bias, keys, bias_strides, p.bias_batch_strides);
        let out = grid.output();

        let product = grid.depth_steps(keys, self.tile.key_step()).sum(|step| {
            let scores = step.scores(score_matrix, self.tile.depth_step(), |step| {
                let q = step.pack_left(|c| q.load(c));
                let k = step.pack_right(|c| k.load(c));
                q.matmul(k)
            });
            let weights = step.softmax(self.flush_nans, |c| {
                let score = scores.load(c) * r.param(p.scale);
                if self.has_bias {
                    score + bias.load(c)
                } else {
                    score
                }
            });
            weights.matmul(step.pack_right(|c| v.load(c)))
        });
        let out_scale = r.param(p.out_scale);
        out.store(|c| product.load(c) * out_scale)
    }
}

/// Apply [`OutputOps`] to the result of a matrix multiplication.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MatMulOutput {
    pub output: OutputOps,
}

impl KernelTemplate for MatMulOutput {
    const NAME: &'static str = "matmul_output";
    type Inputs = MatMulOutputInputs;
    type Params = MatMulOutputParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let [rows, cols] = [p.rows, p.cols];
        let grid = k.grid([cols.into(), rows.into(), Size::LAUNCH]);
        let strides = [1.into(), cols.into(), rows * cols];
        let products = grid.input(inputs.products, strides);
        let bias_strides = match self.output.bias {
            BiasType::Rows => [0, 1, 0],
            BiasType::None | BiasType::Columns => [1, 0, 0],
        };
        let bias = grid.input(inputs.bias, bias_strides);
        let addend = grid.input(inputs.addend, strides);
        let out = grid.output(strides);
        let activation = load_args(r, self.output.activation, p.args);
        out.store(|c| {
            let x = products.load(c);
            self.output.apply(c, x, bias, addend, activation)
        })
    }
}
