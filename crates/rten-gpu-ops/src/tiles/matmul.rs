//! Matrix multiplication.

use rten_gpu::{TileOp, params};
use rten_tile::{Chunk, Group, MatrixGrid, MatrixLayout, Param, Size, Stride, Tile};

use super::elementwise::{apply_unary, op_args};
use super::images::{image_dims, image_size, window_position};
use crate::elementwise::{N_ARGS, UnaryFn};
use crate::kernels::MAX_DIMS;
use crate::params::{AttentionParams, MatMulParams, WindowParams};

params! {
    /// Parameters for matrix multiplications which are written using rten-tile.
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
/// If there are few rows, both use [`TileSize::SplitDepth`] instead.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum TileMatMul {
    /// Uses matrix instructions which multiply 8x8 blocks. This is only supported by Metal.
    Blocks,

    /// Copies tiles of the inputs to memory which is shared by a group of threads.
    Shared,
}

/// Number of threads in the SIMD groups that compute [`MatrixLayout::Blocks`].
const SIMD_WIDTH: usize = 32;

/// Number of rows, columns, or part of the depth, in the blocks of [`MatrixLayout::Blocks`].
const BLOCK: usize = 8;

impl TileMatMul {
    /// Return the best size of tile for a matrix multiplication.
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
                }
            }
            Self::Blocks => {
                Self::block_tile_size(rows, cols, params.depth as usize, params.batch_size())
            }
            Self::Shared => TileSize::Shared {
                rows: if rows <= 64 { 64 } else { 128 },
            },
        }
    }

    /// Return the best size of tile for a convolution, which is computed as a matrix
    /// multiplication.
    pub(crate) fn conv_tile_size(self, params: &MatMulParams) -> TileSize {
        match self {
            Self::Blocks => {
                let [rows, cols, depth] =
                    [params.rows, params.cols, params.depth].map(|size| size as usize);
                Self::block_tile_size(rows, cols, depth, params.batch_size())
            }
            Self::Shared => self.tile_size(params),
        }
    }

    fn block_tile_size(rows: usize, cols: usize, depth: usize, batch: usize) -> TileSize {
        // Total number of SIMD groups to use, if possible.
        const TARGET_SIMD_GROUPS: usize = 1024;

        // Minimum part of the depth for each SIMD group in a workgroup, if there are several.
        const MIN_DEPTH: usize = 32;

        // Size of outputs for which there are enough tiles to use larger ones.
        const MIN_LARGE_OUTPUT: usize = 512 * 1024;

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
            Self::Shared => {
                let tile = AttentionTile::Shared;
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

    /// Number of rows, which is 64 or 128.
    Shared { rows: usize },

    /// One row, where the depth is divided between threads.
    SplitDepth {
        cols: usize,

        /// Whether the columns of the right operand are contiguous, instead of the rows.
        is_transposed: bool,
    },
}

impl TileSize {
    /// Return all sizes which are used by some matrix multiplications.
    #[cfg(all(test, feature = "test-gpu", target_os = "macos"))]
    pub fn all() -> Vec<TileSize> {
        let mut sizes = vec![Self::Shared { rows: 64 }, Self::Shared { rows: 128 }];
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
        sizes.extend([4, 8, 16, 32, 64, 128].map(|cols| Self::SplitDepth {
            cols,
            is_transposed: false,
        }));
        sizes.push(Self::SplitDepth {
            cols: 16,
            is_transposed: true,
        });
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
            // These sizes were chosen by measuring the speed on an NVIDIA GPU. Both use 256
            // threads. Using fewer is slower even if some threads have no rows to compute,
            // because each thread loads more elements, one after another.
            Self::Shared { rows } => MatrixLayout::Threads {
                tile: [rows, 64],
                thread_tile: [rows / 16, 4],
            },
            Self::SplitDepth {
                cols,
                is_transposed,
            } => {
                const THREADS: usize = 16 * SIMD_WIDTH;
                let thread_cols = if is_transposed { 1 } else { 4 };
                MatrixLayout::SplitDepth {
                    cols,
                    thread_cols,
                    parts: THREADS / (cols / thread_cols),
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

    /// Uses shared memory, like [`TileMatMul::Shared`]. This is not supported by Metal.
    Shared,
}

impl AttentionTile {
    const MAX_BLOCK_COLS: usize = 8;

    #[cfg(all(test, feature = "test-gpu", target_os = "macos"))]
    pub const BLOCKS: [AttentionTile; 3] = [
        Self::Blocks { cols: 1 },
        Self::Blocks { cols: 6 },
        Self::Blocks {
            cols: Self::MAX_BLOCK_COLS,
        },
    ];

    pub fn layout(self) -> MatrixLayout {
        match self {
            Self::Blocks { cols } => MatrixLayout::Blocks {
                blocks: [2, cols],
                subgroups: 1,
                whole: true,
            },
            // This needs 36 KB of shared memory, which is more than Metal supports.
            Self::Shared => MatrixLayout::Threads {
                tile: [64, 64],
                thread_tile: [4, 4],
            },
        }
    }

    /// Return the number of keys to process at a time.
    fn key_step(self) -> usize {
        match self {
            Self::Blocks { .. } => 32,
            Self::Shared => 64,
        }
    }

    /// Return the number of columns of the queries to process at a time.
    fn depth_step(self) -> usize {
        match self {
            Self::Blocks { .. } => BLOCK,
            Self::Shared => 32,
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
    pub activation: UnaryFn,
}

impl OutputOps {
    /// Declare inputs for the bias and addend, and return a function which applies the operations.
    fn record<'g>(
        &self,
        g: &'g Group,
        grid: MatrixGrid<'g>,
    ) -> impl Fn(Chunk, Tile<'g, f32>) -> Tile<'g, f32> {
        let bias = match self.bias {
            BiasType::Rows => grid.row_input("bias"),
            BiasType::None | BiasType::Columns => grid.column_input("bias"),
        };
        let addend = grid.input("addend");
        let args = op_args(g);
        move |c, mut x| {
            if self.bias != BiasType::None {
                x = x + bias.load(c);
            }
            if self.has_addend {
                x = x + addend.load(c);
            }
            apply_unary(self.activation, x, args)
        }
    }
}

const BATCH_DIMS: usize = MAX_DIMS - 2;

/// Return the strides of a matrix, given whether elements in each column, and in each row, are
/// contiguous.
fn matrix_strides(g: &Group, name: &'static str, contiguous: [bool; 2]) -> [Stride; 2] {
    let params = g.param_array::<2>(name);
    [0, 1].map(|dim| match contiguous[dim] {
        true => Stride::One,
        false => Stride::Param(params[dim]),
    })
}

/// Return the grid for a matrix multiplication which has [`MatMulParams`], and the depth.
fn matmul_grid(g: &Group, tile: TileSize) -> (MatrixGrid<'_>, Param) {
    let [rows, cols, depth] =
        ["matmul.rows", "matmul.cols", "matmul.depth"].map(|name| g.param(name));
    let batch_shape = g.param_array::<BATCH_DIMS>("matmul.batch_shape");
    (g.matrices([rows, cols], batch_shape, tile.layout()), depth)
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

impl TileOp for TiledMatMul {
    const NAME: &'static str = "matmul";
    type Params = TileMatMulParams;

    fn record(&self, g: &Group) {
        let (grid, depth) = matmul_grid(g, self.tile);
        let a_strides = matrix_strides(g, "matmul.a_strides", self.a_contiguous);
        let a_batch_strides = g.param_array::<BATCH_DIMS>("matmul.a_batch_strides");
        let a = grid.left_input("a", depth, a_strides, a_batch_strides);
        let b_strides = matrix_strides(g, "matmul.b_strides", self.b_contiguous);
        let b_batch_strides = g.param_array::<BATCH_DIMS>("matmul.b_batch_strides");
        let b = grid.right_input("b", depth, b_strides, b_batch_strides);
        let apply_output_ops = self.output.record(g, grid);
        let out = grid.output("result");

        let product = grid.depth_steps(depth, self.tile.depth_step()).sum(|step| {
            let a = step.pack_left(|c| a.load(c));
            let b = step.pack_right(|c| b.load(c));
            a.matmul(b)
        });
        let alpha = g.float_param(g.param("matmul.alpha"));
        grid.for_each(|c| out.store(c, apply_output_ops(c, product.load(c) * alpha)));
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

impl TileOp for TiledConv {
    const NAME: &'static str = "conv";
    type Params = TileConvParams;

    fn record(&self, g: &Group) {
        let (grid, depth) = matmul_grid(g, self.tile);
        let a_strides = matrix_strides(g, "matmul.a_strides", [false, true]);
        let a_batch_strides = g.param_array::<BATCH_DIMS>("matmul.a_batch_strides");
        let a = grid.left_input("a", depth, a_strides, a_batch_strides);
        let in_size = image_size(g, ["window.in_h", "window.in_w"]);
        let in_channels = g.param("window.in_channels").into();
        let [y_dim, x_dim] = image_dims(in_size);
        let channel_dim = [in_channels, in_size[0] * in_size[1]];
        let b_batch_strides = g.param_array::<BATCH_DIMS>("matmul.b_batch_strides");
        let b = grid.indexed_input("b", b_batch_strides, [channel_dim, y_dim, x_dim]);
        let y_params = ["window.stride_y", "window.dilation_y", "window.pad_top"];
        let x_params = ["window.stride_x", "window.dilation_x", "window.pad_left"];
        let apply_output_ops = self.output.record(g, grid);
        let out = grid.output("result");

        let product = grid.depth_steps(depth, self.tile.depth_step()).sum(|step| {
            let a = step.pack_left(|c| a.load(c));
            let b = step.pack_right(|c| {
                let out_w = g.size_value(g.param("window.out_w"));
                let [kernel_h, kernel_w] = self.kernel;
                let (row, col) = (step.position(c), grid.column(c));
                let channel = row / (kernel_h * kernel_w);
                let row = row % (kernel_h * kernel_w);
                let y = window_position(g, col / out_w, row / kernel_w, y_params);
                let x = window_position(g, col % out_w, row % kernel_w, x_params);
                b.load_or([channel, y, x], 0.0)
            });
            a.matmul(b)
        });
        grid.for_each(|c| out.store(c, apply_output_ops(c, product.load(c))));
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

impl TileOp for TiledAttention {
    const NAME: &'static str = "attention";
    type Params = AttentionParams;

    fn record(&self, g: &Group) {
        let [rows, keys, depth] = ["rows", "keys", "depth"].map(|name| g.param(name));
        let batch_shape = g.param_array::<BATCH_DIMS>("batch_shape");
        let grid = g.matrices([rows, depth], batch_shape, self.tile.layout());

        let score_matrix = grid.scores(keys, depth);
        let q_strides = matrix_strides(g, "q_strides", self.q_contiguous);
        let q_batch_strides = g.param_array::<BATCH_DIMS>("q_batch_strides");
        let q = score_matrix.left_input("q", q_strides, q_batch_strides);
        let k_strides = matrix_strides(g, "k_strides", self.k_contiguous);
        let k_batch_strides = g.param_array::<BATCH_DIMS>("k_batch_strides");
        let k = score_matrix.right_input("k", k_strides, k_batch_strides);
        let v_strides = matrix_strides(g, "v_strides", self.v_contiguous);
        let v_batch_strides = g.param_array::<BATCH_DIMS>("v_batch_strides");
        let v = grid.right_input("v", keys, v_strides, v_batch_strides);
        let bias_strides = matrix_strides(g, "bias_strides", [false, false]);
        let bias_batch_strides = g.param_array::<BATCH_DIMS>("bias_batch_strides");
        let bias = grid.left_input("bias", keys, bias_strides, bias_batch_strides);
        let out = grid.output("result");

        let product = grid.depth_steps(keys, self.tile.key_step()).sum(|step| {
            let scores = step.scores(score_matrix, self.tile.depth_step(), |step| {
                let q = step.pack_left(|c| q.load(c));
                let k = step.pack_right(|c| k.load(c));
                q.matmul(k)
            });
            let weights = step.softmax(self.flush_nans, |c| {
                let score = scores.load(c) * g.float_param(g.param("scale"));
                if self.has_bias {
                    score + bias.load(c)
                } else {
                    score
                }
            });
            weights.matmul(step.pack_right(|c| v.load(c)))
        });
        let out_scale = g.float_param(g.param("out_scale"));
        grid.for_each(|c| out.store(c, product.load(c) * out_scale));
    }
}

/// Compute `activation(products + bias + addend)`, where `products` is the result of a matrix
/// multiplication.
///
/// See [`OutputOps`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MatMulOutput {
    pub bias: BiasType,
    pub has_addend: bool,
    pub activation: UnaryFn,
}

impl TileOp for MatMulOutput {
    const NAME: &'static str = "matmul_output";
    type Params = MatMulOutputParams;

    fn record(&self, g: &Group) {
        let [rows, cols] = ["rows", "cols"].map(|name| g.param(name));
        let grid = g.grid([cols.into(), rows.into(), Size::LAUNCH]);
        let strides = [1.into(), cols.into(), rows * cols];
        let products = grid.input("products", strides);
        let bias_strides = match self.bias {
            BiasType::Rows => [0, 1, 0],
            BiasType::None | BiasType::Columns => [1, 0, 0],
        };
        let bias = grid.input("bias", bias_strides);
        let addend = grid.input("addend", strides);
        let out = grid.output("result", strides);
        let args = op_args(g);
        grid.for_each(|c| {
            let mut x = products.load(c);
            if self.bias != BiasType::None {
                x = x + bias.load(c);
            }
            if self.has_addend {
                x = x + addend.load(c);
            }
            out.store(c, apply_unary(self.activation, x, args));
        });
    }
}
