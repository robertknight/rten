//! Types for writing kernels that compute matrices.

use crate::indexed::IndexedInput;
use crate::ir::{
    Access, Axis, BLOCK, Extent, LoopBody, MAX_LANES, MatMul, Matrices, MatrixLayout, Op, Param,
    SUBGROUP_SIZE, Stride, ValueId,
};
use crate::record::{Chunk, Element, Input, Kind, Output, Recorder, Scalar, Tile, zip_dims};
use crate::size::Size;

impl Recorder {
    /// Declare that the kernel computes a batch of matrices, which are divided into tiles.
    ///
    /// `batch_shape` is the shape of the batch, innermost dimension first.
    ///
    /// Panics if a tile can't be divided between threads as specified by `layout`.
    pub fn matrices<const N: usize>(
        &self,
        [rows, cols]: [Param; 2],
        batch_shape: [Param; N],
        layout: MatrixLayout,
    ) -> MatrixGrid<'_> {
        self.set_kind(Kind::Matrices);
        match layout {
            MatrixLayout::Threads { tile, thread_tile } => {
                let is_divisible = |[size, thread_size]: [usize; 2]| {
                    thread_size > 0
                        && thread_size.is_multiple_of(4)
                        && size.is_multiple_of(thread_size)
                };
                assert!(
                    (0..2).all(|dim| is_divisible([tile[dim], thread_tile[dim]])),
                    "tile sizes must be multiples of thread tile sizes, which must be multiples of 4"
                );
            }
            MatrixLayout::SplitDepth {
                cols, thread_cols, ..
            } => assert!(
                thread_cols > 0 && cols.is_multiple_of(thread_cols),
                "number of columns must be a multiple of the number for each thread"
            ),
            MatrixLayout::Blocks { .. } => {}
        }
        let is_valid_size = |size| (1..=MAX_LANES).contains(&size);
        assert!(
            is_valid_size(layout.threads()) && layout.tile().into_iter().all(is_valid_size),
            "tile is empty or too large"
        );
        let previous = self.matrices.borrow_mut().replace(Matrices {
            rows,
            cols,
            batch_shape: batch_shape.to_vec(),
            layout,
        });
        assert!(previous.is_none(), "kernels can only compute one matrix");
        MatrixGrid {
            recorder: self,
            rows,
            cols,
            layout,
        }
    }

    /// Return the position of the current element in a dimension of a matrix.
    fn axis_position(&self, chunk: Chunk, axis: Axis) -> Tile<'_, u32> {
        let axes = match chunk.extent {
            Extent::Operand(axes) => axes,
            Extent::MatrixTile => [Axis::Row, Axis::Column],
            _ => unreachable!("chunk is not part of a matrix"),
        };
        assert!(axes.contains(&axis), "chunk doesn't have this dimension");
        self.tile(Op::AxisPosition(axis))
    }
}

/// A batch of output matrices, where each workgroup computes one tile.
#[derive(Copy, Clone)]
pub struct MatrixGrid<'r> {
    recorder: &'r Recorder,
    rows: Param,
    cols: Param,
    layout: MatrixLayout,
}

impl<'r> MatrixGrid<'r> {
    /// Return the index of the matrix that the workgroup computes part of.
    fn index(self) -> Scalar<'r, u32> {
        self.recorder.scalar(Op::Matrix)
    }

    /// Declare the left operand of a matrix multiplication, which has `depth` columns.
    ///
    /// `strides` are the distances between rows and columns.
    pub fn left_input<const N: usize>(
        self,
        name: &'static str,
        depth: Param,
        strides: [Stride; 2],
        batch_strides: [Param; N],
    ) -> Input<'r> {
        let axes = [Axis::Row, Axis::Depth(depth)];
        self.operand(name, axes, strides, &batch_strides)
    }

    /// Declare the right operand of a matrix multiplication, which has `depth` rows.
    ///
    /// `strides` are the distances between rows and columns.
    pub fn right_input<const N: usize>(
        self,
        name: &'static str,
        depth: Param,
        strides: [Stride; 2],
        batch_strides: [Param; N],
    ) -> Input<'r> {
        let axes = [Axis::Depth(depth), Axis::Column];
        self.operand(name, axes, strides, &batch_strides)
    }

    fn operand(
        self,
        name: &'static str,
        axes: [Axis; 2],
        strides: [Stride; 2],
        batch_strides: &[Param],
    ) -> Input<'r> {
        let (start, batch) = self.batch_start(batch_strides);
        self.recorder.add_input(
            name,
            Access::Operand {
                axes,
                start: start.id,
                strides,
                batch,
            },
        )
    }

    /// Return the index of the first element of an input that the workgroup's matrix uses, and
    /// the sizes and strides of batch dimensions.
    fn batch_start(self, strides: &[Param]) -> (Scalar<'r, u32>, Vec<[Param; 2]>) {
        let matrices = self.recorder.matrices.borrow();
        let batch_shape = &matrices.as_ref().unwrap().batch_shape;
        assert_eq!(
            batch_shape.len(),
            strides.len(),
            "batch shape and strides have different lengths"
        );
        let batch = zip_dims(batch_shape, strides);
        (self.recorder.outer_start(self.index(), &batch), batch)
    }

    /// Declare an input whose elements are loaded from positions that the kernel computes, for
    /// use in operands of matrix multiplications.
    ///
    /// `dims` contains the sizes and strides of the dimensions that the kernel provides
    /// positions in.
    pub fn indexed_input<T: Element, const N: usize, const M: usize>(
        self,
        name: &'static str,
        batch_strides: [Param; N],
        dims: [[Size; 2]; M],
    ) -> IndexedInput<'r, T, M> {
        let (start, batch) = self.batch_start(&batch_strides);
        let access = Access::Indexed {
            outer: Vec::new(),
            batch,
            dims: dims.map(|dim| dim.map(Size::known)).to_vec(),
        };
        IndexedInput {
            input: self.recorder.add_input(name, access),
            start: Some(start),
            outer: Vec::new(),
            dims,
        }
    }

    /// Declare a contiguous input which has the same shape as the output.
    pub fn input(self, name: &'static str) -> Input<'r> {
        self.recorder.add_input(name, self.contiguous())
    }

    /// Declare a contiguous input with an element for each row, which is used for all matrices.
    pub fn row_input(self, name: &'static str) -> Input<'r> {
        self.recorder.add_input(name, Access::Vector(Axis::Row))
    }

    /// Declare a contiguous input with an element for each column, which is used for all
    /// matrices.
    pub fn column_input(self, name: &'static str) -> Input<'r> {
        self.recorder.add_input(name, Access::Vector(Axis::Column))
    }

    /// Declare the output, which is contiguous.
    pub fn output(self, name: &'static str) -> Output<'r> {
        self.recorder.set_output(name, self.contiguous());
        Output {
            recorder: self.recorder,
        }
    }

    fn contiguous(self) -> Access {
        let [rows, cols] = [self.rows, self.cols].map(|size| self.recorder.size_value(size));
        let start = (self.index() * rows * cols).id;
        Access::Matrix { start }
    }

    /// Return the column of the output that contains the current element.
    pub fn column(self, chunk: Chunk) -> Tile<'r, u32> {
        self.recorder.axis_position(chunk, Axis::Column)
    }

    /// Describe a matrix with a row for each row of the output and `cols` columns, which is
    /// the product of matrices with the given depth.
    ///
    /// The left operand of the kernel's matrix multiplication can be calculated from this. See
    /// [`DepthStep::softmax`].
    pub fn scores(self, cols: Param, depth: Param) -> ScoreMatrix<'r> {
        ScoreMatrix {
            grid: self,
            cols,
            depth,
        }
    }

    /// Divide the depth of a matrix multiplication into steps which have a given size.
    pub fn depth_steps(self, depth: Param, size: usize) -> DepthSteps<'r> {
        DepthSteps {
            grid: self,
            axis: Axis::Depth(depth),
            cols: Axis::Column,
            size,
        }
    }

    /// Call `f` to compute the tile. This must store a tile in the output.
    pub fn for_each(self, f: impl FnOnce(Chunk)) {
        self.recorder.record_store(Extent::MatrixTile, f);
    }
}

/// A matrix which is used to compute the left operand of a matrix multiplication.
///
/// See [`MatrixGrid::scores`].
#[derive(Copy, Clone)]
pub struct ScoreMatrix<'r> {
    grid: MatrixGrid<'r>,
    cols: Param,
    depth: Param,
}

impl<'r> ScoreMatrix<'r> {
    /// Declare the left operand. See [`MatrixGrid::left_input`].
    pub fn left_input<const N: usize>(
        self,
        name: &'static str,
        strides: [Stride; 2],
        batch_strides: [Param; N],
    ) -> Input<'r> {
        let axes = [Axis::Row, Axis::ScoreDepth(self.depth)];
        self.grid.operand(name, axes, strides, &batch_strides)
    }

    /// Declare the right operand. See [`MatrixGrid::right_input`].
    pub fn right_input<const N: usize>(
        self,
        name: &'static str,
        strides: [Stride; 2],
        batch_strides: [Param; N],
    ) -> Input<'r> {
        let axes = [Axis::ScoreDepth(self.depth), Axis::Depth(self.cols)];
        self.grid.operand(name, axes, strides, &batch_strides)
    }
}

/// The depth dimension of a matrix multiplication, divided into steps.
#[derive(Copy, Clone)]
pub struct DepthSteps<'r> {
    grid: MatrixGrid<'r>,
    axis: Axis,

    /// Columns of the right operand.
    cols: Axis,
    size: usize,
}

impl<'r> DepthSteps<'r> {
    /// Return the sum of the products that `f` returns for each step.
    ///
    /// This is a tile of the output of a matrix multiplication.
    ///
    /// Panics if the grid's layout doesn't support the size of the steps.
    pub fn sum(self, f: impl FnOnce(DepthStep<'r>) -> StepProduct) -> Product<'r> {
        let recorder = self.grid.recorder;
        let product = f(DepthStep(self));
        let matmul = self.matmul(product);
        let is_softmax = {
            let loops = recorder.loops.borrow();
            matches!(loops[matmul.left].body, LoopBody::Softmax { .. })
        };
        assert!(
            is_softmax || recorder.scores.borrow().is_none(),
            "scores can only be used by a softmax"
        );
        let previous = recorder.matmul.borrow_mut().replace(matmul);
        assert!(
            previous.is_none(),
            "kernels can only have one matrix multiplication"
        );
        Product { recorder }
    }

    /// Return the matrix multiplication for a product.
    fn matmul(self, StepProduct { left, right }: StepProduct) -> MatMul {
        let loops = self.grid.recorder.loops.borrow();
        for (index, axes) in [
            (left.index, [Axis::Row, self.axis]),
            (right.index, [self.axis, self.cols]),
        ] {
            assert_eq!(
                loops.get(index).map(|info| info.extent),
                Some(Extent::Operand(axes)),
                "operand was not created by this step"
            );
        }
        let is_softmax = matches!(loops[left.index].body, LoopBody::Softmax { .. });
        let is_supported = match self.grid.layout {
            // The scores for each step must have the same size as a tile.
            MatrixLayout::Threads { tile, .. } if is_softmax => self.size == tile[1],
            MatrixLayout::Threads { .. } => (1..=MAX_LANES).contains(&self.size),
            // An equal number of threads process each row of the scores.
            MatrixLayout::Blocks {
                blocks: [rows, _],
                subgroups,
                ..
            } if is_softmax => {
                self.size > 0
                    && self.size.is_multiple_of(SUBGROUP_SIZE)
                    && SUBGROUP_SIZE.is_multiple_of(rows * BLOCK)
                    && subgroups == 1
            }
            MatrixLayout::Blocks { .. } => self.size == BLOCK,
            MatrixLayout::SplitDepth { .. } => !is_softmax && self.size == 1,
        };
        assert!(is_supported, "depth step is not supported by the layout");
        let (Axis::Depth(depth) | Axis::ScoreDepth(depth)) = self.axis else {
            unreachable!("axis is not a depth");
        };
        MatMul {
            depth,
            depth_step: self.size,
            left: left.index,
            right: right.index,
        }
    }
}

/// Part of the depth of a matrix multiplication.
#[derive(Copy, Clone)]
pub struct DepthStep<'r>(DepthSteps<'r>);

impl<'r> DepthStep<'r> {
    /// Load part of the left operand into memory that the workgroup shares, or into blocks,
    /// depending on the grid's layout.
    ///
    /// `f` returns the elements for each chunk. Elements outside of the matrix are zero.
    pub fn pack_left(self, f: impl FnOnce(Chunk) -> Tile<'r, f32>) -> LeftTile {
        let axes = [Axis::Row, self.0.axis];
        LeftTile {
            index: self.pack(axes, LoopBody::Operand, f),
        }
    }

    /// Load part of the right operand. See [`pack_left`](Self::pack_left).
    ///
    /// If the kernel uses [`scores`](Self::scores), their right operand has the same columns as
    /// the scores.
    pub fn pack_right(self, f: impl FnOnce(Chunk) -> Tile<'r, f32>) -> RightTile {
        let axes = [self.0.axis, self.0.cols];
        RightTile {
            index: self.pack(axes, LoopBody::Operand, f),
        }
    }

    /// Compute the elements of `matrix` which are in the same columns as this step.
    ///
    /// The depth of the matrix multiplication is divided into steps with size `depth_step`. `f`
    /// returns the product for each one.
    pub fn scores(
        self,
        matrix: ScoreMatrix<'r>,
        depth_step: usize,
        f: impl FnOnce(DepthStep<'r>) -> StepProduct,
    ) -> Scores<'r> {
        let DepthSteps { grid, axis, .. } = self.0;
        assert_eq!(
            axis,
            Axis::Depth(matrix.cols),
            "scores have a different number of columns"
        );
        let steps = DepthSteps {
            grid,
            axis: Axis::ScoreDepth(matrix.depth),
            cols: axis,
            size: depth_step,
        };
        let matmul = steps.matmul(f(DepthStep(steps)));
        let previous = grid.recorder.scores.borrow_mut().replace(matmul);
        assert!(previous.is_none(), "kernels can only compute scores once");
        Scores {
            recorder: grid.recorder,
            axis,
        }
    }

    /// Compute part of the left operand by applying a softmax to the values that `f` returns.
    ///
    /// The softmax is applied to each whole row, not only the part in this step. If all values
    /// in a row are negative infinity, the row of the output is zero if `flush_nans` is true, or
    /// NaN otherwise.
    pub fn softmax(self, flush_nans: bool, f: impl FnOnce(Chunk) -> Tile<'r, f32>) -> LeftTile {
        let axes = [Axis::Row, self.0.axis];
        let body = |value| LoopBody::Softmax { value, flush_nans };
        LeftTile {
            index: self.pack(axes, body, f),
        }
    }

    /// Return the position in the depth dimension of the current element.
    pub fn position(self, chunk: Chunk) -> Tile<'r, u32> {
        self.0.grid.recorder.axis_position(chunk, self.0.axis)
    }

    fn pack(
        self,
        axes: [Axis; 2],
        body: impl FnOnce(ValueId) -> LoopBody,
        f: impl FnOnce(Chunk) -> Tile<'r, f32>,
    ) -> usize {
        let recorder = self.0.grid.recorder;
        recorder.record_loop(Extent::Operand(axes), |chunk| {
            let tile = f(chunk);
            recorder.check_scope(tile.id);
            body(tile.id)
        })
    }
}

/// Part of a [`ScoreMatrix`].
#[derive(Copy, Clone)]
pub struct Scores<'r> {
    recorder: &'r Recorder,
    axis: Axis,
}

impl<'r> Scores<'r> {
    /// Return the elements for a chunk of the left operand of the kernel's matrix
    /// multiplication.
    pub fn load(self, chunk: Chunk) -> Tile<'r, f32> {
        assert_eq!(
            chunk.extent,
            Extent::Operand([Axis::Row, self.axis]),
            "scores and chunk have different shapes"
        );
        self.recorder.tile(Op::Scores)
    }
}

/// Part of the left operand of a matrix multiplication.
pub struct LeftTile {
    index: usize,
}

/// Part of the right operand of a matrix multiplication.
pub struct RightTile {
    index: usize,
}

/// The product of two operands for one [`DepthStep`].
pub struct StepProduct {
    left: LeftTile,
    right: RightTile,
}

impl LeftTile {
    /// Multiply this by the right operand.
    pub fn matmul(self, right: RightTile) -> StepProduct {
        StepProduct { left: self, right }
    }
}

/// The result of a matrix multiplication, which is a tile of the output matrix.
#[derive(Copy, Clone)]
pub struct Product<'r> {
    recorder: &'r Recorder,
}

impl<'r> Product<'r> {
    /// Return the elements for a chunk of the workgroup's tile.
    pub fn load(self, chunk: Chunk) -> Tile<'r, f32> {
        assert_eq!(
            chunk.extent,
            Extent::MatrixTile,
            "product and chunk have different shapes"
        );
        self.recorder.tile(Op::Product)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Buffers, Kernel, Language, LaunchGrid, MatrixLayout, Recorder, Stride};

    const THREADS: MatrixLayout = MatrixLayout::Threads {
        tile: [8, 16],
        thread_tile: [4, 8],
    };
    const BLOCKS: MatrixLayout = MatrixLayout::Blocks {
        blocks: [1, 2],
        subgroups: 1,
        whole: false,
    };

    /// Compute `(a + 1) @ b + bias`.
    fn matmul(r: &Recorder, layout: MatrixLayout) {
        let [rows, cols, depth] = ["rows", "cols", "depth"].map(|name| r.param(name));
        let grid = r.matrices([rows, cols], [r.param("batch")], layout);
        let strides = |name| r.param_array::<2>(name).map(Stride::Param);
        let a_batch_stride = [r.param("a_batch_stride")];
        let a = grid.left_input("a", depth, strides("a_strides"), a_batch_stride);
        let b_batch_stride = [r.param("b_batch_stride")];
        let b = grid.right_input("b", depth, strides("b_strides"), b_batch_stride);
        let bias = grid.column_input("bias");
        let out = grid.output("result");

        let product = grid.depth_steps(depth, 8).sum(|step| {
            let a = step.pack_left(|c| a.load(c) + 1.0);
            let b = step.pack_right(|c| b.load(c));
            a.matmul(b)
        });
        grid.for_each(|c| out.store(c, product.load(c) + bias.load(c)));
    }

    #[test]
    fn test_matmul() {
        // `a` is transposed and there is one `b` for both batches.
        let [batch, rows, cols, depth] = [2, 9, 17, 3];
        let a: Vec<f32> = (0..batch * rows * depth).map(|x| x as f32).collect();
        let b: Vec<f32> = (0..depth * cols).map(|x| (x % 5) as f32).collect();
        let bias: Vec<f32> = (0..cols).map(|x| x as f32).collect();
        let to_u32 = |x: usize| x as u32;
        let params = [
            ("rows", &[to_u32(rows)][..]),
            ("cols", &[to_u32(cols)]),
            ("depth", &[to_u32(depth)]),
            ("batch", &[to_u32(batch)]),
            ("a_strides", &[1, to_u32(rows)]),
            ("a_batch_stride", &[to_u32(rows * depth)]),
            ("b_strides", &[to_u32(cols), 1]),
            ("b_batch_stride", &[0]),
        ];
        let mut expected = Vec::new();
        for i in 0..batch {
            for row in 0..rows {
                for col in 0..cols {
                    let product: f32 = (0..depth)
                        .map(|k| (a[(i * depth + k) * rows + row] + 1.) * b[k * cols + col])
                        .sum();
                    expected.push(product + bias[col]);
                }
            }
        }

        for layout in [THREADS, BLOCKS] {
            let kernel = Kernel::record(|r| matmul(r, layout));
            let grid = LaunchGrid::Tiles([2, 2, batch]);
            let run = |a: &[f32], b: &[f32], grid| {
                let mut result = vec![0.; batch * rows * cols];
                let inputs = [("a", a), ("b", b), ("bias", &bias)];
                let mut buffers = Buffers::new(inputs, ("result", &mut result));
                kernel.run(&params, &mut buffers, grid, 4).map(|_| result)
            };
            assert_eq!(run(&a, &b, grid).unwrap(), expected);

            let err = run(&a[1..], &b, grid).unwrap_err();
            assert!(err.contains("a is too small"), "{err}");
            let err = run(&a, &b[1..], grid).unwrap_err();
            assert!(err.contains("b is too small"), "{err}");
            let err = run(&a, &b, LaunchGrid::Tiles([2, 3, batch])).unwrap_err();
            assert!(err.contains("doesn't match"), "{err}");
        }
    }

    #[test]
    fn test_split_depth() {
        // Each layout computes the same result, so only check how this one is translated.
        let layout = MatrixLayout::SplitDepth {
            cols: 16,
            thread_cols: 4,
            parts: 8,
        };
        let kernel = Kernel::record(|r| {
            let [rows, cols, depth] = ["rows", "cols", "depth"].map(|name| r.param(name));
            let grid = r.matrices([rows, cols], [], layout);
            let strides = |cols| {
                [
                    Stride::Param(cols),
                    Stride::Contiguous(r.param("col_stride")),
                ]
            };
            let a = grid.left_input("a", depth, strides(depth), []);
            let b = grid.right_input("b", depth, strides(cols), []);
            let out = grid.output("result");
            let product = grid.depth_steps(depth, 1).sum(|step| {
                let a = step.pack_left(|c| a.load(c));
                a.matmul(step.pack_right(|c| b.load(c)))
            });
            grid.for_each(|c| out.store(c, product.load(c)));
        });
        assert_eq!(kernel.tile_threads(), Some(32));
        for language in [Language::Metal, Language::Cuda] {
            let source = kernel.write(language, "matmul", "Params").unwrap();
            assert!(source.contains("load4(b_data"), "{source}");
        }

        // The kernel requires contiguous columns.
        for (col_stride, is_valid) in [(1, true), (2, false)] {
            let params = [
                ("rows", &[1][..]),
                ("cols", &[2]),
                ("depth", &[2]),
                ("col_stride", &[col_stride]),
            ];
            let inputs = [
                ("a", &[1., 2., 0., 0.][..]),
                ("b", &[3., 4., 5., 6., 0., 0.]),
            ];
            let mut result = [0.; 2];
            let mut buffers = Buffers::new(inputs, ("result", &mut result));
            let status = kernel.run(&params, &mut buffers, LaunchGrid::Tiles([1, 1, 1]), 4);
            if is_valid {
                status.unwrap();
                assert_eq!(result, [13., 16.]);
            } else {
                let err = status.unwrap_err();
                assert!(err.contains("should be one"), "{err}");
            }
        }
    }

    /// Compute `softmax(q @ k + bias) @ v`, where `k` is loaded from computed positions.
    fn attention(r: &Recorder, layout: MatrixLayout, key_step: usize, flush_nans: bool) {
        let [rows, cols, keys, depth] = ["rows", "cols", "keys", "depth"].map(|name| r.param(name));
        let grid = r.matrices([rows, cols], [], layout);
        let score_matrix = grid.scores(keys, depth);
        let strides = |cols| {
            [
                Stride::Param(cols),
                Stride::Contiguous(r.param("col_stride")),
            ]
        };
        let q = score_matrix.left_input("q", strides(depth), []);
        let k = grid.indexed_input(
            "k",
            [],
            [[depth.into(), keys.into()], [keys.into(), 1.into()]],
        );
        let v = grid.right_input("v", keys, strides(cols), []);
        let bias = grid.left_input("bias", keys, strides(keys), []);
        let out = grid.output("result");
        let product = grid.depth_steps(keys, key_step).sum(|step| {
            let scores = step.scores(score_matrix, 8, |score_step| {
                let q = score_step.pack_left(|c| q.load(c));
                q.matmul(
                    score_step
                        .pack_right(|c| k.load_or([score_step.position(c), step.position(c)], 0.0)),
                )
            });
            let weights = step.softmax(flush_nans, |c| scores.load(c) + bias.load(c));
            weights.matmul(step.pack_right(|c| v.load(c)))
        });
        grid.for_each(|c| out.store(c, product.load(c)));
    }

    #[test]
    fn test_softmax() {
        const NEG_INF: f32 = f32::NEG_INFINITY;
        let threads = MatrixLayout::Threads {
            tile: [8, 16],
            thread_tile: [4, 4],
        };
        let run = |layout, key_step, flush_nans| {
            let kernel = Kernel::record(|r| attention(r, layout, key_step, flush_nans));
            for language in [Language::Metal, Language::Cuda] {
                let is_supported = language == Language::Metal || layout == threads;
                let source = kernel.write(language, "attention", "Params");
                assert_eq!(source.is_ok(), is_supported, "{source:?}");
            }
            let params = [
                ("rows", &[2][..]),
                ("cols", &[1]),
                ("keys", &[3]),
                ("depth", &[1]),
                ("col_stride", &[1]),
            ];
            let inputs = [
                ("q", &[1., 2.][..]),
                ("k", &[0., 1000., 1000.]),
                ("v", &[1., 2., 4.]),
                // The first row only uses the last two keys, and the second is masked.
                ("bias", &[0., 0., 0., NEG_INF, NEG_INF, NEG_INF]),
            ];
            let mut result = [0.; 2];
            let mut buffers = Buffers::new(inputs, ("result", &mut result));
            (kernel.run(&params, &mut buffers, LaunchGrid::Tiles([1, 1, 1]), 4)).map(|_| result)
        };

        assert_eq!(run(threads, 16, true).unwrap(), [3., 0.]);
        assert!(run(threads, 16, false).unwrap()[1].is_nan());
        let blocks = |whole| MatrixLayout::Blocks {
            blocks: [2, 1],
            subgroups: 1,
            whole,
        };
        assert_eq!(run(blocks(false), 32, true).unwrap(), [3., 0.]);
        let err = run(blocks(true), 32, true).unwrap_err();
        assert!(err.contains("whole blocks"), "{err}");
    }

    #[test]
    fn test_unsupported_layout() {
        let kernel = Kernel::record(|r| matmul(r, BLOCKS));
        let err = kernel
            .write(Language::Cuda, "matmul", "Params")
            .unwrap_err();
        assert!(err.contains("not supported"), "{err}");
        kernel.write(Language::Metal, "matmul", "Params").unwrap();
    }

    #[test]
    #[should_panic(expected = "outside of the loop")]
    fn test_mixed_operands() {
        Kernel::record(|r| {
            let [rows, cols, depth] = ["rows", "cols", "depth"].map(|name| r.param(name));
            let grid = r.matrices([rows, cols], [], THREADS);
            let strides = |name| r.param_array::<2>(name).map(Stride::Param);
            let a = grid.left_input("a", depth, strides("a_strides"), []);
            let b = grid.right_input("b", depth, strides("b_strides"), []);
            grid.depth_steps(depth, 8).sum(|step| {
                let mut leaked = None;
                let left = step.pack_left(|c| {
                    leaked = Some(a.load(c));
                    a.load(c)
                });
                left.matmul(step.pack_right(|c| b.load(c) + leaked.unwrap()))
            });
        });
    }
}
