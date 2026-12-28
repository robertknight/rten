//! Types for writing kernels that compute matrices.

use crate::ir::{
    Access, Axis, BLOCK, Extent, LoopBody, MAX_LANES, MatMul, Matrices, MatrixLayout, Op, Param,
    Side, Stride,
};
use crate::record::{Chunk, Group, Input, Kind, Output, Scalar, Tile, zip_dims};

impl Group {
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
        if let MatrixLayout::Threads { tile, thread_tile } = layout {
            let is_divisible = |[size, thread_size]: [usize; 2]| {
                thread_size > 0 && thread_size.is_multiple_of(4) && size.is_multiple_of(thread_size)
            };
            assert!(
                (0..2).all(|dim| is_divisible([tile[dim], thread_tile[dim]])),
                "tile sizes must be multiples of thread tile sizes, which must be multiples of 4"
            );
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
            group: self,
            rows,
            cols,
            layout,
        }
    }
}

/// A batch of output matrices, where each workgroup computes one tile.
#[derive(Copy, Clone)]
pub struct MatrixGrid<'g> {
    group: &'g Group,
    rows: Param,
    cols: Param,
    layout: MatrixLayout,
}

impl<'g> MatrixGrid<'g> {
    /// Return the index of the matrix that the workgroup computes part of.
    fn index(self) -> Scalar<'g, u32> {
        self.group.scalar(Op::Matrix)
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
    ) -> Input<'g> {
        self.operand(name, Side::Left, depth, strides, &batch_strides)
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
    ) -> Input<'g> {
        self.operand(name, Side::Right, depth, strides, &batch_strides)
    }

    fn operand(
        self,
        name: &'static str,
        side: Side,
        depth: Param,
        strides: [Stride; 2],
        batch_strides: &[Param],
    ) -> Input<'g> {
        let matrices = self.group.matrices.borrow();
        let batch_shape = &matrices.as_ref().unwrap().batch_shape;
        assert_eq!(
            batch_shape.len(),
            batch_strides.len(),
            "batch shape and strides have different lengths"
        );
        let batch = zip_dims(batch_shape, batch_strides);
        let start = self.group.outer_start(self.index(), &batch).id;
        self.group.add_input(
            name,
            Access::Operand {
                side,
                depth,
                start,
                strides,
                batch,
            },
        )
    }

    /// Declare a contiguous input which has the same shape as the output.
    pub fn input(self, name: &'static str) -> Input<'g> {
        self.group.add_input(name, self.contiguous())
    }

    /// Declare a contiguous input with an element for each row, which is used for all matrices.
    pub fn row_input(self, name: &'static str) -> Input<'g> {
        self.group.add_input(name, Access::Vector(Axis::Row))
    }

    /// Declare a contiguous input with an element for each column, which is used for all
    /// matrices.
    pub fn column_input(self, name: &'static str) -> Input<'g> {
        self.group.add_input(name, Access::Vector(Axis::Column))
    }

    /// Declare the output, which is contiguous.
    pub fn output(self, name: &'static str) -> Output<'g> {
        self.group.set_output(name, self.contiguous());
        Output { group: self.group }
    }

    fn contiguous(self) -> Access {
        let [rows, cols] = [self.rows, self.cols].map(|size| self.group.param_value(size));
        let start = (self.index() * rows * cols).id;
        Access::Matrix { start }
    }

    /// Divide the depth of a matrix multiplication into steps which have a given size.
    ///
    /// Panics if the size is not supported by the grid's layout.
    pub fn depth_steps(self, depth: Param, size: usize) -> DepthSteps<'g> {
        match self.layout {
            MatrixLayout::Threads { .. } => {
                assert!((1..=MAX_LANES).contains(&size), "invalid depth step");
            }
            MatrixLayout::Blocks { .. } => {
                assert_eq!(size, BLOCK, "depth step must be the size of a block");
            }
        }
        DepthSteps {
            grid: self,
            depth,
            size,
        }
    }

    /// Call `f` to compute the tile. This must store a tile in the output.
    pub fn for_each(self, f: impl FnOnce(Chunk)) {
        self.group.record_store(Extent::MatrixTile, f);
    }
}

/// The depth dimension of a matrix multiplication, divided into steps.
#[derive(Copy, Clone)]
pub struct DepthSteps<'g> {
    grid: MatrixGrid<'g>,
    depth: Param,
    size: usize,
}

impl<'g> DepthSteps<'g> {
    /// Return the sum of the products that `f` returns for each step.
    ///
    /// This is a tile of the output of a matrix multiplication.
    pub fn sum(self, f: impl FnOnce(DepthStep<'g>) -> StepProduct) -> Product<'g> {
        let group = self.grid.group;
        let StepProduct { left, right } = f(DepthStep(self));
        for (side, index) in [(Side::Left, left.index), (Side::Right, right.index)] {
            let extent = group.loops.borrow().get(index).map(|info| info.extent);
            assert_eq!(
                extent,
                Some(Extent::Operand(side, self.depth)),
                "operand was not created by this step"
            );
        }
        let previous = group.matmul.borrow_mut().replace(MatMul {
            depth: self.depth,
            depth_step: self.size,
            left: left.index,
            right: right.index,
        });
        assert!(
            previous.is_none(),
            "kernels can only have one matrix multiplication"
        );
        Product { group }
    }
}

/// Part of the depth of a matrix multiplication.
#[derive(Copy, Clone)]
pub struct DepthStep<'g>(DepthSteps<'g>);

impl<'g> DepthStep<'g> {
    /// Load part of the left operand into memory that the workgroup shares, or into blocks,
    /// depending on the grid's layout.
    ///
    /// `f` returns the elements for each chunk. Elements outside of the matrix are zero.
    pub fn pack_left(self, f: impl FnOnce(Chunk) -> Tile<'g, f32>) -> LeftTile {
        LeftTile {
            index: self.pack(Side::Left, f),
        }
    }

    /// Load part of the right operand. See [`pack_left`](Self::pack_left).
    pub fn pack_right(self, f: impl FnOnce(Chunk) -> Tile<'g, f32>) -> RightTile {
        RightTile {
            index: self.pack(Side::Right, f),
        }
    }

    fn pack(self, side: Side, f: impl FnOnce(Chunk) -> Tile<'g, f32>) -> usize {
        let DepthSteps { grid, depth, .. } = self.0;
        let group = grid.group;
        group.record_loop(Extent::Operand(side, depth), |chunk| {
            let tile = f(chunk);
            group.check_scope(tile.id);
            LoopBody::Operand(tile.id)
        })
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
pub struct Product<'g> {
    group: &'g Group,
}

impl<'g> Product<'g> {
    /// Return the elements for a chunk of the workgroup's tile.
    pub fn load(self, chunk: Chunk) -> Tile<'g, f32> {
        assert_eq!(
            chunk.extent,
            Extent::MatrixTile,
            "product and chunk have different shapes"
        );
        self.group.tile(Op::Product)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Buffers, Group, Kernel, Language, LaunchGrid, MatrixLayout, Stride};

    const THREADS: MatrixLayout = MatrixLayout::Threads {
        tile: [8, 16],
        thread_tile: [4, 8],
    };
    const BLOCKS: MatrixLayout = MatrixLayout::Blocks { blocks: [1, 2] };

    /// Compute `(a + 1) @ b + bias`.
    fn matmul(g: &Group, layout: MatrixLayout) {
        let [rows, cols, depth] = ["rows", "cols", "depth"].map(|name| g.param(name));
        let grid = g.matrices([rows, cols], [g.param("batch")], layout);
        let strides = |name| g.param_array::<2>(name).map(Stride::Param);
        let a_batch_stride = [g.param("a_batch_stride")];
        let a = grid.left_input("a", depth, strides("a_strides"), a_batch_stride);
        let b_batch_stride = [g.param("b_batch_stride")];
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
            let kernel = Kernel::record(|g| matmul(g, layout));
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
    fn test_unsupported_layout() {
        let kernel = Kernel::record(|g| matmul(g, BLOCKS));
        for language in [Language::Wgsl, Language::Cuda] {
            let err = kernel.write(language, "matmul", "Params").unwrap_err();
            assert!(err.contains("not supported"), "{err}");
        }
        kernel.write(Language::Metal, "matmul", "Params").unwrap();
    }

    #[test]
    #[should_panic(expected = "outside of the loop")]
    fn test_mixed_operands() {
        Kernel::record(|g| {
            let [rows, cols, depth] = ["rows", "cols", "depth"].map(|name| g.param(name));
            let grid = g.matrices([rows, cols], [], THREADS);
            let a = grid.left_input("a", depth, [Stride::One; 2], []);
            let b = grid.right_input("b", depth, [Stride::One; 2], []);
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
