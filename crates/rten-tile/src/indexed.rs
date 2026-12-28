//! Types for grid kernels which access elements at positions that they compute.

use std::marker::PhantomData;

use crate::ir::{
    Access, BinaryOp, BlockDim, Coord, Extent, LoopBody, Op, Param, ReduceOp, Split, StoreValue,
};
use crate::record::{Chunk, Element, Grid, Group, Input, IntoTile, Scalar, Tile};
use crate::size::Size;

impl<'g, const N: usize> Grid<'g, N> {
    /// Return the coordinates of elements in each dimension.
    pub fn coords(self) -> [Coord; N] {
        std::array::from_fn(Coord::Grid)
    }

    /// Return the coordinates of elements in several dimensions, given one in a dimension
    /// that contains part of them.
    ///
    /// Element `i` of dimension `dim` has position `first + i` in a space with shape `[..shape,
    /// n]`, where the innermost dimension is first, and `n` is as large as needed. The last
    /// coordinate that is returned is the position in the dimension with size `n`.
    pub fn split<const M: usize>(
        self,
        dim: usize,
        first: Param,
        shape: [Param; M],
    ) -> ([Coord; M], Coord) {
        assert!(dim < N, "grid doesn't have dimension {dim}");
        let mut splits = self.group.splits.borrow_mut();
        let split = splits.len();
        splits.push(Split {
            dim,
            first,
            shape: shape.to_vec(),
        });
        let part = |part| Coord::Part { split, part };
        (std::array::from_fn(part), part(M))
    }

    /// Declare a contiguous or strided input whose elements are loaded from positions that
    /// the kernel computes.
    ///
    /// The kernel provides positions in the dimensions `dims`, which contains sizes and strides.
    /// Positions in other dimensions are given by coordinates in the grid. `outer` contains
    /// these coordinates and strides.
    pub fn indexed_input<T: Element, const M: usize>(
        self,
        name: &'static str,
        outer: &[(Coord, Size)],
        dims: [[Size; 2]; M],
    ) -> IndexedInput<'g, T, M> {
        let access = Access::Indexed {
            outer: known_strides(outer),
            batch: Vec::new(),
            dims: dims.map(|dim| dim.map(Size::known)).to_vec(),
        };
        IndexedInput {
            input: self.group.add_input(name, access),
            start: None,
            dims,
            outer: outer.to_vec(),
        }
    }

    /// Declare an output where each thread stores a block of elements.
    ///
    /// Positions in dimensions which are not in the block are given by coordinates in the grid.
    /// `outer` contains these coordinates and strides. Launches fail if elements of different
    /// blocks overlap.
    ///
    /// Panics if the output doesn't use each dimension of the grid, unless its size is one.
    pub fn block_output<const M: usize>(
        self,
        name: &'static str,
        outer: &[(Coord, Size)],
        block: [BlockDim; M],
    ) -> BlockOutput<'g, M> {
        let used: Vec<_> = (outer.iter().map(|(coord, _)| *coord))
            .chain(block.iter().filter_map(|dim| dim.coord))
            .collect();
        let grid = self.group.grid.borrow();
        let splits = self.group.splits.borrow();
        for (dim, size) in grid.iter().flatten().enumerate() {
            let is_split = splits.iter().enumerate().any(|(index, split)| {
                let mut parts = 0..=split.shape.len();
                split.dim == dim
                    && parts.all(|part| used.contains(&Coord::Part { split: index, part }))
            });
            assert!(
                size.as_constant() == Some(1) || used.contains(&Coord::Grid(dim)) || is_split,
                "output doesn't use dimension {dim} of the grid"
            );
        }
        let access = Access::Block {
            outer: known_strides(outer),
            block: block.to_vec(),
        };
        self.group.set_output(name, access);
        BlockOutput {
            group: self.group,
            outer: outer.to_vec(),
            block,
        }
    }
}

fn known_strides(outer: &[(Coord, Size)]) -> Vec<(Coord, Size)> {
    (outer.iter())
        .map(|(coord, stride)| (*coord, stride.known()))
        .collect()
}

impl BlockDim {
    /// Return a dimension with `len` elements in each block.
    pub fn new(len: u32, stride: impl Into<Size>) -> BlockDim {
        BlockDim {
            coord: None,
            len,
            size: len.into(),
            stride: stride.into().known(),
        }
    }

    /// Return a dimension with `size` elements, which is divided into tiles of length `len`.
    ///
    /// `coord` is the position of the tile. Elements of tiles which are outside of the output
    /// are not stored.
    pub fn tiled(
        coord: Coord,
        len: u32,
        size: impl Into<Size>,
        stride: impl Into<Size>,
    ) -> BlockDim {
        BlockDim {
            coord: Some(coord),
            len,
            size: size.into().known(),
            stride: stride.into().known(),
        }
    }
}

impl Coord {
    /// Return the position of the current element.
    pub fn position(self, g: &Group) -> Tile<'_, u32> {
        match self {
            Coord::Grid(dim) => {
                assert_eq!(
                    g.current_extent(),
                    Some(Extent::Grid),
                    "coordinates can only be used inside loops over a grid"
                );
                g.tile(Op::Position(dim))
            }
            Coord::Part { split, part } => {
                let Split { dim, first, shape } = g.splits.borrow()[split].clone();
                let mut index = Coord::Grid(dim).position(g) + g.size_value(first);
                for size in &shape[..part] {
                    index = index / g.size_value(*size);
                }
                match shape.get(part) {
                    Some(size) => index % g.size_value(*size),
                    None => index,
                }
            }
        }
    }
}

/// Return the index of an element, given positions and strides.
fn element_index<'g>(
    g: &'g Group,
    outer: &[(Coord, Size)],
    dims: impl IntoIterator<Item = (Tile<'g, u32>, Size)>,
) -> Tile<'g, u32> {
    let outer = outer
        .iter()
        .map(|(coord, stride)| (coord.position(g), *stride));
    outer
        .chain(dims)
        .map(|(position, stride)| match stride.as_constant() {
            Some(1) => position,
            _ => position * g.size_value(stride),
        })
        .reduce(|sum, offset| sum + offset)
        .unwrap_or_else(|| g.constant(0).to_tile())
}

/// An input whose elements are loaded from positions that the kernel computes.
///
/// Positions can have any value, so each method specifies what happens if one is outside of
/// the input.
#[derive(Clone)]
pub struct IndexedInput<'g, T, const M: usize> {
    pub(crate) input: Input<'g, T>,

    /// Index of the first element that the workgroup's matrix uses, if the kernel computes
    /// matrices.
    pub(crate) start: Option<Scalar<'g, u32>>,
    pub(crate) outer: Vec<(Coord, Size)>,
    pub(crate) dims: [[Size; 2]; M],
}

impl<'g, T: Element, const M: usize> IndexedInput<'g, T, M> {
    fn element_index(
        &self,
        dims: impl IntoIterator<Item = (Tile<'g, u32>, Size)>,
    ) -> Tile<'g, u32> {
        let index = element_index(self.input.group, &self.outer, dims);
        match self.start {
            Some(start) => start + index,
            None => index,
        }
    }

    /// Load an element. If a position is too large, the last element in that dimension
    /// is used.
    ///
    /// Launches fail if the input is empty.
    pub fn load_clamped(&self, positions: [Tile<'g, u32>; M]) -> Tile<'g, T> {
        let g = self.input.group;
        let dims = std::iter::zip(positions, self.dims).map(|(position, [size, stride])| {
            let is_inside = (size.as_constant().zip(position.as_constant()))
                .is_some_and(|(size, position)| position < size);
            let position = if is_inside {
                position
            } else {
                position.min(g.size_value(size) - g.constant(1))
            };
            (position, stride)
        });
        let index = self.element_index(dims).id;
        g.tile(Op::LoadAt {
            input: self.input.index,
            index,
            otherwise: None,
        })
    }

    /// Load an element, or return `default` if a position is outside of the input.
    ///
    /// Launches fail if the input is empty and this is used in a loop over a range, such as
    /// [`Group::sum_over`], or to compute an operand of a matrix multiplication.
    pub fn load_or(&self, positions: [Tile<'g, u32>; M], default: T) -> Tile<'g, T> {
        let g = self.input.group;
        let is_inside = std::iter::zip(positions, self.dims)
            .map(|(position, [size, _])| position.lt(g.size_value(size)))
            .reduce(|x, y| x & y);
        let strides = self.dims.map(|[_, stride]| stride);
        let dims = std::iter::zip(positions, strides);
        let index = self.element_index(dims).id;
        let default = g.constant(default).id;
        g.tile(Op::LoadAt {
            input: self.input.index,
            index,
            otherwise: is_inside.map(|is_inside| (is_inside.id, default)),
        })
    }
}

/// An output where each thread stores a block of elements.
#[derive(Clone)]
pub struct BlockOutput<'g, const M: usize> {
    group: &'g Group,
    outer: Vec<(Coord, Size)>,
    block: [BlockDim; M],
}

impl<'g, const M: usize> BlockOutput<'g, M> {
    /// Store a block. `f` returns the element for each position in the block.
    pub fn store(&self, chunk: Chunk, mut f: impl FnMut([usize; M]) -> Tile<'g, f32>) {
        let g = self.group;
        assert_eq!(
            chunk.extent,
            Extent::Grid,
            "output and chunk have different shapes"
        );
        let lens = self.block.map(|dim| dim.len as usize);
        for i in 0..lens.iter().product() {
            let mut position = [0; M];
            let mut rest = i;
            for dim in (0..M).rev() {
                position[dim] = rest % lens[dim];
                rest /= lens[dim];
            }
            let value = f(position);
            g.check_scope(value.id);

            let mut is_inside: Option<Tile<bool>> = None;
            let dims = std::iter::zip(position, self.block).map(|(offset, dim)| {
                let offset = g.constant(offset as u32).to_tile();
                let Some(coord) = dim.coord else {
                    return (offset, dim.stride);
                };
                let position = coord.position(g) * g.constant(dim.len) + offset;
                let is_less = position.lt(g.size_value(dim.size));
                is_inside = Some(is_inside.map_or(is_less, |other| other & is_less));
                (position, dim.stride)
            });
            let dims: Vec<_> = dims.collect();
            let index = element_index(g, &self.outer, dims).id;
            g.stored.borrow_mut().push(StoreValue {
                index: Some(index),
                condition: is_inside.map(|is_inside| is_inside.id),
                value: value.id,
            });
        }
    }
}

impl Group {
    /// Return the sum of the values that `f` returns for each integer less than `count`.
    ///
    /// Unlike reductions, each thread computes a separate sum. This can only be used inside
    /// loops.
    pub fn sum_over<'g>(
        &'g self,
        count: impl IntoTile<'g, u32>,
        f: impl FnOnce(Tile<'g, u32>) -> Tile<'g, f32>,
    ) -> Tile<'g, f32> {
        self.reduce_over(ReduceOp::Sum, count, f)
    }

    /// Return the maximum of the values that `f` returns for each integer less than `count`.
    ///
    /// The result is at least `f32::MIN`. See also [`sum_over`](Self::sum_over).
    pub fn max_over<'g>(
        &'g self,
        count: impl IntoTile<'g, u32>,
        f: impl FnOnce(Tile<'g, u32>) -> Tile<'g, f32>,
    ) -> Tile<'g, f32> {
        self.reduce_over(ReduceOp::Max, count, f)
    }

    fn reduce_over<'g>(
        &'g self,
        op: ReduceOp,
        count: impl IntoTile<'g, u32>,
        f: impl FnOnce(Tile<'g, u32>) -> Tile<'g, f32>,
    ) -> Tile<'g, f32> {
        assert!(
            self.current_loop.get().is_some(),
            "tiles can only be used inside loops"
        );
        let count = count.into_tile(self).id;
        self.check_scope(count);
        let index = self.record_nested(Extent::Range(count), |index| {
            let tile = f(Tile {
                group: self,
                id: self.push(Op::RangeIndex(index), Some(index)),
                element: PhantomData,
            });
            self.check_scope(tile.id);
            LoopBody::Reduce(op, tile.id)
        });
        self.tile(Op::ReduceRange(index))
    }
}

impl<'g> Tile<'g, u32> {
    /// Return the smaller of two values.
    pub fn min(self, other: impl IntoTile<'g, u32>) -> Self {
        let other = other.into_tile(self.group);
        self.binary::<bool>(BinaryOp::Less, other)
            .select(self, other)
    }
}

#[cfg(test)]
mod tests {
    use crate::{BlockDim, Buffers, Kernel, LaunchGrid, Size};

    /// Return a kernel which computes the sum of each position of a window in an image.
    fn sum_window() -> Kernel {
        Kernel::record(|g| {
            let [height, width, out_h, out_w, kernel, pad] =
                ["height", "width", "out_h", "out_w", "kernel", "pad"].map(|name| g.param(name));
            let grid = g.grid([out_w.into(), out_h.into(), Size::LAUNCH]);
            let [x, y, image] = grid.coords();
            let a = grid.indexed_input(
                "a",
                &[(image, height * width)],
                [[height.into(), width.into()], [width.into(), 1.into()]],
            );
            let out = grid.output("result", [1.into(), out_w.into(), out_h * out_w]);
            grid.for_each(|c| {
                let [x, y] = [x, y].map(|coord| coord.position(g) - g.size_value(pad));
                let kernel = g.size_value(kernel);
                let sum = g.sum_over(kernel, |i| {
                    g.sum_over(kernel, |j| a.load_or([y + i, x + j], 0.0))
                });
                out.store(c, sum);
            });
        })
    }

    #[test]
    fn test_load_or() {
        struct Case {
            in_size: [u32; 2],
            grid: [usize; 3],
            expected: Result<Vec<f32>, &'static str>,
        }
        let cases = [
            Case {
                in_size: [2, 2],
                grid: [3, 3, 2],
                expected: Ok(vec![
                    1., 3., 2., 4., 10., 6., 3., 7., 4., //
                    5., 11., 6., 12., 26., 14., 7., 15., 8.,
                ]),
            },
            Case {
                in_size: [0, 2],
                grid: [3, 3, 2],
                expected: Err("size of zero"),
            },
            Case {
                in_size: [2, 2],
                grid: [3, 3, 3],
                expected: Err("buffer a is too small"),
            },
            Case {
                in_size: [2, 3],
                grid: [3, 3, 2],
                expected: Err("buffer a is too small"),
            },
            Case {
                in_size: [2, 2],
                grid: [2, 3, 2],
                expected: Err("doesn't match shape"),
            },
        ];
        let kernel = sum_window();
        for case in cases {
            let params = [
                ("height", &case.in_size[..1]),
                ("width", &case.in_size[1..]),
                ("out_h", &[3]),
                ("out_w", &[3]),
                ("kernel", &[2]),
                ("pad", &[1]),
            ];
            let mut out = [f32::NAN; 27];
            let a = [1., 2., 3., 4., 5., 6., 7., 8.];
            let mut buffers = Buffers::new([("a", &a[..])], ("result", &mut out));
            let grid = LaunchGrid::Elements(case.grid);
            let result = kernel.run(&params, &mut buffers, grid, 4);
            match (result, case.expected) {
                (Ok(()), Ok(expected)) => assert_eq!(out[..expected.len()], expected),
                (Err(err), Err(expected)) => assert!(err.contains(expected), "{err}"),
                (result, expected) => panic!("expected {expected:?}, got {result:?}"),
            }
        }
    }

    #[test]
    fn test_load_clamped() {
        // Select rows using integers.
        let kernel = Kernel::record(|g| {
            let [rows, cols] = ["rows", "cols"].map(|name| g.param(name));
            let grid = g.grid([cols.into(), Size::LAUNCH, 1.into()]);
            let [col, _, _] = grid.coords();
            let a = grid.indexed_input(
                "a",
                &[(col, 1.into())],
                [[Size::from(rows), Size::from(cols)]],
            );
            let indices = grid.input::<i32>("indices", [0, 1, 0]);
            let out = grid.output("result", [Size::from(1), cols.into(), 0.into()]);
            grid.for_each(|c| out.store(c, a.load_clamped([indices.load(c).to_u32()])));
        });
        let run = |rows: u32| {
            let params = [("rows", &[rows][..]), ("cols", &[2])];
            let mut out = [0.; 8];
            let a = [1., 2., 3., 4., 5., 6.];
            let mut buffers = Buffers::new([("a", &a[..])], ("result", &mut out))
                .with_ints("indices", &[2, 0, 3, -1]);
            let grid = LaunchGrid::Elements([2, 4, 1]);
            kernel.run(&params, &mut buffers, grid, 4).map(|_| out)
        };
        assert_eq!(run(3).unwrap(), [5., 6., 1., 2., 5., 6., 5., 6.]);
        assert!(run(0).unwrap_err().contains("size of zero"));
        assert!(run(4).unwrap_err().contains("too small"));
    }

    #[test]
    fn test_block_output() {
        // Set the elements of images to the index of the tile that contains them.
        let kernel = Kernel::record(|g| {
            let [height, width, tiles_h, tiles_w] =
                ["height", "width", "tiles_h", "tiles_w"].map(|name| g.param(name));
            let grid = g.grid([Size::LAUNCH, 1.into(), 1.into()]);
            let [tile, _, _] = grid.coords();
            let first = g.param("first");
            let ([x, y], image) = grid.split(0, first, [tiles_w, tiles_h]);
            let out = grid.block_output(
                "result",
                &[(image, height * width)],
                [
                    BlockDim::tiled(y, 2, height, g.param("stride")),
                    BlockDim::tiled(x, 2, width, 1),
                ],
            );
            grid.for_each(|c| {
                let index = tile.position(g) + g.size_value(first);
                out.store(c, |_| index.to_f32());
            });
        });

        #[derive(Clone)]
        struct Case {
            tiles: [u32; 2],
            stride: u32,
            first: u32,
            count: usize,
            expected: Result<Vec<f32>, &'static str>,
        }
        let valid = Case {
            tiles: [2, 2],
            stride: 3,
            first: 0,
            count: 8,
            expected: Ok(vec![
                0., 0., 1., 0., 0., 1., 2., 2., 3., //
                4., 4., 5., 4., 4., 5., 6., 6., 7.,
            ]),
        };
        let cases = [
            // Part of the tiles. Other elements are not changed.
            Case {
                first: 3,
                count: 2,
                expected: Ok(vec![
                    -1., -1., -1., -1., -1., -1., -1., -1., 3., //
                    4., 4., -1., 4., 4., -1., -1., -1., -1.,
                ]),
                ..valid.clone()
            },
            Case {
                count: 9,
                expected: Err("buffer result is too small"),
                ..valid.clone()
            },
            Case {
                first: u32::MAX,
                expected: Err("position in grid is too large"),
                ..valid.clone()
            },
            Case {
                stride: 2,
                expected: Err("output overlap"),
                ..valid.clone()
            },
            Case {
                tiles: [1, 2],
                expected: Err("doesn't cover the output"),
                ..valid.clone()
            },
            Case {
                tiles: [2, 0],
                expected: Err("divisor is zero"),
                ..valid.clone()
            },
            valid,
        ];
        for case in cases {
            let params = [
                ("height", &[3][..]),
                ("width", &[3]),
                ("tiles_h", &case.tiles[..1]),
                ("tiles_w", &case.tiles[1..]),
                ("stride", &[case.stride]),
                ("first", &[case.first]),
            ];
            let mut out = [-1.; 18];
            let mut buffers = Buffers::new([], ("result", &mut out));
            let grid = LaunchGrid::Elements([case.count, 1, 1]);
            let result = kernel.run(&params, &mut buffers, grid, 4);
            match (result, case.expected) {
                (Ok(()), Ok(expected)) => assert_eq!(out[..], expected),
                (Err(err), Err(expected)) => assert!(err.contains(expected), "{err}"),
                (result, expected) => panic!("expected {expected:?}, got {result:?}"),
            }
        }
    }

    #[test]
    #[should_panic(expected = "output doesn't use dimension 1 of the grid")]
    fn test_block_output_unused_dimension() {
        Kernel::record(|g| {
            let grid = g.grid([Size::LAUNCH, Size::LAUNCH, 1.into()]);
            let [x, _, _] = grid.coords();
            let out = grid.block_output("result", &[(x, 2.into())], [BlockDim::new(2, 1)]);
            grid.for_each(|c| out.store(c, |_| g.constant(0.).to_tile()));
        });
    }

    #[test]
    #[should_panic(expected = "integers can only be divided by sizes")]
    fn test_divide_by_position() {
        Kernel::record(|g| {
            let grid = g.grid([Size::LAUNCH, 1.into(), 1.into()]);
            let [x, _, _] = grid.coords();
            let out = grid.output("result", [1, 0, 0]);
            grid.for_each(|c| {
                let x = x.position(g);
                out.store(c, (g.constant(6).to_tile() / x).to_f32());
            });
        });
    }
}
