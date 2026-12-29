//! Types for grid kernels which access elements at positions that they compute.

use std::marker::PhantomData;

use crate::inputs::InputSlot;
use crate::ir::{
    Access, BinaryOp, BlockDim, Coord, Extent, LoopBody, Op, ReduceOp, Split, StoreValue,
};
use crate::params::Param;
use crate::record::{Chunk, Element, Grid, Input, IntoTile, Recorder, Scalar, Stored, Tile};
use crate::size::Size;

impl<'r, const N: usize> Grid<'r, N> {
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
        first: Param<u32>,
        shape: [Param<u32>; M],
    ) -> ([Coord; M], Coord) {
        assert!(dim < N, "grid doesn't have dimension {dim}");
        let split = self.recorder.add_split(Split {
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
        slot: InputSlot,
        outer: &[(Coord, Size)],
        dims: [[Size; 2]; M],
    ) -> IndexedInput<'r, T, M> {
        let access = Access::Indexed {
            outer: known_strides(outer),
            batch: Vec::new(),
            dims: dims.map(|dim| dim.map(Size::known)).to_vec(),
        };
        IndexedInput {
            input: self.recorder.add_input(slot, access),
            start: None,
            dims,
            outer: outer.to_vec(),
        }
    }

    /// Declare a contiguous or strided output whose elements are stored at positions that the
    /// kernel computes.
    ///
    /// `outer` and `dims` have the same meaning as for [`indexed_input`](Self::indexed_input).
    pub fn indexed_output<T: Element>(
        self,
        outer: &[(Coord, Size)],
        dims: &[[Size; 2]],
    ) -> IndexedOutput<'r, T> {
        let access = Access::Indexed {
            outer: known_strides(outer),
            batch: Vec::new(),
            dims: dims.iter().map(|dim| dim.map(Size::known)).collect(),
        };
        self.recorder.add_output::<T>(access);
        IndexedOutput {
            recorder: self.recorder,
            outer: outer.to_vec(),
            dims: dims.to_vec(),
            element: PhantomData,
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
        outer: &[(Coord, Size)],
        block: [BlockDim; M],
    ) -> BlockOutput<'r, M> {
        let used: Vec<_> = (outer.iter().map(|(coord, _)| *coord))
            .chain(block.iter().filter_map(|dim| dim.coord))
            .collect();
        self.recorder.check_covers_grid(&used);
        let access = Access::Block {
            outer: known_strides(outer),
            block: block.to_vec(),
        };
        self.recorder.add_output::<f32>(access);
        BlockOutput {
            recorder: self.recorder,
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
    pub fn position(self, r: &Recorder) -> Tile<'_, u32> {
        match self {
            Coord::Grid(dim) => {
                assert_eq!(
                    r.current_extent(),
                    Some(Extent::Grid),
                    "coordinates can only be used inside loops over a grid"
                );
                r.tile(Op::Position(dim))
            }
            Coord::Part { split, part } => {
                let Split { dim, first, shape } = r.split(split);
                let mut index = Coord::Grid(dim).position(r) + r.param(first);
                for size in &shape[..part] {
                    index = index / r.param(*size);
                }
                match shape.get(part) {
                    Some(size) => index % r.param(*size),
                    None => index,
                }
            }
        }
    }
}

/// Return the index of an element, given positions and strides.
fn element_index<'r>(
    r: &'r Recorder,
    outer: &[(Coord, Size)],
    dims: impl IntoIterator<Item = (Tile<'r, u32>, Size)>,
) -> Tile<'r, u32> {
    let outer = outer
        .iter()
        .map(|(coord, stride)| (coord.position(r), *stride));
    outer
        .chain(dims)
        .map(|(position, stride)| match stride.as_constant() {
            Some(1) => position,
            _ => position * r.size_value(stride),
        })
        .reduce(|sum, offset| sum + offset)
        .unwrap_or_else(|| r.constant(0).to_tile())
}

/// Return whether positions are inside dimensions with the given sizes and strides, or `None` if
/// there are no dimensions.
fn is_inside<'r, 'd>(
    r: &'r Recorder,
    dims: impl IntoIterator<Item = (Tile<'r, u32>, &'d [Size; 2])>,
) -> Option<Tile<'r, bool>> {
    dims.into_iter()
        .map(|(position, [size, _])| position.lt(r.size_value(*size)))
        .reduce(|x, y| x & y)
}

/// An input whose elements are loaded from positions that the kernel computes.
///
/// Positions can have any value, so each method specifies what happens if one is outside of
/// the input.
#[derive(Clone)]
pub struct IndexedInput<'r, T, const M: usize> {
    pub(crate) input: Input<'r, T>,

    /// Index of the first element that the workgroup's matrix uses, if the kernel computes
    /// matrices.
    pub(crate) start: Option<Scalar<'r, u32>>,
    pub(crate) outer: Vec<(Coord, Size)>,
    pub(crate) dims: [[Size; 2]; M],
}

impl<'r, T: Element, const M: usize> IndexedInput<'r, T, M> {
    fn element_index(
        &self,
        dims: impl IntoIterator<Item = (Tile<'r, u32>, Size)>,
    ) -> Tile<'r, u32> {
        let index = element_index(self.input.recorder, &self.outer, dims);
        match self.start {
            Some(start) => start + index,
            None => index,
        }
    }

    /// Load an element. If a position is too large, the last element in that dimension
    /// is used.
    ///
    /// Launches fail if the input is empty.
    pub fn load_clamped(&self, positions: [Tile<'r, u32>; M]) -> Tile<'r, T> {
        let r = self.input.recorder;
        let dims = std::iter::zip(positions, self.dims).map(|(position, [size, stride])| {
            let is_inside = (size.as_constant().zip(position.as_constant()))
                .is_some_and(|(size, position)| position < size);
            let position = if is_inside {
                position
            } else {
                position.min(r.size_value(size) - r.constant(1))
            };
            (position, stride)
        });
        let index = self.element_index(dims).id;
        r.tile(Op::LoadAt {
            input: self.input.index,
            index,
            otherwise: None,
        })
    }

    /// Load an element, or return `default` if a position is outside of the input.
    ///
    /// Launches fail if the input is empty and this is used in a loop over a range, such as
    /// [`Recorder::sum_over`], or to compute an operand of a matrix multiplication.
    pub fn load_or(&self, positions: [Tile<'r, u32>; M], default: T) -> Tile<'r, T> {
        let r = self.input.recorder;
        let is_inside = is_inside(r, std::iter::zip(positions, &self.dims));
        let strides = self.dims.map(|[_, stride]| stride);
        let dims = std::iter::zip(positions, strides);
        let index = self.element_index(dims).id;
        let default = r.constant(default).id;
        r.tile(Op::LoadAt {
            input: self.input.index,
            index,
            otherwise: is_inside.map(|is_inside| (is_inside.id, default)),
        })
    }
}

/// An output whose elements are stored at positions that the kernel computes.
///
/// Several threads can store to the same element. The result is one of the values, but which one
/// is not specified.
pub struct IndexedOutput<'r, T> {
    recorder: &'r Recorder,
    outer: Vec<(Coord, Size)>,
    dims: Vec<[Size; 2]>,
    element: PhantomData<T>,
}

impl<'r, T> IndexedOutput<'r, T> {
    /// Store an element for each position in the grid.
    ///
    /// `f` returns the position in each of the output's `dims`, and the value to store there.
    /// Values are not stored if a position is outside of the output.
    ///
    /// Panics if `f` returns the wrong number of positions.
    pub fn store<V: IntoTile<'r, T>>(
        self,
        f: impl FnOnce(Chunk) -> (Vec<Tile<'r, u32>>, V),
    ) -> Stored<'r> {
        let r = self.recorder;
        r.record_loop(Extent::Grid, |chunk| {
            let (positions, value) = f(chunk);
            assert_eq!(
                positions.len(),
                self.dims.len(),
                "wrong number of positions for output"
            );
            let value = value.into_tile(r);
            r.check_scope(value.id);
            let is_inside = is_inside(r, std::iter::zip(positions.iter().copied(), &self.dims));
            let strides = self.dims.iter().map(|[_, stride]| *stride);
            let index = element_index(r, &self.outer, std::iter::zip(positions, strides));
            LoopBody::Store(vec![StoreValue {
                index: Some(index.id),
                condition: is_inside.map(|is_inside| is_inside.id),
                value: value.id,
            }])
        });
        Stored::new()
    }
}

/// An output where each thread stores a block of elements.
pub struct BlockOutput<'r, const M: usize> {
    recorder: &'r Recorder,
    outer: Vec<(Coord, Size)>,
    block: [BlockDim; M],
}

impl<'r, const M: usize> BlockOutput<'r, M> {
    /// Store a block for each element of the grid.
    ///
    /// `f` returns a function which is called with each position in the block, and returns the
    /// element to store there.
    pub fn store<B>(self, f: impl FnOnce(Chunk) -> B) -> Stored<'r>
    where
        B: FnMut([usize; M]) -> Tile<'r, f32>,
    {
        let r = self.recorder;
        r.record_loop(Extent::Grid, |chunk| {
            let mut block = f(chunk);
            let lens = self.block.map(|dim| dim.len as usize);
            let stores = (0..lens.iter().product()).map(|i| {
                let mut position = [0; M];
                let mut rest = i;
                for dim in (0..M).rev() {
                    position[dim] = rest % lens[dim];
                    rest /= lens[dim];
                }
                let value = block(position);
                r.check_scope(value.id);
                self.store_value(position, value)
            });
            LoopBody::Store(stores.collect())
        });
        Stored::new()
    }

    /// Return how to store `value` in the element at `position` in the block.
    fn store_value(&self, position: [usize; M], value: Tile<'r, f32>) -> StoreValue {
        let r = self.recorder;
        let mut is_inside: Option<Tile<bool>> = None;
        let dims = std::iter::zip(position, self.block).map(|(offset, dim)| {
            let offset = r.constant(offset as u32).to_tile();
            let Some(coord) = dim.coord else {
                return (offset, dim.stride);
            };
            let position = coord.position(r) * r.constant(dim.len) + offset;
            let is_less = position.lt(r.size_value(dim.size));
            is_inside = Some(is_inside.map_or(is_less, |other| other & is_less));
            (position, dim.stride)
        });
        let dims: Vec<_> = dims.collect();
        let index = element_index(r, &self.outer, dims).id;
        StoreValue {
            index: Some(index),
            condition: is_inside.map(|is_inside| is_inside.id),
            value: value.id,
        }
    }
}

impl Recorder {
    /// Return the sum of the values that `f` returns for each integer less than `count`.
    ///
    /// Unlike reductions, each thread computes a separate sum. This can only be used inside
    /// loops.
    pub fn sum_over<'r>(
        &'r self,
        count: impl IntoTile<'r, u32>,
        f: impl FnOnce(Tile<'r, u32>) -> Tile<'r, f32>,
    ) -> Tile<'r, f32> {
        self.reduce_over(ReduceOp::Sum, count, f)
    }

    /// Return the maximum of the values that `f` returns for each integer less than `count`.
    ///
    /// The result is at least `f32::MIN`. See also [`sum_over`](Self::sum_over).
    pub fn max_over<'r>(
        &'r self,
        count: impl IntoTile<'r, u32>,
        f: impl FnOnce(Tile<'r, u32>) -> Tile<'r, f32>,
    ) -> Tile<'r, f32> {
        self.reduce_over(ReduceOp::Max, count, f)
    }

    fn reduce_over<'r>(
        &'r self,
        op: ReduceOp,
        count: impl IntoTile<'r, u32>,
        f: impl FnOnce(Tile<'r, u32>) -> Tile<'r, f32>,
    ) -> Tile<'r, f32> {
        self.check_in_loop();
        let count = count.into_tile(self).id;
        self.check_scope(count);
        let index = self.record_nested(Extent::Range(count), |index| {
            let tile = f(Tile {
                recorder: self,
                id: self.push(Op::RangeIndex(index), Some(index)),
                element: PhantomData,
            });
            self.check_scope(tile.id);
            LoopBody::Reduce(op, tile.id)
        });
        self.tile(Op::ReduceRange(index))
    }
}

impl<'r> Tile<'r, u32> {
    /// Return the smaller of two values.
    pub fn min(self, other: impl IntoTile<'r, u32>) -> Self {
        let other = other.into_tile(self.recorder);
        self.binary::<bool>(BinaryOp::Less, other)
            .select(self, other)
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        BlockDim, Buffers, InputData, Kernel, LaunchGrid, NoInputs, OutputData, Params, Size,
        inputs, params,
    };

    inputs! {
        struct WindowInputs<T> {
            a: T,
        }

        struct SelectInputs<T> {
            a: T,
            indices: T,
        }
    }

    params! {
        struct WindowParams {
            height: u32,
            width: u32,
            out_h: u32,
            out_w: u32,
            kernel: u32,
            pad: u32,
        }

        struct SelectParams {
            rows: u32,
            cols: u32,
        }

        struct ScatterParams {
            rows: u32,
            cols: u32,
            row_stride: u32,
        }

        struct TileParams {
            height: u32,
            width: u32,
            tiles: [u32; 2],
            stride: u32,
            first: u32,
        }
    }

    /// Return a kernel which computes the sum of each position of a window in an image.
    fn sum_window() -> Kernel {
        Kernel::record::<WindowInputs, WindowParams>(|k, inputs, p| {
            let r = k.recorder();
            let [height, width, out_h, out_w] = [p.height, p.width, p.out_h, p.out_w];
            let grid = k.grid([out_w.into(), out_h.into(), Size::LAUNCH]);
            let [x, y, image] = grid.coords();
            let a = grid.indexed_input(
                inputs.a,
                &[(image, height * width)],
                [[height.into(), width.into()], [width.into(), 1.into()]],
            );
            let out = grid.output([1.into(), out_w.into(), out_h * out_w]);
            out.store(|_| {
                let [x, y] = [x, y].map(|coord| coord.position(r) - r.param(p.pad));
                let kernel = r.param(p.kernel);
                r.sum_over(kernel, |i| {
                    r.sum_over(kernel, |j| a.load_or([y + i, x + j], 0.0))
                })
            })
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
            let [height, width] = case.in_size;
            let params = WindowParams {
                height,
                width,
                out_h: 3,
                out_w: 3,
                kernel: 2,
                pad: 1,
            };
            let mut out = [f32::NAN; 27];
            let a = [1., 2., 3., 4., 5., 6., 7., 8.];
            let mut buffers = Buffers::new(&kernel, WindowInputs { a: &a[..] }, &mut out);
            let grid = LaunchGrid::Elements(case.grid);
            let result = kernel.run(params.as_bytes(), &mut buffers, grid, 4);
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
        let kernel = Kernel::record::<SelectInputs, SelectParams>(|k, inputs, p| {
            let [rows, cols] = [p.rows, p.cols];
            let grid = k.grid([cols.into(), Size::LAUNCH, 1.into()]);
            let [col, _, _] = grid.coords();
            let a = grid.indexed_input(
                inputs.a,
                &[(col, 1.into())],
                [[Size::from(rows), Size::from(cols)]],
            );
            let indices = grid.input::<i32>(inputs.indices, [0, 1, 0]);
            let out = grid.output::<f32>([Size::from(1), cols.into(), 0.into()]);
            out.store(|c| a.load_clamped([indices.load(c).to_u32()]))
        });
        let run = |rows: u32| {
            let params = SelectParams { rows, cols: 2 };
            let mut out = [0.; 8];
            let a = [1., 2., 3., 4., 5., 6.];
            let inputs = SelectInputs {
                a: InputData::F32(&a),
                indices: InputData::I32(&[2, 0, 3, -1]),
            };
            let mut buffers = Buffers::with_types(&kernel, inputs, OutputData::F32(&mut out));
            let grid = LaunchGrid::Elements([2, 4, 1]);
            kernel
                .run(params.as_bytes(), &mut buffers, grid, 4)
                .map(|_| out)
        };
        assert_eq!(run(3).unwrap(), [5., 6., 1., 2., 5., 6., 5., 6.]);
        assert!(run(0).unwrap_err().contains("size of zero"));
        assert!(run(4).unwrap_err().contains("too small"));
    }

    #[test]
    fn test_indexed_output() {
        // Store rows at positions given by integers.
        let kernel = Kernel::record::<SelectInputs, ScatterParams>(|k, inputs, p| {
            let grid = k.grid([p.cols.into(), Size::LAUNCH, 1.into()]);
            let [col, _, _] = grid.coords();
            let a = grid.input::<f32>(inputs.a, [Size::from(1), p.cols.into(), 0.into()]);
            let indices = grid.input::<i32>(inputs.indices, [0, 1, 0]);
            let out =
                grid.indexed_output(&[(col, 1.into())], &[[p.rows.into(), p.row_stride.into()]]);
            out.store(|c| (vec![indices.load(c).to_u32()], a.load(c)))
        });

        struct Case {
            rows: u32,
            row_stride: u32,
            expected: Result<[f32; 6], &'static str>,
        }
        let cases = [
            // Rows with an index of -1 or 3 are not stored.
            Case {
                rows: 3,
                row_stride: 2,
                expected: Ok([3., 4., 0., 0., 1., 2.]),
            },
            Case {
                rows: 1,
                row_stride: 2,
                expected: Ok([3., 4., 0., 0., 0., 0.]),
            },
            Case {
                rows: 0,
                row_stride: 2,
                expected: Ok([0.; 6]),
            },
            Case {
                rows: 4,
                row_stride: 2,
                expected: Err("buffer result is too small"),
            },
            Case {
                rows: 3,
                row_stride: 3,
                expected: Err("buffer result is too small"),
            },
        ];
        for case in cases {
            let params = ScatterParams {
                rows: case.rows,
                cols: 2,
                row_stride: case.row_stride,
            };
            let mut out = [0.; 6];
            let inputs = SelectInputs {
                a: InputData::F32(&[1., 2., 3., 4., 5., 6., 7., 8.]),
                indices: InputData::I32(&[2, 0, 3, -1]),
            };
            let mut buffers = Buffers::with_types(&kernel, inputs, OutputData::F32(&mut out));
            let grid = LaunchGrid::Elements([2, 4, 1]);
            let result = kernel.run(params.as_bytes(), &mut buffers, grid, 4);
            match (result, case.expected) {
                (Ok(()), Ok(expected)) => assert_eq!(out, expected),
                (Err(err), Err(expected)) => assert!(err.contains(expected), "{err}"),
                (result, expected) => panic!("expected {expected:?}, got {result:?}"),
            }
        }
    }

    #[test]
    fn test_block_output() {
        // Set the elements of images to the index of the tile that contains them.
        let kernel = Kernel::record::<NoInputs, TileParams>(|k, _, p| {
            let r = k.recorder();
            let [height, width] = [p.height, p.width];
            let [tiles_h, tiles_w] = p.tiles;
            let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
            let [tile, _, _] = grid.coords();
            let ([x, y], image) = grid.split(0, p.first, [tiles_w, tiles_h]);
            let out = grid.block_output(
                &[(image, height * width)],
                [
                    BlockDim::tiled(y, 2, height, p.stride),
                    BlockDim::tiled(x, 2, width, 1),
                ],
            );
            out.store(|_| {
                let index = tile.position(r) + r.param(p.first);
                move |_| index.to_f32()
            })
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
            let params = TileParams {
                height: 3,
                width: 3,
                tiles: case.tiles,
                stride: case.stride,
                first: case.first,
            };
            let mut out = [-1.; 18];
            let mut buffers = Buffers::new(&kernel, NoInputs, &mut out);
            let grid = LaunchGrid::Elements([case.count, 1, 1]);
            let result = kernel.run(params.as_bytes(), &mut buffers, grid, 4);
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
        Kernel::record::<NoInputs, [u32; 0]>(|k, _, _| {
            let r = k.recorder();
            let grid = k.grid([Size::LAUNCH, Size::LAUNCH, 1.into()]);
            let [x, _, _] = grid.coords();
            let out = grid.block_output(&[(x, 2.into())], [BlockDim::new(2, 1)]);
            out.store(|_| |_| r.constant(0.).to_tile())
        });
    }

    #[test]
    #[should_panic(expected = "integers can only be divided by sizes")]
    fn test_divide_by_position() {
        Kernel::record::<NoInputs, [u32; 0]>(|k, _, _| {
            let r = k.recorder();
            let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
            let [x, _, _] = grid.coords();
            let out = grid.output([1, 0, 0]);
            out.store(|_| {
                let x = x.position(r);
                (r.constant(6).to_tile() / x).to_f32()
            })
        });
    }
}
