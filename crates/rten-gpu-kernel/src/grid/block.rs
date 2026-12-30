//! Outputs where each thread stores a block of elements.

use super::indexed::element_index;
use crate::ir::{BlockDim, Coord, Extent, LoopBody, StoreValue};
use crate::recorder::{Chunk, Recorder, Stored};
use crate::size::Size;
use crate::value::Varying;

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

/// An output where each thread stores a block of elements.
pub struct BlockOutput<'r, const M: usize> {
    pub(super) recorder: &'r Recorder,
    pub(super) outer: Vec<(Coord, Size)>,
    pub(super) block: [BlockDim; M],
}

impl<'r, const M: usize> BlockOutput<'r, M> {
    /// Store a block for each element of the grid.
    ///
    /// `f` returns a function which is called with each position in the block, and returns the
    /// element to store there.
    pub fn store<B>(self, f: impl FnOnce(Chunk) -> B) -> Stored<'r>
    where
        B: FnMut([usize; M]) -> Varying<'r, f32>,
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
    fn store_value(&self, position: [usize; M], value: Varying<'r, f32>) -> StoreValue {
        let r = self.recorder;
        let mut is_inside: Option<Varying<bool>> = None;
        let dims = std::iter::zip(position, self.block).map(|(offset, dim)| {
            let offset = r.constant(offset as u32).to_varying();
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

#[cfg(test)]
mod tests {
    use crate::args::Params;
    use crate::backend::LaunchGrid;
    use crate::grid::BlockDim;
    use crate::interpreter::Buffers;
    use crate::{Kernel, NoInputs, Size, params};

    params! {
        struct TileParams {
            height: u32,
            width: u32,
            tiles: [u32; 2],
            stride: u32,
            first: u32,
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
            out.store(|_| |_| r.constant(0.).to_varying())
        });
    }
}
