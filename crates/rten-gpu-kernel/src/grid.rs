//! Types for kernels which compute the elements of a grid independently.
//!
//! Use [`KernelBuilder::grid`] to create a [`Grid`]. Inputs and outputs which are declared using
//! [`Grid::input`] and [`Grid::output`] have an element for each position in the grid.
//!
//! # Computed positions
//!
//! Kernels can also use:
//!
//! - [`IndexedInput`]s, whose elements are loaded from any position. There is no unchecked load.
//!   Positions outside of the input are either clamped or replaced with a default value.
//! - [`IndexedOutput`]s, whose elements are stored at any position. Values are not stored if the
//!   position is outside of the output. If several threads store to an element, any one of the
//!   values can be the result.
//! - [`BlockOutput`]s, where each thread stores several elements. The position of the block is
//!   given by the thread's [`Coord`]s, so that blocks don't overlap.
//! - Loops within each thread, using [`Recorder::sum_over`] and [`Recorder::max_over`].
//!
//! ```
//! use rten_gpu_kernel::grid::IndexedInput;
//! use rten_gpu_kernel::{
//!     Fields, KernelBuilder, KernelTemplate, Size, Slots, Stored, inputs, params,
//! };
//!
//! inputs! {
//!     struct RepeatInputs<T> {
//!         a: T,
//!     }
//! }
//!
//! params! {
//!     struct RepeatParams {
//!         len: u32,
//!     }
//! }
//!
//! /// Repeats each element twice.
//! #[derive(Clone, Debug, PartialEq, Eq, Hash)]
//! struct Repeat;
//!
//! impl KernelTemplate for Repeat {
//!     const NAME: &'static str = "repeat";
//!     type Inputs = RepeatInputs;
//!     type Params = RepeatParams;
//!
//!     fn record<'r>(
//!         &self,
//!         k: KernelBuilder<'r>,
//!         inputs: Slots<Self::Inputs>,
//!         p: Fields<Self::Params>,
//!     ) -> Stored<'r> {
//!         let r = k.recorder();
//!         let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
//!         let [x, _, _] = grid.coords();
//!         let dims = [[p.len.into(), 1.into()]];
//!         let a: IndexedInput<f32, 1> = grid.indexed_input(inputs.a, &[], dims);
//!         let out = grid.output([1, 0, 0]);
//!         out.store(|_| a.load_clamped([x.position(r) / 2]))
//!     }
//! }
//! #
//! # use rten_gpu_kernel::Kernel;
//! # use rten_gpu_kernel::args::Params;
//! # use rten_gpu_kernel::backend::LaunchGrid;
//! # use rten_gpu_kernel::interpreter::Buffers;
//! # let mut out = [0.; 6];
//! # let kernel = Kernel::from_template(&Repeat);
//! # let mut buffers = Buffers::new(&kernel, RepeatInputs { a: &[1., 2., 3.][..] }, &mut out);
//! # let params = RepeatParams { len: 3 };
//! # let grid = LaunchGrid::Elements([6, 1, 1]);
//! # kernel.run(params.as_bytes(), &mut buffers, grid, 4).unwrap();
//! # assert_eq!(out, [1., 1., 2., 2., 3., 3.]);
//! ```

use std::marker::PhantomData;

mod block;
mod indexed;

use crate::args::InputSlot;
use crate::args::params::Param;
use crate::element::Element;
use crate::io::{Input, Output};
use crate::ir::{Access, Extent, Kind, Op, Split};
use crate::recorder::{KernelBuilder, Recorder};
use crate::size::Size;
use crate::value::Varying;

pub use crate::ir::{BlockDim, Coord};
pub use block::BlockOutput;
pub use indexed::{IndexedInput, IndexedOutput};

impl<'r> KernelBuilder<'r> {
    /// Declare that the kernel computes each element of a grid independently.
    ///
    /// `shape` contains the size of each dimension, innermost first.
    pub fn grid<const N: usize>(self, shape: [impl Into<Size>; N]) -> Grid<'r, N> {
        let recorder = self.recorder();
        assert!(N >= 3, "grids must have at least 3 dimensions");
        let shape = shape.map(|size| size.into());
        let shape = Vec::from_iter((0..N).map(|dim| shape[dim].for_dim(dim)));
        let is_valid = |dim: usize| dim < 2 || dim == N - 1 || !shape[dim].is_launch();
        assert!(
            (0..N).all(is_valid),
            "the size of the launch can only be used for the first two dimensions and the last one"
        );
        self.set_kind(Kind::Grid {
            shape,
            splits: Vec::new(),
        });
        Grid { recorder }
    }
}

/// A grid of elements that are computed independently, by any number of workgroups.
#[derive(Copy, Clone)]
pub struct Grid<'r, const N: usize> {
    recorder: &'r Recorder,
}

impl<'r, const N: usize> Grid<'r, N> {
    /// Declare an input, given the stride of each dimension. Strides can be zero.
    pub fn input<T: Element>(self, slot: InputSlot, strides: [impl Into<Size>; N]) -> Input<'r, T> {
        let strides = strides.map(|stride| stride.into().known()).to_vec();
        self.recorder.add_input(slot, Access::Grid { strides })
    }

    /// Declare the output, given the stride of each dimension.
    pub fn output<T: Element>(self, strides: [impl Into<Size>; N]) -> Output<'r, T> {
        let strides = strides.map(|stride| stride.into().known()).to_vec();
        self.recorder.add_output(Access::Grid { strides })
    }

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

impl Coord {
    /// Return the position of the current element.
    pub fn position(self, r: &Recorder) -> Varying<'_, u32> {
        match self {
            Coord::Grid(dim) => {
                assert_eq!(
                    r.current_extent(),
                    Some(Extent::Grid),
                    "coordinates can only be used inside loops over a grid"
                );
                r.varying(Op::GridPosition(dim))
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
