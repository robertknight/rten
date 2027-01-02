//! Operations which store elements at positions that are given by a tensor.

use rten_gpu_kernel::grid::IndexedInput;
use rten_gpu_kernel::{
    Fields, Input, KernelBuilder, KernelTemplate, Param, Recorder, Size, Slots, Stored, Varying,
    inputs, params,
};

use crate::shape::MAX_DIMS;

inputs! {
    /// Inputs of [`ScatterElements`] and [`ScatterNd`].
    pub(crate) struct ScatterInputs<T> {
        pub indices: T,
        pub updates: T,
    }
}

params! {
    /// Shapes and strides are innermost first. Shapes are padded at the end with ones.
    pub(crate) struct ScatterElementsParams {
        /// Shape of the indices and updates.
        pub shape: [u32; MAX_DIMS],
        pub indices_strides: [u32; MAX_DIMS],
        pub updates_strides: [u32; MAX_DIMS],

        /// Strides of the output, which are zero for the indexed dimension.
        pub out_strides: [u32; MAX_DIMS],

        /// Size and stride of the output's indexed dimension.
        pub axis_size: u32,
        pub axis_stride: u32,
    }

    pub(crate) struct ScatterNdParams {
        /// Number of elements to replace for each index.
        pub slice_len: u32,

        /// Sizes and strides of the output's indexed dimensions, outermost first. Only the first
        /// [`ScatterNd::index_len`] entries are used.
        pub sizes: [u32; MAX_DIMS],
        pub strides: [u32; MAX_DIMS],
    }
}

/// Convert an index to a position in a dimension. Negative indices are relative to the end.
fn resolve_index<'r>(
    r: &'r Recorder,
    index: Varying<'r, i32>,
    size: Param<u32>,
) -> Varying<'r, u32> {
    let position = index.to_u32();
    // Adding the size to a negative value which was converted wraps to the position.
    let from_end = position + r.param(size);
    index.lt(0).select::<u32>(from_end, position)
}

/// Replace elements of the output, whose positions in one dimension are given by a tensor. Other
/// elements are not changed.
///
/// Negative positions are relative to the end of the dimension. Updates whose position is out of
/// range are ignored.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ScatterElements;

impl KernelTemplate for ScatterElements {
    const NAME: &'static str = "scatter_elements";
    type Inputs = ScatterInputs;
    type Params = ScatterElementsParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let grid = k.grid(p.shape);
        let indices: Input<i32> = grid.input(inputs.indices, p.indices_strides);
        let updates: Input = grid.input(inputs.updates, p.updates_strides);
        let strides = p.out_strides.map(Size::from);
        let outer: Vec<_> = std::iter::zip(grid.coords(), strides).collect();
        let size = p.axis_size;
        let out = grid.indexed_output(&outer, &[[size.into(), p.axis_stride.into()]]);
        out.store(|c| {
            let position = resolve_index(r, indices.load(c), size);
            (vec![position], updates.load(c))
        })
    }
}

/// Replace slices of the output, whose positions in the first dimensions are given by a tensor.
/// Other elements are not changed.
///
/// Negative positions are relative to the end of the dimension. Slices whose position is out of
/// range are ignored.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ScatterNd {
    /// Number of dimensions which are indexed. This is at most [`MAX_DIMS`].
    pub index_len: usize,
}

impl KernelTemplate for ScatterNd {
    const NAME: &'static str = "scatter_nd";
    type Inputs = ScatterInputs;
    type Params = ScatterNdParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let slice_len = p.slice_len;
        let grid = k.grid([slice_len.into(), Size::LAUNCH, 1.into()]);
        let [element, update, _] = grid.coords();
        let index_len = Size::from(self.index_len as u32);
        let indices: IndexedInput<i32, 1> = grid.indexed_input(
            inputs.indices,
            &[(update, index_len)],
            [[index_len, 1.into()]],
        );
        let updates: Input =
            grid.input(inputs.updates, [Size::from(1), slice_len.into(), 0.into()]);
        let sizes = &p.sizes[..self.index_len];
        let dims: Vec<_> = std::iter::zip(sizes, p.strides)
            .map(|(size, stride)| [(*size).into(), stride.into()])
            .collect();
        let out = grid.indexed_output(&[(element, 1.into())], &dims);
        out.store(|c| {
            let positions = sizes.iter().enumerate().map(|(i, size)| {
                let index = indices.load_clamped([r.constant(i as u32).to_varying()]);
                resolve_index(r, index, *size)
            });
            (positions.collect(), updates.load(c))
        })
    }
}
