//! Operations which store elements at positions that are given by a tensor, using kernels which are
//! written using [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Expr, Fields, KernelTemplate, Slots, inputs, params};

use super::dims::{element_index, resolve_index, tensor_position};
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

/// Convert an index which was loaded from a tensor to a position in a dimension.
///
/// Returns the position, and a condition which is true if the index is valid. The position is always
/// inside the dimension. Negative indices are relative to the end.
fn checked_position<'k>(
    k: Builder<'k>,
    index: Expr<'k, i32>,
    size: Expr<'k, u32>,
) -> (Expr<'k, u32>, Expr<'k, bool>) {
    let resolved = k.let_unique("resolved", resolve_index(index, size));
    let position = k.let_unique("position", resolved.clamp_index(size));
    // Clamping changes positions which are outside of the dimension.
    (position, position.to_i32().equals(resolved))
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

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<ScatterInputs>,
        p: Fields<'k, ScatterElementsParams>,
    ) {
        let indices = k.typed_input::<i32>(inputs.indices);
        let updates = k.input(inputs.updates);
        let output = k.atomic_output();
        let thread = tensor_position(k, p.shape);

        let index = k.let_(
            "index",
            indices.load(element_index(thread, p.indices_strides)),
        );
        let (position, is_valid) = checked_position(k, index, p.axis_size);
        k.if_(is_valid, || {
            let update = k.let_(
                "update",
                updates.load(element_index(thread, p.updates_strides)),
            );
            let outer = element_index(thread, p.out_strides);
            output.store(outer + position * p.axis_stride, update);
        });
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

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<ScatterInputs>,
        p: Fields<'k, ScatterNdParams>,
    ) {
        let indices = k.typed_input::<i32>(inputs.indices);
        let updates = k.input(inputs.updates);
        let output = k.atomic_output();
        let [element, slice] = k.thread_position(["element", "slice"]);

        let dims: Vec<_> = (0..self.index_len)
            .map(|dim| {
                let index = indices.load(slice * self.index_len as u32 + dim as u32);
                let index = k.let_unique("index", index);
                let (position, is_valid) = checked_position(k, index, p.sizes[dim]);
                (position * p.strides[dim], is_valid)
            })
            .collect();
        let (start, is_valid) = (dims.into_iter())
            .reduce(|(start, is_valid), (offset, is_dim_valid)| {
                (start + offset, is_valid.and(is_dim_valid))
            })
            .expect("should index at least one dimension");
        k.if_(is_valid, || {
            let update = k.let_("update", updates.load(slice * p.slice_len + element));
            output.store(start + element, update);
        });
    }
}
