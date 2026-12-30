//! Sorting.

use rten_gpu::KernelTemplate;
use rten_gpu_kernel::grid::IndexedInput;
use rten_gpu_kernel::{Fields, KernelBuilder, Size, Slots, Stored, inputs, params};

inputs! {
    /// Inputs of [`Sort`].
    pub(crate) struct SortInputs<T> {
        pub a: T,

        /// The result of the previous step. This is not used by the first one.
        pub indices: Option<T>,
    }
}

params! {
    pub(crate) struct SortParams {
        pub row_len: u32,

        /// Distance between elements to compare, or the size of the blocks to merge for
        /// [`SortStep::Merge`].
        pub size: u32,
    }
}

/// Which pairs of elements to compare in one step of a sort.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SortStep {
    /// Sort pairs of adjacent elements. The input is not sorted, so there are no indices yet.
    First,

    /// Compare each element of a block with the one at the same distance from the block's other
    /// end. This is the first step for merging the sorted halves of the block.
    Merge,

    /// Compare elements of each block with those at the same position in the block after it.
    Compare,
}

/// Compute one step of sorting the indices of elements in each row.
///
/// This is part of a bitonic sort where each comparison moves the element that should be first to
/// the lower position. Rows whose length is not a power of two are sorted as if they were followed
/// by elements that are last in the sorted order. These would never move, so they don't need to be
/// stored.
///
/// Elements which are equal are sorted by their index.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Sort {
    /// Sort from the largest value to the smallest.
    pub descending: bool,
    pub step: SortStep,
}

impl KernelTemplate for Sort {
    const NAME: &'static str = "sort";
    type Inputs = SortInputs;
    type Params = SortParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let row_len = p.row_len;
        let grid = k.grid([row_len.into(), Size::LAUNCH, 1.into()]);
        let [col, row, _] = grid.coords();
        let outer = [(row, row_len.into())];
        let dims = [[row_len.into(), 1.into()]];
        let a: IndexedInput<f32, 1> = grid.indexed_input(inputs.a, &outer, dims);
        let indices: Option<IndexedInput<i32, 1>> = (self.step != SortStep::First)
            .then(|| grid.indexed_input(inputs.indices, &outer, dims));
        let out = grid.output([Size::from(1), row_len.into(), 0.into()]);

        out.store(|_| {
            let position = col.position(r);
            let size = r.param(p.size).to_varying();
            let (is_lower, other) = match self.step {
                SortStep::First | SortStep::Compare => {
                    let is_lower = (position / size % 2).eq(0);
                    let other = is_lower.select::<u32>(position + size, position - size);
                    (is_lower, other)
                }
                SortStep::Merge => {
                    let offset = position % size;
                    let other = position - offset + (size - 1 - offset);
                    (offset.lt(size / 2), other)
                }
            };

            // Return the index of an element and the value to sort it by.
            let load = |position| {
                let index = match &indices {
                    Some(indices) => indices.load_clamped([position]).to_u32(),
                    None => position,
                };
                let value = a.load_clamped([index]);
                (index, if self.descending { -value } else { value })
            };
            let (index, value) = load(position);
            let (other_index, other_value) = load(other);

            // The threads for both elements must agree about whether to swap them, even if there are
            // NaNs, so compare the elements in the same order.
            let lower_index = is_lower.select::<u32>(index, other_index);
            let lower_value = is_lower.select::<f32>(value, other_value);
            let upper_index = is_lower.select::<u32>(other_index, index);
            let upper_value = is_lower.select::<f32>(other_value, value);
            let swap_equal = upper_value.eq(lower_value) & upper_index.lt(lower_index);
            let result = upper_value
                .lt(lower_value)
                .select::<u32>(other_index, swap_equal.select::<u32>(other_index, index));

            // Elements after the end of the row are last.
            let has_other = other.lt(r.param(row_len));
            has_other.select::<u32>(result, index).to_i32()
        })
    }
}

#[cfg(test)]
impl Sort {
    pub fn all() -> impl Iterator<Item = Sort> {
        [SortStep::First, SortStep::Merge, SortStep::Compare]
            .into_iter()
            .flat_map(|step| [false, true].map(|descending| Sort { descending, step }))
    }
}
