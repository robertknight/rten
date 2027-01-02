//! Sorting, using a kernel which is written using [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Expr, Fields, KernelTemplate, Slots, inputs, params};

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

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<SortInputs>, p: Fields<'k, SortParams>) {
        let a = k.input(inputs.a);
        let indices = (self.step != SortStep::First).then(|| k.typed_input::<i32>(inputs.indices));
        let output = k.output::<i32>();
        let [col, row] = k.thread_position(["col", "row"]);

        // Find the element to compare with. This can be after the end of the row. Its position
        // always fits in an `i32`, as the last position in each block does.
        let (is_lower, other) = match self.step {
            SortStep::First | SortStep::Compare => {
                let side = k.let_("side", col / p.size % 2);
                let is_lower = side.equals(0);
                let after = (col + p.size).to_i32();
                let before = col.to_i32() - p.size.to_i32();
                (is_lower, is_lower.select::<i32>(after, before))
            }
            SortStep::Merge => {
                let offset = k.let_("offset", col % p.size);
                let is_lower = offset.less_than(p.size / 2);
                let block_end = (col / p.size * p.size + p.size).to_i32();
                (is_lower, block_end - 1 - offset.to_i32())
            }
        };
        let other = k.let_("other", other);

        // Return the index of an element and the value to sort it by.
        let row_start = k.let_("row_start", row * p.row_len);
        let load = |name: &str, col: Expr<'k, u32>| {
            let (index, element) = match indices {
                Some(indices) => {
                    let index = indices.load(row_start + col);
                    let index = k.let_(&format!("{name}_index"), index);
                    (index, index.clamp_index(p.row_len))
                }
                None => (col.to_i32(), col),
            };
            let value = k.let_(&format!("{name}_value"), a.load(row_start + element));
            (index, if self.descending { -value } else { value })
        };
        let (index, value) = load("this", col);
        let other_col = k.let_("other_col", other.clamp_index(p.row_len));
        let (other_index, other_value) = load("other", other_col);

        // The threads for both elements must agree about whether to swap them, even if there are
        // NaNs, so compare the elements in the same order.
        let lower_index = is_lower.select::<i32>(index, other_index);
        let upper_index = is_lower.select::<i32>(other_index, index);
        let lower_value = k.let_("lower_value", is_lower.select::<f32>(value, other_value));
        let upper_value = k.let_("upper_value", is_lower.select::<f32>(other_value, value));
        let is_equal_swap =
            (upper_value.equals(lower_value)).and(upper_index.less_than(lower_index));
        let is_swap = upper_value.less_than(lower_value).or(is_equal_swap);

        // Elements after the end of the row are last.
        let has_other = other.less_than(p.row_len.to_i32());
        output.store(
            row_start + col,
            has_other.and(is_swap).select::<i32>(other_index, index),
        );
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
