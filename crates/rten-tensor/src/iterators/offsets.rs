//! Iteration over the storage offsets of a tensor's elements.
//!
//! [`Offsets`] provides a common base iterator upon which other tensor
//! iterators are built.

use std::iter::FusedIterator;
use std::ops::Range;

use rten_base::iter::SplitIterator;

use crate::layout::{Layout, merge_axes};

/// Iterator over element offsets of a tensor.
///
/// `Offsets` does not hold a reference to the tensor, allowing the tensor to
/// be modified during iteration. It is the caller's responsibilty not to modify
/// the tensor in ways that invalidate the offset sequence returned by this
/// iterator.
#[derive(Clone)]
pub(super) struct Offsets {
    kind: OffsetsKind,
}

#[derive(Clone)]
enum OffsetsKind {
    /// Offsets of a contiguous tensor.
    Range(Range<usize>),

    /// Offsets of a non-contiguous tensor.
    Indexing(OffsetsBase),
}

impl Offsets {
    pub(super) fn new<L: Layout>(layout: &L) -> Offsets {
        let kind = if layout.is_contiguous() {
            OffsetsKind::Range(0..layout.min_data_len())
        } else {
            OffsetsKind::Indexing(OffsetsBase::new(layout))
        };
        Offsets { kind }
    }
}

impl Iterator for Offsets {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.kind {
            OffsetsKind::Range(r) => r.next(),
            OffsetsKind::Indexing(base) => base.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.kind {
            OffsetsKind::Range(r) => r.size_hint(),
            OffsetsKind::Indexing(base) => (base.len, Some(base.len)),
        }
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        match &mut self.kind {
            OffsetsKind::Range(r) => r.nth(n),
            OffsetsKind::Indexing(base) => {
                base.step_by(n);
                self.next()
            }
        }
    }

    fn fold<B, F>(self, init: B, f: F) -> B
    where
        Self: Sized,
        F: FnMut(B, Self::Item) -> B,
    {
        match self.kind {
            OffsetsKind::Range(r) => r.fold(init, f),
            OffsetsKind::Indexing(base) => base.fold(init, f),
        }
    }
}

impl DoubleEndedIterator for Offsets {
    fn next_back(&mut self) -> Option<Self::Item> {
        match &mut self.kind {
            OffsetsKind::Range(r) => r.next_back(),
            OffsetsKind::Indexing(base) => base.next_back(),
        }
    }
}

impl ExactSizeIterator for Offsets {}

impl FusedIterator for Offsets {}

impl SplitIterator for Offsets {
    fn split_at(self, index: usize) -> (Self, Self) {
        assert!(index <= self.len());
        let (left, right) = match self.kind {
            OffsetsKind::Range(r) => {
                let left = r.start..r.start + index;
                let right = r.start + index..r.end;
                (OffsetsKind::Range(left), OffsetsKind::Range(right))
            }
            OffsetsKind::Indexing(base) => {
                let (left, right) = base.split_at(index);
                (OffsetsKind::Indexing(left), OffsetsKind::Indexing(right))
            }
        };
        (Offsets { kind: left }, Offsets { kind: right })
    }
}

/// Tracks the iteration position within a single dimension.
#[derive(Copy, Clone, Debug, Default)]
struct IterPos {
    /// Remaining steps along this dimension before it needs to be reset.
    remaining: usize,

    /// Current index in this dimension pre-multiplied by stride.
    offset: usize,

    /// Update to `offset` for each step.
    stride: usize,

    /// Maximum value of `self.remaining`. Used when resetting position.
    max_remaining: usize,
}

impl IterPos {
    fn from_size_stride(size: usize, stride: usize) -> Self {
        let remaining = size.saturating_sub(1);
        IterPos {
            remaining,
            offset: 0,
            stride,
            max_remaining: remaining,
        }
    }

    #[inline(always)]
    fn step(&mut self) -> bool {
        if self.remaining != 0 {
            self.remaining -= 1;
            self.offset += self.stride;
            true
        } else {
            self.remaining = self.max_remaining;
            self.offset = 0;
            false
        }
    }

    /// Return the size of this dimension.
    fn size(&self) -> usize {
        // nb. The size is always > 0 since if any dim has zero size, the
        // iterator will have a length of zero.
        self.max_remaining + 1
    }

    /// Return the current index along this dimension.
    fn index(&self) -> usize {
        self.max_remaining - self.remaining
    }

    /// Set the current index along this dimension.
    fn set_index(&mut self, index: usize) {
        self.remaining = self.max_remaining - index;
        self.offset = index * self.stride;
    }
}

const INNER_NDIM: usize = 2;

/// Iterator over offsets of a non-contiguous tensor.
#[derive(Clone, Debug)]
struct OffsetsBase {
    /// Remaining number of elements this iterator will yield.
    ///
    /// The offsets and positions in other fields are only valid if this is
    /// non-zero.
    len: usize,

    /// Component of next element offset from innermost (fastest-changing) dims.
    inner_offset: usize,

    /// Current position in innermost dims.
    inner_pos: [IterPos; INNER_NDIM],

    /// Component of next element offset from outermost (slowest-changing) dims.
    outer_offset: usize,

    /// Current position in outermost dims.
    ///
    /// Optimization note: The number of outermost dims will usually be small,
    /// so you might be tempted to use `SmallVec`. However this resulted in
    /// worse performance for `IndexingIterBase::step`, as the compiler was
    /// less likely/able to unroll iteration loops.
    outer_pos: Vec<IterPos>,
}

impl OffsetsBase {
    /// Create an iterator over element offsets in `tensor`.
    fn new<L: Layout>(layout: &L) -> OffsetsBase {
        // Merge axes to maximize the number of iterations that use the fast
        // path for stepping over the inner dimensions.
        let merged = merge_axes(&layout.shape(), &layout.strides());

        let inner_pos_pad = INNER_NDIM.saturating_sub(merged.len());
        let n_outer = merged.len().saturating_sub(INNER_NDIM);

        let inner_pos = std::array::from_fn(|dim| {
            let (size, stride) = if dim < inner_pos_pad {
                (1, 0)
            } else {
                merged[n_outer + dim - inner_pos_pad]
            };
            IterPos::from_size_stride(size, stride)
        });

        let outer_pos = (0..n_outer)
            .map(|i| {
                let (size, stride) = merged[i];
                IterPos::from_size_stride(size, stride)
            })
            .collect();

        OffsetsBase {
            len: merged.iter().map(|dim| dim.0).product(),
            inner_pos,
            inner_offset: 0,
            outer_pos,
            outer_offset: 0,
        }
    }

    /// Step in the outer dimensions.
    ///
    /// Returns `true` if the position was advanced or `false` if the end was
    /// reached.
    fn step_outer_pos(&mut self) -> bool {
        let mut done = self.outer_pos.is_empty();
        for (i, dim) in self.outer_pos.iter_mut().enumerate().rev() {
            if dim.step() {
                break;
            } else if i == 0 {
                done = true;
            }
        }
        self.outer_offset = self.outer_pos.iter().map(|p| p.offset).sum();
        !done
    }

    fn pos(&self, dim: usize) -> IterPos {
        let outer_ndim = self.outer_pos.len();
        if dim >= outer_ndim {
            self.inner_pos[dim - outer_ndim]
        } else {
            self.outer_pos[dim]
        }
    }

    fn pos_mut(&mut self, dim: usize) -> &mut IterPos {
        let outer_ndim = self.outer_pos.len();
        if dim >= outer_ndim {
            &mut self.inner_pos[dim - outer_ndim]
        } else {
            &mut self.outer_pos[dim]
        }
    }

    /// Advance iterator by up to `n` indices.
    fn step_by(&mut self, n: usize) {
        let mut remaining = n.min(self.len);
        self.len -= remaining;

        for dim in (0..self.ndim()).rev() {
            if remaining == 0 {
                break;
            }

            let pos = self.pos_mut(dim);
            let size = pos.size();
            let new_index = pos.index() + remaining;
            pos.set_index(new_index % size);
            remaining = new_index / size;
        }

        // Update offset of next element.
        self.inner_offset = self.inner_pos.iter().map(|p| p.offset).sum();
        self.outer_offset = self.outer_pos.iter().map(|p| p.offset).sum();
    }

    fn ndim(&self) -> usize {
        self.outer_pos.len() + self.inner_pos.len()
    }

    /// Truncate this iterator so that it yields at most `len` elements.
    fn truncate(&mut self, len: usize) {
        // We adjust `self.len` here but not any of the iteration positions.
        // This means that methods like `next` and `fold` must always check
        // `self.len` before each step.
        self.len = self.len.min(len);
    }
}

impl Iterator for OffsetsBase {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.len == 0 {
            return None;
        }
        let offset = self.outer_offset + self.inner_offset;

        self.len -= 1;

        // Optimistically update offset, assuming we haven't reached the
        // end of the last dimension.
        self.inner_offset += self.inner_pos[1].stride;

        // Use a fast path to step inner dimensions and fall back to the slower
        // path to step the outer dimensions only when we reach the end.
        if !self.inner_pos[1].step() {
            if !self.inner_pos[0].step() {
                self.step_outer_pos();
            }

            // `inner_offset` is the sum of `inner_pos[i].offset`. It only
            // contains two entries, and we know `inner_pos[1].offset` is zero
            // since `inner_pos[1].step()` returned false. Hence we can use
            // an assignment.
            self.inner_offset = self.inner_pos[0].offset;
        }

        Some(offset)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len, Some(self.len))
    }

    fn fold<B, F>(mut self, init: B, mut f: F) -> B
    where
        Self: Sized,
        F: FnMut(B, usize) -> B,
    {
        // Iter positions are only valid if `self.len > 0`.
        if self.len == 0 {
            return init;
        }

        let mut accum = init;
        'outer: loop {
            for i0 in self.inner_pos[0].index()..self.inner_pos[0].size() {
                for i1 in self.inner_pos[1].index()..self.inner_pos[1].size() {
                    let inner_offset =
                        i0 * self.inner_pos[0].stride + i1 * self.inner_pos[1].stride;
                    accum = f(accum, self.outer_offset + inner_offset);

                    self.len -= 1;
                    if self.len == 0 {
                        break 'outer;
                    }
                }
                self.inner_pos[1].set_index(0);
            }
            self.inner_pos[0].set_index(0);

            if !self.step_outer_pos() {
                break;
            }
        }

        accum
    }
}

impl ExactSizeIterator for OffsetsBase {}

impl DoubleEndedIterator for OffsetsBase {
    fn next_back(&mut self) -> Option<usize> {
        if self.len == 0 {
            return None;
        }

        // Find the position of the last remaining element by adding
        // `len - 1` to the front position, carrying between dimensions.
        //
        // This is inefficient compared to forward iteration, but that's OK
        // because reverse iteration is not performance critical.
        let mut carry = self.len - 1;
        let mut offset = 0;
        for dim in (0..self.ndim()).rev() {
            let pos = self.pos(dim);
            let index = pos.index() + carry;
            offset += (index % pos.size()) * pos.stride;
            carry = index / pos.size();
        }
        self.len -= 1;

        Some(offset)
    }
}

impl SplitIterator for OffsetsBase {
    /// Split this iterator into two. The left result visits indices before
    /// `index`, the right result visits indices from `index` onwards.
    fn split_at(mut self, index: usize) -> (Self, Self) {
        assert!(self.len >= index);

        let mut right = self.clone();
        OffsetsBase::step_by(&mut right, index);

        self.truncate(index);

        (self, right)
    }
}

#[cfg(test)]
mod tests {
    use rten_base::iter::SplitIterator;

    use super::Offsets;
    use crate::layout::{DynLayout, Layout, MutLayout, OverlapPolicy};
    use crate::rng::XorShiftRng;

    /// Generates random layouts and partially consumed iterators for
    /// [`Offsets`] property tests.
    struct CaseGenerator {
        rng: XorShiftRng,
    }

    impl CaseGenerator {
        fn new() -> Self {
            CaseGenerator {
                rng: XorShiftRng::new(1234),
            }
        }

        /// Return a random value in `0..n`.
        fn below(&mut self, n: usize) -> usize {
            (self.rng.next_u64() % n as u64) as usize
        }

        /// Return a random value in `0..=n`.
        fn up_to(&mut self, n: usize) -> usize {
            self.below(n + 1)
        }

        /// Create a random strided layout.
        ///
        /// Layouts are slices of a contiguous parent layout, with permuted
        /// dims. Some are contiguous, some have zero-sized dims and some have
        /// broadcast (zero-stride) dims.
        fn layout(&mut self) -> DynLayout {
            let ndim = self.up_to(5);
            let min_size = if self.below(10) == 0 { 0 } else { 1 };
            let shape: Vec<usize> = (0..ndim).map(|_| min_size + self.up_to(4)).collect();

            // Pad each dim of the parent by 0 or 1 elements, so slicing
            // leaves gaps between rows in some dims.
            let parent_shape: Vec<usize> = shape
                .iter()
                .map(|&size| size + if self.below(3) == 0 { 1 } else { 0 })
                .collect();
            let mut strides = vec![0; ndim];
            let mut stride = 1;
            for i in (0..ndim).rev() {
                strides[i] = stride;
                stride *= parent_shape[i];
            }

            // Randomly permute dims
            let mut dims: Vec<(usize, usize)> = shape.into_iter().zip(strides).collect();
            if self.below(2) == 0 {
                for i in (1..dims.len()).rev() {
                    let j = self.up_to(i);
                    dims.swap(i, j);
                }
            }

            // Randomly turn certain dimensions into broadcast dims (stride 0)
            for dim in &mut dims {
                if self.below(8) == 0 {
                    dim.1 = 0;
                }
            }

            let (shape, strides): (Vec<_>, Vec<_>) = dims.into_iter().unzip();
            DynLayout::from_shape_and_strides(&shape, &strides, OverlapPolicy::AllowOverlap)
                .unwrap()
        }

        /// Create a test case consisting of a random strided layout and an
        /// iterator over its offsets, which has been partially consumed by a
        /// random sequence of operations.
        ///
        /// Returns the layout, the offset iterator and the expected remaining
        /// offsets that the iterator should yield.
        fn test_case(&mut self) -> (DynLayout, Offsets, Vec<usize>) {
            let layout = self.layout();
            let mut offsets = Offsets::new(&layout);
            let all = reference_offsets(&layout);
            let (mut front, mut back) = (0, all.len());

            // Partially consume the iterator with random operations
            for _ in 0..self.up_to(3) {
                let len = back - front;
                match self.below(4) {
                    // Consume from front
                    0 => {
                        offsets.next();
                        front = (front + 1).min(back);
                    }
                    // Consume from back
                    1 => {
                        offsets.next_back();
                        back = back.saturating_sub(1).max(front);
                    }
                    // Skip over elements
                    2 => {
                        let n = self.below(len.max(1));
                        offsets.nth(n);
                        front = (front + n + 1).min(back);
                    }
                    // Split iterator and randomly choose the left or right
                    // split
                    _ => {
                        let index = self.up_to(len);
                        let (left, right) = offsets.split_at(index);
                        if self.below(2) == 0 {
                            offsets = left;
                            back = front + index;
                        } else {
                            offsets = right;
                            front += index;
                        }
                    }
                }
            }

            (layout, offsets, all[front..back].to_vec())
        }
    }

    /// Return the offsets of elements in `layout` in logical order, computed
    /// independently of [`Offsets`].
    fn reference_offsets(layout: &DynLayout) -> Vec<usize> {
        layout
            .indices()
            .map(|index| layout.offset(&index).unwrap())
            .collect()
    }

    /// Number of random cases to check for each property.
    const N_CASES: usize = 1000;

    #[test]
    fn test_offsets_yields_elements_in_logical_order() {
        let mut g = CaseGenerator::new();
        for _ in 0..N_CASES {
            let layout = g.layout();
            let expected = reference_offsets(&layout);

            let forward: Vec<_> = Offsets::new(&layout).collect();
            assert_eq!(forward, expected, "layout {:?}", layout);

            let reverse: Vec<_> = Offsets::new(&layout).rev().collect();
            let expected_reverse: Vec<_> = expected.iter().copied().rev().collect();
            assert_eq!(reverse, expected_reverse, "layout {:?}", layout);
        }
    }

    #[test]
    fn test_offsets_len_is_exact() {
        let mut g = CaseGenerator::new();
        for _ in 0..N_CASES {
            let (layout, offsets, expected) = g.test_case();
            assert_eq!(offsets.len(), expected.len(), "layout {:?}", layout);
            assert_eq!(
                offsets.size_hint(),
                (expected.len(), Some(expected.len())),
                "layout {:?}",
                layout
            );
        }
    }

    // Taking elements from both ends must yield each remaining element exactly
    // once, with the front and back meeting in the middle.
    #[test]
    fn test_offsets_next_and_next_back_meet() {
        let mut g = CaseGenerator::new();
        for _ in 0..N_CASES {
            let (layout, mut offsets, expected) = g.test_case();
            let mut from_front = Vec::new();
            let mut from_back = Vec::new();
            loop {
                let item = if g.below(2) == 0 {
                    offsets.next().inspect(|&x| from_front.push(x))
                } else {
                    offsets.next_back().inspect(|&x| from_back.push(x))
                };
                if item.is_none() {
                    break;
                }
            }
            from_front.extend(from_back.iter().rev());
            assert_eq!(from_front, expected, "layout {:?}", layout);
        }
    }

    // `nth(n)` must return the same element as calling `next` `n + 1` times,
    // and leave the same elements remaining.
    #[test]
    fn test_offsets_nth_skips_elements() {
        let mut g = CaseGenerator::new();
        for _ in 0..N_CASES {
            let (layout, mut offsets, expected) = g.test_case();
            let n = g.up_to(expected.len() + 1);
            assert_eq!(
                offsets.nth(n),
                expected.get(n).copied(),
                "layout {:?} n {}",
                layout,
                n
            );
            let rest: Vec<_> = offsets.collect();
            let expected_rest = expected.get(n + 1..).unwrap_or_default();
            assert_eq!(rest, expected_rest, "layout {:?} n {}", layout, n);
        }
    }

    // `split_at(index)` must partition the remaining elements at `index`.
    #[test]
    fn test_offsets_split_at_partitions_elements() {
        let mut g = CaseGenerator::new();
        for _ in 0..N_CASES {
            let (layout, offsets, expected) = g.test_case();
            let index = g.up_to(expected.len());
            let (left, right) = offsets.split_at(index);
            assert_eq!(left.len(), index);
            let left: Vec<_> = left.collect();
            let right: Vec<_> = right.collect();
            assert_eq!(
                left,
                expected[..index],
                "layout {:?} index {}",
                layout,
                index
            );
            assert_eq!(
                right,
                expected[index..],
                "layout {:?} index {}",
                layout,
                index
            );
        }
    }

    // `fold` and `rfold` have their own implementations, which must visit the
    // same elements as `next` and `next_back`.
    #[test]
    fn test_offsets_fold_matches_next() {
        let mut g = CaseGenerator::new();
        for _ in 0..N_CASES {
            let (layout, offsets, expected) = g.test_case();

            let folded = offsets.clone().fold(Vec::new(), |mut acc, x| {
                acc.push(x);
                acc
            });
            assert_eq!(folded, expected, "layout {:?}", layout);

            let rfolded = offsets.rfold(Vec::new(), |mut acc, x| {
                acc.push(x);
                acc
            });
            let expected_reverse: Vec<_> = expected.iter().copied().rev().collect();
            assert_eq!(rfolded, expected_reverse, "layout {:?}", layout);
        }
    }

    // Once exhausted from either end, the iterator must stay exhausted.
    #[test]
    fn test_offsets_stays_exhausted() {
        let mut g = CaseGenerator::new();
        for _ in 0..N_CASES {
            let (layout, mut offsets, _) = g.test_case();
            if g.below(2) == 0 {
                while offsets.next().is_some() {}
            } else {
                while offsets.next_back().is_some() {}
            }
            assert_eq!(offsets.next(), None, "layout {:?}", layout);
            assert_eq!(offsets.next_back(), None, "layout {:?}", layout);
            assert_eq!(offsets.len(), 0, "layout {:?}", layout);
        }
    }
}
