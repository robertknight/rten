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
            OffsetsKind::Indexing(base) => base.size_hint(),
        }
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        match &mut self.kind {
            OffsetsKind::Range(r) => r.nth(n),
            OffsetsKind::Indexing(base) => base.nth(n),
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
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        match &mut self.kind {
            OffsetsKind::Range(r) => r.next_back(),
            OffsetsKind::Indexing(base) => base.next_back(),
        }
    }

    fn rfold<B, F>(self, init: B, f: F) -> B
    where
        Self: Sized,
        F: FnMut(B, Self::Item) -> B,
    {
        match self.kind {
            OffsetsKind::Range(r) => r.rfold(init, f),
            OffsetsKind::Indexing(base) => base.rfold(init, f),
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
#[derive(Copy, Clone, Debug)]
struct IterPos {
    /// Current index in this dimension.
    index: usize,

    /// Size of this dimension.
    size: usize,

    /// Stride of this dimension.
    stride: usize,
}

impl IterPos {
    fn from_size_stride(size: usize, stride: usize) -> Self {
        IterPos {
            index: 0,
            size,
            stride,
        }
    }

    /// Return the offset of the current index.
    fn offset(&self) -> usize {
        self.index * self.stride
    }

    /// Add `n` to the index, wrapping around, and return the number of times
    /// it wrapped.
    fn add(&mut self, n: usize) -> usize {
        let index = self.index + n;
        self.index = index % self.size;
        index / self.size
    }

    /// Advance to the next index, or wrap around to the start.
    ///
    /// Returns `false` if the position wrapped around.
    #[inline(always)]
    fn step(&mut self) -> bool {
        self.index += 1;
        if self.index < self.size {
            true
        } else {
            self.index = 0;
            false
        }
    }
}

/// Iterator over offsets of a non-contiguous tensor.
///
/// The iterator yields elements in runs. A run is a sequence of elements along
/// the innermost dimension, which ends at the end of the dimension or the end
/// of the iterator, whichever comes first.
#[derive(Clone, Debug)]
struct OffsetsBase {
    /// Number of elements remaining in the current run.
    ///
    /// This is the only counter that `next` updates for each element.
    run_len: usize,

    /// Number of elements remaining after the current run.
    ///
    /// If this is non-zero, the current run extends to the end of the
    /// innermost dimension, so the index of the next element in that dimension
    /// is `row_size - run_len`.
    len_after_run: usize,

    /// Offset of the next element.
    offset: usize,

    /// Size of the innermost dimension.
    row_size: usize,

    /// Stride of the innermost dimension.
    col_stride: usize,

    /// Current position in the second-innermost dimension.
    row_pos: IterPos,

    /// Component of the offset of the current row from the outer dims.
    outer_offset: usize,

    /// Current position in dims outside the two innermost ones.
    ///
    /// Optimization note: The number of outer dims will usually be small, so
    /// you might be tempted to use `SmallVec`. However this resulted in worse
    /// performance when stepping through dims, as the compiler was less
    /// likely/able to unroll iteration loops.
    outer_pos: Box<[IterPos]>,
}

impl OffsetsBase {
    /// Create an iterator over element offsets in `tensor`.
    fn new<L: Layout>(layout: &L) -> OffsetsBase {
        // Merge axes to maximize the number of iterations that use the fast
        // path for stepping over the inner dimensions.
        let mut merged = merge_axes(&layout.shape(), &layout.strides());
        let len = merged.iter().map(|dim| dim.0).product();
        while merged.len() < 2 {
            merged.insert(0, (1, 0));
        }

        let (row_size, col_stride) = merged.pop().unwrap();
        let (size, stride) = merged.pop().unwrap();
        let row_pos = IterPos::from_size_stride(size, stride);
        let outer_pos = merged
            .iter()
            .map(|&(size, stride)| IterPos::from_size_stride(size, stride))
            .collect();

        let mut iter = OffsetsBase {
            run_len: 0,
            len_after_run: 0,
            offset: 0,
            row_size,
            col_stride,
            row_pos,
            outer_offset: 0,
            outer_pos,
        };
        iter.start_run(0, len);
        iter
    }

    /// Return the number of elements remaining.
    fn len(&self) -> usize {
        self.run_len + self.len_after_run
    }

    /// Start a run at `index` in the innermost dimension of the current row,
    /// with `len` elements remaining in total.
    fn start_run(&mut self, index: usize, len: usize) {
        self.run_len = (self.row_size - index).min(len);
        self.len_after_run = len - self.run_len;
        self.offset = self.outer_offset + self.row_pos.offset() + index * self.col_stride;
    }

    /// Start a run at the beginning of the next row.
    ///
    /// `len_after_run` must be non-zero.
    #[inline(always)]
    fn next_row(&mut self) {
        debug_assert!(self.len_after_run != 0);
        if !self.row_pos.step() {
            self.outer_offset = Self::step_outer(&mut self.outer_pos);
        }
        self.start_run(0, self.len_after_run);
    }

    /// Step the outer dimensions and return the new outer offset.
    ///
    /// This is called infrequently compared to `next`, so it is kept out of line
    /// to avoid slowing down the common case where only the inner dimensions are
    /// stepped. It doesn't take `self` so that the iterator state can stay in
    /// registers in the caller.
    #[inline(never)]
    fn step_outer(outer_pos: &mut [IterPos]) -> usize {
        for dim in outer_pos.iter_mut().rev() {
            if dim.step() {
                break;
            }
        }
        Self::outer_offset(outer_pos)
    }

    /// Return the offset of the current position in the outer dims.
    fn outer_offset(outer_pos: &[IterPos]) -> usize {
        outer_pos.iter().map(|p| p.offset()).sum()
    }

    /// Advance iterator by up to `n` indices.
    fn step_by(&mut self, n: usize) {
        let len = self.len();
        let n = n.min(len);
        if n < self.run_len {
            self.run_len -= n;
            self.offset += n * self.col_stride;
            return;
        }
        if n == len {
            // Exhaust the iterator without updating positions. This also
            // avoids dividing by a zero-sized dim below if the iterator is
            // empty.
            self.run_len = 0;
            self.len_after_run = 0;
            return;
        }

        // Add `n` to the current position, carrying between dimensions. This is
        // only reached if `len_after_run` is non-zero.
        let index = self.row_size - self.run_len + n;
        let mut carry = self.row_pos.add(index / self.row_size);
        for pos in self.outer_pos.iter_mut().rev() {
            if carry == 0 {
                break;
            }
            carry = pos.add(carry);
        }
        self.outer_offset = Self::outer_offset(&self.outer_pos);
        self.start_run(index % self.row_size, len - n);
    }

    /// Return the offset of the element at `index` in the innermost dimension
    /// of the row at `row_pos` and `outer_pos`, where `index` may exceed the
    /// size of the dimension.
    ///
    /// This carries the overflow of `index` into the outer dims. It is kept out
    /// of line and doesn't take `self`, so that callers which only use the fast
    /// paths of `next_back` can inline it and keep the iterator state in
    /// registers. This is inefficient compared to forward iteration, but that's
    /// OK because reverse iteration is not performance critical.
    #[inline(never)]
    fn offset_at(
        index: usize,
        row_size: usize,
        col_stride: usize,
        mut row_pos: IterPos,
        outer_pos: &[IterPos],
    ) -> usize {
        let mut offset = (index % row_size) * col_stride;
        let mut carry = row_pos.add(index / row_size);
        offset += row_pos.offset();

        for &pos in outer_pos.iter().rev() {
            let mut pos = pos;
            carry = pos.add(carry);
            offset += pos.offset();
        }
        offset
    }

    /// Truncate this iterator so that it yields at most `len` elements.
    fn truncate(&mut self, len: usize) {
        if len <= self.run_len {
            self.run_len = len;
            self.len_after_run = 0;
        } else {
            self.len_after_run = self.len_after_run.min(len - self.run_len);
        }
    }
}

impl Iterator for OffsetsBase {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.run_len == 0 {
            if self.len_after_run == 0 {
                return None;
            }
            self.next_row();
        }
        self.run_len -= 1;
        let offset = self.offset;
        self.offset += self.col_stride;
        Some(offset)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }

    fn nth(&mut self, n: usize) -> Option<usize> {
        self.step_by(n);
        self.next()
    }

    fn fold<B, F>(mut self, init: B, mut f: F) -> B
    where
        Self: Sized,
        F: FnMut(B, usize) -> B,
    {
        let mut accum = init;
        loop {
            let offset = self.offset;
            for i in 0..self.run_len {
                accum = f(accum, offset + i * self.col_stride);
            }
            if self.len_after_run == 0 {
                break;
            }
            self.next_row();
        }
        accum
    }
}

impl ExactSizeIterator for OffsetsBase {}

impl DoubleEndedIterator for OffsetsBase {
    #[inline]
    fn next_back(&mut self) -> Option<usize> {
        let len = self.len();
        if len == 0 {
            return None;
        }

        if self.len_after_run == 0 {
            // The last element is in the current run.
            self.run_len -= 1;
            return Some(self.offset + self.run_len * self.col_stride);
        }

        let offset = Self::offset_at(
            self.row_size - self.run_len + len - 1,
            self.row_size,
            self.col_stride,
            self.row_pos,
            &self.outer_pos,
        );
        self.len_after_run -= 1;
        Some(offset)
    }
}

impl SplitIterator for OffsetsBase {
    /// Split this iterator into two. The left result visits indices before
    /// `index`, the right result visits indices from `index` onwards.
    fn split_at(mut self, index: usize) -> (Self, Self) {
        assert!(self.len() >= index);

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
