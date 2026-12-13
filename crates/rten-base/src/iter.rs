//! Iterators and iterator-related traits.
mod range;
pub use range::{RangeChunks, RangeChunksExact, range_chunks, range_chunks_exact};

/// Split an iterator at a given position.
pub trait SplitIterator: ExactSizeIterator {
    /// Split the iterator in two at a given index.
    ///
    /// The left result will yield the first `index` items and the right result
    /// will yield items starting from `index`.
    ///
    /// Panics if `index` is greater than the iterator's length, as reported by
    /// [`ExactSizeIterator::len`].
    fn split_at(self, index: usize) -> (Self, Self)
    where
        Self: Sized;
}

impl SplitIterator for std::ops::Range<usize> {
    fn split_at(self, index: usize) -> (Self, Self) {
        assert!(index <= self.len());
        let mid = self.start + index;
        (self.start..mid, mid..self.end)
    }
}

impl<T> SplitIterator for std::slice::Iter<'_, T> {
    fn split_at(self, index: usize) -> (Self, Self) {
        let (left, right) = self.as_slice().split_at(index);
        (left.iter(), right.iter())
    }
}

impl<T> SplitIterator for std::slice::IterMut<'_, T> {
    fn split_at(self, index: usize) -> (Self, Self) {
        let (left, right) = self.into_slice().split_at_mut(index);
        (left.iter_mut(), right.iter_mut())
    }
}

#[cfg(test)]
mod tests {
    use super::SplitIterator;

    #[test]
    fn test_split_range() {
        let (left, right) = (2..10).split_at(3);
        assert_eq!(left, 2..5);
        assert_eq!(right, 5..10);
    }

    #[test]
    fn test_split_slice_iter() {
        let data = [1, 2, 3, 4, 5];
        let (left, right) = data.iter().split_at(2);
        assert_eq!(left.as_slice(), [1, 2]);
        assert_eq!(right.as_slice(), [3, 4, 5]);

        let mut data = [1, 2, 3, 4, 5];
        let (left, right) = data.iter_mut().split_at(5);
        assert_eq!(left.into_slice(), [1, 2, 3, 4, 5]);
        assert!(right.into_slice().is_empty());
    }
}
