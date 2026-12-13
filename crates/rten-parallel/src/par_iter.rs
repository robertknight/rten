//! [`ParIter`] utility to simplify implementing parallel iterators.

use rten_base::iter::SplitIterator;

use crate::prelude::*;

/// Wraps a splittable iterator to implement [`ParallelIterator`].
///
/// To add parallel iteration support to a custom iterator, implement
/// [`ExactSizeIterator`] and [`SplitIterator`] for it. A parallel iterator can
/// then be created using `ParIter::from(iter)`. For improved ergonomics, you
/// can also implement [`IntoParallelIterator`] using [`ParIter<I>`] as the
/// parallel iterator type.
///
/// # Example
///
/// ```
/// use rten_base::iter::SplitIterator;
/// use rten_parallel::par_iter::ParIter;
/// use rten_parallel::prelude::*;
///
/// #[derive(Clone)]
/// struct CustomRange {
///     start: u32,
///     end: u32,
/// }
///
/// impl Iterator for CustomRange {
///     type Item = u32;
///
///     fn next(&mut self) -> Option<u32> {
///         if self.start < self.end {
///             let item = self.start;
///             self.start += 1;
///             Some(item)
///         } else {
///             None
///         }
///     }
///
///     fn size_hint(&self) -> (usize, Option<usize>) {
///         let len = self.end as usize - self.start as usize;
///         (len, Some(len))
///     }
/// }
///
/// impl ExactSizeIterator for CustomRange {}
///
/// impl SplitIterator for CustomRange {
///     fn split_at(self, index: usize) -> (Self, Self) {
///         assert!(index <= self.len());
///         let mid = self.start + index as u32;
///         let left = CustomRange { start: self.start, end: mid };
///         let right = CustomRange { start: mid, end: self.end };
///         (left, right)
///     }
/// }
///
/// impl IntoParallelIterator for CustomRange {
///     type Iter = ParIter<Self>;
///     type Item = u32;
///
///     fn into_par_iter(self) -> Self::Iter {
///         ParIter::from(self)
///     }
/// }
///
/// let range = CustomRange { start: 0, end: 100 };
/// let serial_sum: usize = range.clone().map(|x| x as usize).sum();
/// let par_sum = range.into_par_iter().map_sum(|x| x as usize);
/// assert_eq!(par_sum, serial_sum);
/// ```
pub struct ParIter<I: SplitIterator>(I);

impl<I: SplitIterator> From<I> for ParIter<I> {
    fn from(val: I) -> Self {
        ParIter(val)
    }
}

impl<I: SplitIterator + Send> ParallelIterator for ParIter<I> {
    type Item = I::Item;
    type Serial = I;

    fn len(&self) -> usize {
        ExactSizeIterator::len(&self.0)
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let (left, right) = SplitIterator::split_at(self.0, index);
        (Self(left), Self(right))
    }

    fn into_serial(self) -> I {
        self.0
    }
}

/// Wrapper around either a serial or parallel iterator, returned by
/// [`MaybeParIter::maybe_par_iter`].
pub enum MaybeParallel<PI: ParallelIterator, SI: Iterator<Item = PI::Item>> {
    Serial(SI),
    Parallel(PI),
}

impl<PI: ParallelIterator, SI: Iterator<Item = PI::Item>> MaybeParallel<PI, SI> {
    pub fn for_each<F: Fn(PI::Item) + Send + Sync>(self, f: F) {
        match self {
            MaybeParallel::Serial(iter) => iter.for_each(f),
            MaybeParallel::Parallel(iter) => iter.for_each(f),
        }
    }
}

/// Trait which allows parallelism to be conditionally enabled.
pub trait MaybeParIter {
    type Item;
    type ParIter: ParallelIterator<Item = Self::Item>;
    type Iter: Iterator<Item = Self::Item>;

    /// Return an iterator which executes either in serial on the current
    /// thread, or in parallel in the current thread pool if `parallel` is true.
    fn maybe_par_iter(self, parallel: bool) -> MaybeParallel<Self::ParIter, Self::Iter>;
}

impl<Item, I: IntoParallelIterator<Item = Item> + IntoIterator<Item = Item>> MaybeParIter for I {
    type Item = Item;
    type ParIter = I::Iter;
    type Iter = I::IntoIter;

    fn maybe_par_iter(self, parallel: bool) -> MaybeParallel<Self::ParIter, Self::Iter> {
        if parallel {
            MaybeParallel::Parallel(self.into_par_iter())
        } else {
            MaybeParallel::Serial(self.into_iter())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::MaybeParIter;

    #[test]
    fn test_maybe_par_iter() {
        let count = AtomicU32::new(0);
        (0..1000).maybe_par_iter(false).for_each(|_| {
            count.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(count.load(Ordering::SeqCst), 1000);

        let count = AtomicU32::new(0);
        (0..1000).maybe_par_iter(true).for_each(|_| {
            count.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(count.load(Ordering::SeqCst), 1000);
    }
}
