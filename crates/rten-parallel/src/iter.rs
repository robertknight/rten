//! Indexed parallel iterators.
//!
//! A [`ParallelIterator`] is a sequence of known length which can be split
//! into two at any index and converted into a serial iterator. Terminal
//! operations such as [`for_each`](ParallelIterator::for_each) split the
//! iterator recursively using [`join_context`] and process each piece
//! serially.
//!
//! The recursive splitting is driven by non-generic code operating on a
//! type-erased iterator, so only the code which processes each piece is
//! instantiated per call site.

use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::pool::{current_num_threads, join_context};

/// An iterator which can be split and processed in parallel.
pub trait ParallelIterator: Sized + Send {
    type Item;

    /// Serial iterator which yields the same items.
    type Serial: Iterator<Item = Self::Item>;

    /// Return the number of items.
    fn len(&self) -> usize;

    /// Return true if this iterator has no items.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Split the iterator into one which yields the first `index` items and
    /// one which yields the rest.
    fn split_at(self, index: usize) -> (Self, Self);

    /// Convert this into a serial iterator.
    fn into_serial(self) -> Self::Serial;

    /// Return the minimum number of items to process in each piece.
    fn min_len(&self) -> usize {
        1
    }

    /// Return the maximum number of items to process in each piece.
    fn max_len(&self) -> usize {
        usize::MAX
    }

    /// Iterate over pairs of items from `self` and `other`.
    ///
    /// The length is the minimum of the two lengths.
    fn zip<B: IntoParallelIterator>(self, other: B) -> Zip<Self, B::Iter> {
        Zip {
            a: self,
            b: other.into_par_iter(),
        }
    }

    /// Iterate over `(index, item)` pairs.
    fn enumerate(self) -> Enumerate<Self> {
        Enumerate {
            base: self,
            offset: 0,
        }
    }

    /// Set the minimum number of items to process in each piece.
    fn with_min_len(self, min: usize) -> MinLen<Self> {
        MinLen { base: self, min }
    }

    /// Call `f` for each item in parallel.
    fn for_each<F: Fn(Self::Item) + Sync>(self, f: F) {
        self.map_sum(|item| {
            f(item);
            0
        });
    }

    /// Call a fallible function `f` for each item in parallel.
    ///
    /// After an error occurs, `f` is not called for any items not yet
    /// started, and one of the errors is returned.
    fn try_for_each<E: Send, F: Fn(Self::Item) -> Result<(), E> + Sync>(
        self,
        f: F,
    ) -> Result<(), E> {
        let failed = AtomicBool::new(false);
        let error = Mutex::new(None);
        self.for_each(|item| {
            if failed.load(Ordering::Relaxed) {
                return;
            }
            if let Err(err) = f(item) {
                failed.store(true, Ordering::Relaxed);
                error.lock().unwrap().get_or_insert(err);
            }
        });
        match error.into_inner().unwrap() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Call `f` for each item in parallel and return the sum of the results.
    fn map_sum<F: Fn(Self::Item) -> usize + Sync>(self, f: F) -> usize {
        let len = self.len();
        let splitter = Splitter::new(len, self.min_len(), self.max_len());
        let mut producer = ErasedProducer::new(self, &f);
        drive(&mut producer, splitter, false)
    }

    /// Collect the items into a vector, preserving their order.
    fn collect_vec(self) -> Vec<Self::Item>
    where
        Self::Item: Send,
    {
        let len = self.len();
        let mut vec = Vec::with_capacity(len);
        vec.spare_capacity_mut()[..len]
            .par_iter_mut()
            .zip(self)
            .for_each(|(out, item)| {
                out.write(item);
            });

        // Safety: The loop above initialized `len` elements. If it panicked,
        // the initialized items are leaked.
        unsafe { vec.set_len(len) };

        vec
    }
}

/// Conversion into a [`ParallelIterator`].
pub trait IntoParallelIterator {
    type Item;
    type Iter: ParallelIterator<Item = Self::Item>;

    fn into_par_iter(self) -> Self::Iter;
}

impl<P: ParallelIterator> IntoParallelIterator for P {
    type Item = P::Item;
    type Iter = P;

    fn into_par_iter(self) -> P {
        self
    }
}

/// Type-erased [`ParallelIterator`] combined with the function to call for
/// each item.
///
/// Iterators are split into new values on the stack of the generic
/// [`DynProducer::split_and_join`] method, which then passes references to the
/// halves to the non-generic [`join`] function. This avoids allocating for
/// each split.
trait DynProducer: Send {
    fn len(&self) -> usize;

    /// Split the iterator at `index` and process both halves in parallel.
    ///
    /// Returns the sum of results for both halves.
    fn split_and_join(&mut self, index: usize, splitter: Splitter) -> usize;

    /// Process all items and return the sum of results.
    fn run(&mut self) -> usize;
}

struct ErasedProducer<'a, P, F> {
    // This is an `Option` so that it can be taken by value by methods which
    // receive `&mut self`. It is `None` only after being taken.
    iter: Option<P>,
    len: usize,
    f: &'a F,
}

impl<'a, P: ParallelIterator, F> ErasedProducer<'a, P, F> {
    fn new(iter: P, f: &'a F) -> Self {
        Self {
            len: iter.len(),
            iter: Some(iter),
            f,
        }
    }
}

impl<P, F> DynProducer for ErasedProducer<'_, P, F>
where
    P: ParallelIterator,
    F: Fn(P::Item) -> usize + Sync,
{
    fn len(&self) -> usize {
        self.len
    }

    fn split_and_join(&mut self, index: usize, splitter: Splitter) -> usize {
        let (left, right) = self.iter.take().unwrap().split_at(index);
        let mut left = ErasedProducer::new(left, self.f);
        let mut right = ErasedProducer::new(right, self.f);
        join(&mut left, &mut right, splitter)
    }

    fn run(&mut self) -> usize {
        self.iter.take().unwrap().into_serial().map(self.f).sum()
    }
}

/// Splitting heuristic matching Rayon's `LengthSplitter`.
#[derive(Clone, Copy)]
struct Splitter {
    splits: usize,
    min: usize,
}

impl Splitter {
    fn new(len: usize, min: usize, max: usize) -> Self {
        let splits = current_num_threads().max(len / max.max(1));
        Splitter {
            splits,
            min: min.max(1),
        }
    }

    fn try_split(&mut self, len: usize, migrated: bool) -> bool {
        if len / 2 < self.min {
            return false;
        }
        if migrated {
            self.splits = current_num_threads().max(self.splits / 2);
            true
        } else if self.splits > 0 {
            self.splits /= 2;
            true
        } else {
            false
        }
    }
}

fn join(left: &mut dyn DynProducer, right: &mut dyn DynProducer, splitter: Splitter) -> usize {
    let (left_sum, right_sum) = join_context(
        |ctx| drive(left, splitter, ctx.migrated()),
        |ctx| drive(right, splitter, ctx.migrated()),
    );
    left_sum + right_sum
}

fn drive(producer: &mut dyn DynProducer, mut splitter: Splitter, migrated: bool) -> usize {
    let len = producer.len();
    if splitter.try_split(len, migrated) {
        producer.split_and_join(len / 2, splitter)
    } else {
        producer.run()
    }
}

/// Iterator returned by [`ParallelIterator::zip`].
pub struct Zip<A, B> {
    a: A,
    b: B,
}

impl<A: ParallelIterator, B: ParallelIterator> ParallelIterator for Zip<A, B> {
    type Item = (A::Item, B::Item);
    type Serial = std::iter::Zip<A::Serial, B::Serial>;

    fn len(&self) -> usize {
        self.a.len().min(self.b.len())
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let (a_left, a_right) = self.a.split_at(index);
        let (b_left, b_right) = self.b.split_at(index);
        (
            Zip {
                a: a_left,
                b: b_left,
            },
            Zip {
                a: a_right,
                b: b_right,
            },
        )
    }

    fn into_serial(self) -> Self::Serial {
        self.a.into_serial().zip(self.b.into_serial())
    }

    fn min_len(&self) -> usize {
        self.a.min_len().max(self.b.min_len())
    }

    fn max_len(&self) -> usize {
        self.a.max_len().min(self.b.max_len())
    }
}

/// Iterator returned by [`ParallelIterator::enumerate`].
pub struct Enumerate<P> {
    base: P,
    offset: usize,
}

impl<P: ParallelIterator> ParallelIterator for Enumerate<P> {
    type Item = (usize, P::Item);
    type Serial = std::iter::Zip<Range<usize>, P::Serial>;

    fn len(&self) -> usize {
        self.base.len()
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let (left, right) = self.base.split_at(index);
        (
            Enumerate {
                base: left,
                offset: self.offset,
            },
            Enumerate {
                base: right,
                offset: self.offset + index,
            },
        )
    }

    fn into_serial(self) -> Self::Serial {
        let len = self.base.len();
        (self.offset..self.offset + len).zip(self.base.into_serial())
    }

    fn min_len(&self) -> usize {
        self.base.min_len()
    }

    fn max_len(&self) -> usize {
        self.base.max_len()
    }
}

/// Iterator returned by [`ParallelIterator::with_min_len`].
pub struct MinLen<P> {
    base: P,
    min: usize,
}

impl<P: ParallelIterator> ParallelIterator for MinLen<P> {
    type Item = P::Item;
    type Serial = P::Serial;

    fn len(&self) -> usize {
        self.base.len()
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let (left, right) = self.base.split_at(index);
        (
            MinLen {
                base: left,
                min: self.min,
            },
            MinLen {
                base: right,
                min: self.min,
            },
        )
    }

    fn into_serial(self) -> Self::Serial {
        self.base.into_serial()
    }

    fn min_len(&self) -> usize {
        self.base.min_len().max(self.min)
    }

    fn max_len(&self) -> usize {
        self.base.max_len()
    }
}

/// Parallel iterator over a range of `usize` values.
pub struct RangeIter(Range<usize>);

impl ParallelIterator for RangeIter {
    type Item = usize;
    type Serial = Range<usize>;

    fn len(&self) -> usize {
        self.0.len()
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let mid = self.0.start + index;
        (RangeIter(self.0.start..mid), RangeIter(mid..self.0.end))
    }

    fn into_serial(self) -> Range<usize> {
        self.0
    }
}

impl IntoParallelIterator for Range<usize> {
    type Item = usize;
    type Iter = RangeIter;

    fn into_par_iter(self) -> RangeIter {
        RangeIter(self)
    }
}

/// Parallel iterator over references to slice elements.
pub struct SliceIter<'a, T>(&'a [T]);

impl<'a, T: Sync> ParallelIterator for SliceIter<'a, T> {
    type Item = &'a T;
    type Serial = std::slice::Iter<'a, T>;

    fn len(&self) -> usize {
        self.0.len()
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let (left, right) = self.0.split_at(index);
        (SliceIter(left), SliceIter(right))
    }

    fn into_serial(self) -> Self::Serial {
        self.0.iter()
    }
}

/// Parallel iterator over mutable references to slice elements.
pub struct SliceIterMut<'a, T>(&'a mut [T]);

impl<'a, T: Send> ParallelIterator for SliceIterMut<'a, T> {
    type Item = &'a mut T;
    type Serial = std::slice::IterMut<'a, T>;

    fn len(&self) -> usize {
        self.0.len()
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let (left, right) = self.0.split_at_mut(index);
        (SliceIterMut(left), SliceIterMut(right))
    }

    fn into_serial(self) -> Self::Serial {
        self.0.iter_mut()
    }
}

/// Parallel iterator over chunks of a slice.
pub struct Chunks<'a, T> {
    slice: &'a [T],
    chunk_size: usize,
}

impl<'a, T: Sync> ParallelIterator for Chunks<'a, T> {
    type Item = &'a [T];
    type Serial = std::slice::Chunks<'a, T>;

    fn len(&self) -> usize {
        self.slice.len().div_ceil(self.chunk_size)
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let mid = (index * self.chunk_size).min(self.slice.len());
        let (left, right) = self.slice.split_at(mid);
        (
            Chunks {
                slice: left,
                chunk_size: self.chunk_size,
            },
            Chunks {
                slice: right,
                chunk_size: self.chunk_size,
            },
        )
    }

    fn into_serial(self) -> Self::Serial {
        self.slice.chunks(self.chunk_size)
    }
}

/// Parallel iterator over mutable chunks of a slice.
pub struct ChunksMut<'a, T> {
    slice: &'a mut [T],
    chunk_size: usize,
}

impl<'a, T: Send> ParallelIterator for ChunksMut<'a, T> {
    type Item = &'a mut [T];
    type Serial = std::slice::ChunksMut<'a, T>;

    fn len(&self) -> usize {
        self.slice.len().div_ceil(self.chunk_size)
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let mid = (index * self.chunk_size).min(self.slice.len());
        let (left, right) = self.slice.split_at_mut(mid);
        (
            ChunksMut {
                slice: left,
                chunk_size: self.chunk_size,
            },
            ChunksMut {
                slice: right,
                chunk_size: self.chunk_size,
            },
        )
    }

    fn into_serial(self) -> Self::Serial {
        self.slice.chunks_mut(self.chunk_size)
    }
}

impl<'a, T: Sync> IntoParallelIterator for &'a [T] {
    type Item = &'a T;
    type Iter = SliceIter<'a, T>;

    fn into_par_iter(self) -> Self::Iter {
        SliceIter(self)
    }
}

impl<'a, T: Send> IntoParallelIterator for &'a mut [T] {
    type Item = &'a mut T;
    type Iter = SliceIterMut<'a, T>;

    fn into_par_iter(self) -> Self::Iter {
        SliceIterMut(self)
    }
}

/// Parallel iteration over shared slices.
pub trait ParallelSlice<T: Sync> {
    /// Return a parallel iterator over references to elements.
    fn par_iter(&self) -> SliceIter<'_, T>;

    /// Return a parallel iterator over `chunk_size` elements at a time.
    ///
    /// Panics if `chunk_size` is zero.
    fn par_chunks(&self, chunk_size: usize) -> Chunks<'_, T>;
}

impl<T: Sync> ParallelSlice<T> for [T] {
    fn par_iter(&self) -> SliceIter<'_, T> {
        SliceIter(self)
    }

    fn par_chunks(&self, chunk_size: usize) -> Chunks<'_, T> {
        assert!(chunk_size != 0, "chunk_size must not be zero");
        Chunks {
            slice: self,
            chunk_size,
        }
    }
}

/// Parallel iteration over mutable slices.
pub trait ParallelSliceMut<T: Send> {
    /// Return a parallel iterator over mutable references to elements.
    fn par_iter_mut(&mut self) -> SliceIterMut<'_, T>;

    /// Return a parallel iterator over `chunk_size` elements at a time.
    ///
    /// Panics if `chunk_size` is zero.
    fn par_chunks_mut(&mut self, chunk_size: usize) -> ChunksMut<'_, T>;
}

impl<T: Send> ParallelSliceMut<T> for [T] {
    fn par_iter_mut(&mut self) -> SliceIterMut<'_, T> {
        SliceIterMut(self)
    }

    fn par_chunks_mut(&mut self, chunk_size: usize) -> ChunksMut<'_, T> {
        assert!(chunk_size != 0, "chunk_size must not be zero");
        ChunksMut {
            slice: self,
            chunk_size,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{IntoParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};

    #[test]
    fn test_for_each() {
        for len in [0, 1, 2, 7, 100, 1000] {
            let mut data: Vec<usize> = vec![0; len];
            let sum = AtomicUsize::new(0);
            data.par_iter_mut()
                .enumerate()
                .zip(0..len)
                .for_each(|((i, x), j)| {
                    assert_eq!(i, j);
                    *x = i * 2;
                    sum.fetch_add(i, Ordering::SeqCst);
                });
            assert!(data.iter().enumerate().all(|(i, x)| *x == i * 2));
            assert_eq!(sum.load(Ordering::SeqCst), (0..len).sum::<usize>());
        }
    }

    #[test]
    fn test_map_sum() {
        for len in [0, 1, 7, 1000] {
            let sum = (0..len).into_par_iter().map_sum(|x| x * 2);
            assert_eq!(sum, (0..len).map(|x| x * 2).sum::<usize>());
        }
    }

    #[test]
    fn test_try_for_each() {
        let count = AtomicUsize::new(0);
        let result: Result<(), usize> = (0..1000).into_par_iter().try_for_each(|_x| {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });
        assert_eq!(result, Ok(()));
        assert_eq!(count.load(Ordering::SeqCst), 1000);

        let result = (0..1000)
            .into_par_iter()
            .try_for_each(|x| if x % 100 == 99 { Err(x) } else { Ok(()) });
        assert!(matches!(result, Err(x) if x % 100 == 99));
    }

    #[test]
    fn test_with_min_len() {
        let count = AtomicUsize::new(0);
        (0..1000).into_par_iter().with_min_len(100).for_each(|_| {
            count.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(count.load(Ordering::SeqCst), 1000);
    }

    #[test]
    fn test_chunks() {
        let data: Vec<usize> = (0..10).collect();
        let chunks = data.par_chunks(3).collect_vec();
        assert_eq!(chunks, [&[0, 1, 2][..], &[3, 4, 5], &[6, 7, 8], &[9]]);

        let mut data = vec![0; 10];
        data.par_chunks_mut(3).enumerate().for_each(|(i, chunk)| {
            chunk.fill(i);
        });
        assert_eq!(data, [0, 0, 0, 1, 1, 1, 2, 2, 2, 3]);
    }

    #[test]
    fn test_zip_unequal_lengths() {
        let a: Vec<usize> = (0..100).collect();
        let b: Vec<usize> = (0..37).collect();
        let pairs = a.par_iter().zip(b.as_slice()).collect_vec();
        assert_eq!(pairs.len(), 37);
        assert!(pairs.iter().all(|(x, y)| x == y));
    }

    #[test]
    fn test_collect_vec() {
        for len in [0, 1, 1000] {
            let items = (0..len).into_par_iter().collect_vec();
            assert_eq!(items, (0..len).collect::<Vec<_>>());
        }
    }
}
