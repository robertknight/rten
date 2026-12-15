//! Parallel iterators over collections of known length.
//!
//! This module provides iterators which can be processed in parallel, using a
//! design based on a simplified version of
//! [Rayon](https://docs.rs/rayon/latest/rayon/)'s APIs.
//!
//! Parallel processing uses the same primitives from [`rayon_core`] as Rayon
//! and execute in the same thread pool as if Rayon's own iterator APIs were
//! used. The motivation for having a different "front-end" is to reduce
//! binary size, as explained in the _Differences from Rayon_ section below.
//!
//! ## Using parallel iterators
//!
//! The entry point is to use [`IntoParallelIterator`] to convert a serial
//! iterator into a parallel one which implements [`ParallelIterator`]. Methods
//! of `ParallelIterator` can then be used to modify or combine iterators
//! (`map`, `zip`). To dispatch processing, use a terminal method like
//! [`for_each`](ParallelIterator::for_each) or
//! [`fold_reduce`](ParallelIterator::fold_reduce).
//!
//! The [`IntoParallelIterator`] trait is implemented for several common
//! collections (`Range`, slices) plus there is a [`ParIter`] utility which
//! implements the trait for all iterators that can be partitioned using
//! [`SplitIterator`].
//!
//! ## Differences from Rayon
//!
//! Compared to Rayon's parallel iterators, the main differences are:
//!
//! 1. The design is simpler but less flexible. In particular it does not
//!    support iterators of unknown length or composing iterator consumers.
//!
//! 2. The dispatch of tasks to rayon_core's thread pool uses dynamic dispatch
//!    to share the instantiation of [`rayon_core::join_context`] between all
//!    consumers of parallel iterators. This adds a small amount of overhead
//!    but reduces binary size when there are many consumers.
//!
//! The above limitations are acceptable for RTen because all iterators work
//! with collections of known size (eg. tiles of a tensor) and the units of work
//! are large enough that the overhead of dynamic dispatch is negligable.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon_core::{current_num_threads, join_context};
use rten_base::iter::{RangeChunks, SplitIterator};

/// An iterator which can be split and processed in parallel.
pub trait ParallelIterator: Sized + Send {
    type Item: Send;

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
    fn enumerate(self) -> Zip<ParIter<Range<usize>>, Self> {
        (0..self.len()).into_par_iter().zip(self)
    }

    /// Map each item using `f`.
    fn map<T: Send, F: Fn(Self::Item) -> T + Clone + Send + Sync>(self, f: F) -> Map<Self, F> {
        Map { base: self, f }
    }

    /// Reduce the items to a single value in parallel.
    ///
    /// The iterator is split into pieces. `fold` is called with a serial
    /// iterator over each piece, which may be empty, and the results are
    /// combined using `reduce`. Results are combined in the order of the
    /// pieces, so `reduce` must be associative but need not be commutative.
    fn fold_reduce<T, F, R>(self, fold: F, reduce: R) -> T
    where
        T: Send,
        F: Fn(Self::Serial) -> T + Sync,
        R: Fn(T, T) -> T + Sync,
    {
        let mut task = ReduceTask {
            iter: Some(self),
            result: None,
            fold: &fold,
            reduce: &reduce,
        };
        execute(&mut task, Splitter::new(), false);
        task.result.unwrap()
    }

    /// Call `f` for each item in parallel.
    fn for_each<F: Fn(Self::Item) + Sync>(self, f: F) {
        self.fold_reduce(|items| items.for_each(&f), |(), ()| ())
    }

    /// Call a fallible function `f` for each item in parallel.
    ///
    /// If an error occurs, iteration terminates as soon as possible and returns
    /// the termination value. If multiple errors occur in parallel, it is
    /// unspecified which is returned.
    fn try_for_each<E: Send, F: Fn(Self::Item) -> Result<(), E> + Sync>(
        self,
        f: F,
    ) -> Result<(), E> {
        let failed = AtomicBool::new(false);
        self.fold_reduce(
            |items| {
                for item in items {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Err(err) = f(item) {
                        failed.store(true, Ordering::Relaxed);
                        return Err(err);
                    }
                }
                Ok(())
            },
            Result::and,
        )
    }

    /// Call `f` for each item in parallel and return the sum of the results.
    fn map_sum<F: Fn(Self::Item) -> usize + Sync>(self, f: F) -> usize {
        self.fold_reduce(|items| items.map(&f).sum(), |left, right| left + right)
    }

    /// Collect the items into a vector, preserving their order.
    fn collect_vec(self) -> Vec<Self::Item>
    where
        Self::Item: Send,
    {
        self.collect_into_vec(Vec::new())
    }

    /// Collect the items into `vec`, replacing its contents, and return it.
    ///
    /// This allows reusing an existing allocation.
    fn collect_into_vec(self, mut vec: Vec<Self::Item>) -> Vec<Self::Item>
    where
        Self::Item: Send,
    {
        let len = self.len();
        vec.clear();
        vec.reserve(len);
        let written = vec.spare_capacity_mut()[..len]
            .par_iter_mut()
            .zip(self)
            .map_sum(|(out, item)| {
                out.write(item);
                1
            });

        // Iterator lengths are reported by safe trait methods, so check that
        // the iterator yielded as many items as it claimed.
        assert_eq!(written, len);

        // Safety: The loop initialized `len` elements.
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

/// A task which processes a number of items and stores a result.
///
/// The task is either run serially on the current thread, or split into two
/// sub-tasks which are processed in parallel and whose results are combined.
/// To avoid making this trait or its methods generic over the result type, it
/// has no way to read the result. Code which creates a task reads the result
/// from the concrete type.
///
/// Callers should invoke exactly one of [`split_and_join`](Self::split_and_join)
/// or [`run`](Self::run), once. This consumes the items and stores the
/// result. Further calls to either method do nothing.
trait DynTask: Send {
    /// Return the number of items, or zero if the items have been consumed.
    fn len(&self) -> usize;

    /// Split the task at item `index`, process both halves in parallel and
    /// store the combined result.
    fn split_and_join(&mut self, index: usize, splitter: Splitter);

    /// Process all items and store the result.
    fn run(&mut self);
}

/// Task which reduces the items of a [`ParallelIterator`] to a single value.
struct ReduceTask<'a, P, T, F, R> {
    // This is an `Option` so that it can be taken by value by methods which
    // receive `&mut self`. It is `None` after the iterator has been consumed.
    iter: Option<P>,

    /// Result of processing the items. This is set by `split_and_join` or
    /// `run`.
    result: Option<T>,
    fold: &'a F,
    reduce: &'a R,
}

impl<P, T, F, R> DynTask for ReduceTask<'_, P, T, F, R>
where
    P: ParallelIterator,
    T: Send,
    F: Fn(P::Serial) -> T + Sync,
    R: Fn(T, T) -> T + Sync,
{
    fn len(&self) -> usize {
        self.iter.as_ref().map_or(0, |iter| iter.len())
    }

    fn split_and_join(&mut self, index: usize, splitter: Splitter) {
        let Some(iter) = self.iter.take() else {
            return;
        };
        let (left, right) = iter.split_at(index);
        let mut left = ReduceTask {
            iter: Some(left),
            result: None,
            fold: self.fold,
            reduce: self.reduce,
        };
        let mut right = ReduceTask {
            iter: Some(right),
            result: None,
            fold: self.fold,
            reduce: self.reduce,
        };
        join(&mut left, &mut right, splitter);
        self.result = Some((self.reduce)(left.result.unwrap(), right.result.unwrap()));
    }

    fn run(&mut self) {
        let Some(iter) = self.iter.take() else {
            return;
        };
        self.result = Some((self.fold)(iter.into_serial()));
    }
}

/// Splitting heuristic based on Rayon's `LengthSplitter`.
#[derive(Clone, Copy)]
struct Splitter {
    splits: usize,
}

impl Splitter {
    fn new() -> Self {
        // With a single thread there is nothing to gain from splitting.
        let splits = match current_num_threads() {
            1 => 0,
            n => n,
        };
        Splitter { splits }
    }

    fn try_split(&mut self, len: usize, migrated: bool) -> bool {
        if len < 2 {
            return false;
        }
        if migrated {
            // Reset the split budget if this task was stolen. Stealing means
            // that other threads ran out of work, so split further to give
            // them more to steal.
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

/// Run `left` and `right`, potentially in parallel.
///
/// This is a separate function rather than part of
/// [`DynTask::split_and_join`] so that [`join_context`] is instantiated only
/// once. Calling it from generic code would instantiate it for each parallel
/// loop in the program, which significantly increases binary size.
fn join(left: &mut dyn DynTask, right: &mut dyn DynTask, splitter: Splitter) {
    join_context(
        |ctx| execute(left, splitter, ctx.migrated()),
        |ctx| execute(right, splitter, ctx.migrated()),
    );
}

/// Execute `task`, either by splitting it into two sub-tasks which may run in
/// parallel, or by running it on the current thread.
///
/// `migrated` specifies whether the task was stolen by a different thread than
/// the one which created it.
fn execute(task: &mut dyn DynTask, mut splitter: Splitter, migrated: bool) {
    let len = task.len();
    if splitter.try_split(len, migrated) {
        task.split_and_join(len / 2, splitter)
    } else {
        task.run()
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
}

/// Iterator returned by [`ParallelIterator::map`].
pub struct Map<P, F> {
    base: P,
    f: F,
}

impl<T: Send, P: ParallelIterator, F: Fn(P::Item) -> T + Clone + Send + Sync> ParallelIterator
    for Map<P, F>
{
    type Item = T;
    type Serial = std::iter::Map<P::Serial, F>;

    fn len(&self) -> usize {
        self.base.len()
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let (left, right) = self.base.split_at(index);
        (
            Map {
                base: left,
                f: self.f.clone(),
            },
            Map {
                base: right,
                f: self.f,
            },
        )
    }

    fn into_serial(self) -> Self::Serial {
        self.base.into_serial().map(self.f)
    }
}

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
/// use rten_parallel::iter::{IntoParallelIterator, ParIter, ParallelIterator};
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

impl<I: SplitIterator<Item: Send> + Send> ParallelIterator for ParIter<I> {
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

impl IntoParallelIterator for Range<usize> {
    type Item = usize;
    type Iter = ParIter<Range<usize>>;

    fn into_par_iter(self) -> Self::Iter {
        self.into()
    }
}

impl IntoParallelIterator for RangeChunks {
    type Item = Range<usize>;
    type Iter = ParIter<RangeChunks>;

    fn into_par_iter(self) -> Self::Iter {
        self.into()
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
    type Iter = ParIter<std::slice::Iter<'a, T>>;

    fn into_par_iter(self) -> Self::Iter {
        self.iter().into()
    }
}

impl<'a, T: Send> IntoParallelIterator for &'a mut [T] {
    type Item = &'a mut T;
    type Iter = ParIter<std::slice::IterMut<'a, T>>;

    fn into_par_iter(self) -> Self::Iter {
        self.iter_mut().into()
    }
}

/// Parallel iteration over shared slices.
pub trait ParallelSlice<T: Sync> {
    /// Return a parallel iterator over references to elements.
    fn par_iter(&self) -> ParIter<std::slice::Iter<'_, T>>;

    /// Return a parallel iterator over `chunk_size` elements at a time.
    ///
    /// Panics if `chunk_size` is zero.
    fn par_chunks(&self, chunk_size: usize) -> Chunks<'_, T> {
        self.try_par_chunks(chunk_size)
            .expect("chunk_size must not be zero")
    }

    /// Variant of [`par_chunks`](ParallelSlice::par_chunks) which returns
    /// `None` if `chunk_size` is zero.
    fn try_par_chunks(&self, chunk_size: usize) -> Option<Chunks<'_, T>>;
}

impl<T: Sync> ParallelSlice<T> for [T] {
    fn par_iter(&self) -> ParIter<std::slice::Iter<'_, T>> {
        self.iter().into()
    }

    fn try_par_chunks(&self, chunk_size: usize) -> Option<Chunks<'_, T>> {
        (chunk_size > 0).then_some(Chunks {
            slice: self,
            chunk_size,
        })
    }
}

/// Parallel iteration over mutable slices.
pub trait ParallelSliceMut<T: Send> {
    /// Return a parallel iterator over mutable references to elements.
    fn par_iter_mut(&mut self) -> ParIter<std::slice::IterMut<'_, T>>;

    /// Return a parallel iterator over `chunk_size` elements at a time.
    ///
    /// Panics if `chunk_size` is zero.
    fn par_chunks_mut(&mut self, chunk_size: usize) -> ChunksMut<'_, T> {
        self.try_par_chunks_mut(chunk_size)
            .expect("chunk_size must not be zero")
    }

    /// Variant of [`par_chunks_mut`](ParallelSliceMut::par_chunks_mut) which
    /// returns `None` if `chunk_size` is zero.
    fn try_par_chunks_mut(&mut self, chunk_size: usize) -> Option<ChunksMut<'_, T>>;
}

impl<T: Send> ParallelSliceMut<T> for [T] {
    fn par_iter_mut(&mut self) -> ParIter<std::slice::IterMut<'_, T>> {
        self.iter_mut().into()
    }

    fn try_par_chunks_mut(&mut self, chunk_size: usize) -> Option<ChunksMut<'_, T>> {
        (chunk_size > 0).then_some(ChunksMut {
            slice: self,
            chunk_size,
        })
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
    fn test_fold_reduce() {
        // Use a non-commutative reduction to check that results are combined
        // in order.
        for len in [0, 1, 7, 1000] {
            let items = (0..len)
                .into_par_iter()
                .fold_reduce(Vec::from_iter, |mut left, right| {
                    left.extend(right);
                    left
                });
            assert_eq!(items, (0..len).collect::<Vec<_>>());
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
    fn test_map() {
        for len in [0, 1, 1000] {
            let items = (0..len).into_par_iter().map(|x| x * 2).collect_vec();
            assert_eq!(items, (0..len).map(|x| x * 2).collect::<Vec<_>>());
        }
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
    fn test_try_par_chunks() {
        let mut data = [1, 2, 3, 4, 5];

        let chunks = data.try_par_chunks(2).unwrap().collect_vec();
        assert_eq!(chunks, [&[1, 2][..], &[3, 4], &[5]]);
        assert!(data.try_par_chunks(0).is_none());

        data.try_par_chunks_mut(2)
            .unwrap()
            .for_each(|chunk| chunk[0] = 0);
        assert_eq!(data, [0, 2, 0, 4, 0]);
        assert!(data.try_par_chunks_mut(0).is_none());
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

    #[test]
    fn test_collect_into_vec() {
        let vec = vec![42; 5];
        let items = (0..3).into_par_iter().collect_into_vec(vec);
        assert_eq!(items, [0, 1, 2]);
    }
}
