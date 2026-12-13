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

use crate::par_iter::ParIter;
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

    /// Map each item using `f`.
    fn map<T, F: Fn(Self::Item) -> T + Clone + Send + Sync>(self, f: F) -> Map<Self, F> {
        Map { base: self, f }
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
        let mut producer = ErasedProducer {
            iter: Some(self),
            f: &f,
        };
        drive(&mut producer, Splitter::new(), false)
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
        assert_eq!(written, len, "iterator yielded fewer items than its length");

        // Safety: The loop above initialized `len` elements, as each wrote a
        // different element. If it panicked, the initialized items are leaked.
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
    f: &'a F,
}

impl<P, F> DynProducer for ErasedProducer<'_, P, F>
where
    P: ParallelIterator,
    F: Fn(P::Item) -> usize + Sync,
{
    fn len(&self) -> usize {
        self.iter.as_ref().map_or(0, |iter| iter.len())
    }

    fn split_and_join(&mut self, index: usize, splitter: Splitter) -> usize {
        let (left, right) = self.iter.take().unwrap().split_at(index);
        let mut left = ErasedProducer {
            iter: Some(left),
            f: self.f,
        };
        let mut right = ErasedProducer {
            iter: Some(right),
            f: self.f,
        };
        join(&mut left, &mut right, splitter)
    }

    fn run(&mut self) -> usize {
        self.iter.take().unwrap().into_serial().map(self.f).sum()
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
}

/// Iterator returned by [`ParallelIterator::map`].
pub struct Map<P, F> {
    base: P,
    f: F,
}

impl<T, P: ParallelIterator, F: Fn(P::Item) -> T + Clone + Send + Sync> ParallelIterator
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

impl IntoParallelIterator for Range<usize> {
    type Item = usize;
    type Iter = ParIter<Range<usize>>;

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
    fn par_chunks(&self, chunk_size: usize) -> Chunks<'_, T>;
}

impl<T: Sync> ParallelSlice<T> for [T] {
    fn par_iter(&self) -> ParIter<std::slice::Iter<'_, T>> {
        self.iter().into()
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
    fn par_iter_mut(&mut self) -> ParIter<std::slice::IterMut<'_, T>>;

    /// Return a parallel iterator over `chunk_size` elements at a time.
    ///
    /// Panics if `chunk_size` is zero.
    fn par_chunks_mut(&mut self, chunk_size: usize) -> ChunksMut<'_, T>;
}

impl<T: Send> ParallelSliceMut<T> for [T] {
    fn par_iter_mut(&mut self) -> ParIter<std::slice::IterMut<'_, T>> {
        self.iter_mut().into()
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

    use rten_base::iter::SplitIterator;

    use super::{IntoParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};
    use crate::par_iter::ParIter;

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

    // An iterator whose reported length is longer than the number of items
    // it yields.
    struct WrongLen(std::ops::Range<usize>);

    impl Iterator for WrongLen {
        type Item = usize;

        fn next(&mut self) -> Option<usize> {
            self.0.next()
        }

        fn size_hint(&self) -> (usize, Option<usize>) {
            let len = self.0.len() + 2;
            (len, Some(len))
        }
    }

    impl ExactSizeIterator for WrongLen {}

    impl SplitIterator for WrongLen {
        fn split_at(self, index: usize) -> (Self, Self) {
            let mid = (self.0.start + index).min(self.0.end);
            (WrongLen(self.0.start..mid), WrongLen(mid..self.0.end))
        }
    }

    #[test]
    #[should_panic(expected = "iterator yielded fewer items than its length")]
    fn test_collect_vec_wrong_len() {
        ParIter::from(WrongLen(0..8)).collect_vec();
    }

    #[test]
    fn test_collect_into_vec() {
        let vec = vec![42; 5];
        let items = (0..3).into_par_iter().collect_into_vec(vec);
        assert_eq!(items, [0, 1, 2]);
    }
}
