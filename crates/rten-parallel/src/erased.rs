//! Parallel iteration with type-erased splitting.
//!
//! Rayon's machinery for splitting work and scheduling jobs is generic over
//! the iterator and closure types, so each parallel loop instantiates its own
//! copy. [`ErasedForEach::for_each_erased`] instead drives the loop via a
//! non-generic function, so that only the code which processes each chunk of
//! items is instantiated per call site.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::iter::IndexedParallelIterator;
use rayon::iter::plumbing::{Producer, ProducerCallback};

/// Type-erased Rayon [`Producer`] combined with the function to call for each
/// item.
///
/// Producers are split into new values on the stack of the generic
/// [`DynProducer::split_and_join`] method, which then passes references to the
/// halves to the non-generic [`join`] function. This avoids allocating for
/// each split.
trait DynProducer: Send {
    fn len(&self) -> usize;

    /// Split the producer at `index` and process both halves in parallel.
    ///
    /// Returns the sum of results for both halves.
    fn split_and_join(&mut self, index: usize, splitter: Splitter) -> usize;

    /// Process all items in the producer and return the sum of results.
    fn run(&mut self) -> usize;
}

struct ErasedProducer<'a, P, F> {
    // This is an `Option` so that it can be taken by value by methods which
    // receive `&mut self`. It is `None` only after being taken.
    producer: Option<P>,
    len: usize,
    f: &'a F,
}

impl<'a, P, F> ErasedProducer<'a, P, F> {
    fn new(producer: P, len: usize, f: &'a F) -> Self {
        Self {
            producer: Some(producer),
            len,
            f,
        }
    }
}

impl<P, F> DynProducer for ErasedProducer<'_, P, F>
where
    P: Producer,
    F: Fn(P::Item) -> usize + Sync,
{
    fn len(&self) -> usize {
        self.len
    }

    fn split_and_join(&mut self, index: usize, splitter: Splitter) -> usize {
        let (left, right) = self.producer.take().unwrap().split_at(index);
        let mut left = ErasedProducer::new(left, index, self.f);
        let mut right = ErasedProducer::new(right, self.len - index, self.f);
        join(&mut left, &mut right, splitter)
    }

    fn run(&mut self) -> usize {
        self.producer.take().unwrap().into_iter().map(self.f).sum()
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
        let mut splits = rayon::current_num_threads();
        let min_splits = len / max.max(1);
        if min_splits > splits {
            splits = min_splits;
        }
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
            self.splits = rayon::current_num_threads().max(self.splits / 2);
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
    let (left_sum, right_sum) = rayon::join_context(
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

struct Callback<'a, F> {
    len: usize,
    f: &'a F,
}

impl<T, F: Fn(T) -> usize + Sync> ProducerCallback<T> for Callback<'_, F> {
    type Output = usize;

    fn callback<P: Producer<Item = T>>(self, producer: P) -> usize {
        let splitter = Splitter::new(self.len, producer.min_len(), producer.max_len());
        let mut producer = ErasedProducer::new(producer, self.len, self.f);
        drive(&mut producer, splitter, false)
    }
}

/// Extension trait for Rayon's [`IndexedParallelIterator`] which provides a
/// `for_each` variant that generates less code.
pub trait ErasedForEach: IndexedParallelIterator {
    /// Call `f` for each item in parallel.
    ///
    /// This is equivalent to [`ParallelIterator::for_each`](rayon::iter::ParallelIterator::for_each)
    /// but uses a shared, non-generic implementation of work splitting and
    /// scheduling. This adds a small overhead (a dynamic call) for each split,
    /// which is negligible unless items are very cheap.
    fn for_each_erased<F: Fn(Self::Item) + Sync + Send>(self, f: F) {
        self.map_sum_erased(|item| {
            f(item);
            0
        });
    }

    /// Call a fallible function `f` for each item in parallel.
    ///
    /// This is equivalent to [`ParallelIterator::try_for_each`](rayon::iter::ParallelIterator::try_for_each)
    /// for functions that return `Result<(), E>`, with the same code size
    /// benefits as [`for_each_erased`](Self::for_each_erased). After an error
    /// occurs, `f` is not called for any items not yet started, and one of
    /// the errors is returned.
    fn try_for_each_erased<E: Send, F: Fn(Self::Item) -> Result<(), E> + Sync + Send>(
        self,
        f: F,
    ) -> Result<(), E> {
        let failed = AtomicBool::new(false);
        let error = Mutex::new(None);
        self.for_each_erased(|item| {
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
    ///
    /// This is equivalent to `self.map(f).sum::<usize>()`, with the same
    /// code size benefits as [`for_each_erased`](Self::for_each_erased).
    fn map_sum_erased<F: Fn(Self::Item) -> usize + Sync + Send>(self, f: F) -> usize {
        let len = self.len();
        self.with_producer(Callback { len, f: &f })
    }
}

impl<I: IndexedParallelIterator> ErasedForEach for I {}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use rayon::prelude::*;

    use super::ErasedForEach;

    #[test]
    fn test_for_each_erased() {
        for len in [0, 1, 2, 7, 100, 1000] {
            let mut data: Vec<usize> = vec![0; len];
            let sum = AtomicUsize::new(0);
            data.par_iter_mut()
                .enumerate()
                .zip(0..len)
                .for_each_erased(|((i, x), j)| {
                    assert_eq!(i, j);
                    *x = i * 2;
                    sum.fetch_add(i, Ordering::SeqCst);
                });
            assert!(data.iter().enumerate().all(|(i, x)| *x == i * 2));
            assert_eq!(sum.load(Ordering::SeqCst), (0..len).sum::<usize>());
        }
    }

    #[test]
    fn test_map_sum_erased() {
        for len in [0, 1, 7, 1000] {
            let sum = (0..len).into_par_iter().map_sum_erased(|x| x * 2);
            assert_eq!(sum, (0..len).map(|x| x * 2).sum::<usize>());
        }
    }

    #[test]
    fn test_try_for_each_erased() {
        let count = AtomicUsize::new(0);
        let result: Result<(), usize> = (0..1000).into_par_iter().try_for_each_erased(|_x| {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });
        assert_eq!(result, Ok(()));
        assert_eq!(count.load(Ordering::SeqCst), 1000);

        let result = (0..1000)
            .into_par_iter()
            .try_for_each_erased(|x| if x % 100 == 99 { Err(x) } else { Ok(()) });
        assert!(matches!(result, Err(x) if x % 100 == 99));
    }

    #[test]
    fn test_for_each_erased_min_len() {
        let count = AtomicUsize::new(0);
        (0..1000)
            .into_par_iter()
            .with_min_len(100)
            .for_each_erased(|_| {
                count.fetch_add(1, Ordering::SeqCst);
            });
        assert_eq!(count.load(Ordering::SeqCst), 1000);
    }
}

#[cfg(test)]
mod bench {
    use std::hint::black_box;
    use std::time::Instant;

    use rayon::prelude::*;

    use super::ErasedForEach;

    // Compare overhead of Rayon's `for_each` with `for_each_erased`.
    #[test]
    #[ignore]
    fn bench_for_each_erased() {
        // (number of items, work per item)
        let configs = [(8, 10), (64, 10), (64, 1000), (1024, 100), (16384, 10)];
        for (len, work) in configs {
            let mut data = vec![0u64; len];
            let iters = (2_000_000 / (len * work).max(1)).clamp(200, 20_000);

            let item = |(i, x): (usize, &mut u64)| {
                let mut acc = i as u64;
                for k in 0..work {
                    acc = black_box(acc.wrapping_mul(31).wrapping_add(k as u64));
                }
                *x = acc;
            };

            for round in 0..3 {
                let start = Instant::now();
                for _ in 0..iters {
                    data.par_iter_mut().enumerate().for_each(item);
                }
                let rayon_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;

                let start = Instant::now();
                for _ in 0..iters {
                    data.par_iter_mut().enumerate().for_each_erased(item);
                }
                let erased_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;

                println!(
                    "len {len:5} work {work:4} round {round}: rayon {rayon_us:8.2}us erased {erased_us:8.2}us ratio {:.3}",
                    erased_us / rayon_us
                );
            }
        }
    }
}
