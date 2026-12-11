//! Slice-related traits.

use rayon::prelude::*;
use rayon::slice::{Chunks, ChunksMut};

/// Variants of Rayon's [`par_chunks`](ParallelSlice::par_chunks) and
/// [`par_chunks_mut`](ParallelSliceMut::par_chunks_mut) which return `None`
/// instead of panicking if the chunk size is zero.
///
/// This is the parallel counterpart to [`rten_base::slice::TryChunks`].
pub trait TryParChunks<T> {
    /// Return a parallel iterator over `chunk_size` elements of the slice at a
    /// time, or `None` if `chunk_size` is zero.
    ///
    /// See [`ParallelSlice::par_chunks`].
    fn try_par_chunks(&self, chunk_size: usize) -> Option<Chunks<'_, T>>
    where
        T: Sync;

    /// Return a parallel iterator over `chunk_size` elements of the slice at a
    /// time, or `None` if `chunk_size` is zero.
    ///
    /// See [`ParallelSliceMut::par_chunks_mut`].
    fn try_par_chunks_mut(&mut self, chunk_size: usize) -> Option<ChunksMut<'_, T>>
    where
        T: Send;
}

impl<T> TryParChunks<T> for [T] {
    fn try_par_chunks(&self, chunk_size: usize) -> Option<Chunks<'_, T>>
    where
        T: Sync,
    {
        (chunk_size > 0).then(|| self.par_chunks(chunk_size))
    }

    fn try_par_chunks_mut(&mut self, chunk_size: usize) -> Option<ChunksMut<'_, T>>
    where
        T: Send,
    {
        (chunk_size > 0).then(|| self.par_chunks_mut(chunk_size))
    }
}

#[cfg(test)]
mod tests {
    use rayon::prelude::*;

    use super::TryParChunks;

    #[test]
    fn test_try_par_chunks() {
        let mut data = [1, 2, 3, 4, 5];

        let chunks: Vec<_> = data.try_par_chunks(2).unwrap().collect();
        assert_eq!(chunks, [&[1, 2][..], &[3, 4], &[5]]);
        assert!(data.try_par_chunks(0).is_none());

        data.try_par_chunks_mut(2)
            .unwrap()
            .for_each(|chunk| chunk[0] = 0);
        assert_eq!(data, [0, 2, 0, 4, 0]);
        assert!(data.try_par_chunks_mut(0).is_none());
    }
}
