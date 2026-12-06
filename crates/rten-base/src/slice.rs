//! Slice-related traits.

use std::slice::{Chunks, ChunksMut};

/// Variants of [`slice::chunks`] and [`slice::chunks_mut`] which return `None`
/// instead of panicking if the chunk size is zero.
pub trait TryChunks<T> {
    /// Return an iterator over `chunk_size` elements of the slice at a time,
    /// or `None` if `chunk_size` is zero.
    ///
    /// See [`slice::chunks`].
    fn try_chunks(&self, chunk_size: usize) -> Option<Chunks<'_, T>>;

    /// Return an iterator over `chunk_size` elements of the slice at a time,
    /// or `None` if `chunk_size` is zero.
    ///
    /// See [`slice::chunks_mut`].
    fn try_chunks_mut(&mut self, chunk_size: usize) -> Option<ChunksMut<'_, T>>;
}

impl<T> TryChunks<T> for [T] {
    fn try_chunks(&self, chunk_size: usize) -> Option<Chunks<'_, T>> {
        (chunk_size > 0).then(|| self.chunks(chunk_size))
    }

    fn try_chunks_mut(&mut self, chunk_size: usize) -> Option<ChunksMut<'_, T>> {
        (chunk_size > 0).then(|| self.chunks_mut(chunk_size))
    }
}

#[cfg(test)]
mod tests {
    use super::TryChunks;

    #[test]
    fn test_try_chunks() {
        let mut data = [1, 2, 3, 4, 5];

        let chunks: Vec<_> = data.try_chunks(2).unwrap().collect();
        assert_eq!(chunks, [&[1, 2][..], &[3, 4], &[5]]);
        assert!(data.try_chunks(0).is_none());

        for chunk in data.try_chunks_mut(2).unwrap() {
            chunk[0] = 0;
        }
        assert_eq!(data, [0, 2, 0, 4, 0]);
        assert!(data.try_chunks_mut(0).is_none());
    }
}
