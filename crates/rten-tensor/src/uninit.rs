//! Safe functions for initializing slices of uninitialized values.
//!
//! Each function initializes every element of a `&mut [MaybeUninit<T>]` and
//! returns the same slice as a `&mut [T]`. The returned slice serves as proof
//! that the elements have been initialized, which
//! [`TensorBase::init_with`](crate::TensorBase::init_with) can use to convert
//! an uninitialized tensor into an initialized one.

use std::mem::MaybeUninit;

use crate::AsView;
use crate::assume_init::AssumeInit;

/// Return true if `init` is the initialized version of a slice with a given
/// start pointer and length.
///
/// A non-empty slice that passes this test must have been derived from the
/// original slice, since safe code cannot otherwise obtain a mutable
/// reference to the same memory. This does not hold for zero-sized types, so
/// these are rejected at compile time.
pub(crate) fn is_init_of<T>(init: &[T], ptr: *const MaybeUninit<T>, len: usize) -> bool {
    const { assert!(size_of::<T>() != 0) };
    std::ptr::eq(init.as_ptr(), ptr as *const T) && init.len() == len
}

/// Initialize every element of `dst` with `value`.
pub fn fill<T: Copy>(dst: &mut [MaybeUninit<T>], value: T) -> &mut [T] {
    dst.fill(MaybeUninit::new(value));
    // Safety: All elements were initialized by `fill`.
    unsafe { dst.assume_init() }
}

/// Initialize every element of `dst` by applying `f` to the corresponding
/// element of `src`.
///
/// Panics if `src` and `dst` have different lengths.
pub fn init_from_map<'a, T, U, F: FnMut(&U) -> T>(
    dst: &'a mut [MaybeUninit<T>],
    src: &[U],
    mut f: F,
) -> &'a mut [T] {
    assert!(src.len() == dst.len(), "slice lengths differ");
    for (y, x) in dst.iter_mut().zip(src) {
        y.write(f(x));
    }
    // Safety: The loop above initialized all `dst.len()` elements.
    unsafe { dst.assume_init() }
}

/// Initialize `dst` with each element of `src` repeated `repeats` times.
///
/// Panics if `dst.len()` is not equal to `src.len() * repeats`.
pub fn init_from_repeated<'a, T: Copy>(
    dst: &'a mut [MaybeUninit<T>],
    src: &[T],
    repeats: usize,
) -> &'a mut [T] {
    assert!(
        src.len().checked_mul(repeats) == Some(dst.len()),
        "slice lengths differ"
    );
    if repeats > 0 {
        for (run, x) in dst.chunks_exact_mut(repeats).zip(src) {
            run.fill(MaybeUninit::new(*x));
        }
    }
    // Safety: The loop above initialized all `src.len() * repeats` elements.
    unsafe { dst.assume_init() }
}

/// Utility for initializing a slice incrementally, from start to end.
pub struct Writer<'a, T> {
    buf: &'a mut [MaybeUninit<T>],
    n_init: usize,
}

impl<'a, T> Writer<'a, T> {
    /// Create a writer which initializes the elements of `buf`.
    pub fn new(buf: &'a mut [MaybeUninit<T>]) -> Self {
        Writer { buf, n_init: 0 }
    }

    /// Initialize the next `n` elements with `value`.
    ///
    /// Panics if there are fewer than `n` elements remaining.
    pub fn fill(&mut self, n: usize, value: T)
    where
        T: Copy,
    {
        self.buf[self.n_init..][..n].fill(MaybeUninit::new(value));
        self.n_init += n;
    }

    /// Initialize the next `src.len()` elements with a copy of `src`.
    ///
    /// Panics if there are fewer than `src.len()` elements remaining.
    pub fn copy_from_slice(&mut self, src: &[T])
    where
        T: Copy,
    {
        self.buf[self.n_init..][..src.len()].write_copy_of_slice(src);
        self.n_init += src.len();
    }

    /// Initialize the next `src.len()` elements with a copy of the elements of
    /// `src`, in logical order.
    ///
    /// Panics if there are fewer than `src.len()` elements remaining.
    pub fn copy_from_view<V: AsView<Elem = T>>(&mut self, src: &V)
    where
        T: Copy,
    {
        let len = src.len();
        src.copy_into_slice(&mut self.buf[self.n_init..][..len]);
        self.n_init += len;
    }

    /// Initialize the next elements with items from `src`.
    ///
    /// This stops when either `src` is exhausted or there are no elements
    /// remaining.
    pub fn extend<I: IntoIterator<Item = T>>(&mut self, src: I) {
        let n_init = &mut self.n_init;
        self.buf[*n_init..].iter_mut().zip(src).for_each(|(y, x)| {
            y.write(x);
            *n_init += 1;
        });
    }

    /// Return the initialized slice.
    ///
    /// Panics if not all elements have been initialized.
    pub fn finish(self) -> &'a mut [T] {
        assert!(
            self.n_init == self.buf.len(),
            "slice was not fully initialized"
        );
        // Safety: All elements of `buf` have been initialized.
        unsafe { self.buf.assume_init() }
    }
}

/// Initialize `dst` in chunks of `chunk_len` elements.
///
/// `init` is called with the index of each chunk and the chunk to initialize.
/// It must return the initialized chunk. The last chunk may be shorter than
/// `chunk_len`.
///
/// Panics if `chunk_len` is zero or `init` returns a slice other than the
/// chunk it was given.
pub fn init_chunks<T, F>(dst: &mut [MaybeUninit<T>], chunk_len: usize, mut init: F) -> &mut [T]
where
    F: for<'a> FnMut(usize, &'a mut [MaybeUninit<T>]) -> &'a mut [T],
{
    for (i, chunk) in dst.chunks_mut(chunk_len).enumerate() {
        let (ptr, len) = (chunk.as_ptr(), chunk.len());
        let chunk = init(i, chunk);
        assert!(is_init_of(chunk, ptr, len), "chunk was not initialized");
    }
    // Safety: `init` returned the initialized version of every chunk.
    unsafe { dst.assume_init() }
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;

    use super::{Writer, fill, init_chunks, init_from_map, init_from_repeated};

    use crate::{AsView, NdTensor};

    fn uninit_buf<const N: usize>() -> [MaybeUninit<i32>; N] {
        [MaybeUninit::uninit(); N]
    }

    #[test]
    fn test_fill() {
        let mut buf = uninit_buf::<3>();
        assert_eq!(fill(&mut buf, 7), [7, 7, 7]);
    }

    #[test]
    fn test_init_from_map() {
        let mut buf = uninit_buf::<3>();
        assert_eq!(init_from_map(&mut buf, &[1, 2, 3], |x| x * 2), [2, 4, 6]);
    }

    #[test]
    #[should_panic(expected = "slice lengths differ")]
    fn test_init_from_map_length_mismatch() {
        let mut buf = uninit_buf::<3>();
        init_from_map(&mut buf, &[1, 2], |x| x * 2);
    }

    #[test]
    fn test_init_from_repeated() {
        let mut buf = uninit_buf::<6>();
        assert_eq!(
            init_from_repeated(&mut buf, &[1, 2, 3], 2),
            [1, 1, 2, 2, 3, 3]
        );

        let mut buf = uninit_buf::<0>();
        assert_eq!(init_from_repeated(&mut buf, &[1, 2, 3], 0), [0i32; 0]);
    }

    #[test]
    #[should_panic(expected = "slice lengths differ")]
    fn test_init_from_repeated_length_mismatch() {
        let mut buf = uninit_buf::<5>();
        init_from_repeated(&mut buf, &[1, 2, 3], 2);
    }

    #[test]
    fn test_writer() {
        let mut buf = uninit_buf::<8>();
        let mut writer = Writer::new(&mut buf);

        writer.fill(2, 1);
        writer.copy_from_slice(&[2, 3]);
        writer.extend([4, 5]);
        writer.copy_from_view(&NdTensor::from([[6]]).transposed());

        // `extend` stops when the slice is full.
        writer.extend(7..);

        assert_eq!(writer.finish(), [1, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    #[should_panic(expected = "slice was not fully initialized")]
    fn test_writer_partial_init() {
        let mut buf = uninit_buf::<3>();
        let mut writer = Writer::new(&mut buf);
        writer.fill(2, 0);
        writer.finish();
    }

    #[test]
    #[should_panic]
    fn test_writer_overflow() {
        let mut buf = uninit_buf::<3>();
        let mut writer = Writer::new(&mut buf);
        writer.fill(4, 0);
    }

    #[test]
    fn test_init_chunks() {
        let mut buf = uninit_buf::<5>();
        let init = init_chunks(&mut buf, 2, |i, chunk| fill(chunk, i as i32));
        assert_eq!(init, [0, 0, 1, 1, 2]);
    }

    #[test]
    #[should_panic(expected = "chunk was not initialized")]
    fn test_init_chunks_partial_init() {
        let mut buf = uninit_buf::<4>();
        init_chunks(&mut buf, 2, |_, chunk| fill(&mut chunk[..1], 0));
    }

    #[test]
    #[should_panic(expected = "chunk was not initialized")]
    fn test_init_chunks_other_slice() {
        let mut buf = uninit_buf::<4>();
        init_chunks(&mut buf, 2, |_, _| Vec::leak(vec![0, 0]));
    }
}
