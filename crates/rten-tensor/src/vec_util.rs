/// Append an element to a `Vec` if there is spare capacity, or return the
/// element as an error otherwise.
///
/// Initializing a `Vec` by allocating it once and then using this function is
/// faster than using `Vec::push`, because this function cannot reallocate.
///
/// This is a copy of the unstable `Vec::push_within_capacity` method. It can be
/// replaced with that method once it is stabilized.
#[inline]
pub fn push_within_capacity<T>(vec: &mut Vec<T>, value: T) -> Result<&mut T, T> {
    let len = vec.len();
    if len == vec.capacity() {
        return Err(value);
    }

    // Safety: `len < capacity`, so the slot at `len` is within the allocation
    // and uninitialized.
    unsafe {
        let end = vec.as_mut_ptr().add(len);
        end.write(value);
        vec.set_len(len + 1);
        Ok(&mut *end)
    }
}

#[cfg(test)]
mod tests {
    use super::push_within_capacity;

    #[test]
    fn test_push_within_capacity() {
        let mut vec = Vec::with_capacity(3);
        vec.push(1);

        assert_eq!(push_within_capacity(&mut vec, 2), Ok(&mut 2));
        assert_eq!(push_within_capacity(&mut vec, 3), Ok(&mut 3));
        assert_eq!(push_within_capacity(&mut vec, 4), Err(4));
        assert_eq!(vec, [1, 2, 3]);
    }
}
