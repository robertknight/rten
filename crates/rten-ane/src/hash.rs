//! Computes hashes of data, for use as cache keys.

use std::ffi::{c_int, c_uchar, c_void};
use std::io::{self, Write};

/// State of a hash. This matches `CC_SHA256_CTX` in macOS's `CommonDigest.h`.
#[repr(C)]
#[derive(Default)]
struct Context {
    count: [u32; 2],
    hash: [u32; 8],
    buffer: [u32; 16],
}

const DIGEST_LEN: usize = 32;

// These functions are in macOS's system library, which is always linked. They always
// return one.
unsafe extern "C" {
    fn CC_SHA256_Init(context: *mut Context) -> c_int;
    fn CC_SHA256_Update(context: *mut Context, data: *const c_void, len: u32) -> c_int;
    fn CC_SHA256_Final(digest: *mut c_uchar, context: *mut Context) -> c_int;
}

/// Computes the SHA-256 hash of the data which is written to it.
pub struct Sha256(Context);

impl Sha256 {
    pub fn new() -> Self {
        let mut context = Context::default();
        // Safety: `context` has the expected type.
        unsafe { CC_SHA256_Init(&mut context) };
        Sha256(context)
    }

    /// Return the hash of all data written so far, as a hexadecimal string.
    pub fn finish(mut self) -> String {
        let mut digest = [0; DIGEST_LEN];
        // Safety: `digest` has the expected size and the context is initialized.
        unsafe { CC_SHA256_Final(digest.as_mut_ptr(), &mut self.0) };
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Write for Sha256 {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
        // Safety: `data` contains at least `len` bytes and the context is initialized.
        unsafe { CC_SHA256_Update(&mut self.0, data.as_ptr().cast(), len) };
        Ok(len as usize)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::Sha256;

    #[test]
    fn test_sha256() {
        let mut hash = Sha256::new();
        hash.write_all(b"a").unwrap();
        hash.write_all(b"bc").unwrap();
        assert_eq!(
            hash.finish(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
