//! Names which are used in the source of kernels.

use std::fmt;

/// A name for a function, type or variable in the source of kernels.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Identifier(&'static str);

impl Identifier {
    /// Create an identifier. Use this in a `const` context to check names when they are compiled.
    ///
    /// Panics unless `name` consists of ASCII letters, digits and underscores, and doesn't start
    /// with a digit. This doesn't check for keywords, which are different in each language.
    pub const fn new(name: &'static str) -> Identifier {
        assert!(is_valid(name), "name is not a valid identifier");
        Identifier(name)
    }

    pub(crate) const fn as_str(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for Identifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

const fn is_valid(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes[0].is_ascii_digit() {
        return false;
    }
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphanumeric() && bytes[i] != b'_' {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::is_valid;

    #[test]
    fn test_is_valid() {
        for name in ["a", "_", "row_len", "MatMulParams", "x2"] {
            assert!(is_valid(name), "{name}");
        }
        for name in ["", "2x", "r#type", "a b", "a;", "a\n", "a-b", "é"] {
            assert!(!is_valid(name), "{name}");
        }
    }
}
