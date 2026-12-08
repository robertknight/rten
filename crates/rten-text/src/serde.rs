//! Internal utilities related to serde deserialization.

use std::borrow::Cow;

use serde::Deserializer;

/// Decode base64 text using the standard alphabet (RFC 4648), with optional
/// padding.
///
/// Returns `None` if the text contains characters outside the alphabet.
pub fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let sextet = |ch: u8| match ch {
        b'A'..=b'Z' => Some(ch - b'A'),
        b'a'..=b'z' => Some(ch - b'a' + 26),
        b'0'..=b'9' => Some(ch - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    };

    let text = text.trim_end_matches('=');
    let mut bytes = Vec::with_capacity(text.len() * 3 / 4);
    let mut acc = 0u32;
    let mut n_bits = 0;
    for ch in text.bytes() {
        acc = (acc << 6) | sextet(ch)? as u32;
        n_bits += 6;
        if n_bits >= 8 {
            n_bits -= 8;
            bytes.push((acc >> n_bits) as u8);
        }
    }
    Some(bytes)
}

/// A wrapper around [`Cow<str>`] which implements [`serde::Deserialize`] as
/// expected.
///
/// By default serde_json will always allocate when deserializing into a
/// `Cow<str>`, instead of borrowing where possible.
///
/// Code based on https://github.com/GnomedDev/serde_cow. See also
/// https://users.rust-lang.org/t/cow-serde-json/72359.
#[derive(Clone, Debug, PartialEq)]
pub struct CowStr<'de>(pub Cow<'de, str>);

impl<'de> AsRef<str> for CowStr<'de> {
    fn as_ref(&self) -> &str {
        self.0.as_ref()
    }
}

impl serde::Serialize for CowStr<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> serde::Deserialize<'de> for CowStr<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_string(CowStrVisitor)
    }
}

struct CowStrVisitor;

impl<'de> serde::de::Visitor<'de> for CowStrVisitor {
    type Value = CowStr<'de>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a string")
    }

    fn visit_borrowed_str<E>(self, val: &'de str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(CowStr(Cow::Borrowed(val)))
    }

    fn visit_str<E>(self, val: &str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        self.visit_string(val.into())
    }

    fn visit_string<E>(self, val: String) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(CowStr(Cow::Owned(val)))
    }
}

#[cfg(test)]
mod tests {
    use super::decode_base64;

    #[test]
    fn test_decode_base64() {
        assert_eq!(decode_base64("").unwrap(), b"");
        assert_eq!(decode_base64("Zg==").unwrap(), b"f");
        assert_eq!(decode_base64("Zm8=").unwrap(), b"fo");
        assert_eq!(decode_base64("Zm9v").unwrap(), b"foo");
        assert_eq!(decode_base64("Zm9vYg").unwrap(), b"foob");
        assert_eq!(decode_base64("+/+/").unwrap(), [0xfb, 0xff, 0xbf]);
        assert_eq!(decode_base64("Zm9v!"), None);
    }
}
