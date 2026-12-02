//! Traits and types for reading primitive values in Protocol Buffers messages.

use std::borrow::Cow;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read, Seek, SeekFrom};

use crate::protobuf::errors::{ErrorKind, ProtobufError};
use crate::protobuf::varint::read_varint;

/// Specifies the types produced when reading certain types of message field.
///
/// This determines whether the reader produces owned types (`String`, `Vec`),
/// slices (`&str`, `&[u8]`) or something else.
///
/// See [`ReadValue::Types`].
pub trait FieldTypes {
    /// Type produced when reading string fields.
    type String: AsRef<str>;

    /// Type produced when reading bytes fields.
    type Bytes: AsRef<[u8]>;
}

/// Implementation of [`FieldTypes`] that uses owned types.
pub struct OwnedValues;

impl FieldTypes for OwnedValues {
    type String = String;
    type Bytes = Vec<u8>;
}

/// Trait for reading primitive values from a Protocol Buffers message.
///
/// The basic building block of Protocol Buffers messages are primitives that
/// can be one of 4 types: variable-length integer (varints), 32-bit value,
/// 64-bit value or a variable-length sequence of bytes. Strings are represented
/// as sequences of UTF-8 bytes and embedded messages are also sequences of bytes.
///
/// This trait provides methods to read these primitives, or skip over
/// variable-sized fields. It also provides a [`position`](ReadValue::position)
/// method which allows the caller to determine when the end of an embedded
/// message has been reached. The types used to represent variable-length fields
/// are specified via the `Types` associated type.
pub trait ReadValue {
    /// Collection of types used for fields that are read.
    type Types: FieldTypes;

    /// Read a 4-byte little-endian value as an i32.
    fn read_i32(&mut self) -> Result<i32, ProtobufError>;

    /// Read a 4-byte little-endian value as an i64.
    fn read_i64(&mut self) -> Result<i64, ProtobufError>;

    /// Read an LEB128-encoded varint.
    ///
    /// See <https://protobuf.dev/programming-guides/encoding/#varints> for
    /// details.
    ///
    /// Implementations will usually delegate to
    /// [`read_varint](crate::protobuf::varint::read_varint).
    fn read_varint(&mut self) -> Result<u64, ProtobufError>;

    /// Read the value of a `bytes` field.
    fn read_bytes(
        &mut self,
        len: usize,
    ) -> Result<<Self::Types as FieldTypes>::Bytes, ProtobufError>;

    /// Read a string encoded as `len` bytes of UTF-8.
    fn read_string(
        &mut self,
        len: usize,
    ) -> Result<<Self::Types as FieldTypes>::String, ProtobufError>;

    /// Skip over `len` bytes.
    fn skip(&mut self, len: usize) -> Result<(), ProtobufError>;

    /// Return the current position of the reader.
    fn position(&self) -> u64;
}

/// A Protocol Buffers primitive reader that returns owned values.
///
/// This implements the [`ReadValue`] trait and returns `Vec` when reading a
/// bytes field, `String` for strings fields and so on.
#[derive(Default)]
pub struct ValueReader<R> {
    inner: R,
}

impl<R: BufRead + Seek + Position> ValueReader<R> {
    /// Create a value reader from an underlying file or buffer.
    ///
    /// See [`from_buf`](Self::from_buf) and [`from_file`](Self::from_file)
    /// for convenient wrappers for this which create readers from byte buffers
    /// and files.
    pub fn new(inner: R) -> Self {
        Self { inner }
    }
}

impl<T: AsRef<[u8]>> ValueReader<Cursor<T>> {
    /// Convenience method that creates a reader from a byte buffer.
    pub fn from_buf(buf: T) -> Self {
        Self::new(Cursor::new(buf))
    }
}

impl ValueReader<ReadPos<BufReader<File>>> {
    /// Convenience method that creates a reader from a file.
    pub fn from_file(file: File) -> Self {
        Self::new(ReadPos::new(BufReader::new(file)))
    }
}

impl<R: BufRead + Seek + Position> ReadValue for ValueReader<R> {
    type Types = OwnedValues;

    fn read_i32(&mut self) -> Result<i32, ProtobufError> {
        let mut buf = [0; 4];
        self.inner.read_exact(&mut buf)?;
        Ok(i32::from_le_bytes(buf))
    }

    fn read_i64(&mut self) -> Result<i64, ProtobufError> {
        let mut buf = [0; 8];
        self.inner.read_exact(&mut buf)?;
        Ok(i64::from_le_bytes(buf))
    }

    fn read_varint(&mut self) -> Result<u64, ProtobufError> {
        let value = read_varint(&mut self.inner)?;
        Ok(value)
    }

    fn read_bytes(
        &mut self,
        len: usize,
    ) -> Result<<Self::Types as FieldTypes>::Bytes, ProtobufError> {
        let mut buf = vec![0; len];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn read_string(
        &mut self,
        len: usize,
    ) -> Result<<Self::Types as FieldTypes>::String, ProtobufError> {
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes).map_err(|_| ProtobufError::new(ErrorKind::InvalidUtf8))
    }

    fn skip(&mut self, len: usize) -> Result<(), ProtobufError> {
        self.inner.seek_relative(len as i64)?;
        Ok(())
    }

    fn position(&self) -> u64 {
        self.inner.position()
    }
}

/// Trait for readers that can report their current position cheaply.
///
/// This can be implemented for any reader using [`ReadPos`].
pub trait Position {
    fn position(&self) -> u64;
}

impl<T> Position for Cursor<T> {
    fn position(&self) -> u64 {
        Cursor::position(self)
    }
}

/// Reader adapter that tracks the current read position.
pub struct ReadPos<R: Read> {
    inner: R,
    pos: u64,
}

impl<R: Read + Seek> ReadPos<R> {
    /// Create a new `ReadPos` that wraps a reader.
    pub fn new(inner: R) -> Self {
        Self { inner, pos: 0 }
    }

    /// Return the wrapped reader.
    pub fn into_inner(self) -> R {
        self.inner
    }
}

impl<R: Read> Read for ReadPos<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n_read = self.inner.read(buf)?;
        self.pos += n_read as u64;
        Ok(n_read)
    }
}

impl<R: Read + Seek> Seek for ReadPos<R> {
    fn seek(&mut self, seek: SeekFrom) -> std::io::Result<u64> {
        match seek {
            SeekFrom::Current(offset) => {
                self.inner.seek_relative(offset)?;
                self.pos = (self.pos as i64 + offset) as u64;
                Ok(self.pos)
            }
            SeekFrom::Start(_) | SeekFrom::End(_) => {
                self.inner.seek(seek)?;
                self.pos = self.inner.stream_position()?;
                Ok(self.pos)
            }
        }
    }

    // It is important to implement `seek_relative` here in order to delegate
    // to `seek_relative` on the underlying reader. This is much more efficient
    // for `BufReader`.
    fn seek_relative(&mut self, offset: i64) -> std::io::Result<()> {
        self.inner.seek_relative(offset)?;
        self.pos = (self.pos as i64 + offset) as u64;
        Ok(())
    }
}

impl<R: BufRead> BufRead for ReadPos<R> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        self.inner.fill_buf()
    }

    fn consume(&mut self, amount: usize) {
        self.inner.consume(amount);
        self.pos += amount as u64;
    }
}

impl<R: BufRead> Position for ReadPos<R> {
    fn position(&self) -> u64 {
        self.pos
    }
}

/// Protocol Buffers value reader for a file or a buffer.
///
/// Using one type for both sources, instead of a generic parameter, means that
/// message decoding code is only compiled once. Values are read from a slice
/// which is either the whole input buffer, or a chunk of the file. The file is
/// only read from when the slice has been used up.
pub struct FileOrBuf<'a> {
    /// The input buffer, or the buffer that file chunks are read into.
    buf: Cow<'a, [u8]>,
    /// Read position in `buf`.
    pos: usize,
    /// End of valid data in `buf`.
    end: usize,
    /// Stream offset of `buf[0]`.
    offset: u64,
    file: Option<File>,
}

impl<'a> FileOrBuf<'a> {
    /// Create a reader for a file.
    pub fn file(file: File) -> Self {
        Self::file_with_chunk_size(file, 8 * 1024)
    }

    fn file_with_chunk_size(file: File, chunk_size: usize) -> Self {
        Self {
            buf: Cow::Owned(vec![0; chunk_size]),
            pos: 0,
            end: 0,
            offset: 0,
            file: Some(file),
        }
    }

    /// Create a reader for a buffer.
    pub fn buf(buf: &'a [u8]) -> Self {
        Self {
            end: buf.len(),
            buf: Cow::Borrowed(buf),
            pos: 0,
            offset: 0,
            file: None,
        }
    }

    /// Read the next chunk of the file into `buf`.
    ///
    /// This must only be called when all buffered data has been consumed.
    #[cold]
    #[inline(never)]
    fn refill(&mut self) -> std::io::Result<()> {
        let Some(file) = &mut self.file else {
            return Ok(());
        };
        self.offset += self.pos as u64;
        self.pos = 0;
        self.end = 0;
        self.end = file.read(self.buf.to_mut())?;
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn read_varint_slow(&mut self) -> Result<u64, ProtobufError> {
        Ok(read_varint(self)?)
    }

    #[cold]
    #[inline(never)]
    fn read_exact_slow(&mut self, mut out: &mut [u8]) -> std::io::Result<()> {
        while !out.is_empty() {
            let n = self.read(out)?;
            if n == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            out = &mut out[n..];
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn skip_slow(&mut self, len: usize) -> std::io::Result<()> {
        let target = self.position().saturating_add(len as u64);
        if let Some(file) = &mut self.file {
            file.seek(SeekFrom::Start(target))?;
            self.offset = target;
            self.pos = 0;
            self.end = 0;
        } else {
            // Skipping past the end of a buffer is allowed, as with `Cursor`.
            // Subsequent reads will fail with an EOF error.
            self.offset = target - self.end as u64;
            self.pos = self.end;
        }
        Ok(())
    }
}

impl ReadValue for FileOrBuf<'_> {
    type Types = OwnedValues;

    fn read_i32(&mut self) -> Result<i32, ProtobufError> {
        let mut buf = [0; 4];
        self.read_exact(&mut buf)?;
        Ok(i32::from_le_bytes(buf))
    }

    fn read_i64(&mut self) -> Result<i64, ProtobufError> {
        let mut buf = [0; 8];
        self.read_exact(&mut buf)?;
        Ok(i64::from_le_bytes(buf))
    }

    // Decode from the buffered data without going through `fill_buf`, since
    // the refill check there makes parsing ~12% slower.
    #[inline]
    fn read_varint(&mut self) -> Result<u64, ProtobufError> {
        let mut avail = &self.buf[self.pos..self.end];
        let avail_len = avail.len();
        match read_varint(&mut avail) {
            Ok(value) => {
                self.pos += avail_len - avail.len();
                Ok(value)
            }
            // The varint may continue in the next chunk of the file.
            Err(_) if self.file.is_some() => self.read_varint_slow(),
            Err(err) => Err(err.into()),
        }
    }

    fn read_bytes(&mut self, len: usize) -> Result<Vec<u8>, ProtobufError> {
        let mut buf = vec![0; len];
        self.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn read_string(&mut self, len: usize) -> Result<String, ProtobufError> {
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes).map_err(|_| ProtobufError::new(ErrorKind::InvalidUtf8))
    }

    #[inline]
    fn skip(&mut self, len: usize) -> Result<(), ProtobufError> {
        if len <= self.end - self.pos {
            self.pos += len;
        } else {
            self.skip_slow(len)?;
        }
        Ok(())
    }

    #[inline]
    fn position(&self) -> u64 {
        self.offset + self.pos as u64
    }
}

impl Read for FileOrBuf<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        // Bypass the buffer for large reads from a file.
        if self.pos == self.end
            && out.len() >= self.buf.len()
            && let Some(file) = &mut self.file
        {
            let n = file.read(out)?;
            self.offset += n as u64;
            return Ok(n);
        }

        let avail = self.fill_buf()?;
        let n = avail.len().min(out.len());
        out[..n].copy_from_slice(&avail[..n]);
        self.pos += n;
        Ok(n)
    }

    #[inline]
    fn read_exact(&mut self, out: &mut [u8]) -> std::io::Result<()> {
        if let Some(avail) = self.buf[self.pos..self.end].get(..out.len()) {
            out.copy_from_slice(avail);
            self.pos += out.len();
            Ok(())
        } else {
            self.read_exact_slow(out)
        }
    }
}

impl BufRead for FileOrBuf<'_> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.pos >= self.end {
            self.refill()?;
        }
        Ok(&self.buf[self.pos..self.end])
    }

    fn consume(&mut self, amount: usize) {
        self.pos = (self.pos + amount).min(self.end);
    }
}

/// Wraps a [`ReadValue`] to limit the maximum offset in the stream that can
/// be read up to.
///
/// This is used for reading embedded messages for example.
pub(crate) struct LimitReader<'a, R: ReadValue> {
    inner: &'a mut R,
    end: u64,
}

impl<'a, R: ReadValue> LimitReader<'a, R> {
    /// Create a reader which reads up to `len` bytes of `inner`.
    pub fn new(inner: &'a mut R, len: u64) -> Self {
        Self {
            end: inner.position() + len,
            inner,
        }
    }

    /// Create a sub-reader which reads up to `len` bytes of this reader.
    pub fn sub_limit(&mut self, len: u64) -> LimitReader<'_, R> {
        LimitReader {
            end: self.inner.position() + len,
            inner: self.inner,
        }
    }

    fn check_has_bytes(&self, len: usize) -> Result<(), ProtobufError> {
        if self.position() + (len as u64) <= self.end {
            Ok(())
        } else {
            Err(ProtobufError::new(ErrorKind::Eof))
        }
    }
}

impl<'a, R: ReadValue> ReadValue for LimitReader<'a, R> {
    type Types = R::Types;

    fn read_i32(&mut self) -> Result<i32, ProtobufError> {
        self.check_has_bytes(4)?;
        let val = self.inner.read_i32()?;
        Ok(val)
    }

    fn read_i64(&mut self) -> Result<i64, ProtobufError> {
        self.check_has_bytes(8)?;
        let val = self.inner.read_i64()?;
        Ok(val)
    }

    fn read_varint(&mut self) -> Result<u64, ProtobufError> {
        // Varints are at least 1 byte long, and can be up to 10.
        self.check_has_bytes(1)?;
        let val = self.inner.read_varint()?;

        // Check for varint extending beyond the limit of this reader
        if self.position() > self.end {
            return Err(ProtobufError::new(ErrorKind::InvalidVarint));
        }

        Ok(val)
    }

    fn read_bytes(
        &mut self,
        len: usize,
    ) -> Result<<Self::Types as FieldTypes>::Bytes, ProtobufError> {
        self.check_has_bytes(len)?;
        let bytes = self.inner.read_bytes(len)?;
        Ok(bytes)
    }

    fn read_string(
        &mut self,
        len: usize,
    ) -> Result<<Self::Types as FieldTypes>::String, ProtobufError> {
        self.check_has_bytes(len)?;
        let string = self.inner.read_string(len)?;
        Ok(string)
    }

    fn skip(&mut self, len: usize) -> Result<(), ProtobufError> {
        self.check_has_bytes(len)?;
        self.inner.skip(len)?;
        Ok(())
    }

    fn position(&self) -> u64 {
        self.inner.position()
    }
}

#[cfg(test)]
mod tests {
    use super::{FileOrBuf, LimitReader, ReadValue, ValueReader};
    use crate::protobuf::ErrorKind;
    use crate::protobuf::varint::encode_varint_vec;

    fn test_read_value<R: ReadValue>(make_reader: impl Fn(Vec<u8>) -> R) {
        let mut buf = Vec::new();
        buf.extend((42i32).to_le_bytes());
        buf.extend((84i64).to_le_bytes());
        buf.extend(encode_varint_vec(1234));
        buf.extend([1, 2, 3, 4]);
        buf.extend("hello world".as_bytes());

        // Read each value.
        let mut reader = make_reader(buf.clone());
        assert_eq!(reader.position(), 0);

        assert_eq!(reader.read_i32().unwrap(), 42);
        assert_eq!(reader.position(), 4);

        assert_eq!(reader.read_i64().unwrap(), 84);
        assert_eq!(reader.position(), 12);

        assert_eq!(reader.read_varint().unwrap(), 1234);
        assert_eq!(reader.position(), 14);

        assert_eq!(reader.read_bytes(4).unwrap().as_ref(), [1, 2, 3, 4]);
        assert_eq!(reader.position(), 18);

        assert_eq!(reader.read_string(11).unwrap().as_ref(), "hello world");
        assert_eq!(reader.position(), 29);

        // Read buffer again, but skip over some values.
        let mut reader = make_reader(buf);
        assert_eq!(reader.read_i32().unwrap(), 42);
        assert_eq!(reader.read_i64().unwrap(), 84);
        assert_eq!(reader.read_varint().unwrap(), 1234);
        reader.skip(4).unwrap();
        assert_eq!(reader.read_string(11).unwrap().as_ref(), "hello world");
    }

    #[test]
    fn test_value_reader() {
        test_read_value(ValueReader::from_buf);
    }

    #[test]
    fn test_limit_reader() {
        let mut buf = Vec::new();
        buf.extend((42i32).to_le_bytes());
        buf.extend((84i64).to_le_bytes());
        buf.extend(encode_varint_vec(1234));
        buf.extend([1, 2, 3, 4]);
        buf.extend("hello world".as_bytes());

        let limit = buf.len();
        buf.extend(encode_varint_vec(5678));

        let mut reader = ValueReader::from_buf(buf);

        // Create a sub-reader which only reads up to `limit`.
        let mut lr = LimitReader::new(&mut reader, limit as u64);
        assert_eq!(lr.read_i32().unwrap(), 42);
        assert_eq!(lr.read_i64().unwrap(), 84);
        assert_eq!(lr.read_varint().unwrap(), 1234);
        assert_eq!(lr.read_bytes(4).unwrap(), [1, 2, 3, 4]);
        assert_eq!(lr.read_string(11).unwrap(), "hello world");

        let eof = lr.read_varint().err().unwrap();
        assert!(matches!(eof.kind(), ErrorKind::Eof));
    }

    #[test]
    fn test_limit_reader_varint_at_limit() {
        let mut buf = encode_varint_vec(1234);
        let varint_len = buf.len();
        buf.extend(encode_varint_vec(5678));

        // Varint which ends exactly at the limit.
        let mut reader = ValueReader::from_buf(buf.clone());
        let mut lr = LimitReader::new(&mut reader, varint_len as u64);
        assert_eq!(lr.read_varint().unwrap(), 1234);

        // Varint which is truncated by the limit.
        let mut reader = ValueReader::from_buf(buf);
        let mut lr = LimitReader::new(&mut reader, varint_len as u64 - 1);
        let err = lr.read_varint().err().unwrap();
        assert!(matches!(err.kind(), ErrorKind::InvalidVarint));
    }

    #[test]
    fn test_file_or_buf() {
        let bytes: Vec<u8> = (0..100).collect();
        let mut data = Vec::new();
        data.extend((42i32).to_le_bytes());
        data.extend(encode_varint_vec(u64::MAX));
        data.extend(&bytes);
        data.extend((84i64).to_le_bytes());
        data.extend([0; 10]);
        data.extend("hello world".as_bytes());
        data.extend(encode_varint_vec(1234));

        let check_reader = |mut reader: FileOrBuf| {
            assert_eq!(reader.read_i32().unwrap(), 42);
            assert_eq!(reader.read_varint().unwrap(), u64::MAX);
            assert_eq!(reader.position(), 14);

            assert_eq!(reader.read_bytes(bytes.len()).unwrap(), bytes);
            assert_eq!(reader.read_i64().unwrap(), 84);
            assert_eq!(reader.position(), 122);

            reader.skip(10).unwrap();
            assert_eq!(reader.position(), 132);

            assert_eq!(reader.read_string(11).unwrap(), "hello world");
            assert_eq!(reader.read_varint().unwrap(), 1234);
            assert_eq!(reader.position(), data.len() as u64);

            let err = reader.read_varint().err().unwrap();
            assert!(matches!(err.kind(), ErrorKind::Eof));

            // Skipping past the end is allowed, but reads then fail.
            reader.skip(5).unwrap();
            assert_eq!(reader.position(), data.len() as u64 + 5);
            assert!(reader.read_i32().is_err());
        };

        check_reader(FileOrBuf::buf(&data));

        let path =
            std::env::temp_dir().join(format!("rten-onnx-test-file-or-buf-{}", std::process::id()));
        std::fs::write(&path, &data).unwrap();

        // Use chunk sizes which split values across chunks, and which are
        // smaller and larger than the bytes field.
        for chunk_size in [1, 2, 3, 7, 16, 1024] {
            let file = std::fs::File::open(&path).unwrap();
            check_reader(FileOrBuf::file_with_chunk_size(file, chunk_size));
        }

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn test_file_or_buf_truncated_varint() {
        let mut data = encode_varint_vec(1234);
        data.pop();

        let err = FileOrBuf::buf(&data).read_varint().err().unwrap();
        assert!(matches!(err.kind(), ErrorKind::InvalidVarint));

        let path = std::env::temp_dir().join(format!(
            "rten-onnx-test-file-or-buf-truncated-{}",
            std::process::id()
        ));
        std::fs::write(&path, &data).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let err = FileOrBuf::file_with_chunk_size(file, 1)
            .read_varint()
            .err()
            .unwrap();
        assert!(matches!(err.kind(), ErrorKind::InvalidVarint));
        std::fs::remove_file(&path).unwrap();
    }
}
