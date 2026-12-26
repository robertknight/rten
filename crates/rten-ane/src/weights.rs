//! Writes files which contain programs' weights.

use std::io::{self, Write};

use rten_base::f16::f32_to_f16;

/// Size and alignment of the headers for the file and for each tensor.
const HEADER_SIZE: usize = 64;

const VERSION: u32 = 2;

/// Identifies the start of a tensor's header.
const TENSOR_MAGIC: u32 = 0xdead_beef;

/// Identifies the type of a tensor's elements.
const DTYPE_FLOAT16: u32 = 1;

/// Calculates the locations of tensors in a file created by [`WeightsWriter`].
pub struct WeightsLayout {
    /// Size of the file so far.
    len: usize,
}

impl WeightsLayout {
    /// Create the layout for a file which doesn't contain any tensors yet.
    pub fn new() -> Self {
        Self { len: HEADER_SIZE }
    }

    /// Add a tensor with `n_elements` elements, and return its offset.
    ///
    /// The offset can be passed to [`Builder::weight`](crate::Builder::weight).
    pub fn add(&mut self, n_elements: usize) -> u64 {
        let offset = self.len;
        let size = n_elements * size_of::<u16>();
        self.len += HEADER_SIZE + size.next_multiple_of(HEADER_SIZE);
        offset as u64
    }
}

impl Default for WeightsLayout {
    fn default() -> Self {
        Self::new()
    }
}

/// Writes the file that contains a program's weights.
///
/// The file has a header which contains the number of tensors. This is followed by each
/// tensor, which has its own header.
pub struct WeightsWriter<W: Write> {
    file: W,

    /// Number of tensors which haven't been added yet.
    remaining: u32,

    layout: WeightsLayout,
}

impl<W: Write> WeightsWriter<W> {
    /// Start writing a file which will contain `n_tensors` tensors.
    pub fn new(mut file: W, n_tensors: u32) -> io::Result<Self> {
        let mut header = [0; HEADER_SIZE];
        header[0..4].copy_from_slice(&n_tensors.to_le_bytes());
        header[4..8].copy_from_slice(&VERSION.to_le_bytes());
        file.write_all(&header)?;
        Ok(Self {
            file,
            remaining: n_tensors,
            layout: WeightsLayout::new(),
        })
    }

    /// Add a tensor, converting it to half precision.
    ///
    /// Use [`WeightsLayout`] to get its offset.
    ///
    /// Panics if this is called more times than the number of tensors passed to
    /// [`new`](Self::new).
    pub fn add(&mut self, data: &[f32]) -> io::Result<()> {
        assert!(self.remaining > 0, "too many tensors");
        let data_offset = self.layout.add(data.len()) + HEADER_SIZE as u64;
        let size = data.len() * size_of::<u16>();

        let mut header = [0; HEADER_SIZE];
        header[0..4].copy_from_slice(&TENSOR_MAGIC.to_le_bytes());
        header[4..8].copy_from_slice(&DTYPE_FLOAT16.to_le_bytes());
        header[8..16].copy_from_slice(&(size as u64).to_le_bytes());
        header[16..24].copy_from_slice(&data_offset.to_le_bytes());
        self.file.write_all(&header)?;

        const CHUNK_LEN: usize = 1024;
        let mut halves = [0; CHUNK_LEN];
        let mut bytes = [[0; size_of::<u16>()]; CHUNK_LEN];
        for chunk in data.chunks(CHUNK_LEN) {
            let halves = &mut halves[..chunk.len()];
            let bytes = &mut bytes[..chunk.len()];
            f32_to_f16(chunk, halves);
            for (bytes, half) in bytes.iter_mut().zip(halves) {
                *bytes = half.to_le_bytes();
            }
            // Write the whole chunk at once, as there is some overhead for each write.
            self.file.write_all(bytes.as_flattened())?;
        }

        // Align the next header.
        let padded_size = size.next_multiple_of(HEADER_SIZE);
        self.file
            .write_all(&[0; HEADER_SIZE][..padded_size - size])?;
        self.remaining -= 1;
        Ok(())
    }

    /// Finish writing the file.
    ///
    /// Panics if some of the tensors haven't been added.
    pub fn finish(mut self) -> io::Result<()> {
        assert_eq!(self.remaining, 0, "missing tensors");
        self.file.flush()
    }
}
