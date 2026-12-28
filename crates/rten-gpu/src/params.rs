//! Parameters that are passed to kernels.

use std::ops::Range;

use crate::elementwise::N_ARGS;
use crate::kernels::MAX_DIMS;

/// Types which can be passed to kernels as parameters.
///
/// # Safety
///
/// Types must have the same layout as the type in kernels, and must consist of 4-byte
/// values without padding.
pub unsafe trait Params: Copy {
    /// Return the declaration of a variable with this type in kernels.
    fn declare(name: &str) -> String;

    /// Append the definitions of structs that this type uses, unless they are already in
    /// `definitions`. Each one follows those it depends on.
    fn add_definitions(_definitions: &mut Vec<String>) {}

    /// Return the position of a field, in units of 4 bytes, given a path such as `shape.dims`.
    ///
    /// The path is empty for the value itself. Returns `None` if the field doesn't exist.
    fn field_words(path: &str) -> Option<Range<usize>> {
        path.is_empty().then_some(0..size_of::<Self>() / 4)
    }

    fn as_bytes(&self) -> &[u8] {
        // Safety: `self` is valid for this many bytes, which are initialized
        // because there is no padding.
        unsafe { std::slice::from_raw_parts((&raw const *self).cast(), size_of::<Self>()) }
    }
}

// Safety: These have the same layout in all backends.
unsafe impl Params for u32 {
    fn declare(name: &str) -> String {
        format!("uint {name}")
    }
}

// Safety: As above.
unsafe impl Params for f32 {
    fn declare(name: &str) -> String {
        format!("float {name}")
    }
}

// Safety: Arrays don't have padding between elements. Backends use layouts where
// this is also true in kernels.
unsafe impl<T: Params, const N: usize> Params for [T; N] {
    fn declare(name: &str) -> String {
        T::declare(&format!("{name}[{N}]"))
    }

    fn add_definitions(definitions: &mut Vec<String>) {
        T::add_definitions(definitions);
    }
}

/// Structs which contain all of a kernel's parameters.
pub trait ParamStruct: Params {
    const NAME: &'static str;
}

/// Define structs which contain parameters for kernels.
///
/// The types of fields must implement [`Params`].
#[macro_export]
macro_rules! params {
    ($(
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $($(#[$field_meta:meta])* $field_vis:vis $field:ident: $type:ty),* $(,)?
        }
    )*) => {$(
        $(#[$meta])*
        #[derive(Copy, Clone, Debug, Default)]
        #[repr(C)]
        $vis struct $name {
            $($(#[$field_meta])* $field_vis $field: $type),*
        }

        // Attributes could change the layout.
        const _: () = assert!(size_of::<$name>() == 0 $(+ size_of::<$type>())*);

        // Safety: Fields have the same order and types in kernels. There is no
        // padding because the size is the total size of the fields.
        unsafe impl $crate::Params for $name {
            fn declare(name: &str) -> String {
                format!("{} {name}", stringify!($name))
            }

            fn add_definitions(definitions: &mut Vec<String>) {
                $(<$type as $crate::Params>::add_definitions(definitions);)*
                let fields = [
                    $(<$type as $crate::Params>::declare(stringify!($field))),*
                ];
                let fields = fields.join(";\n    ");
                let definition = format!("struct {} {{\n    {fields};\n}};\n", stringify!($name));
                if !definitions.contains(&definition) {
                    definitions.push(definition);
                }
            }

            fn field_words(path: &str) -> Option<std::ops::Range<usize>> {
                if path.is_empty() {
                    return Some(0..size_of::<Self>() / 4);
                }
                let (name, rest) = path.split_once('.').unwrap_or((path, ""));
                $(if name == stringify!($field) {
                    let start = std::mem::offset_of!(Self, $field) / 4;
                    let words = <$type as $crate::Params>::field_words(rest)?;
                    return Some(start + words.start..start + words.end);
                })*
                None
            }
        }

        impl $crate::ParamStruct for $name {
            const NAME: &'static str = stringify!($name);
        }
    )*};
}

params! {
    /// Shape or strides of a tensor, innermost first. Shapes are padded at the end
    /// with ones.
    ///
    /// This is a struct because arrays can't be passed to functions in all languages.
    pub(crate) struct Dims {
        pub dims: [u32; MAX_DIMS],
    }

    /// Parameters for kernels which apply a sliding window to an image.
    pub struct WindowParams {
        pub in_channels: u32,
        pub out_channels: u32,
        pub in_h: u32,
        pub in_w: u32,
        pub out_h: u32,
        pub out_w: u32,
        pub kernel_h: u32,
        pub kernel_w: u32,
        pub stride_y: u32,
        pub stride_x: u32,
        pub dilation_y: u32,
        pub dilation_x: u32,
        pub pad_top: u32,
        pub pad_left: u32,

        /// Arguments of the activation, for shared kernels that support one.
        pub args: [f32; N_ARGS],
    }

    /// Parameters for a batch of matrix multiplications.
    ///
    /// Strides are in units of elements.
    pub struct MatMulParams {
        pub alpha: f32,
        pub rows: u32,
        pub cols: u32,
        pub depth: u32,

        /// Offset between rows and columns of `a`.
        pub a_strides: [u32; 2],

        /// Offset between rows and columns of `b`.
        pub b_strides: [u32; 2],

        /// Shape and strides of batch dimensions, innermost first.
        pub batch_shape: [u32; MAX_DIMS - 2],
        pub a_batch_strides: [u32; MAX_DIMS - 2],
        pub b_batch_strides: [u32; MAX_DIMS - 2],
    }

    /// Parameters for attention.
    ///
    /// Strides are in units of elements.
    pub struct AttentionParams {
        /// Multiplier for `q @ k`.
        pub scale: f32,

        /// Multiplier for the output.
        pub out_scale: f32,

        /// Number of rows in `q` and the output.
        pub rows: u32,

        /// Number of columns in `k` and rows in `v`.
        pub keys: u32,

        /// Number of columns in `q` and `v`, and rows in `k`.
        pub depth: u32,

        /// Offset between rows and columns.
        pub q_strides: [u32; 2],
        pub k_strides: [u32; 2],
        pub v_strides: [u32; 2],
        pub bias_strides: [u32; 2],

        /// Shape and strides of batch dimensions, innermost first.
        pub batch_shape: [u32; MAX_DIMS - 2],
        pub q_batch_strides: [u32; MAX_DIMS - 2],
        pub k_batch_strides: [u32; MAX_DIMS - 2],
        pub v_batch_strides: [u32; MAX_DIMS - 2],
        pub bias_batch_strides: [u32; MAX_DIMS - 2],
    }
}

impl From<[u32; MAX_DIMS]> for Dims {
    fn from(dims: [u32; MAX_DIMS]) -> Dims {
        Dims { dims }
    }
}

impl MatMulParams {
    /// Return flags which are set if elements in each row of `a` (1) and `b` (2)
    /// are contiguous.
    pub fn contiguous_rows(&self) -> i32 {
        (self.a_strides[1] == 1) as i32 | ((self.b_strides[1] == 1) as i32) << 1
    }

    /// Return the total number of matrices in the batch.
    pub fn batch_size(&self) -> usize {
        self.batch_shape.iter().map(|size| *size as usize).product()
    }
}

impl AttentionParams {
    /// Return the total number of matrices in the batch.
    pub fn batch_size(&self) -> usize {
        self.batch_shape.iter().map(|size| *size as usize).product()
    }

    /// Return true if the rows or the columns of each of `q`, `k` and `v` are contiguous.
    pub fn has_contiguous_inputs(&self) -> bool {
        [self.q_strides, self.k_strides, self.v_strides]
            .iter()
            .all(|strides| strides.contains(&1))
    }
}

#[cfg(test)]
mod tests {
    use super::{Dims, Params};

    #[test]
    fn test_definitions() {
        crate::params! {
            struct Inner {
                dims: Dims,
                scale: f32,
            }

            struct Outer {
                strides: [Dims; 2],
                inner: Inner,
            }
        }

        let mut definitions = Vec::new();
        Outer::add_definitions(&mut definitions);
        let expected = [
            "struct Dims {\n    uint dims[5];\n};\n",
            "struct Inner {\n    Dims dims;\n    float scale;\n};\n",
            "struct Outer {\n    Dims strides[2];\n    Inner inner;\n};\n",
        ];
        assert_eq!(definitions, expected);
        assert_eq!(Outer::declare("params"), "Outer params");
    }
}
