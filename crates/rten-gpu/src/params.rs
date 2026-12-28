//! Parameters that are passed to kernels.

use std::ops::Range;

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

#[cfg(test)]
mod tests {
    use super::Params;

    #[test]
    fn test_definitions() {
        crate::params! {
            struct Dims {
                dims: [u32; 5],
            }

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
