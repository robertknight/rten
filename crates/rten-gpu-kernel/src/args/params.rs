//! Parameters that are passed to kernels.

use std::marker::PhantomData;

use super::identifier::Identifier;

/// Position of a value in a kernel's parameters.
///
/// Only [`Kernel::from_template`](crate::Kernel::from_template) creates the first position, so that
/// kernels can only use values from their own parameters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ParamPosition(usize);

impl ParamPosition {
    pub(crate) const START: ParamPosition = ParamPosition(0);

    /// Return the position which is a number of bytes after this one.
    ///
    /// Panics if `bytes` is not a multiple of 4.
    pub fn add_bytes(self, bytes: usize) -> ParamPosition {
        assert!(bytes.is_multiple_of(4));
        ParamPosition(self.0 + bytes / 4)
    }
}

/// A 32-bit value that is passed to the kernel when it is launched.
///
/// `T` is the type of the value. Kernels get these from the [`Fields`] of their parameters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Param<T> {
    position: ParamPosition,
    ty: PhantomData<T>,
}

impl<T> Param<T> {
    fn new(position: ParamPosition) -> Param<T> {
        Param {
            position,
            ty: PhantomData,
        }
    }

    /// Return the position in the kernel's parameters, in units of 4 bytes.
    pub(crate) fn index(&self) -> usize {
        self.position.0
    }
}

/// The [`Param`]s for a type which implements [`Params`].
///
/// For structs that are defined by [`params!`](crate::params), this is a struct which has the same
/// fields. The type of each one is a [`Param`] for numbers, an array for arrays, or the `Fields` of
/// other structs.
pub type Fields<P> = <P as Params>::Fields;

/// Describes a type which implements [`Params`].
#[derive(Copy, Clone, Debug)]
pub enum ParamType {
    U32,
    F32,

    /// An array of elements with a given type and length.
    Array(&'static ParamType, usize),

    /// A struct with the name and type of each field.
    Struct {
        name: Identifier,
        fields: &'static [(Identifier, ParamType)],
    },
}

impl ParamType {
    /// Append an expression for each 4-byte value in kernels, given one for the value of this type.
    pub(crate) fn add_names(&self, name: &str, names: &mut Vec<String>) {
        match *self {
            ParamType::U32 | ParamType::F32 => names.push(name.to_string()),
            ParamType::Array(element, len) => {
                for i in 0..len {
                    element.add_names(&format!("{name}[{i}]"), names);
                }
            }
            ParamType::Struct { fields, .. } => {
                for (field, ty) in fields {
                    ty.add_names(&format!("{name}.{field}"), names);
                }
            }
        }
    }

    /// Return the declaration of a variable with this type in kernels.
    fn declare(&self, name: &str) -> String {
        match *self {
            ParamType::U32 => format!("uint {name}"),
            ParamType::F32 => format!("float {name}"),
            ParamType::Array(element, len) => element.declare(&format!("{name}[{len}]")),
            ParamType::Struct { name: ty, .. } => format!("{ty} {name}"),
        }
    }

    /// Return the definitions of structs that this type uses. Each one follows those it depends
    /// on.
    pub fn definitions(&self) -> String {
        let mut definitions = Vec::new();
        self.add_definitions(&mut definitions);
        definitions.concat()
    }

    /// Append the definitions of structs, unless they are already in `definitions`.
    fn add_definitions(&self, definitions: &mut Vec<String>) {
        match *self {
            ParamType::U32 | ParamType::F32 => {}
            ParamType::Array(element, _) => element.add_definitions(definitions),
            ParamType::Struct { name, fields } => {
                for (_, ty) in fields {
                    ty.add_definitions(definitions);
                }
                let fields: Vec<_> = fields
                    .iter()
                    .map(|(name, ty)| ty.declare(name.as_str()))
                    .collect();
                let fields = fields.join(";\n    ");
                let definition = format!("struct {name} {{\n    {fields};\n}};\n");
                if !definitions.contains(&definition) {
                    definitions.push(definition);
                }
            }
        }
    }
}

/// Types which can be passed to kernels as parameters.
///
/// # Safety
///
/// Types must have the same layout as the type in kernels, and must consist of 4-byte
/// values without padding.
/// [`TYPE`](Self::TYPE) and [`fields`](Self::fields) must use the positions and types of these
/// values.
pub unsafe trait Params: Copy {
    /// See [`Fields`].
    type Fields: Copy;

    /// Describes the type in kernels.
    const TYPE: ParamType;

    /// Return the [`Param`]s for a value of this type which starts at `position`.
    fn fields(position: ParamPosition) -> Self::Fields;

    fn as_bytes(&self) -> &[u8] {
        // Safety: `self` is valid for this many bytes, which are initialized
        // because there is no padding.
        unsafe { std::slice::from_raw_parts((&raw const *self).cast(), size_of::<Self>()) }
    }
}

// Safety: These have the same layout in all backends.
unsafe impl Params for u32 {
    type Fields = Param<u32>;

    const TYPE: ParamType = ParamType::U32;

    fn fields(position: ParamPosition) -> Param<u32> {
        Param::new(position)
    }
}

// Safety: As above.
unsafe impl Params for f32 {
    type Fields = Param<f32>;

    const TYPE: ParamType = ParamType::F32;

    fn fields(position: ParamPosition) -> Param<f32> {
        Param::new(position)
    }
}

// Safety: Arrays don't have padding between elements. Backends use layouts where
// this is also true in kernels.
unsafe impl<T: Params, const N: usize> Params for [T; N] {
    type Fields = [T::Fields; N];

    const TYPE: ParamType = ParamType::Array(&T::TYPE, N);

    fn fields(position: ParamPosition) -> Self::Fields {
        std::array::from_fn(|i| T::fields(position.add_bytes(i * size_of::<T>())))
    }
}

/// Structs which contain all of a kernel's parameters.
pub trait ParamStruct: Params {
    const NAME: Identifier;
}

/// Define structs which contain parameters for kernels.
///
/// The types of fields must implement [`Params`]. Kernels refer to them using [`Fields`].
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

        // Use a separate scope for each struct, so that `ParamFields` can have the same name.
        const _: () = {
            #[derive(Copy, Clone)]
            pub struct ParamFields {
                $(pub $field: $crate::Fields<$type>),*
            }

            // Safety: Fields have the same order and types in kernels. There is no
            // padding because the size is the total size of the fields.
            unsafe impl $crate::args::Params for $name {
                type Fields = ParamFields;

                const TYPE: $crate::args::ParamType = $crate::args::ParamType::Struct {
                    name: $crate::args::Identifier::new(stringify!($name)),
                    fields: &[
                        $((
                            $crate::args::Identifier::new(stringify!($field)),
                            <$type as $crate::args::Params>::TYPE,
                        )),*
                    ],
                };

                fn fields(position: $crate::args::ParamPosition) -> ParamFields {
                    ParamFields {
                        $($field: <$type as $crate::args::Params>::fields(
                            position.add_bytes(std::mem::offset_of!($name, $field))
                        )),*
                    }
                }
            }
        };

        impl $crate::args::ParamStruct for $name {
            const NAME: $crate::args::Identifier = $crate::args::Identifier::new(stringify!($name));
        }
    )*};
}

#[cfg(test)]
mod tests {
    use super::{ParamPosition, Params};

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

    #[test]
    fn test_definitions() {
        let expected = [
            "struct Dims {\n    uint dims[5];\n};\n",
            "struct Inner {\n    Dims dims;\n    float scale;\n};\n",
            "struct Outer {\n    Dims strides[2];\n    Inner inner;\n};\n",
        ];
        assert_eq!(Outer::TYPE.definitions(), expected.concat());
        assert_eq!(Outer::TYPE.declare("params"), "Outer params");
    }

    #[test]
    fn test_fields() {
        let fields = Outer::fields(ParamPosition::START);
        let mut names = Vec::new();
        Outer::TYPE.add_names("params", &mut names);
        assert_eq!(names.len(), size_of::<Outer>() / 4);
        for (index, name) in [
            (
                fields.strides[0].dims[4].index(),
                "params.strides[0].dims[4]",
            ),
            (
                fields.strides[1].dims[0].index(),
                "params.strides[1].dims[0]",
            ),
            (
                fields.inner.dims.dims[2].index(),
                "params.inner.dims.dims[2]",
            ),
            (fields.inner.scale.index(), "params.inner.scale"),
        ] {
            assert_eq!(names[index], name);
        }
    }
}
