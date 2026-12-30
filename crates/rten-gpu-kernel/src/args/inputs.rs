//! Inputs that are passed to kernels.

use super::identifier::Identifier;

/// Identifies one of a kernel's inputs.
///
/// Kernels get these from the [`Slots`] of their inputs.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct InputSlot {
    index: usize,
    name: Identifier,
}

impl InputSlot {
    /// Return the input with a given position in [`InputValues::values`].
    pub fn new(index: usize, name: Identifier) -> InputSlot {
        InputSlot { index, name }
    }

    pub(crate) fn index(self) -> usize {
        self.index
    }

    pub(crate) fn name(self) -> Identifier {
        self.name
    }
}

/// A set of named inputs. Use [`inputs!`](crate::inputs) to define these.
pub trait Inputs {
    /// See [`Slots`].
    type Slots: Copy;

    /// A struct which contains a value of type `T` for each input, such as a tensor.
    type Values<T: Copy>: InputValues<T>;

    fn slots() -> Self::Slots;
}

/// A struct which contains an [`InputSlot`] for each input in a set.
pub type Slots<I> = <I as Inputs>::Slots;

/// Values for a set of inputs.
pub trait InputValues<T> {
    /// Return the value for each input, or `None` for optional inputs which are missing.
    fn values(&self) -> impl Iterator<Item = Option<T>>;
}

impl<T: Copy> InputValues<T> for [Option<T>] {
    fn values(&self) -> impl Iterator<Item = Option<T>> {
        self.iter().copied()
    }
}

/// The inputs of kernels which don't have any.
#[derive(Copy, Clone, Debug)]
pub struct NoInputs;

impl Inputs for NoInputs {
    type Slots = ();
    type Values<T: Copy> = NoInputs;

    fn slots() {}
}

impl<T> InputValues<T> for NoInputs {
    fn values(&self) -> impl Iterator<Item = Option<T>> {
        std::iter::empty()
    }
}

/// Define structs which contain the inputs of kernels.
///
/// Each struct has a type parameter for the type of its values. The type of each field is this
/// parameter, or an `Option` for inputs which some variants of a kernel don't load. The struct's
/// name without a type implements [`Inputs`].
///
/// ```
/// use rten_gpu_kernel::args::InputValues;
/// use rten_gpu_kernel::inputs;
///
/// inputs! {
///     struct SumInputs<T> {
///         a: T,
///         bias: Option<T>,
///     }
/// }
///
/// let inputs = SumInputs { a: 1, bias: None };
/// assert!(inputs.values().eq([Some(1), None]));
/// ```
#[macro_export]
macro_rules! inputs {
    ($(
        $(#[$meta:meta])*
        $vis:vis struct $name:ident<$value:ident> {
            $($(#[$field_meta:meta])* $field_vis:vis $field:ident: $type:ty),* $(,)?
        }
    )*) => {$(
        $(#[$meta])*
        #[derive(Copy, Clone, Debug)]
        $vis struct $name<$value = ()> {
            $($(#[$field_meta])* $field_vis $field: $type),*
        }

        // Use a separate scope for each struct, so that `InputSlots` can have the same name.
        const _: () = {
            #[derive(Copy, Clone)]
            pub struct InputSlots {
                $(pub $field: $crate::args::InputSlot),*
            }

            impl $crate::args::Inputs for $name {
                type Slots = InputSlots;
                type Values<T: Copy> = $name<T>;

                fn slots() -> InputSlots {
                    let mut indices = 0..;
                    let mut slot =
                        |name| $crate::args::InputSlot::new(indices.next().unwrap(), name);
                    InputSlots {
                        $($field: slot(
                            const { $crate::args::Identifier::new(stringify!($field)) }
                        )),*
                    }
                }
            }

            impl<$value: Copy> $crate::args::InputValues<$value> for $name<$value> {
                fn values(&self) -> impl Iterator<Item = Option<$value>> {
                    [$(self.$field.into()),*].into_iter()
                }
            }
        };
    )*};
}
