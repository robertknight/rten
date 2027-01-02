//! Inputs and parameters that are passed to kernels.
//!
//! [`inputs!`](crate::inputs) and [`params!`](crate::params) define structs which implement the
//! traits in this module. The same struct is used to write a kernel and to launch it, so the
//! compiler checks that they use the same names.

use crate::builder::{Builder, Expr};
use crate::ir::{ExprKind, ParamType};

/// Identifies one of a kernel's inputs. Pass this to [`Builder::input`] to declare it.
///
/// Kernels get these from the [`Slots`] of their inputs.
#[derive(Copy, Clone, Debug)]
pub struct InputSlot {
    name: &'static str,
}

impl InputSlot {
    /// Return the slot for an input with a given name.
    pub fn new(name: &'static str) -> InputSlot {
        InputSlot { name }
    }

    pub(crate) fn name(self) -> &'static str {
        self.name
    }
}

/// A set of named inputs. Use [`inputs!`](crate::inputs) to define these, or `()` if a kernel
/// doesn't have any.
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
    /// Return the name and value of each input. The value is `None` for optional inputs which are
    /// missing.
    fn values(&self) -> impl Iterator<Item = (&'static str, Option<T>)>;
}

impl Inputs for () {
    type Slots = ();
    type Values<T: Copy> = ();

    fn slots() {}
}

impl<T> InputValues<T> for () {
    fn values(&self) -> impl Iterator<Item = (&'static str, Option<T>)> {
        std::iter::empty()
    }
}

/// Define structs which contain the inputs of kernels.
///
/// Each struct has a type parameter for the type of its values. The type of each field is this
/// parameter, or an `Option` for inputs which some variants of a kernel don't use. The struct's
/// name without a type implements [`Inputs`](crate::args::Inputs).
///
/// ```
/// use rten_gpu_kernel_ng::args::InputValues;
/// use rten_gpu_kernel_ng::inputs;
///
/// inputs! {
///     struct SumInputs<T> {
///         a: T,
///         bias: Option<T>,
///     }
/// }
///
/// let inputs = SumInputs { a: 1, bias: None };
/// assert!(inputs.values().eq([("a", Some(1)), ("bias", None)]));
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
                    InputSlots {
                        $($field: $crate::args::InputSlot::new(stringify!($field))),*
                    }
                }
            }

            impl<$value: Copy> $crate::args::InputValues<$value> for $name<$value> {
                fn values(&self) -> impl Iterator<Item = (&'static str, Option<$value>)> {
                    [$((stringify!($field), self.$field.into())),*].into_iter()
                }
            }
        };
    )*};
}

/// A struct which contains a kernel's parameters. Use [`params!`](crate::params) to define these, or
/// `()` if a kernel doesn't have any.
pub trait Params: Copy {
    /// Name of the struct in the generated code.
    const NAME: &'static str;

    /// See [`Fields`].
    type Fields<'k>: Copy;

    /// Declare the fields, in the order that they have in [`values`](Self::values).
    fn fields<'k>(declare: FieldBuilder<'k>) -> Self::Fields<'k>;

    /// Return the bits of each value in the struct. Arrays contain several.
    fn values(&self) -> Vec<u32>;
}

/// A struct with the same fields as a [`Params`] type, which a kernel uses to get their values.
///
/// The type of each one is an [`Expr`], or an array of them.
pub type Fields<'k, P> = <P as Params>::Fields<'k>;

impl Params for () {
    const NAME: &'static str = "Params";

    type Fields<'k> = ();

    fn fields(_: FieldBuilder<'_>) {}

    fn values(&self) -> Vec<u32> {
        Vec::new()
    }
}

/// Types that the elements of a [`ParamField`] can have. These are `u32` and `f32`.
pub trait ParamElement: Copy {
    #[doc(hidden)]
    const IS_FLOAT: bool;

    /// Return the value's bits.
    fn to_bits(self) -> u32;
}

impl ParamElement for u32 {
    const IS_FLOAT: bool = false;

    fn to_bits(self) -> u32 {
        self
    }
}

impl ParamElement for f32 {
    const IS_FLOAT: bool = true;

    fn to_bits(self) -> u32 {
        self.to_bits()
    }
}

/// Types that the fields of [`Params`] can have. These are `u32`, `f32` and arrays of them.
pub trait ParamField {
    type Element: ParamElement;
    type Expr<'k>: Copy;

    /// The number of elements if this is an array.
    const LEN: Option<usize>;

    /// Return the expression for a field, given a function that returns the one for each element.
    fn expr<'k>(next: impl FnMut() -> Expr<'k, Self::Element>) -> Self::Expr<'k>;

    /// Return the elements.
    fn elements(&self) -> &[Self::Element];
}

impl<T: ParamElement> ParamField for T {
    type Element = T;
    type Expr<'k> = Expr<'k, T>;

    const LEN: Option<usize> = None;

    fn expr<'k>(mut next: impl FnMut() -> Expr<'k, T>) -> Expr<'k, T> {
        next()
    }

    fn elements(&self) -> &[T] {
        std::slice::from_ref(self)
    }
}

impl<T: ParamElement, const N: usize> ParamField for [T; N] {
    type Element = T;
    type Expr<'k> = [Expr<'k, T>; N];

    const LEN: Option<usize> = Some(N);

    fn expr<'k>(mut next: impl FnMut() -> Expr<'k, T>) -> [Expr<'k, T>; N] {
        std::array::from_fn(|_| next())
    }

    fn elements(&self) -> &[T] {
        self
    }
}

/// Declares the fields of a kernel's parameters.
pub struct FieldBuilder<'k> {
    builder: Builder<'k>,
}

impl<'k> FieldBuilder<'k> {
    pub(crate) fn new(builder: Builder<'k>) -> FieldBuilder<'k> {
        FieldBuilder { builder }
    }

    /// Add a field, after those which have already been added.
    ///
    /// Panics if `name` is not an identifier, or if this is an array with no elements.
    pub fn field<F: ParamField>(&mut self, name: &str) -> F::Expr<'k> {
        let (ty, kind): (_, fn(usize) -> ExprKind) = if F::Element::IS_FLOAT {
            (ParamType::Float, ExprKind::FloatParam)
        } else {
            (ParamType::Integer, ExprKind::Param)
        };
        let mut params = self.builder.add_param_field(name, ty, F::LEN);
        F::expr(|| {
            let param = params.next().expect("field should have this length");
            self.builder.expr(kind(param))
        })
    }
}

/// Define structs which contain parameters for kernels.
///
/// The type of each field is `u32`, `f32` or an array of them. The struct implements
/// [`Params`](crate::args::Params), and kernels refer to its fields using
/// [`Fields`](crate::Fields).
///
/// ```
/// use rten_gpu_kernel_ng::args::Params;
/// use rten_gpu_kernel_ng::params;
///
/// params! {
///     struct CopyParams {
///         shape: [u32; 2],
///         stride: u32,
///         scale: f32,
///     }
/// }
///
/// let params = CopyParams { shape: [2, 3], stride: 4, scale: 0.5 };
/// assert_eq!(params.values(), [2, 3, 4, 0.5f32.to_bits()]);
/// ```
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
        $vis struct $name {
            $($(#[$field_meta])* $field_vis $field: $type),*
        }

        // Use a separate scope for each struct, so that `ParamFields` can have the same name.
        const _: () = {
            #[derive(Copy, Clone)]
            pub struct ParamFields<'k> {
                $(pub $field: <$type as $crate::args::ParamField>::Expr<'k>),*
            }

            impl $crate::args::Params for $name {
                const NAME: &'static str = stringify!($name);

                type Fields<'k> = ParamFields<'k>;

                fn fields<'k>(mut declare: $crate::args::FieldBuilder<'k>) -> ParamFields<'k> {
                    ParamFields {
                        $($field: declare.field::<$type>(stringify!($field))),*
                    }
                }

                fn values(&self) -> Vec<u32> {
                    let mut values = Vec::new();
                    $(
                        let elements = $crate::args::ParamField::elements(&self.$field);
                        values.extend(
                            (elements.iter()).map(|x| $crate::args::ParamElement::to_bits(*x)),
                        );
                    )*
                    values
                }
            }
        };
    )*};
}

#[cfg(test)]
mod tests {
    use super::{Fields, InputValues, Params, Slots};
    use crate::{Builder, Grid, Kernel, KernelTemplate};

    crate::inputs! {
        struct SumInputs<T> {
            a: T,
            b: Option<T>,
        }
    }

    crate::params! {
        struct SumParams {
            offset: u32,
            strides: [u32; 2],
            scale: u32,
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    enum Sum {
        /// Declare the inputs in a different order than their fields.
        WithB,
        WithoutB,
        NoOutput,
        OutputFirst,
    }

    impl KernelTemplate for Sum {
        const NAME: &'static str = "sum";
        type Inputs = SumInputs;
        type Params = SumParams;

        fn record<'k>(&self, k: Builder<'k>, inputs: Slots<SumInputs>, p: Fields<'k, SumParams>) {
            if *self == Sum::NoOutput {
                return;
            }
            let output = (*self == Sum::OutputFirst).then(|| k.output());
            let b = (*self == Sum::WithB).then(|| k.input(inputs.b));
            let a = k.input(inputs.a);
            let output = output.unwrap_or_else(|| k.output());
            let [x, y] = k.thread_position(["x", "y"]);

            let index = y * p.strides[1] + x * p.strides[0] + p.offset;
            let mut sum = k.let_("x_a", a.load(index * p.scale));
            if let Some(b) = b {
                sum = sum + k.let_("x_b", b.load(index));
            }
            output.store(y * 3 + x, sum);
        }
    }

    #[test]
    fn test_bind_inputs() {
        let with_b = Kernel::from_template(&Sum::WithB);
        let without_b = Kernel::from_template(&Sum::WithoutB);
        let [one, two] = [None, Some(2)].map(|b| SumInputs { a: 1, b });
        assert_eq!(with_b.bind_inputs(two.values()), Ok(vec![2, 1]));
        assert_eq!(without_b.bind_inputs(one.values()), Ok(vec![1]));
        let error = with_b.bind_inputs(one.values()).unwrap_err();
        assert_eq!(error, "missing input \"b\"");
        let error = without_b.bind_inputs(two.values()).unwrap_err();
        assert_eq!(error, "input \"b\" is not used by the kernel");
    }

    #[test]
    fn test_params() {
        let kernel = Kernel::from_template(&Sum::WithoutB);
        let expected = "
struct SumParams {
    uint offset;
    uint strides[2];
    uint scale;
};
";
        for source in [kernel.to_metal(), kernel.to_cuda()] {
            assert!(source.contains(expected), "{source}");
            let load =
                "a[(y * params.strides[1] + x * params.strides[0] + params.offset) * params.scale]";
            assert!(source.contains(load), "{source}");
        }

        // Check that values have the same order as the fields.
        let params = SumParams {
            offset: 1,
            strides: [2, 10],
            scale: 3,
        };
        assert_eq!(params.values(), [1, 2, 10, 3]);
        let input: Vec<f32> = (0..50).map(|x| x as f32).collect();
        let mut buffers = [input, vec![0.0; 6]];
        let result = kernel.run(Grid::Threads(&[3, 2]), &params.values(), &mut buffers);
        assert_eq!(result, Ok(()));
        assert_eq!(buffers[1], [3., 9., 15., 33., 39., 45.]);
    }

    #[test]
    fn test_float_params() {
        crate::params! {
            struct RootParams {
                len: u32,
                scale: f32,
                offsets: [f32; 2],
            }
        }

        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        struct Root;

        impl KernelTemplate for Root {
            const NAME: &'static str = "root";
            type Inputs = ();
            type Params = RootParams;

            fn record<'k>(&self, k: Builder<'k>, _: Slots<()>, p: Fields<'k, RootParams>) {
                let output = k.output();
                let [x] = k.thread_position(["x"]);
                let offset = p.offsets[1] - p.offsets[0];
                let root = ((x + p.len).to_f32() * p.scale + offset).sqrt();
                output.store(x, root);
            }
        }

        let kernel = Kernel::from_template(&Root);
        let fields = "    uint len;\n    float scale;\n    float offsets[2];\n";
        let args =
            "(float(x + params.len) * params.scale + (params.offsets[1] - params.offsets[0]))";
        for (source, function) in [(kernel.to_metal(), "sqrt"), (kernel.to_cuda(), "sqrtf")] {
            assert!(source.contains(fields), "{source}");
            assert!(source.contains(&format!("{function}{args}")), "{source}");
        }

        let params = RootParams {
            len: 4,
            scale: 0.5,
            offsets: [1.0, 3.0],
        };
        let mut buffers = [vec![0.0; 3]];
        let result = kernel.run(Grid::Threads(&[3]), &params.values(), &mut buffers);
        assert_eq!(result, Ok(()));
        assert_eq!(buffers[0], [4.0, 4.5, 5.0].map(f32::sqrt));
    }

    #[test]
    #[should_panic(expected = "kernel should declare one output, after its inputs")]
    fn test_no_output() {
        Kernel::from_template(&Sum::NoOutput);
    }

    #[test]
    #[should_panic(expected = "kernel should declare one output, after its inputs")]
    fn test_output_before_inputs() {
        Kernel::from_template(&Sum::OutputFirst);
    }
}
