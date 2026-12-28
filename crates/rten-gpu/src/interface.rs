//! Declarations of kernels and their parameters, which are shared by all backends.

use std::marker::PhantomData;
use std::ops::Range;

use crate::GpuError;
use crate::device::{BufferSlice, Commands, Grid, Kernel};
use crate::elementwise::{N_ARGS, UnaryOp};
use crate::kernels::MAX_DIMS;
use crate::tensor::DataType;
use crate::tiles::{check_launch, tile_kernel};

/// Types which can be passed to kernels as parameters.
///
/// # Safety
///
/// Types must have the same layout as the type in kernels, and must consist of 4-byte
/// values without padding.
pub unsafe trait Params: Copy {
    /// Return the declaration of a variable with this type in kernels.
    fn declare(name: &str) -> String;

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
}

/// Structs which contain all of a kernel's parameters.
pub trait ParamStruct: Params {
    const NAME: &'static str;
}

/// Define structs which contain parameters for kernels.
///
/// The types of fields must implement [`Params`]. Each struct has a `source` method which
/// returns its definition in kernels.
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

        impl $name {
            /// Return the definition of this struct in kernels.
            $vis fn source() -> String {
                let fields = [
                    $(<$type as $crate::Params>::declare(stringify!($field))),*
                ];
                format!("struct {} {{\n    {};\n}};\n", stringify!($name), fields.join(";\n    "))
            }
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

    pub(crate) struct ElementwiseParams {
        pub shape: Dims,
        pub out_strides: Dims,
        pub a_strides: Dims,
        pub b_strides: Dims,

        /// Additional parameters used by some unary operations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }

    pub(crate) struct SelectParams {
        pub shape: Dims,
        pub cond_strides: Dims,
        pub a_strides: Dims,
        pub b_strides: Dims,
        pub out_strides: Dims,
    }

    pub(crate) struct FillParams {
        pub value: f32,
    }

    pub(crate) struct GatherParams {
        /// Number of elements in each entry that is selected.
        pub entry_len: u32,
        pub n_indices: u32,

        /// Size of the indexed dimension.
        pub axis_size: u32,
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

    /// The input coordinate for output coordinate `i` is `i * scale + offset`.
    pub(crate) struct ResizeParams {
        pub in_h: u32,
        pub in_w: u32,
        pub out_h: u32,
        pub out_w: u32,
        pub scale_y: f32,
        pub scale_x: f32,
        pub offset_y: f32,
        pub offset_x: f32,
    }

    pub(crate) struct GridSampleParams {
        pub channels: u32,
        pub in_h: u32,
        pub in_w: u32,
        pub out_h: u32,
        pub out_w: u32,

        /// Values which convert a coordinate in `[0, 1]` to a position in pixels.
        pub scale_y: f32,
        pub scale_x: f32,
        pub offset: f32,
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

    pub(crate) struct ReduceParams {
        pub row_len: u32,
    }

    pub(crate) struct SoftmaxParams {
        pub row_len: u32,
        pub bias_stride: u32,

        /// Shape and strides of outer dimensions of `bias`, innermost first.
        pub outer_shape: [u32; MAX_DIMS - 1],
        pub bias_outer_strides: [u32; MAX_DIMS - 1],
    }

    pub(crate) struct LayerNormParams {
        pub row_len: u32,

        /// Number of channels for instance normalization. Each row is one channel.
        pub channels: u32,
        pub epsilon: f32,
    }

    /// Parameters for the steps of a Winograd convolution.
    ///
    /// The output is divided into tiles, which are ordered by batch, row and column.
    pub(crate) struct WinogradParams {
        pub in_channels: u32,
        pub out_channels: u32,
        pub in_h: u32,
        pub in_w: u32,
        pub out_h: u32,
        pub out_w: u32,
        pub pad_top: u32,
        pub pad_left: u32,

        /// Number of tiles in each dimension of an image.
        pub tiles_h: u32,
        pub tiles_w: u32,

        /// Range of tiles to process. This consists of whole rows of tiles.
        pub first_tile: u32,
        pub n_tiles: u32,

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }

    /// Parameters for matrix multiplications which are written using rten-tile.
    pub(crate) struct TileMatMulParams {
        pub matmul: MatMulParams,

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }

    /// Parameters for the operations after a matrix multiplication.
    pub(crate) struct MatMulOutputParams {
        pub rows: u32,
        pub cols: u32,

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }

    /// Parameters for one time step of a GRU.
    pub(crate) struct GruParams {
        pub seq_len: u32,
        pub batch: u32,
        pub hidden_size: u32,

        /// Number of steps before this one.
        pub step: u32,

        /// Bit `i` is set if direction `i` processes the sequence in reverse.
        pub reverse_dirs: u32,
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

/// Declares a kernel which has `N` buffers and parameters of type `P`.
///
/// The kernel is implemented by the function that [`tile_kernel`] uses for the same name.
pub(crate) struct KernelDef<P, const N: usize> {
    name: &'static str,
    params: PhantomData<fn(P)>,
}

impl<P: Params, const N: usize> KernelDef<P, N> {
    const fn new(name: &'static str) -> Self {
        KernelDef {
            name,
            params: PhantomData,
        }
    }

    /// Record a command to run this kernel. This does nothing if the grid is empty.
    ///
    /// Fails if the kernel would access elements outside of the buffers.
    ///
    /// # Safety
    ///
    /// See [`Commands::dispatch`].
    pub unsafe fn dispatch(
        &self,
        commands: &mut dyn Commands,
        variant: i32,
        buffers: [BufferSlice; N],
        params: &P,
        grid: Grid,
    ) -> Result<(), GpuError> {
        let kernel = Kernel {
            name: self.name,
            variant,
        };
        check_launch(kernel, &buffers, params, grid)?;
        // Safety: The caller ensures that this is safe.
        unsafe { commands.dispatch(kernel, &buffers, params.as_bytes(), grid) }
    }

    /// Return the type of elements in each buffer.
    pub fn dtypes(&self, variant: i32) -> [DataType; N] {
        let kernel = tile_kernel(Kernel {
            name: self.name,
            variant,
        });
        let dtypes = kernel.expect("kernel should be defined").dtypes();
        dtypes
            .try_into()
            .expect("kernel should have the declared number of buffers")
    }
}

pub(crate) const MATMUL_TILES: KernelDef<TileMatMulParams, 5> = KernelDef::new("matmul_tiles");
pub(crate) const UNARY: KernelDef<ElementwiseParams, 2> = KernelDef::new("unary");
pub(crate) const BINARY: KernelDef<ElementwiseParams, 3> = KernelDef::new("binary");
pub(crate) const SELECT: KernelDef<SelectParams, 4> = KernelDef::new("select");
pub(crate) const FILL: KernelDef<FillParams, 1> = KernelDef::new("fill");
pub(crate) const GATHER: KernelDef<GatherParams, 3> = KernelDef::new("gather");
pub(crate) const CONV_DEPTHWISE: KernelDef<WindowParams, 4> = KernelDef::new("conv_depthwise");
pub(crate) const POOL: KernelDef<WindowParams, 2> = KernelDef::new("pool");
pub(crate) const RESIZE_LINEAR: KernelDef<ResizeParams, 2> = KernelDef::new("resize_linear");
pub(crate) const GRID_SAMPLE: KernelDef<GridSampleParams, 3> = KernelDef::new("grid_sample");
pub(crate) const IM2COL: KernelDef<WindowParams, 2> = KernelDef::new("im2col");
pub(crate) const COL2IM: KernelDef<WindowParams, 3> = KernelDef::new("col2im");
pub(crate) const GRU_STEP: KernelDef<GruParams, 4> = KernelDef::new("gru_step");
pub(crate) const REDUCE: KernelDef<ReduceParams, 2> = KernelDef::new("reduce");
pub(crate) const SOFTMAX: KernelDef<SoftmaxParams, 3> = KernelDef::new("softmax");
pub(crate) const LAYER_NORM: KernelDef<LayerNormParams, 4> = KernelDef::new("layer_norm");
pub(crate) const MATMUL_OUTPUT: KernelDef<MatMulOutputParams, 4> = KernelDef::new("matmul_output");
pub(crate) const WINOGRAD_WEIGHTS: KernelDef<WinogradParams, 2> =
    KernelDef::new("winograd_weights");
pub(crate) const WINOGRAD_INPUT: KernelDef<WinogradParams, 2> = KernelDef::new("winograd_input");
pub(crate) const WINOGRAD_OUTPUT: KernelDef<WinogradParams, 4> = KernelDef::new("winograd_output");

/// Return definitions of the constants and parameter structs used by kernels.
pub fn params_source() -> String {
    let mut result = format!("#define MAX_DIMS {MAX_DIMS}\n");
    macro_rules! add_sources {
        ($($name:ident),* $(,)?) => {
            $(result += &$name::source();)*
        };
    }
    add_sources![
        Dims,
        ElementwiseParams,
        SelectParams,
        FillParams,
        GatherParams,
        WindowParams,
        ResizeParams,
        GridSampleParams,
        MatMulParams,
        TileMatMulParams,
        AttentionParams,
        ReduceParams,
        SoftmaxParams,
        LayerNormParams,
        GruParams,
        MatMulOutputParams,
        WinogradParams,
    ];
    result
}

/// Return definitions of constants for each [`UnaryOp`], such as `UNARY_RELU`, for use by
/// kernels that a backend implements itself.
pub fn unary_op_constants() -> String {
    let mut result = String::new();
    for op in UnaryOp::ALL {
        // Convert a value such as `LeakyRelu { alpha: 1. }` to `LEAKY_RELU`.
        let mut name = "UNARY".to_string();
        for c in (format!("{op:?}").chars()).take_while(|c| c.is_alphanumeric()) {
            if c.is_uppercase() {
                name.push('_');
            }
            name.push(c.to_ascii_uppercase());
        }
        result += &format!("#define {name} {}\n", op.code());
    }
    result
}

#[cfg(test)]
mod tests {
    use super::{Params, SoftmaxParams, unary_op_constants};

    #[test]
    fn test_params_source() {
        assert_eq!(
            SoftmaxParams::source(),
            "struct SoftmaxParams {
    uint row_len;
    uint bias_stride;
    uint outer_shape[4];
    uint bias_outer_strides[4];
};
"
        );
        assert_eq!(SoftmaxParams::declare("params"), "SoftmaxParams params");
    }

    #[test]
    fn test_unary_op_constants() {
        let source = unary_op_constants();
        assert!(source.starts_with("#define UNARY_IDENTITY 0\n"));
        assert!(source.contains("#define UNARY_LEAKY_RELU "));
    }
}
