//! Declarations of kernels and their parameters, which are shared by all backends.

use std::marker::PhantomData;
use std::ops::Range;

use crate::GpuError;
use crate::device::{BufferSlice, Commands, Grid, Kernel};
use crate::elementwise::N_ARGS;
#[cfg(doc)]
use crate::elementwise::UnaryOp;
use crate::kernels::MAX_DIMS;
use crate::tensor::DataType;
use crate::tiles::check_launch;

/// Types which can be passed to kernels as parameters.
///
/// # Safety
///
/// Types must have the same layout as the type in kernels, and must consist of 4-byte
/// values without padding.
pub unsafe trait Params: Copy {
    /// Return the declaration of a variable with this type in kernels.
    fn declare(name: &str) -> String;

    /// Return the name of this type in WGSL.
    fn wgsl_type() -> String;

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

    fn wgsl_type() -> String {
        "u32".to_string()
    }
}

// Safety: As above.
unsafe impl Params for f32 {
    fn declare(name: &str) -> String {
        format!("float {name}")
    }

    fn wgsl_type() -> String {
        "f32".to_string()
    }
}

// Safety: Arrays don't have padding between elements. Backends use layouts where
// this is also true in kernels.
unsafe impl<T: Params, const N: usize> Params for [T; N] {
    fn declare(name: &str) -> String {
        T::declare(&format!("{name}[{N}]"))
    }

    fn wgsl_type() -> String {
        format!("array<{}, {N}>", T::wgsl_type())
    }
}

/// Define structs which contain parameters for kernels.
///
/// The types of fields must implement [`Params`]. Each struct has `source` and
/// `wgsl_source` methods which return its definition in kernels.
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

            fn wgsl_type() -> String {
                stringify!($name).to_string()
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

        impl $name {
            /// Return the definition of this struct in kernels.
            $vis fn source() -> String {
                let fields = [
                    $(<$type as $crate::Params>::declare(stringify!($field))),*
                ];
                format!("struct {} {{\n    {};\n}};\n", stringify!($name), fields.join(";\n    "))
            }

            /// Return the definition of this struct in WGSL.
            #[allow(dead_code)]
            $vis fn wgsl_source() -> String {
                let fields = [
                    $(format!(
                        "    {}: {},\n",
                        stringify!($field),
                        <$type as $crate::Params>::wgsl_type()
                    )),*
                ];
                format!("struct {} {{\n{}}}\n", stringify!($name), fields.concat())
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
        pub row_len: u32,

        /// Number of rows in the input.
        pub rows: u32,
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

/// Types of buffers which are passed to kernels.
///
/// Backends define types with the same names.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum BufferType {
    Floats,
    Ints,
    OutFloats,
}

impl BufferType {
    /// Return the type of elements in the buffer.
    pub(crate) fn dtype(self) -> DataType {
        match self {
            Self::Floats | Self::OutFloats => DataType::Float32,
            Self::Ints => DataType::Int32,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Floats => "Floats",
            Self::Ints => "Ints",
            Self::OutFloats => "OutFloats",
        }
    }
}

/// How the work done by a kernel is divided. See [`Grid`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum GridType {
    Elements,
    Rows,
    Tiles,
}

/// Declares a kernel which has `N` buffers and parameters of type `P`.
///
/// The kernel is implemented by the WGSL module in `src/wgsl` with the same name.
pub(crate) struct KernelDef<P, const N: usize> {
    name: &'static str,
    buffers: [BufferType; N],
    grid: GridType,
    params: PhantomData<fn(P)>,
}

impl<P: Params, const N: usize> KernelDef<P, N> {
    const fn new(name: &'static str, grid: GridType, buffers: [BufferType; N]) -> Self {
        KernelDef {
            name,
            buffers,
            grid,
            params: PhantomData,
        }
    }

    /// Record a command to run this kernel. This does nothing if the grid is empty.
    ///
    /// Fails if the kernel is written using rten-tile and would access elements outside of
    /// the buffers.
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
        let grid_type = match grid {
            Grid::Elements(_) => GridType::Elements,
            Grid::Rows { .. } => GridType::Rows,
            Grid::Tiles { .. } => GridType::Tiles,
        };
        assert_eq!(grid_type, self.grid);
        let kernel = Kernel {
            name: self.name,
            variant,
        };
        check_launch(kernel, &buffers, params, grid)?;
        // Safety: The caller ensures that this is safe.
        unsafe { commands.dispatch(kernel, &buffers, params.as_bytes(), grid) }
    }

    /// Return the type of elements in each buffer.
    pub fn dtypes(&self) -> [DataType; N] {
        self.buffers.map(|buffer| buffer.dtype())
    }

    fn signature(&self) -> KernelSignature {
        KernelSignature {
            name: self.name,
            buffers: self.buffers.to_vec(),
            params: P::wgsl_type(),
        }
    }
}

use BufferType::{Floats, Ints, OutFloats};
use GridType::{Elements, Rows, Tiles};

/// This is not in [`kernel_signatures`], because it doesn't have a handwritten version.
pub(crate) const MATMUL_TILES: KernelDef<TileMatMulParams, 5> = KernelDef::new(
    "matmul_tiles",
    Tiles,
    [Floats, Floats, Floats, Floats, OutFloats],
);
pub(crate) const UNARY: KernelDef<ElementwiseParams, 2> =
    KernelDef::new("unary", Elements, [Floats, OutFloats]);
pub(crate) const BINARY: KernelDef<ElementwiseParams, 3> =
    KernelDef::new("binary", Elements, [Floats, Floats, OutFloats]);
pub(crate) const SELECT: KernelDef<SelectParams, 4> =
    KernelDef::new("select", Elements, [Ints, Floats, Floats, OutFloats]);
pub(crate) const FILL: KernelDef<FillParams, 1> = KernelDef::new("fill", Elements, [OutFloats]);
pub(crate) const GATHER: KernelDef<GatherParams, 3> =
    KernelDef::new("gather", Elements, [Floats, Ints, OutFloats]);
pub(crate) const CONV_DEPTHWISE: KernelDef<WindowParams, 4> = KernelDef::new(
    "conv_depthwise",
    Elements,
    [Floats, Floats, Floats, OutFloats],
);
pub(crate) const POOL: KernelDef<WindowParams, 2> =
    KernelDef::new("pool", Elements, [Floats, OutFloats]);
pub(crate) const RESIZE_LINEAR: KernelDef<ResizeParams, 2> =
    KernelDef::new("resize_linear", Elements, [Floats, OutFloats]);
pub(crate) const GRID_SAMPLE: KernelDef<GridSampleParams, 3> =
    KernelDef::new("grid_sample", Elements, [Floats, Floats, OutFloats]);
pub(crate) const IM2COL: KernelDef<WindowParams, 2> =
    KernelDef::new("im2col", Elements, [Floats, OutFloats]);
pub(crate) const COL2IM: KernelDef<WindowParams, 3> =
    KernelDef::new("col2im", Elements, [Floats, Floats, OutFloats]);
pub(crate) const GRU_STEP: KernelDef<GruParams, 4> =
    KernelDef::new("gru_step", Elements, [Floats, Floats, Floats, OutFloats]);
pub(crate) const REDUCE: KernelDef<ReduceParams, 2> =
    KernelDef::new("reduce", Rows, [Floats, OutFloats]);
pub(crate) const SOFTMAX: KernelDef<SoftmaxParams, 3> =
    KernelDef::new("softmax", Rows, [Floats, Floats, OutFloats]);
pub(crate) const LAYER_NORM: KernelDef<LayerNormParams, 4> =
    KernelDef::new("layer_norm", Rows, [Floats, Floats, Floats, OutFloats]);
pub(crate) const MATMUL_OUTPUT: KernelDef<MatMulOutputParams, 4> = KernelDef::new(
    "matmul_output",
    Elements,
    [Floats, Floats, Floats, OutFloats],
);
pub(crate) const WINOGRAD_WEIGHTS: KernelDef<WinogradParams, 2> =
    KernelDef::new("winograd_weights", Elements, [Floats, OutFloats]);
pub(crate) const WINOGRAD_INPUT: KernelDef<WinogradParams, 2> =
    KernelDef::new("winograd_input", Elements, [Floats, OutFloats]);
pub(crate) const WINOGRAD_OUTPUT: KernelDef<WinogradParams, 4> = KernelDef::new(
    "winograd_output",
    Elements,
    [Floats, Floats, Floats, OutFloats],
);

/// Describes a kernel that is shared by all backends.
pub struct KernelSignature {
    pub name: &'static str,
    pub buffers: Vec<BufferType>,

    /// Name of the parameter struct.
    pub params: String,
}

/// Return descriptions of the kernels that are shared by all backends.
pub fn kernel_signatures() -> Vec<KernelSignature> {
    vec![
        UNARY.signature(),
        BINARY.signature(),
        SELECT.signature(),
        FILL.signature(),
        GATHER.signature(),
        CONV_DEPTHWISE.signature(),
        POOL.signature(),
        RESIZE_LINEAR.signature(),
        GRID_SAMPLE.signature(),
        IM2COL.signature(),
        COL2IM.signature(),
        GRU_STEP.signature(),
        REDUCE.signature(),
        SOFTMAX.signature(),
        LAYER_NORM.signature(),
        MATMUL_OUTPUT.signature(),
        WINOGRAD_WEIGHTS.signature(),
        WINOGRAD_INPUT.signature(),
        WINOGRAD_OUTPUT.signature(),
    ]
}

/// Return the WGSL source of the kernels that are shared by all backends.
///
/// The rten-wgsl crate translates these to the languages used by each backend. Run its
/// tests with the environment variable `RTEN_UPDATE_KERNELS=1` after changing them.
#[cfg(feature = "testing")]
pub fn wgsl_sources() -> [String; 19] {
    let header = wgsl_header();
    [
        concat!(
            include_str!("wgsl/elementwise.wgsl"),
            include_str!("wgsl/unary_ops.wgsl"),
            include_str!("wgsl/unary.wgsl")
        ),
        concat!(
            include_str!("wgsl/elementwise.wgsl"),
            include_str!("wgsl/unary_ops.wgsl"),
            include_str!("wgsl/binary.wgsl")
        ),
        concat!(
            include_str!("wgsl/elementwise.wgsl"),
            include_str!("wgsl/select.wgsl")
        ),
        include_str!("wgsl/fill.wgsl"),
        include_str!("wgsl/gather.wgsl"),
        concat!(
            include_str!("wgsl/unary_ops.wgsl"),
            include_str!("wgsl/conv_depthwise.wgsl")
        ),
        include_str!("wgsl/pool.wgsl"),
        include_str!("wgsl/resize_linear.wgsl"),
        include_str!("wgsl/grid_sample.wgsl"),
        include_str!("wgsl/im2col.wgsl"),
        include_str!("wgsl/col2im.wgsl"),
        include_str!("wgsl/gru_step.wgsl"),
        concat!(
            include_str!("wgsl/rows.wgsl"),
            include_str!("wgsl/reduce.wgsl")
        ),
        concat!(
            include_str!("wgsl/rows.wgsl"),
            include_str!("wgsl/softmax.wgsl")
        ),
        concat!(
            include_str!("wgsl/rows.wgsl"),
            include_str!("wgsl/layer_norm.wgsl")
        ),
        concat!(
            include_str!("wgsl/unary_ops.wgsl"),
            include_str!("wgsl/matmul_output.wgsl")
        ),
        concat!(
            include_str!("wgsl/winograd.wgsl"),
            include_str!("wgsl/winograd_weights.wgsl")
        ),
        concat!(
            include_str!("wgsl/winograd.wgsl"),
            include_str!("wgsl/winograd_input.wgsl")
        ),
        concat!(
            include_str!("wgsl/winograd.wgsl"),
            include_str!("wgsl/unary_ops.wgsl"),
            include_str!("wgsl/winograd_output.wgsl")
        ),
    ]
    .map(|source| format!("{header}{source}"))
}

/// Return the definitions that are available to all WGSL kernels.
#[cfg(feature = "testing")]
pub fn wgsl_header() -> String {
    use crate::elementwise::{BinaryOp, UnaryOp};
    use crate::kernels::{
        COL2IM_HAS_BIAS, DEPTHWISE_HAS_BIAS, DEPTHWISE_MAX_TILED_KERNEL, DEPTHWISE_TILE,
        GRU_HAS_BIAS, PoolOp,
    };
    use crate::rows::{LayerNormOp, ReduceOp, SoftmaxOp};
    use crate::util::{MATMUL_HAS_ADDEND, MATMUL_HAS_COLUMN_BIAS, MATMUL_HAS_ROW_BIAS};
    use crate::winograd::{WINOGRAD_HAS_ADDEND, WINOGRAD_HAS_BIAS};

    // Convert a value such as `LeakyRelu { alpha: 1. }` to `LEAKY_RELU`.
    let constant_name = |debug: String| {
        let mut name = String::new();
        for c in debug.chars().take_while(|c| c.is_alphanumeric()) {
            if c.is_uppercase() && !name.is_empty() {
                name.push('_');
            }
            name.push(c.to_ascii_uppercase());
        }
        name
    };

    let mut variants: Vec<(String, i32)> = Vec::new();
    for op in UnaryOp::ALL {
        variants.push((
            format!("UNARY_{}", constant_name(format!("{op:?}"))),
            op.code(),
        ));
    }
    for op in BinaryOp::ALL {
        variants.push((
            format!("BINARY_{}", constant_name(format!("{op:?}"))),
            op.code(),
        ));
    }
    for op in PoolOp::ALL {
        variants.push((
            format!("POOL_{}", constant_name(format!("{op:?}"))),
            op as i32,
        ));
    }
    for op in ReduceOp::ALL {
        variants.push((
            format!("REDUCE_{}", constant_name(format!("{op:?}"))),
            op.code(),
        ));
    }
    let layer_norm = |has_scale, has_bias, rms, is_instance_norm| {
        LayerNormOp {
            has_scale,
            has_bias,
            rms,
            is_instance_norm,
        }
        .code()
    };
    let softmax = |has_bias, flush_nans, log| {
        SoftmaxOp {
            has_bias,
            flush_nans,
            log,
        }
        .code()
    };
    let flags = [
        ("MATMUL_HAS_ROW_BIAS", MATMUL_HAS_ROW_BIAS),
        ("MATMUL_HAS_COLUMN_BIAS", MATMUL_HAS_COLUMN_BIAS),
        ("MATMUL_HAS_ADDEND", MATMUL_HAS_ADDEND),
        (
            "LAYER_NORM_HAS_SCALE",
            layer_norm(true, false, false, false),
        ),
        ("LAYER_NORM_HAS_BIAS", layer_norm(false, true, false, false)),
        ("LAYER_NORM_RMS", layer_norm(false, false, true, false)),
        (
            "LAYER_NORM_IS_INSTANCE_NORM",
            layer_norm(false, false, false, true),
        ),
        ("SOFTMAX_HAS_BIAS", softmax(true, false, false)),
        ("SOFTMAX_FLUSH_NANS", softmax(false, true, false)),
        ("SOFTMAX_LOG", softmax(false, false, true)),
        ("COL2IM_HAS_BIAS", COL2IM_HAS_BIAS),
        ("DEPTHWISE_HAS_BIAS", DEPTHWISE_HAS_BIAS),
        ("GRU_HAS_BIAS", GRU_HAS_BIAS),
        ("WINOGRAD_HAS_BIAS", WINOGRAD_HAS_BIAS),
        ("WINOGRAD_HAS_ADDEND", WINOGRAD_HAS_ADDEND),
    ];
    variants.extend(flags.map(|(name, value)| (name.to_string(), value)));

    let mut header = format!(
        "override VARIANT: i32;
override WORKGROUP_SIZE: u32;
const LOWEST: f32 = {:?};
const MAX_DIMS: u32 = {MAX_DIMS};
// Vulkan devices can have one thread in each subgroup.
const MAX_SUBGROUPS: u32 = 256;
const DEPTHWISE_TILE_H: u32 = {};
const DEPTHWISE_TILE_W: u32 = {};
const DEPTHWISE_TILE_LEN: u32 = {};
const DEPTHWISE_MAX_TILED_KERNEL: u32 = {DEPTHWISE_MAX_TILED_KERNEL};
",
        f32::MIN,
        DEPTHWISE_TILE[0],
        DEPTHWISE_TILE[1],
        DEPTHWISE_TILE[0] * DEPTHWISE_TILE[1],
    );
    for (name, value) in variants {
        header += &format!("const {name}: i32 = {value};\n");
    }
    for (_, wgsl_source) in param_sources() {
        header += &wgsl_source;
    }
    header
}

/// Return the definitions of parameter structs in the languages used by backends,
/// and in WGSL.
fn param_sources() -> [(String, String); 17] {
    macro_rules! sources {
        ($($name:ident),* $(,)?) => {
            [$(($name::source(), $name::wgsl_source())),*]
        };
    }
    sources![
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
    ]
}

/// Return definitions of the constants and parameter structs used by kernels.
pub fn params_source() -> String {
    let mut result = format!("#define MAX_DIMS {MAX_DIMS}\n");
    for (source, _) in param_sources() {
        result += &source;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::{Params, SoftmaxParams};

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
}
