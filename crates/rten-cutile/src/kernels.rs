//! Kernels written using cuTile.
//!
//! These have the same behavior as the WGSL kernels in rten-gpu with the same names.
//!
//! Kernels are safe functions which are launched by the functions in `launch.rs`.
//!
//! Operations are identified by `i32` constants, because const generic parameters can't be enums.
//! These match the WGSL constants with the same names. They are defined in the functions that use
//! them, because cuTile adds all of a module's constants to the generated code each time that a
//! function is called, which makes compiling kernels take twice as long.

/// Number of elements that each tile block computes, for kernels which compute elements of a
/// grid.
pub(crate) const LANES: usize = 256;

#[cutile::module]
pub(crate) mod kernels {
    // `cutile::module` replaces types such as `Tile` with a type for each number of dimensions,
    // such as `Tile_1`.
    use cutile::core::{
        Latency, LoadTileLike, PartitionMut_2, PartitionMut_3, PointerTile_0, PointerTile_1,
        Reshape, ReshapePtr, Shape_0, Shape_1, Shape_2, Shape_3, Shape_4, Shape_5,
        StoreTileAtCurrentBlock, Tensor_1, Tensor_2, Tensor_3, Tensor_4, Tensor_5, Tile_0, Tile_1,
        Tile_2, Tile_3, Tile_4, Tile_5, Token, absf, broadcast_scalar, cat, ceil, ceil_div,
        constant, convert_scalar, convert_tile, cos, eq_tile, exp, exti, floor, fma, ftz, ge_tile,
        get_tensor_stride, gt_tile, iota, load_ptr_tko, log, lt_tile, max_tile, min_tile, mma,
        ne_tile, negf, ordering, pointer_to_tile, pow, program_id, reduce_max, reduce_sum,
        rounding, scope, select, sin, sqrt, tanh, tf32, tile_to_scalar,
    };

    // This must match `LANES`.
    const N: i32 = 256;

    const LOWEST: f32 = -3.40282347e38f32;

    fn splat(x: i32) -> Tile<i32, { [256] }> {
        broadcast_scalar(x, shape![256])
    }

    fn splatf(x: f32) -> Tile<f32, { [256] }> {
        broadcast_scalar(x, shape![256])
    }

    fn splat_2d<const R: i32, const C: i32>(x: f32) -> Tile<f32, { [R, C] }> {
        broadcast_scalar(x, shape![R, C])
    }

    fn clamp(x: Tile<f32, { [256] }>, low: f32, high: f32) -> Tile<f32, { [256] }> {
        min_tile(max_tile(x, splatf(low)), splatf(high))
    }

    /// Return the position of each lane in the grid, in row-major order.
    fn grid_index() -> Tile<i32, { [256] }> {
        let start: i32 = program_id(0) * N;
        splat(start) + iota(shape![256])
    }

    /// Return a mask of lanes where `0 <= x < size`.
    fn in_range(x: Tile<i32, { [256] }>, size: i32) -> Tile<bool, { [256] }> {
        ge_tile(x, splat(0i32)) & lt_tile(x, splat(size))
    }

    /// Load the elements where `mask` is true and `index` is inside the tensor. Others are set
    /// to `fill`.
    fn gather_elements(
        x: &Tensor<f32, { [-1] }>,
        index: Tile<i32, { [256] }>,
        mask: Tile<bool, { [256] }>,
        fill: f32,
    ) -> Tile<f32, { [256] }> {
        let len: i32 = x.shape()[0];
        let mask = mask & in_range(index, len);
        let index: Tile<i64, { [256] }> = exti(index);
        let stride: Tile<i32, { [256] }> = splat(get_tensor_stride(x, 0i32));
        let stride: Tile<i64, { [256] }> = exti(stride);
        let base: PointerTile<*const f32, { [] }> = pointer_to_tile(x.as_ptr());
        let base: PointerTile<*const f32, { [1] }> = base.reshape(shape![1]);
        let base: PointerTile<*const f32, { [256] }> = base.broadcast(shape![256]);
        let ptrs: PointerTile<*const f32, { [256] }> = base.offset_tile(index * stride);
        // Safety: Lanes where `mask` is false are not loaded. This includes all lanes where `index`
        // is outside the tensor.
        let result: (Tile<f32, { [256] }>, Token) = unsafe {
            load_ptr_tko(
                ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(mask),
                Some(fill),
                None,
                Latency::<0>,
            )
        };
        result.0
    }

    /// Return `a * b + c`.
    fn muladd<const R: i32, const C: i32>(
        a: Tile<f32, { [R, C] }>,
        b: Tile<f32, { [R, C] }>,
        c: f32,
    ) -> Tile<f32, { [R, C] }> {
        fma(
            a,
            b,
            splat_2d::<R, C>(c),
            rounding::NearestEven,
            ftz::Disabled,
        )
    }

    fn erf<const R: i32, const C: i32>(x: Tile<f32, { [R, C] }>) -> Tile<f32, { [R, C] }> {
        let x_abs = absf(x);
        let square = x * x;

        let high = muladd::<R, C>(x_abs, splat_2d::<R, C>(-1.72853470e-5f32), 3.83197126e-4f32);
        let low = muladd::<R, C>(x_abs, splat_2d::<R, C>(-3.88396438e-3f32), 2.42546219e-2f32);
        let y = fma(high, square, low, rounding::NearestEven, ftz::Disabled);
        let y = muladd::<R, C>(y, x_abs, -1.06777877e-1f32);
        let y = muladd::<R, C>(y, x_abs, -6.34846687e-1f32);
        let y = muladd::<R, C>(y, x_abs, -1.28717512e-1f32);
        let y = fma(y, x_abs, negf(x_abs), rounding::NearestEven, ftz::Disabled);
        let y = splat_2d::<R, C>(1.0f32) - exp(y);
        let large = select(lt_tile(x, splat_2d::<R, C>(0.0f32)), negf(y), y);

        let y = muladd::<R, C>(
            square,
            splat_2d::<R, C>(-5.96761703e-4f32),
            4.99119423e-3f32,
        );
        let y = muladd::<R, C>(y, square, -2.67681349e-2f32);
        let y = muladd::<R, C>(y, square, 1.12819925e-1f32);
        let y = muladd::<R, C>(y, square, -3.76125336e-1f32);
        let y = muladd::<R, C>(y, square, 1.28379166e-1f32);
        let small = fma(y, x, x, rounding::NearestEven, ftz::Disabled);

        select(
            gt_tile(x_abs, splat_2d::<R, C>(0.927734375f32)),
            large,
            small,
        )
    }

    fn sigmoid<const R: i32, const C: i32>(x: Tile<f32, { [R, C] }>) -> Tile<f32, { [R, C] }> {
        splat_2d::<R, C>(1.0f32) / (splat_2d::<R, C>(1.0f32) + exp(negf(x)))
    }

    fn clamp_2d<const R: i32, const C: i32>(
        x: Tile<f32, { [R, C] }>,
        low: f32,
        high: f32,
    ) -> Tile<f32, { [R, C] }> {
        min_tile(max_tile(x, splat_2d::<R, C>(low)), splat_2d::<R, C>(high))
    }

    /// Apply a `UnaryOp`.
    fn apply_unary<const OP: i32, const R: i32, const C: i32>(
        x: Tile<f32, { [R, C] }>,
        arg0: f32,
        arg1: f32,
    ) -> Tile<f32, { [R, C] }> {
        const UNARY_IDENTITY: i32 = 0;
        const UNARY_ERF: i32 = 1;
        const UNARY_EXP: i32 = 2;
        const UNARY_GELU: i32 = 3;
        const UNARY_APPROX_GELU: i32 = 4;
        const UNARY_NEG: i32 = 5;
        const UNARY_RELU: i32 = 6;
        const UNARY_SIGMOID: i32 = 7;
        const UNARY_SILU: i32 = 8;
        const UNARY_SQRT: i32 = 9;
        const UNARY_TANH: i32 = 10;
        const UNARY_ABS: i32 = 11;
        const UNARY_COS: i32 = 12;
        const UNARY_SIN: i32 = 13;
        const UNARY_LOG: i32 = 14;
        const UNARY_RECIPROCAL: i32 = 15;
        const UNARY_CEIL: i32 = 16;
        const UNARY_FLOOR: i32 = 17;
        const UNARY_SOFTPLUS: i32 = 18;
        const UNARY_HARD_SWISH: i32 = 19;
        const UNARY_LEAKY_RELU: i32 = 20;
        const UNARY_CLIP: i32 = 21;
        const UNARY_HARD_SIGMOID: i32 = 22;
        const UNARY_ELU: i32 = 23;
        const UNARY_SWISH: i32 = 24;

        let one = splat_2d::<R, C>(1.0f32);
        let zero = splat_2d::<R, C>(0.0f32);
        if OP == UNARY_ERF {
            erf::<R, C>(x)
        } else if OP == UNARY_EXP {
            exp(x)
        } else if OP == UNARY_GELU {
            x * splat_2d::<R, C>(0.5f32) * (one + erf::<R, C>(x * splat_2d::<R, C>(0.70710678f32)))
        } else if OP == UNARY_APPROX_GELU {
            let cube = x * x * x;
            let y = splat_2d::<R, C>(0.79788456f32) * (x + splat_2d::<R, C>(0.044715f32) * cube);
            splat_2d::<R, C>(0.5f32) * x * (one + tanh(y))
        } else if OP == UNARY_NEG {
            negf(x)
        } else if OP == UNARY_RELU {
            max_tile(x, zero)
        } else if OP == UNARY_SIGMOID {
            sigmoid::<R, C>(x)
        } else if OP == UNARY_SILU {
            x / (one + exp(negf(x)))
        } else if OP == UNARY_SQRT {
            sqrt(x, rounding::NearestEven, ftz::Disabled)
        } else if OP == UNARY_TANH {
            tanh(x)
        } else if OP == UNARY_ABS {
            absf(x)
        } else if OP == UNARY_COS {
            cos(x)
        } else if OP == UNARY_SIN {
            sin(x)
        } else if OP == UNARY_LOG {
            log(x)
        } else if OP == UNARY_RECIPROCAL {
            one / x
        } else if OP == UNARY_CEIL {
            ceil(x)
        } else if OP == UNARY_FLOOR {
            floor(x)
        } else if OP == UNARY_SOFTPLUS {
            max_tile(x, zero) + log(one + exp(negf(absf(x))))
        } else if OP == UNARY_HARD_SWISH {
            x * clamp_2d::<R, C>(
                x / splat_2d::<R, C>(6.0f32) + splat_2d::<R, C>(0.5f32),
                0.0f32,
                1.0f32,
            )
        } else if OP == UNARY_LEAKY_RELU {
            select(lt_tile(x, zero), x * splat_2d::<R, C>(arg0), x)
        } else if OP == UNARY_CLIP {
            clamp_2d::<R, C>(x, arg0, arg1)
        } else if OP == UNARY_HARD_SIGMOID {
            clamp_2d::<R, C>(
                x * splat_2d::<R, C>(arg0) + splat_2d::<R, C>(arg1),
                0.0f32,
                1.0f32,
            )
        } else if OP == UNARY_ELU {
            select(lt_tile(x, zero), splat_2d::<R, C>(arg0) * (exp(x) - one), x)
        } else if OP == UNARY_SWISH {
            x / (one + exp(negf(splat_2d::<R, C>(arg0) * x)))
        } else {
            x
        }
    }

    /// Compute `x` to the power `y`.
    fn power(x: Tile<f32, { [256] }>, y: Tile<f32, { [256] }>) -> Tile<f32, { [256] }> {
        let zero = splatf(0.0f32);
        let half_y = y * splatf(0.5f32);
        let is_integer = eq_tile(floor(y), y);
        let is_odd: Tile<bool, { [256] }> = ne_tile(floor(half_y), half_y);
        // If `y` is not an integer, there is no result for negative bases.
        let value = pow(select(is_integer, absf(x), x), y);
        let is_negative: Tile<bool, { [256] }> = lt_tile(x, zero);
        let value = select(is_negative & is_odd, negf(value), value);
        let value = select(eq_tile(y, splatf(2.0f32)), x * x, value);
        select(eq_tile(y, zero), splatf(1.0f32), value)
    }

    /// Apply a `BinaryOp`.
    fn apply_binary<const OP: i32>(
        x: Tile<f32, { [256] }>,
        y: Tile<f32, { [256] }>,
    ) -> Tile<f32, { [256] }> {
        const BINARY_ADD: i32 = 0;
        const BINARY_SUB: i32 = 1;
        const BINARY_MUL: i32 = 2;
        const BINARY_DIV: i32 = 3;
        const BINARY_POW: i32 = 4;
        const BINARY_MIN: i32 = 5;
        const BINARY_MAX: i32 = 6;

        if OP == BINARY_SUB {
            x - y
        } else if OP == BINARY_MUL {
            x * y
        } else if OP == BINARY_DIV {
            x / y
        } else if OP == BINARY_POW {
            power(x, y)
        } else if OP == BINARY_MIN {
            min_tile(x, y)
        } else if OP == BINARY_MAX {
            max_tile(x, y)
        } else {
            x + y
        }
    }

    // The following kernels load from an image at positions which can't be expressed as aligned
    // tiles of a tensor. The image is a 1D tensor which contains `[images, in_h, in_w]` elements.

    /// `out` contains the elements of a `[images, kernel_h * kernel_w, positions]` tensor, where
    /// `positions` is the size of the convolution's output.
    #[cutile::entry()]
    fn im2col(
        out: &mut Tensor<f32, { [256] }>,
        a: &Tensor<f32, { [-1] }>,
        len: i32,
        in_h: i32,
        in_w: i32,
        out_h: i32,
        out_w: i32,
        kernel_h: i32,
        kernel_w: i32,
        stride_y: i32,
        stride_x: i32,
        dilation_y: i32,
        dilation_x: i32,
        pad_top: i32,
        pad_left: i32,
    ) {
        let index = grid_index();
        let mask = lt_tile(index, splat(len));
        let position = index % splat(out_h * out_w);
        let rest = index / splat(out_h * out_w);
        let element = rest % splat(kernel_h * kernel_w);
        let image = rest / splat(kernel_h * kernel_w) * splat(in_h * in_w);
        let ky = element / splat(kernel_w);
        let kx = element % splat(kernel_w);
        let y = position / splat(out_w) * splat(stride_y) + ky * splat(dilation_y) - splat(pad_top);
        let x =
            position % splat(out_w) * splat(stride_x) + kx * splat(dilation_x) - splat(pad_left);
        out.store(load_pixel(a, image, y, x, in_h, in_w, mask));
    }

    /// The shape of the output is `[images, out_h * out_w]`.
    #[cutile::entry()]
    fn col2im<const HAS_BIAS: bool>(
        out: &mut Tensor<f32, { [1, 256] }>,
        a: &Tensor<f32, { [-1] }>,
        bias: &Tensor<f32, { [-1] }>,
        out_channels: i32,
        in_h: i32,
        in_w: i32,
        out_h: i32,
        out_w: i32,
        kernel_h: i32,
        kernel_w: i32,
        stride_y: i32,
        stride_x: i32,
        pad_top: i32,
        pad_left: i32,
    ) {
        let image: i32 = program_id(0);
        let position = splat(program_id(1) * N) + iota(shape![256]);
        let mask = lt_tile(position, splat(out_h * out_w));
        let y = position / splat(out_w) + splat(pad_top);
        let x = position % splat(out_w) + splat(pad_left);
        let last_y = y / splat(stride_y);
        let last_x = x / splat(stride_x);
        let first_ky = y % splat(stride_y);
        let first_kx = x % splat(stride_x);
        let matrix = splat(image * kernel_h * kernel_w);

        let mut sum = splatf(0.0f32);
        if HAS_BIAS {
            let offset: Tile<f32, { [1] }> = bias.load_tile(shape![1], [image % out_channels]);
            sum = offset.broadcast(shape![256]);
        }
        let steps_y: i32 = ceil_div(kernel_h, stride_y);
        let steps_x: i32 = ceil_div(kernel_w, stride_x);
        for i in 0i32..steps_y {
            let ky = first_ky + splat(i * stride_y);
            let in_y = last_y - splat(i);
            let row_mask = mask & lt_tile(ky, splat(kernel_h));
            for j in 0i32..steps_x {
                let kx = first_kx + splat(j * stride_x);
                let in_x = last_x - splat(j);
                let row_mask = row_mask & lt_tile(kx, splat(kernel_w));
                let row = (matrix + ky * splat(kernel_w) + kx) * splat(in_h * in_w);
                sum = sum + load_pixel(a, row, in_y, in_x, in_h, in_w, row_mask);
            }
        }
        out.store(sum.reshape(shape![1, 256]));
    }

    /// `out` contains the elements of an `[images, out_h, out_w]` tensor.
    #[cutile::entry()]
    fn pool<const OP: i32>(
        out: &mut Tensor<f32, { [256] }>,
        a: &Tensor<f32, { [-1] }>,
        len: i32,
        in_h: i32,
        in_w: i32,
        out_h: i32,
        out_w: i32,
        kernel_h: i32,
        kernel_w: i32,
        stride_y: i32,
        stride_x: i32,
        pad_top: i32,
        pad_left: i32,
    ) {
        const POOL_MAX: i32 = 0;
        const POOL_AVERAGE: i32 = 1;
        const POOL_AVERAGE_WITH_PADDING: i32 = 2;

        let index = grid_index();
        let mask = lt_tile(index, splat(len));
        let rest = index / splat(out_w);
        let image = rest / splat(out_h);
        let first_y = rest % splat(out_h) * splat(stride_y) - splat(pad_top);
        let first_x = index % splat(out_w) * splat(stride_x) - splat(pad_left);

        let mut highest = splatf(LOWEST);
        let mut sum = splatf(0.0f32);
        let mut count = splatf(0.0f32);
        for ky in 0i32..kernel_h {
            let y = first_y + splat(ky);
            let row_mask = mask & in_range(y, in_h);
            for kx in 0i32..kernel_w {
                let x = first_x + splat(kx);
                let is_inside = row_mask & in_range(x, in_w);
                let source = (image * splat(in_h) + y) * splat(in_w) + x;
                if OP == POOL_MAX {
                    highest = max_tile(highest, gather_elements(a, source, is_inside, LOWEST));
                } else {
                    sum = sum + gather_elements(a, source, is_inside, 0.0f32);
                    count = count + select(is_inside, splatf(1.0f32), splatf(0.0f32));
                }
            }
        }
        if OP == POOL_MAX {
            out.store(highest);
        } else if OP == POOL_AVERAGE {
            out.store(sum / count);
        } else {
            let len: f32 = convert_scalar(kernel_h * kernel_w);
            out.store(sum / splatf(len));
        }
    }

    /// The shape of the output is `[images, out_h * out_w]` and the shape of `weights` is
    /// `[out_channels, kernel_h * kernel_w]`.
    #[cutile::entry()]
    fn conv_depthwise<const HAS_BIAS: bool, const OP: i32>(
        out: &mut Tensor<f32, { [1, 256] }>,
        a: &Tensor<f32, { [-1] }>,
        weights: &Tensor<f32, { [-1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
        in_channels: i32,
        out_channels: i32,
        in_h: i32,
        in_w: i32,
        out_h: i32,
        out_w: i32,
        kernel_h: i32,
        kernel_w: i32,
        stride_y: i32,
        stride_x: i32,
        dilation_y: i32,
        dilation_x: i32,
        pad_top: i32,
        pad_left: i32,
        arg0: f32,
        arg1: f32,
    ) {
        let out_image: i32 = program_id(0);
        let channel: i32 = out_image % out_channels;
        let in_channel: i32 = channel / (out_channels / in_channels);
        let image = splat((out_image / out_channels * in_channels + in_channel) * in_h * in_w);
        let position = splat(program_id(1) * N) + iota(shape![256]);
        let mask = lt_tile(position, splat(out_h * out_w));
        let first_y = position / splat(out_w) * splat(stride_y) - splat(pad_top);
        let first_x = position % splat(out_w) * splat(stride_x) - splat(pad_left);

        let mut sum = splatf(0.0f32);
        if HAS_BIAS {
            let offset: Tile<f32, { [1] }> = bias.load_tile(shape![1], [channel]);
            sum = offset.broadcast(shape![256]);
        }
        for ky in 0i32..kernel_h {
            let y = first_y + splat(ky * dilation_y);
            for kx in 0i32..kernel_w {
                let x = first_x + splat(kx * dilation_x);
                let value = load_pixel(a, image, y, x, in_h, in_w, mask);
                let weight: Tile<f32, { [1, 1] }> =
                    weights.load_tile(shape![1, 1], [channel, ky * kernel_w + kx]);
                let weight: Tile<f32, { [1] }> = weight.reshape(shape![1]);
                sum = sum + value * weight.broadcast(shape![256]);
            }
        }
        let sum: Tile<f32, { [1, 256] }> = sum.reshape(shape![1, 256]);
        out.store(apply_unary::<OP, 1, 256>(sum, arg0, arg1));
    }

    fn lerp(
        a: Tile<f32, { [256] }>,
        b: Tile<f32, { [256] }>,
        weight: Tile<f32, { [256] }>,
    ) -> Tile<f32, { [256] }> {
        a * (splatf(1.0f32) - weight) + b * weight
    }

    /// `out` contains the elements of an `[images, out_h, out_w]` tensor.
    #[cutile::entry()]
    fn resize_linear(
        out: &mut Tensor<f32, { [256] }>,
        a: &Tensor<f32, { [-1] }>,
        len: i32,
        in_h: i32,
        in_w: i32,
        out_h: i32,
        out_w: i32,
        scale_y: f32,
        scale_x: f32,
        offset_y: f32,
        offset_x: f32,
    ) {
        let index = grid_index();
        let mask = lt_tile(index, splat(len));
        let rest = index / splat(out_w);
        let image = rest / splat(out_h) * splat(in_h * in_w);
        let pos_y: Tile<f32, { [256] }> = convert_tile(rest % splat(out_h));
        let pos_x: Tile<f32, { [256] }> = convert_tile(index % splat(out_w));
        let max_y: i32 = in_h - 1i32;
        let max_x: i32 = in_w - 1i32;
        let max_y_float: f32 = convert_scalar(max_y);
        let max_x_float: f32 = convert_scalar(max_x);
        let y = clamp(
            pos_y * splatf(scale_y) + splatf(offset_y),
            0.0f32,
            max_y_float,
        );
        let x = clamp(
            pos_x * splatf(scale_x) + splatf(offset_x),
            0.0f32,
            max_x_float,
        );

        // Limit the integer coordinates too, as converting the maximum to a float can round
        // it up.
        let y0: Tile<i32, { [256] }> = convert_tile(y);
        let x0: Tile<i32, { [256] }> = convert_tile(x);
        let y0 = min_tile(y0, splat(max_y));
        let x0 = min_tile(x0, splat(max_x));
        let y1 = min_tile(y0 + splat(1i32), splat(max_y));
        let x1 = min_tile(x0 + splat(1i32), splat(max_x));

        let row0 = image + y0 * splat(in_w);
        let row1 = image + y1 * splat(in_w);
        let y0_float: Tile<f32, { [256] }> = convert_tile(y0);
        let x0_float: Tile<f32, { [256] }> = convert_tile(x0);
        let weight_x = x - x0_float;
        let top = lerp(
            gather_elements(a, row0 + x0, mask, 0.0f32),
            gather_elements(a, row0 + x1, mask, 0.0f32),
            weight_x,
        );
        let bottom = lerp(
            gather_elements(a, row1 + x0, mask, 0.0f32),
            gather_elements(a, row1 + x1, mask, 0.0f32),
            weight_x,
        );
        out.store(lerp(top, bottom, y - y0_float));
    }

    /// Return elements of an image, or zero for positions outside it.
    fn load_pixel(
        a: &Tensor<f32, { [-1] }>,
        image: Tile<i32, { [256] }>,
        y: Tile<i32, { [256] }>,
        x: Tile<i32, { [256] }>,
        in_h: i32,
        in_w: i32,
        mask: Tile<bool, { [256] }>,
    ) -> Tile<f32, { [256] }> {
        let is_inside = mask & in_range(y, in_h) & in_range(x, in_w);
        gather_elements(a, image + y * splat(in_w) + x, is_inside, 0.0f32)
    }

    /// The shape of the output is `[images, out_h * out_w]` and the shape of `coords` is
    /// `[batch, out_h * out_w, 2]`.
    #[cutile::entry()]
    fn grid_sample(
        out: &mut Tensor<f32, { [1, 256] }>,
        a: &Tensor<f32, { [-1] }>,
        coords: &Tensor<f32, { [-1, -1, -1] }>,
        n_positions: i32,
        channels: i32,
        in_h: i32,
        in_w: i32,
        scale_y: f32,
        scale_x: f32,
        offset: f32,
    ) {
        let out_image: i32 = program_id(0);
        let batch: i32 = out_image / channels;
        let tile: i32 = program_id(1);
        let mask = row_mask(n_positions, tile);
        let coord_x: Tile<f32, { [1, 256, 1] }> =
            coords.load_tile(shape![1, 256, 1], [batch, tile, 0i32]);
        let coord_x: Tile<f32, { [256] }> = coord_x.reshape(shape![256]);
        let coord_y: Tile<f32, { [1, 256, 1] }> =
            coords.load_tile(shape![1, 256, 1], [batch, tile, 1i32]);
        let coord_y: Tile<f32, { [256] }> = coord_y.reshape(shape![256]);

        // Limit positions to a pixel outside the image, so that they can be converted to
        // integers.
        let half = splatf(0.5f32);
        let one = splatf(1.0f32);
        let x = (coord_x + one) * half * splatf(scale_x) + splatf(offset);
        let y = (coord_y + one) * half * splatf(scale_y) + splatf(offset);
        let max_x: f32 = convert_scalar(in_w + 1i32);
        let max_y: f32 = convert_scalar(in_h + 1i32);
        let x = clamp(x, -2.0f32, max_x);
        let y = clamp(y, -2.0f32, max_y);
        let x0: Tile<i32, { [256] }> = convert_tile(floor(x));
        let y0: Tile<i32, { [256] }> = convert_tile(floor(y));
        let x1 = x0 + splat(1i32);
        let y1 = y0 + splat(1i32);
        let weight_x = x - floor(x);
        let weight_y = y - floor(y);

        let image = splat(out_image * in_h * in_w);
        let top_left = load_pixel(a, image, y0, x0, in_h, in_w, mask);
        let top_right = load_pixel(a, image, y0, x1, in_h, in_w, mask);
        let bottom_left = load_pixel(a, image, y1, x0, in_h, in_w, mask);
        let bottom_right = load_pixel(a, image, y1, x1, in_h, in_w, mask);
        let top = top_left + (top_right - top_left) * weight_x;
        let bottom = bottom_left + (bottom_right - bottom_left) * weight_x;
        let value = top + (bottom - top) * weight_y;
        out.store(value.reshape(shape![1, 256]));
    }

    /// Load a column of a tile for a Winograd convolution and transform it.
    fn winograd_input_column(
        a: &Tensor<f32, { [-1] }>,
        image: Tile<i32, { [256] }>,
        y: Tile<i32, { [256] }>,
        x: Tile<i32, { [256] }>,
        in_h: i32,
        in_w: i32,
        mask: Tile<bool, { [256] }>,
    ) -> (
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
    ) {
        let d0 = load_pixel(a, image, y + splat(0i32), x, in_h, in_w, mask);
        let d1 = load_pixel(a, image, y + splat(1i32), x, in_h, in_w, mask);
        let d2 = load_pixel(a, image, y + splat(2i32), x, in_h, in_w, mask);
        let d3 = load_pixel(a, image, y + splat(3i32), x, in_h, in_w, mask);
        let d4 = load_pixel(a, image, y + splat(4i32), x, in_h, in_w, mask);
        let d5 = load_pixel(a, image, y + splat(5i32), x, in_h, in_w, mask);
        winograd_transform_input(d0, d1, d2, d3, d4, d5)
    }

    fn winograd_transform_input(
        d0: Tile<f32, { [256] }>,
        d1: Tile<f32, { [256] }>,
        d2: Tile<f32, { [256] }>,
        d3: Tile<f32, { [256] }>,
        d4: Tile<f32, { [256] }>,
        d5: Tile<f32, { [256] }>,
    ) -> (
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
    ) {
        let four = splatf(4.0f32);
        let five = splatf(5.0f32);
        let a = d4 - four * d2;
        let b = d3 - four * d1;
        let c = d4 - d2;
        let d = splatf(2.0f32) * (d3 - d1);
        (
            four * d0 - five * d2 + d4,
            a + b,
            a - b,
            c + d,
            c - d,
            four * d1 - five * d3 + d5,
        )
    }

    /// The shape of the output is `[36, in_channels * n_tiles]`.
    #[cutile::entry()]
    fn winograd_input(
        out: &mut Tensor<f32, { [36, 256] }>,
        a: &Tensor<f32, { [-1] }>,
        len: i32,
        in_channels: i32,
        in_h: i32,
        in_w: i32,
        pad_top: i32,
        pad_left: i32,
        tiles_h: i32,
        tiles_w: i32,
        first_tile: i32,
        n_tiles: i32,
    ) {
        let index = splat(program_id(1) * N) + iota(shape![256]);
        let mask = lt_tile(index, splat(len));
        let channel = index / splat(n_tiles);
        let tile = index % splat(n_tiles) + splat(first_tile);
        let tile_x = tile % splat(tiles_w);
        let tile_y = tile / splat(tiles_w) % splat(tiles_h);
        let batch = tile / splat(tiles_w * tiles_h);
        let image = (batch * splat(in_channels) + channel) * splat(in_h * in_w);
        let y = tile_y * splat(4i32) - splat(pad_top);
        let x = tile_x * splat(4i32) - splat(pad_left);
        let c0 = winograd_input_column(a, image, y, x + splat(0i32), in_h, in_w, mask);
        let c1 = winograd_input_column(a, image, y, x + splat(1i32), in_h, in_w, mask);
        let c2 = winograd_input_column(a, image, y, x + splat(2i32), in_h, in_w, mask);
        let c3 = winograd_input_column(a, image, y, x + splat(3i32), in_h, in_w, mask);
        let c4 = winograd_input_column(a, image, y, x + splat(4i32), in_h, in_w, mask);
        let c5 = winograd_input_column(a, image, y, x + splat(5i32), in_h, in_w, mask);
        let mut rows: PartitionMut<f32, { [1, 256] }> = out.partition_mut(shape![1, 256]);
        let row = winograd_transform_input(c0.0, c1.0, c2.0, c3.0, c4.0, c5.0);
        rows.store(row.0.reshape(shape![1, 256]), [0i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [1i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [2i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [3i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [4i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [5i32, 0i32]);
        let row = winograd_transform_input(c0.1, c1.1, c2.1, c3.1, c4.1, c5.1);
        rows.store(row.0.reshape(shape![1, 256]), [6i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [7i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [8i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [9i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [10i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [11i32, 0i32]);
        let row = winograd_transform_input(c0.2, c1.2, c2.2, c3.2, c4.2, c5.2);
        rows.store(row.0.reshape(shape![1, 256]), [12i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [13i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [14i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [15i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [16i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [17i32, 0i32]);
        let row = winograd_transform_input(c0.3, c1.3, c2.3, c3.3, c4.3, c5.3);
        rows.store(row.0.reshape(shape![1, 256]), [18i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [19i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [20i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [21i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [22i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [23i32, 0i32]);
        let row = winograd_transform_input(c0.4, c1.4, c2.4, c3.4, c4.4, c5.4);
        rows.store(row.0.reshape(shape![1, 256]), [24i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [25i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [26i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [27i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [28i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [29i32, 0i32]);
        let row = winograd_transform_input(c0.5, c1.5, c2.5, c3.5, c4.5, c5.5);
        rows.store(row.0.reshape(shape![1, 256]), [30i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [31i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [32i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [33i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [34i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [35i32, 0i32]);
    }

    // In the following kernels, each tile block computes a tile of the output using aligned tiles
    // of the inputs.

    #[cutile::entry()]
    fn fill(out: &mut Tensor<f32, { [256] }>, value: f32) {
        out.store(splatf(value));
    }

    /// `S` is the shape of a tile with 256 elements.
    #[cutile::entry()]
    fn unary<const OP: i32, const S: [i32; 3]>(
        out: &mut Tensor<f32, S>,
        a: &Tensor<f32, { [-1, -1, -1] }>,
        arg0: f32,
        arg1: f32,
    ) {
        let x: Tile<f32, S> = a.load_like(out);
        let x: Tile<f32, { [1, 256] }> = x.reshape(shape![1, 256]);
        let value = apply_unary::<OP, 1, 256>(x, arg0, arg1);
        out.store(value.reshape(out.shape()));
    }

    #[cutile::entry()]
    fn binary<const OP: i32, const UNARY_OP: i32, const S: [i32; 3]>(
        out: &mut Tensor<f32, S>,
        a: &Tensor<f32, { [-1, -1, -1] }>,
        b: &Tensor<f32, { [-1, -1, -1] }>,
        arg0: f32,
        arg1: f32,
    ) {
        let x: Tile<f32, S> = a.load_like(out);
        let x: Tile<f32, { [256] }> = x.reshape(shape![256]);
        let y: Tile<f32, S> = b.load_like(out);
        let y: Tile<f32, { [256] }> = y.reshape(shape![256]);
        let value = apply_binary::<OP>(x, y);
        let value: Tile<f32, { [1, 256] }> = value.reshape(shape![1, 256]);
        let value = apply_unary::<UNARY_OP, 1, 256>(value, arg0, arg1);
        out.store(value.reshape(out.shape()));
    }

    #[cutile::entry()]
    fn select_elements<const S: [i32; 3]>(
        out: &mut Tensor<f32, S>,
        cond: &Tensor<i32, { [-1, -1, -1] }>,
        a: &Tensor<f32, { [-1, -1, -1] }>,
        b: &Tensor<f32, { [-1, -1, -1] }>,
    ) {
        let cond: Tile<i32, S> = cond.load_like(out);
        let x: Tile<f32, S> = a.load_like(out);
        let y: Tile<f32, S> = b.load_like(out);
        let zero: Tile<i32, S> = constant(0i32, out.shape());
        out.store(select(ne_tile(cond, zero), x, y));
    }

    /// Copy rows of `a`. The shape of the output is `[indices, row_len]`.
    #[cutile::entry()]
    fn gather(
        out: &mut Tensor<f32, { [1, 256] }>,
        a: &Tensor<f32, { [-1, -1] }>,
        indices: &Tensor<i32, { [-1] }>,
    ) {
        let row: Tile<i32, { [1] }> = indices.load_tile(shape![1], [program_id(0)]);
        let row: Tile<i32, { [] }> = row.reshape(shape![]);
        let row: i32 = tile_to_scalar(row);
        let value: Tile<f32, { [1, 256] }> = a.load_tile(shape![1, 256], [row, program_id(1)]);
        out.store(value);
    }

    /// Load part of a row of the inputs for one gate of a GRU.
    fn load_gate(
        x: &Tensor<f32, { [-1, -1, 3, -1] }>,
        dir: i32,
        row: i32,
        gate: i32,
        col: i32,
    ) -> Tile<f32, { [256] }> {
        let value: Tile<f32, { [1, 1, 1, 256] }> =
            x.load_tile(shape![1, 1, 1, 256], [dir, row, gate, col]);
        value.reshape(shape![256])
    }

    /// The shape of `from_input` is `[directions, rows, gates, hidden_size]`. Each row is an
    /// element of the sequence and batch, followed by two rows of biases if `HAS_BIAS` is set.
    #[cutile::entry()]
    fn gru_step<const HAS_BIAS: bool>(
        out: &mut Tensor<f32, { [1, 1, 256] }>,
        from_input: &Tensor<f32, { [-1, -1, 3, -1] }>,
        from_state: &Tensor<f32, { [-1, -1, 3, -1] }>,
        state: &Tensor<f32, { [-1, -1, -1] }>,
        seq_len: i32,
        batch: i32,
        step: i32,
        reverse_dirs: i32,
    ) {
        let dir: i32 = program_id(0);
        let row: i32 = program_id(1);
        let col: i32 = program_id(2);
        let mut time: i32 = step;
        if (reverse_dirs >> dir) & 1i32 != 0i32 {
            time = seq_len - 1i32 - step;
        }
        let x_row: i32 = time * batch + row;

        let mut update = load_gate(from_input, dir, x_row, 0i32, col)
            + load_gate(from_state, dir, row, 0i32, col);
        let mut reset = load_gate(from_input, dir, x_row, 1i32, col)
            + load_gate(from_state, dir, row, 1i32, col);
        let mut hidden_input = load_gate(from_input, dir, x_row, 2i32, col);
        let mut hidden_state = load_gate(from_state, dir, row, 2i32, col);
        if HAS_BIAS {
            let input_bias: i32 = seq_len * batch;
            let state_bias: i32 = input_bias + 1i32;
            update = update
                + (load_gate(from_input, dir, input_bias, 0i32, col)
                    + load_gate(from_input, dir, state_bias, 0i32, col));
            reset = reset
                + (load_gate(from_input, dir, input_bias, 1i32, col)
                    + load_gate(from_input, dir, state_bias, 1i32, col));
            hidden_input = hidden_input + load_gate(from_input, dir, input_bias, 2i32, col);
            hidden_state = hidden_state + load_gate(from_input, dir, state_bias, 2i32, col);
        }
        let one = splatf(1.0f32);
        let update = one / (one + exp(negf(update)));
        let reset = one / (one + exp(negf(reset)));
        let new_state = tanh(hidden_input + reset * hidden_state);
        let old_state: Tile<f32, { [1, 1, 256] }> = state.load_like(out);
        let old_state: Tile<f32, { [256] }> = old_state.reshape(shape![256]);
        let value = (splatf(1.0f32) - update) * new_state + update * old_state;
        out.store(value.reshape(shape![1, 1, 256]));
    }

    /// Load part of a row of a matrix. Elements after the end of the row are zero.
    fn load_row(x: &Tensor<f32, { [-1, -1] }>, row: i32, tile: i32) -> Tile<f32, { [256] }> {
        let value: Tile<f32, { [1, 256] }> = x.load_tile(shape![1, 256], [row, tile]);
        value.reshape(shape![256])
    }

    /// Return a mask of lanes which are inside a row.
    fn row_mask(row_len: i32, tile: i32) -> Tile<bool, { [256] }> {
        lt_tile(splat(tile * N) + iota(shape![256]), splat(row_len))
    }

    /// Reduce each row of `a` using a `ReduceOp`.
    #[cutile::entry()]
    fn reduce_rows<const OP: i32>(
        out: &mut Tensor<f32, { [1] }>,
        a: &Tensor<f32, { [-1, -1] }>,
        row_len: i32,
    ) {
        const REDUCE_MEAN: i32 = 0;
        const REDUCE_SUM: i32 = 1;
        const REDUCE_L2: i32 = 2;
        const REDUCE_MAX: i32 = 3;

        let row: i32 = program_id(0);
        let mut highest = splatf(LOWEST);
        let mut sum = splatf(0.0f32);
        for i in 0i32..ceil_div(row_len, N) {
            let x = load_row(a, row, i);
            if OP == REDUCE_MAX {
                highest = max_tile(highest, select(row_mask(row_len, i), x, splatf(LOWEST)));
            } else if OP == REDUCE_L2 {
                sum = sum + x * x;
            } else {
                sum = sum + x;
            }
        }
        let mut value: Tile<f32, { [] }> = reduce_sum(sum, 0i32);
        if OP == REDUCE_MAX {
            value = reduce_max(highest, 0i32);
        }
        let mut value: Tile<f32, { [1] }> = value.reshape(shape![1]);
        if OP == REDUCE_MEAN {
            let len: f32 = convert_scalar(row_len);
            value = value / broadcast_scalar(len, shape![1]);
        }
        if OP == REDUCE_L2 {
            value = sqrt(value, rounding::NearestEven, ftz::Disabled);
        }
        out.store(value);
    }

    /// Return a mask of lanes which are inside rows, for a tile which contains parts of `R` rows.
    fn rows_mask<const R: i32, const C: i32>(row_len: i32, tile: i32) -> Tile<bool, { [R, C] }> {
        let first: Tile<i32, { [C] }> = broadcast_scalar(tile * C, shape![C]);
        let index: Tile<i32, { [C] }> = first + iota(shape![C]);
        let index: Tile<i32, { [R, C] }> = index.reshape(shape![1, C]).broadcast(shape![R, C]);
        lt_tile(index, broadcast_scalar(row_len, shape![R, C]))
    }

    /// Return the sum of each row.
    fn sum_rows<const R: i32, const C: i32>(x: Tile<f32, { [R, C] }>) -> Tile<f32, { [R, C] }> {
        let sum: Tile<f32, { [R] }> = reduce_sum(x, 1i32);
        sum.reshape(shape![R, 1]).broadcast(shape![R, C])
    }

    /// Load parts of `R` rows of the input for softmax. `s1` and `s2` are the sizes of the middle
    /// dimensions of `bias`.
    fn load_softmax_input<const HAS_BIAS: bool, const R: i32, const C: i32>(
        a: &Tensor<f32, { [-1, -1, -1] }>,
        bias: &Tensor<f32, { [-1, -1, -1, -1, -1] }>,
        matrix: i32,
        row: i32,
        tile: i32,
        s1: i32,
        s2: i32,
    ) -> Tile<f32, { [R, C] }> {
        let x: Tile<f32, { [1, R, C] }> = a.load_tile(shape![1, R, C], [matrix, row, tile]);
        let mut x: Tile<f32, { [R, C] }> = x.reshape(shape![R, C]);
        if HAS_BIAS {
            let rest: i32 = matrix / s1;
            let y: Tile<f32, { [1, 1, 1, R, C] }> = bias.load_tile(
                shape![1, 1, 1, R, C],
                [rest / s2, rest % s2, matrix % s1, row, tile],
            );
            x = x + y.reshape(shape![R, C]);
        }
        x
    }

    /// Each tile block computes `R` rows, using tiles with `C` columns. `W` is the size of rows,
    /// rounded up to a multiple of `C`.
    #[cutile::entry()]
    fn softmax<
        const HAS_BIAS: bool,
        const FLUSH_NANS: bool,
        const IS_LOG: bool,
        const R: i32,
        const C: i32,
        const W: i32,
    >(
        out: &mut Tensor<f32, { [1, R, W] }>,
        a: &Tensor<f32, { [-1, -1, -1] }>,
        bias: &Tensor<f32, { [-1, -1, -1, -1, -1] }>,
        row_len: i32,
        s1: i32,
        s2: i32,
    ) {
        let matrix: i32 = program_id(0);
        let row: i32 = program_id(1);
        let mut n_tiles: i32 = 1;
        if W != C {
            n_tiles = ceil_div(row_len, C);
        }
        let lowest = splat_2d::<R, C>(LOWEST);
        let zero = splat_2d::<R, C>(0.0f32);

        // If rows fit in one tile, it is only loaded once.
        let first = load_softmax_input::<HAS_BIAS, R, C>(a, bias, matrix, row, 0i32, s1, s2);

        // This is finite even if all elements are negative infinity.
        let mut highest = lowest;
        for i in 0i32..n_tiles {
            let mut x = first;
            if W != C {
                x = load_softmax_input::<HAS_BIAS, R, C>(a, bias, matrix, row, i, s1, s2);
            }
            highest = max_tile(highest, select(rows_mask::<R, C>(row_len, i), x, lowest));
        }
        let highest: Tile<f32, { [R] }> = reduce_max(highest, 1i32);
        let highest: Tile<f32, { [R, C] }> = highest.reshape(shape![R, 1]).broadcast(shape![R, C]);

        let mut sum = zero;
        for i in 0i32..n_tiles {
            let mut x = first;
            if W != C {
                x = load_softmax_input::<HAS_BIAS, R, C>(a, bias, matrix, row, i, s1, s2);
            }
            sum = sum + select(rows_mask::<R, C>(row_len, i), exp(x - highest), zero);
        }
        let sum = sum_rows::<R, C>(sum);

        let mut scale = splat_2d::<R, C>(1.0f32) / sum;
        if FLUSH_NANS {
            // The sum is zero if all elements are negative infinity.
            scale = select(gt_tile(sum, zero), scale, zero);
        }
        let mut out_tiles: PartitionMut<f32, { [1, R, C] }> = out.partition_mut(shape![1, R, C]);
        for i in 0i32..n_tiles {
            let mut x = first;
            if W != C {
                x = load_softmax_input::<HAS_BIAS, R, C>(a, bias, matrix, row, i, s1, s2);
            }
            let mut value = x - highest;
            if IS_LOG {
                value = value - log(sum);
            } else {
                value = exp(value) * scale;
            }
            out_tiles.store(value.reshape(shape![1, R, C]), [0i32, 0i32, i]);
        }
    }

    /// Load the scale or bias for part of a row. This has one element for each column, or for
    /// each channel if `IS_INSTANCE_NORM` is set.
    fn load_norm_param<const IS_INSTANCE_NORM: bool, const R: i32, const C: i32>(
        x: &Tensor<f32, { [-1] }>,
        channel: i32,
        tile: i32,
    ) -> Tile<f32, { [R, C] }> {
        if IS_INSTANCE_NORM {
            let value: Tile<f32, { [1] }> = x.load_tile(shape![1], [channel]);
            value.reshape(shape![1, 1]).broadcast(shape![R, C])
        } else {
            let value: Tile<f32, { [C] }> = x.load_tile(shape![C], [tile]);
            value.reshape(shape![1, C]).broadcast(shape![R, C])
        }
    }

    /// Load parts of `R` rows of a matrix. Elements after the end of the rows are zero.
    fn load_rows<const R: i32, const C: i32>(
        x: &Tensor<f32, { [-1, -1] }>,
        row: i32,
        tile: i32,
    ) -> Tile<f32, { [R, C] }> {
        let value: Tile<f32, { [R, C] }> = x.load_tile(shape![R, C], [row, tile]);
        value
    }

    /// Each tile block computes `R` rows, using tiles with `C` columns. `W` is the size of rows,
    /// rounded up to a multiple of `C`. `R` is one if `IS_INSTANCE_NORM` is set.
    #[cutile::entry()]
    fn layer_norm<
        const HAS_SCALE: bool,
        const HAS_BIAS: bool,
        const SUBTRACT_MEAN: bool,
        const IS_INSTANCE_NORM: bool,
        const R: i32,
        const C: i32,
        const W: i32,
    >(
        out: &mut Tensor<f32, { [R, W] }>,
        a: &Tensor<f32, { [-1, -1] }>,
        scale: &Tensor<f32, { [-1] }>,
        bias: &Tensor<f32, { [-1] }>,
        row_len: i32,
        channels: i32,
        epsilon: f32,
    ) {
        let row: i32 = program_id(0);
        let channel: i32 = row % channels;
        let mut n_tiles: i32 = 1;
        if W != C {
            n_tiles = ceil_div(row_len, C);
        }
        let len: f32 = convert_scalar(row_len);
        let len = splat_2d::<R, C>(len);
        let zero = splat_2d::<R, C>(0.0f32);

        // If rows fit in one tile, it is only loaded once.
        let first = load_rows::<R, C>(a, row, 0i32);

        let mut mean = zero;
        if SUBTRACT_MEAN {
            let mut sum = zero;
            for i in 0i32..n_tiles {
                let mut x = first;
                if W != C {
                    x = load_rows::<R, C>(a, row, i);
                }
                sum = sum + x;
            }
            mean = sum_rows::<R, C>(sum) / len;
        }

        let mut sum = zero;
        for i in 0i32..n_tiles {
            let mut x = first;
            if W != C {
                x = load_rows::<R, C>(a, row, i);
            }
            let x = x - mean;
            sum = sum + select(rows_mask::<R, C>(row_len, i), x * x, zero);
        }
        let variance = sum_rows::<R, C>(sum) / len;
        let multiplier = splat_2d::<R, C>(1.0f32)
            / sqrt(
                variance + splat_2d::<R, C>(epsilon),
                rounding::NearestEven,
                ftz::Disabled,
            );

        let mut out_tiles: PartitionMut<f32, { [R, C] }> = out.partition_mut(shape![R, C]);
        for i in 0i32..n_tiles {
            let mut x = first;
            if W != C {
                x = load_rows::<R, C>(a, row, i);
            }
            let mut value = (x - mean) * multiplier;
            if HAS_SCALE {
                value = value * load_norm_param::<IS_INSTANCE_NORM, R, C>(scale, channel, i);
            }
            if HAS_BIAS {
                value = value + load_norm_param::<IS_INSTANCE_NORM, R, C>(bias, channel, i);
            }
            out_tiles.store(value, [0i32, i]);
        }
    }

    /// Compute `activation(a @ b * alpha + bias + addend)`.
    ///
    /// The inputs have three batch dimensions, with sizes `[_, batch1, batch0]`. If `A_TRANS`
    /// or `B_TRANS` are set, the rows and columns of that input are swapped.
    #[cutile::entry(optimization_hints = (sm_100 = (occupancy = 2,), sm_121 = (occupancy = 2,),))]
    fn matmul<
        const BM: i32,
        const BN: i32,
        const BK: i32,
        const A_TRANS: bool,
        const B_TRANS: bool,
        const TF32: bool,
        const HAS_ROW_BIAS: bool,
        const HAS_COLUMN_BIAS: bool,
        const HAS_ADDEND: bool,
        const OP: i32,
    >(
        out: &mut Tensor<f32, { [1, BM, BN] }>,
        a: &Tensor<f32, { [-1, -1, -1, -1, -1] }>,
        b: &Tensor<f32, { [-1, -1, -1, -1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
        addend: &Tensor<f32, { [-1, -1, -1] }>,
        alpha: f32,
        depth: i32,
        batch0: i32,
        batch1: i32,
        arg0: f32,
        arg1: f32,
    ) {
        let batch: i32 = program_id(0);
        let m: i32 = program_id(1);
        let n: i32 = program_id(2);
        let i0: i32 = batch % batch0;
        let i1: i32 = batch / batch0 % batch1;
        let i2: i32 = batch / batch0 / batch1;

        // Compute the transposed product, `transpose(b) @ transpose(a)`. The compiler generates
        // much faster code for this.
        let mut acc: Tile<f32, { [BN, BM] }> = constant(0.0f32, shape![BN, BM]);
        for k in 0i32..ceil_div(depth, BK) {
            let a_tile: Tile<f32, { [BK, BM] }> = if A_TRANS {
                let tile: Tile<f32, { [1, 1, 1, BK, BM] }> =
                    a.load_tile(shape![1, 1, 1, BK, BM], [i2, i1, i0, k, m]);
                let tile: Tile<f32, { [BK, BM] }> = tile.reshape(shape![BK, BM]);
                tile
            } else {
                let tile: Tile<f32, { [1, 1, 1, BM, BK] }> =
                    a.load_tile(shape![1, 1, 1, BM, BK], [i2, i1, i0, m, k]);
                let tile: Tile<f32, { [BM, BK] }> = tile.reshape(shape![BM, BK]);
                tile.transpose()
            };
            let b_tile: Tile<f32, { [BN, BK] }> = if B_TRANS {
                let tile: Tile<f32, { [1, 1, 1, BN, BK] }> =
                    b.load_tile(shape![1, 1, 1, BN, BK], [i2, i1, i0, n, k]);
                let tile: Tile<f32, { [BN, BK] }> = tile.reshape(shape![BN, BK]);
                tile
            } else {
                let tile: Tile<f32, { [1, 1, 1, BK, BN] }> =
                    b.load_tile(shape![1, 1, 1, BK, BN], [i2, i1, i0, k, n]);
                let tile: Tile<f32, { [BK, BN] }> = tile.reshape(shape![BK, BN]);
                tile.transpose()
            };
            if TF32 {
                let a_tile: Tile<tf32, { [BK, BM] }> = convert_tile(a_tile);
                let b_tile: Tile<tf32, { [BN, BK] }> = convert_tile(b_tile);
                acc = mma(b_tile, a_tile, acc);
            } else {
                acc = mma(b_tile, a_tile, acc);
            }
        }
        let acc: Tile<f32, { [BM, BN] }> = acc.transpose();
        let mut value = acc * broadcast_scalar(alpha, shape![BM, BN]);
        if HAS_ROW_BIAS {
            let row: Tile<f32, { [BM] }> = bias.load_tile(shape![BM], [m]);
            value = value + row.reshape(shape![BM, 1]).broadcast(shape![BM, BN]);
        }
        if HAS_COLUMN_BIAS {
            let col: Tile<f32, { [BN] }> = bias.load_tile(shape![BN], [n]);
            value = value + col.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        }
        if HAS_ADDEND {
            let y: Tile<f32, { [1, BM, BN] }> = addend.load_like(out);
            value = value + y.reshape(shape![BM, BN]);
        }
        let value = apply_unary::<OP, BM, BN>(value, arg0, arg1);
        out.store(value.reshape(shape![1, BM, BN]));
    }

    fn winograd_transform_weights(
        a: Tile<f32, { [256] }>,
        b: Tile<f32, { [256] }>,
        c: Tile<f32, { [256] }>,
    ) -> (
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
        Tile<f32, { [256] }>,
    ) {
        let sixth = splatf(6.0f32);
        let b_part = b / splatf(12.0f32);
        let even = a / splatf(24.0f32) + c / sixth;
        (
            a / splatf(4.0f32),
            negf(a + b + c) / sixth,
            negf(a - b + c) / sixth,
            even + b_part,
            even - b_part,
            c,
        )
    }

    /// The shape of `a` is `[9, kernels]` and the shape of the output is `[36, kernels]`.
    #[cutile::entry()]
    fn winograd_weights(out: &mut Tensor<f32, { [36, 256] }>, a: &Tensor<f32, { [-1, -1] }>) {
        let id: i32 = program_id(1);
        let c0 = winograd_transform_weights(
            load_row(a, 0i32, id),
            load_row(a, 3i32, id),
            load_row(a, 6i32, id),
        );
        let c1 = winograd_transform_weights(
            load_row(a, 1i32, id),
            load_row(a, 4i32, id),
            load_row(a, 7i32, id),
        );
        let c2 = winograd_transform_weights(
            load_row(a, 2i32, id),
            load_row(a, 5i32, id),
            load_row(a, 8i32, id),
        );
        let mut rows: PartitionMut<f32, { [1, 256] }> = out.partition_mut(shape![1, 256]);
        let row = winograd_transform_weights(c0.0, c1.0, c2.0);
        rows.store(row.0.reshape(shape![1, 256]), [0i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [1i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [2i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [3i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [4i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [5i32, 0i32]);
        let row = winograd_transform_weights(c0.1, c1.1, c2.1);
        rows.store(row.0.reshape(shape![1, 256]), [6i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [7i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [8i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [9i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [10i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [11i32, 0i32]);
        let row = winograd_transform_weights(c0.2, c1.2, c2.2);
        rows.store(row.0.reshape(shape![1, 256]), [12i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [13i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [14i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [15i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [16i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [17i32, 0i32]);
        let row = winograd_transform_weights(c0.3, c1.3, c2.3);
        rows.store(row.0.reshape(shape![1, 256]), [18i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [19i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [20i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [21i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [22i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [23i32, 0i32]);
        let row = winograd_transform_weights(c0.4, c1.4, c2.4);
        rows.store(row.0.reshape(shape![1, 256]), [24i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [25i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [26i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [27i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [28i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [29i32, 0i32]);
        let row = winograd_transform_weights(c0.5, c1.5, c2.5);
        rows.store(row.0.reshape(shape![1, 256]), [30i32, 0i32]);
        rows.store(row.1.reshape(shape![1, 256]), [31i32, 0i32]);
        rows.store(row.2.reshape(shape![1, 256]), [32i32, 0i32]);
        rows.store(row.3.reshape(shape![1, 256]), [33i32, 0i32]);
        rows.store(row.4.reshape(shape![1, 256]), [34i32, 0i32]);
        rows.store(row.5.reshape(shape![1, 256]), [35i32, 0i32]);
    }

    fn winograd_transform_output(
        m0: Tile<f32, { [16] }>,
        m1: Tile<f32, { [16] }>,
        m2: Tile<f32, { [16] }>,
        m3: Tile<f32, { [16] }>,
        m4: Tile<f32, { [16] }>,
        m5: Tile<f32, { [16] }>,
    ) -> (
        Tile<f32, { [16] }>,
        Tile<f32, { [16] }>,
        Tile<f32, { [16] }>,
        Tile<f32, { [16] }>,
    ) {
        let a = m1 + m2;
        let b = m1 - m2;
        let c = m3 + m4;
        let d = m3 - m4;
        (
            m0 + a + c,
            b + broadcast_scalar(2.0f32, shape![16]) * d,
            a + broadcast_scalar(4.0f32, shape![16]) * c,
            b + broadcast_scalar(8.0f32, shape![16]) * d + m5,
        )
    }

    /// Load one element of 16 adjacent Winograd tiles.
    fn load_products(
        products: &Tensor<f32, { [-1, -1, -1, -1, -1] }>,
        element: i32,
        channel: i32,
        batch: i32,
        tile_y: i32,
        tile_x: i32,
    ) -> Tile<f32, { [16] }> {
        let value: Tile<f32, { [1, 1, 1, 1, 16] }> = products.load_tile(
            shape![1, 1, 1, 1, 16],
            [element, channel, batch, tile_y, tile_x],
        );
        value.reshape(shape![16])
    }

    /// Load a column of 16 adjacent Winograd tiles and transform it.
    fn winograd_output_column(
        products: &Tensor<f32, { [-1, -1, -1, -1, -1] }>,
        column: i32,
        channel: i32,
        batch: i32,
        tile_y: i32,
        tile_x: i32,
    ) -> (
        Tile<f32, { [16] }>,
        Tile<f32, { [16] }>,
        Tile<f32, { [16] }>,
        Tile<f32, { [16] }>,
    ) {
        winograd_transform_output(
            load_products(products, column, channel, batch, tile_y, tile_x),
            load_products(products, column + 6i32, channel, batch, tile_y, tile_x),
            load_products(products, column + 12i32, channel, batch, tile_y, tile_x),
            load_products(products, column + 18i32, channel, batch, tile_y, tile_x),
            load_products(products, column + 24i32, channel, batch, tile_y, tile_x),
            load_products(products, column + 30i32, channel, batch, tile_y, tile_x),
        )
    }

    /// Transform a row of 16 adjacent Winograd tiles. Returns a row of the output.
    fn winograd_output_row(
        m0: Tile<f32, { [16] }>,
        m1: Tile<f32, { [16] }>,
        m2: Tile<f32, { [16] }>,
        m3: Tile<f32, { [16] }>,
        m4: Tile<f32, { [16] }>,
        m5: Tile<f32, { [16] }>,
    ) -> Tile<f32, { [1, 64] }> {
        let row = winograd_transform_output(m0, m1, m2, m3, m4, m5);
        let x0: Tile<f32, { [16, 1] }> = row.0.reshape(shape![16, 1]);
        let x1: Tile<f32, { [16, 1] }> = row.1.reshape(shape![16, 1]);
        let x2: Tile<f32, { [16, 1] }> = row.2.reshape(shape![16, 1]);
        let x3: Tile<f32, { [16, 1] }> = row.3.reshape(shape![16, 1]);
        let left: Tile<f32, { [16, 2] }> = cat(x0, x1, 1i32);
        let right: Tile<f32, { [16, 2] }> = cat(x2, x3, 1i32);
        let row: Tile<f32, { [16, 4] }> = cat(left, right, 1i32);
        row.reshape(shape![1, 64])
    }

    /// The shape of the output is `[batch * out_channels, out_h, out_w]` and the shape of
    /// `products` is `[36, out_channels, batch, tiles_h, tiles_w]`.
    ///
    /// Each tile block computes the output for 16 adjacent Winograd tiles.
    #[cutile::entry()]
    fn winograd_output<const HAS_BIAS: bool, const HAS_ADDEND: bool, const OP: i32>(
        out: &mut Tensor<f32, { [1, 4, 64] }>,
        products: &Tensor<f32, { [-1, -1, -1, -1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
        addend: &Tensor<f32, { [-1, -1, -1] }>,
        out_channels: i32,
        arg0: f32,
        arg1: f32,
    ) {
        let image: i32 = program_id(0);
        let channel: i32 = image % out_channels;
        let batch: i32 = image / out_channels;
        let y: i32 = program_id(1);
        let x: i32 = program_id(2);
        let c0 = winograd_output_column(products, 0i32, channel, batch, y, x);
        let c1 = winograd_output_column(products, 1i32, channel, batch, y, x);
        let c2 = winograd_output_column(products, 2i32, channel, batch, y, x);
        let c3 = winograd_output_column(products, 3i32, channel, batch, y, x);
        let c4 = winograd_output_column(products, 4i32, channel, batch, y, x);
        let c5 = winograd_output_column(products, 5i32, channel, batch, y, x);
        let row0 = winograd_output_row(c0.0, c1.0, c2.0, c3.0, c4.0, c5.0);
        let row1 = winograd_output_row(c0.1, c1.1, c2.1, c3.1, c4.1, c5.1);
        let row2 = winograd_output_row(c0.2, c1.2, c2.2, c3.2, c4.2, c5.2);
        let row3 = winograd_output_row(c0.3, c1.3, c2.3, c3.3, c4.3, c5.3);
        let top: Tile<f32, { [2, 64] }> = cat(row0, row1, 0i32);
        let bottom: Tile<f32, { [2, 64] }> = cat(row2, row3, 0i32);
        let value: Tile<f32, { [4, 64] }> = cat(top, bottom, 0i32);
        let mut value: Tile<f32, { [256] }> = value.reshape(shape![256]);
        if HAS_BIAS {
            let offset: Tile<f32, { [1] }> = bias.load_tile(shape![1], [channel]);
            value = value + offset.broadcast(shape![256]);
        }
        if HAS_ADDEND {
            let y: Tile<f32, { [1, 4, 64] }> = addend.load_like(out);
            value = value + y.reshape(shape![256]);
        }
        let value: Tile<f32, { [1, 256] }> = value.reshape(shape![1, 256]);
        let value = apply_unary::<OP, 1, 256>(value, arg0, arg1);
        out.store(value.reshape(out.shape()));
    }
}
