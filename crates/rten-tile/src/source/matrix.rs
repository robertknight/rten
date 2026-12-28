//! Translates kernels which compute matrices.

use super::{Language, Writer, write_param};
use crate::ir::{Access, BLOCK, Kernel, LoopBody, MatMul, MatrixLayout, Op, Side, Stride};

impl Kernel {
    /// Return the matrix multiplication if the kernel uses its result.
    fn used_matmul(&self) -> Option<&MatMul> {
        let is_used = self.values.iter().any(|value| value.op == Op::Product);
        self.matmul.as_ref().filter(|_| is_used)
    }

    /// Return true if operands are stored in memory which is shared by the workgroup.
    pub(super) fn uses_shared_operands(&self) -> bool {
        let layout = self.matrices.as_ref().map(|matrices| matrices.layout);
        matches!(layout, Some(MatrixLayout::Threads { .. })) && self.used_matmul().is_some()
    }
}

/// Return the number of elements in each operand for a step of a matrix multiplication.
fn operand_lens(kernel: &Kernel) -> [usize; 2] {
    let [rows, cols] = kernel.matrices.as_ref().unwrap().layout.tile();
    let depth = kernel.matmul.as_ref().unwrap().depth_step;
    [rows * depth, cols * depth]
}

/// Return declarations for operands which are shared by the workgroup.
///
/// The left operand contains a vector for each group of 4 rows and each column. The right operand
/// contains a vector for each row and group of 4 columns.
pub(super) fn shared_arrays(kernel: &Kernel, language: Language) -> String {
    let [left_len, right_len] = operand_lens(kernel);
    match language {
        Language::Wgsl => format!(
            "
var<workgroup> left: array<f32, {left_len}>;
var<workgroup> right: array<f32, {right_len}>;

fn left_vec(i: u32) -> vec4<f32> {{
    return vec4<f32>(left[i * 4u], left[i * 4u + 1u], left[i * 4u + 2u], left[i * 4u + 3u]);
}}

fn right_vec(i: u32) -> vec4<f32> {{
    return vec4<f32>(right[i * 4u], right[i * 4u + 1u], right[i * 4u + 2u], right[i * 4u + 3u]);
}}

fn mul_add(x: f32, y: vec4<f32>, z: vec4<f32>) -> vec4<f32> {{
    return fma(vec4<f32>(x), y, z);
}}
"
        ),
        // Arrays in threadgroup memory must be declared in the kernel.
        Language::Metal => "
static float4 mul_add(float x, float4 y, float4 z) {
    return fma(float4(x), y, z);
}
"
        .to_string(),
        Language::Cuda => format!(
            "
static __shared__ float4 left_vecs[{}];
static __shared__ float4 right_vecs[{}];

__device__ __forceinline__ float4 mul_add(float x, float4 y, float4 z) {{
    return make_float4(fmaf(x, y.x, z.x), fmaf(x, y.y, z.y), fmaf(x, y.z, z.z), fmaf(x, y.w, z.w));
}}

__device__ __forceinline__ float component(float4 value, uint i) {{
    return i == 0 ? value.x : i == 1 ? value.y : i == 2 ? value.z : value.w;
}}
",
            left_len / 4,
            right_len / 4
        ),
    }
}

/// How to load blocks from an input using matrix instructions.
struct DirectLoad {
    /// Position in [`Kernel::inputs`].
    input: usize,

    /// Distance between contiguous rows or columns.
    stride: String,

    /// Whether columns are contiguous instead of rows.
    transpose: bool,
}

impl Writer<'_> {
    fn layout(&self) -> MatrixLayout {
        self.kernel.matrices.as_ref().unwrap().layout
    }

    /// Return the parameters that contain the size of the output.
    fn matrix_size(&self) -> [String; 2] {
        let matrices = self.kernel.matrices.as_ref().unwrap();
        [matrices.rows, matrices.cols].map(write_param)
    }

    /// Write the start of a loop whose variable is an integer, starting from `start`.
    fn open_for(&mut self, var: &str, start: &str, end: &str, step: usize) {
        let uint = match self.language {
            Language::Wgsl => "var",
            Language::Metal | Language::Cuda => "uint",
        };
        self.open_block(&format!(
            "for ({uint} {var} = {start}; {var} < {end}; {var} += {step}u)"
        ));
    }

    /// Write the start of a loop with a constant number of iterations, which is unrolled.
    fn open_unrolled(&mut self, var: &str, end: usize) {
        match self.language {
            Language::Wgsl => {}
            Language::Metal => self.line("#pragma clang loop unroll(full)"),
            Language::Cuda => self.line("#pragma unroll"),
        }
        self.open_for(var, "0u", &format!("{end}u"), 1);
    }

    fn barrier(&mut self) {
        self.line(match self.language {
            Language::Wgsl => "workgroupBarrier();",
            Language::Metal => "threadgroup_barrier(mem_flags::mem_threadgroup);",
            Language::Cuda => "__syncthreads();",
        });
    }

    /// Write the kernel's matrix multiplication, if its result is used.
    pub(super) fn write_matmul(&mut self) -> Result<(), String> {
        if self.kernel.matrices.is_none() {
            return Ok(());
        }
        let [tile_rows, tile_cols] = self.layout().tile();
        let sizes = self.matrix_size();
        for (dim, tile, tile_size, size) in [
            ("row", "tile.y", tile_rows, &sizes[0]),
            ("col", "tile.x", tile_cols, &sizes[1]),
        ] {
            let start = format!("{tile} * {tile_size}u");
            if let MatrixLayout::Threads { .. } = self.layout() {
                self.declare(&format!("first_{dim}"), &start);
                continue;
            }
            // Move the last tile so that it is inside the matrix, if the matrix is large enough,
            // because this allows whole blocks to be loaded. Elements before `start` are
            // computed but not stored.
            self.declare(&format!("start_{dim}"), &start);
            self.declare(
                &format!("first_{dim}"),
                &format!("{size} < {tile_size}u ? 0u : min(start_{dim}, {size} - {tile_size}u)"),
            );
        }
        if let MatrixLayout::Threads {
            thread_tile: [rows, cols],
            ..
        } = self.layout()
        {
            let threads_per_row = tile_cols / cols;
            self.declare(
                "thread_row",
                &format!("thread_index / {threads_per_row}u * {rows}u"),
            );
            self.declare(
                "thread_col",
                &format!("thread_index % {threads_per_row}u * {cols}u"),
            );
        }
        let Some(matmul) = self.kernel.used_matmul() else {
            return Ok(());
        };
        match self.layout() {
            MatrixLayout::Threads { thread_tile, .. } => {
                self.write_shared_matmul(matmul, thread_tile)
            }
            MatrixLayout::Blocks { blocks } => {
                if self.language != Language::Metal {
                    return Err(format!(
                        "matrix blocks are not supported in {:?}",
                        self.language
                    ));
                }
                self.write_block_matmul(matmul, blocks)
            }
        }
    }

    /// Return the stride that is contiguous in the first buffer that an operand loads from.
    fn contiguous_dim(&self, loop_index: usize) -> Option<usize> {
        self.kernel.values.iter().find_map(|value| match value.op {
            Op::Load(index) if value.parent == Some(loop_index) => {
                match &self.kernel.inputs[index].access {
                    Access::Operand { strides, .. } => {
                        strides.iter().position(|stride| *stride == Stride::One)
                    }
                    _ => None,
                }
            }
            _ => None,
        })
    }

    /// Write the element of an operand at the position in `row` or `col`, and `k`, to the
    /// variable `value`. Elements outside of the matrix are zero.
    fn write_operand_element(&mut self, side: Side, loop_index: usize) -> Result<(), String> {
        let LoopBody::Operand(id) = self.kernel.loops[loop_index].body else {
            unreachable!("loop is not an operand");
        };
        let [rows, cols] = self.matrix_size();
        let depth = write_param(self.kernel.matmul.as_ref().unwrap().depth);
        let float = match self.language {
            Language::Wgsl => "var",
            Language::Metal | Language::Cuda => "float",
        };
        self.line(&format!("{float} value = 0.0f;"));
        self.open_block(&match side {
            Side::Left => format!("if (row < {rows} && k < {depth})"),
            Side::Right => format!("if (k < {depth} && col < {cols})"),
        });
        self.write_values(Some(loop_index))?;
        let value = self.expressions[&id].clone();
        self.line(&format!("value = {value};"));
        self.close_blocks(1);
        Ok(())
    }

    /// Write a matrix multiplication where the threads copy operands to shared memory, and
    /// then each compute part of the tile.
    fn write_shared_matmul(
        &mut self,
        matmul: &MatMul,
        [thread_rows, thread_cols]: [usize; 2],
    ) -> Result<(), String> {
        let [tile_rows, tile_cols] = self.layout().tile();
        let threads = self.layout().threads();
        let step = matmul.depth_step;
        let [left_len, right_len] = operand_lens(self.kernel);
        let col_vecs = thread_cols / 4;
        let n_vecs = thread_rows * col_vecs;

        match self.language {
            Language::Wgsl => {
                self.line(&format!("var product: array<vec4<f32>, {n_vecs}>;"));
            }
            Language::Metal => {
                self.line(&format!("threadgroup float4 left_vecs[{}];", left_len / 4));
                self.line(&format!(
                    "threadgroup float4 right_vecs[{}];",
                    right_len / 4
                ));
                self.line("threadgroup float* left = (threadgroup float*)left_vecs;");
                self.line("threadgroup float* right = (threadgroup float*)right_vecs;");
                self.line(&format!("float4 product[{n_vecs}];"));
            }
            Language::Cuda => {
                self.line("float* left = (float*)left_vecs;");
                self.line("float* right = (float*)right_vecs;");
                self.line(&format!("float4 product[{n_vecs}];"));
            }
        }
        self.open_unrolled("i", n_vecs);
        self.line(match self.language {
            Language::Wgsl => "product[i] = vec4<f32>(0.0f);",
            Language::Metal => "product[i] = 0.0f;",
            Language::Cuda => "product[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
        });
        self.close_blocks(1);

        self.open_for("first_k", "0u", &write_param(matmul.depth), step);
        // Wait for threads to finish reading the operands for the previous step.
        self.barrier();
        for (side, loop_index, len) in [
            (Side::Left, matmul.left, left_len),
            (Side::Right, matmul.right, right_len),
        ] {
            self.open_for("i", "thread_index", &format!("{len}u"), threads);
            // Threads which are next to each other load contiguous elements if possible.
            let (outer, inner, inner_len) = match (side, self.contiguous_dim(loop_index)) {
                (Side::Left, Some(0)) => ("k", "row", tile_rows),
                (Side::Left, _) => ("row", "k", step),
                (Side::Right, Some(0)) => ("col", "k", step),
                (Side::Right, _) => ("k", "col", tile_cols),
            };
            for (name, position) in [
                (outer, format!("i / {inner_len}u")),
                (inner, format!("i % {inner_len}u")),
            ] {
                self.declare(&format!("tile_{name}"), &position);
                self.declare(name, &format!("first_{name} + tile_{name}"));
            }
            self.write_operand_element(side, loop_index)?;
            self.line(&match side {
                Side::Left => format!(
                    "left[(tile_row / 4u * {step}u + tile_k) * 4u + tile_row % 4u] = value;"
                ),
                Side::Right => format!("right[tile_k * {tile_cols}u + tile_col] = value;"),
            });
            self.close_blocks(1);
        }
        self.barrier();

        self.open_unrolled("k", step);
        let load = |name: &str, index: String| match self.language {
            Language::Wgsl => format!("{name}_vec({index})"),
            Language::Metal | Language::Cuda => format!("{name}_vecs[{index}]"),
        };
        let right: Vec<_> = (0..col_vecs)
            .map(|i| {
                load(
                    "right",
                    format!("(k * {tile_cols}u + thread_col) / 4u + {i}u"),
                )
            })
            .collect();
        let left = load("left", format!("(thread_row / 4u + r) * {step}u + k"));
        for (i, right) in right.iter().enumerate() {
            self.declare(&format!("right{i}"), right);
        }
        self.open_unrolled("r", thread_rows / 4);
        self.declare("left0", &left);
        for (row, component) in ["x", "y", "z", "w"].into_iter().enumerate() {
            for i in 0..col_vecs {
                let index = format!("product[r * {}u + {}u]", col_vecs * 4, row * col_vecs + i);
                self.line(&format!(
                    "{index} = mul_add(left0.{component}, right{i}, {index});"
                ));
            }
        }
        self.close_blocks(3);
        Ok(())
    }

    /// Write a matrix multiplication where a SIMD group loads 8x8 blocks from the inputs.
    fn write_block_matmul(
        &mut self,
        matmul: &MatMul,
        [block_rows, block_cols]: [usize; 2],
    ) -> Result<(), String> {
        let [tile_rows, tile_cols] = self.layout().tile();
        let block_len = BLOCK * BLOCK;
        self.line(&format!(
            "simdgroup_float8x8 blocks[{block_rows}][{block_cols}];"
        ));
        self.open_unrolled("r", block_rows);
        self.open_unrolled("c", block_cols);
        self.line("blocks[r][c] = simdgroup_float8x8(0.0f);");
        self.close_blocks(2);
        self.line(&format!("threadgroup float block[{block_len}];"));

        // Load whole blocks directly from the inputs if possible. This leaves the end of the
        // depth dimension, and tiles that are partly outside of the matrix.
        let depth = write_param(matmul.depth);
        let mut first_k = "0u";
        let loads = [matmul.left, matmul.right].map(|index| self.direct_load(index));
        if let [Some(left), Some(right)] = &loads {
            let [rows, cols] = self.matrix_size();
            self.declare(
                "is_full",
                &format!(
                    "first_row + {tile_rows}u <= {rows} && first_col + {tile_cols}u <= {cols}"
                ),
            );
            self.declare(
                "full_depth",
                &format!("is_full ? {depth} / {BLOCK}u * {BLOCK}u : 0u"),
            );
            self.open_for("first_k", "0u", "full_depth", BLOCK);
            self.declare("k", "first_k");
            for (name, dim, n_blocks, load) in [
                ("left", "row", block_rows, left),
                ("right", "col", block_cols, right),
            ] {
                self.line(&format!("simdgroup_float8x8 {name}[{n_blocks}];"));
                self.open_unrolled("n", n_blocks);
                self.declare(dim, &format!("first_{dim} + n * {BLOCK}u"));
                let DirectLoad {
                    input,
                    stride,
                    transpose,
                } = load;
                let input = &self.kernel.inputs[*input];
                let index = self.element_index(&input.access);
                self.line(&format!(
                    "simdgroup_load({name}[n], {} + ({index}), {stride}, 0, {transpose});",
                    input.name
                ));
                self.close_blocks(1);
            }
            self.write_multiply_blocks([block_rows, block_cols]);
            self.close_blocks(1);
            first_k = "full_depth";
        }

        self.open_for("first_k", first_k, &depth, BLOCK);
        for (side, loop_index, n_blocks) in [
            (Side::Left, matmul.left, block_rows),
            (Side::Right, matmul.right, block_cols),
        ] {
            let (name, dim, dim_pos, k_pos) = match side {
                Side::Left => ("left", "row", "/", "%"),
                Side::Right => ("right", "col", "%", "/"),
            };
            self.line(&format!("simdgroup_float8x8 {name}[{n_blocks}];"));
            self.open_for("n", "0u", &format!("{n_blocks}u"), 1);
            // Wait for threads to finish loading the previous block.
            self.barrier();
            let threads = self.layout().threads();
            self.open_for("i", "thread_index", &format!("{block_len}u"), threads);
            self.declare(
                dim,
                &format!("first_{dim} + n * {BLOCK}u + i {dim_pos} {BLOCK}u"),
            );
            self.declare("k", &format!("first_k + i {k_pos} {BLOCK}u"));
            self.write_operand_element(side, loop_index)?;
            self.line("block[i] = value;");
            self.close_blocks(1);
            self.barrier();
            self.line(&format!("simdgroup_load({name}[n], block, {BLOCK});"));
            self.close_blocks(1);
        }
        self.write_multiply_blocks([block_rows, block_cols]);
        self.close_blocks(1);

        // Copy the result to memory where threads can access each element.
        self.line(&format!(
            "threadgroup float product[{}];",
            tile_rows * tile_cols
        ));
        self.open_unrolled("r", block_rows);
        self.open_unrolled("c", block_cols);
        self.line(&format!(
            "simdgroup_store(blocks[r][c], product + r * {}u + c * {BLOCK}u, {tile_cols});",
            BLOCK * tile_cols
        ));
        self.close_blocks(2);
        self.barrier();
        Ok(())
    }

    /// Write statements which add the products of the blocks in `left` and `right` to `blocks`.
    fn write_multiply_blocks(&mut self, [block_rows, block_cols]: [usize; 2]) {
        self.open_unrolled("r", block_rows);
        self.open_unrolled("c", block_cols);
        self.line("simdgroup_multiply_accumulate(blocks[r][c], left[r], right[c], blocks[r][c]);");
        self.close_blocks(2);
    }

    /// Return how to load an operand's blocks from an input using matrix instructions, if this
    /// is possible.
    fn direct_load(&self, loop_index: usize) -> Option<DirectLoad> {
        let LoopBody::Operand(id) = self.kernel.loops[loop_index].body else {
            return None;
        };
        let Op::Load(input) = self.kernel.values[id].op else {
            return None;
        };
        let Access::Operand { strides, .. } = &self.kernel.inputs[input].access else {
            return None;
        };
        let (stride, transpose) = match strides {
            [stride, Stride::One] => (stride, false),
            [Stride::One, stride] => (stride, true),
            _ => return None,
        };
        let stride = match stride {
            Stride::One => "1".to_string(),
            Stride::Param(param) => write_param(*param),
        };
        Some(DirectLoad {
            input,
            stride,
            transpose,
        })
    }

    /// Write the start of a loop over the elements that a thread computes.
    pub(super) fn start_tile_loop(&mut self) {
        let [rows, cols] = self.matrix_size();
        match self.layout() {
            MatrixLayout::Threads {
                thread_tile: [thread_rows, thread_cols],
                ..
            } => {
                self.open_unrolled("r", thread_rows);
                self.open_unrolled("c", thread_cols);
                self.declare("row", "first_row + thread_row + r");
                self.declare("col", "first_col + thread_col + c");
            }
            MatrixLayout::Blocks { .. } => {
                let [tile_rows, tile_cols] = self.layout().tile();
                let len = format!("{}u", tile_rows * tile_cols);
                self.open_for("i", "thread_index", &len, self.layout().threads());
                self.declare("row", &format!("first_row + i / {tile_cols}u"));
                self.declare("col", &format!("first_col + i % {tile_cols}u"));
            }
        }
        let mut condition = format!("row < {rows} && col < {cols}");
        if let MatrixLayout::Blocks { .. } = self.layout() {
            condition += " && row >= start_row && col >= start_col";
        }
        self.open_block(&format!("if ({condition})"));
    }

    pub(super) fn end_tile_loop(&mut self) {
        self.close_blocks(match self.layout() {
            MatrixLayout::Threads { .. } => 3,
            MatrixLayout::Blocks { .. } => 2,
        });
    }

    /// Return the current element of the result of the matrix multiplication.
    pub(super) fn product_element(&self) -> String {
        match self.layout() {
            MatrixLayout::Threads {
                thread_tile: [_, thread_cols],
                ..
            } => {
                let vector = format!("product[r * {}u + c / 4u]", thread_cols / 4);
                match self.language {
                    Language::Wgsl | Language::Metal => format!("{vector}[c % 4u]"),
                    Language::Cuda => format!("component({vector}, c % 4u)"),
                }
            }
            MatrixLayout::Blocks { .. } => "product[i]".to_string(),
        }
    }
}
