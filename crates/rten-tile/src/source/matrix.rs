//! Translates kernels which compute matrices.
//!
//! The position of an element in each dimension is in the variable given by [`axis_name`], and
//! the start of the current tile or step is in the variable `first_{name}`.

use super::{Language, Writer, buffer_name, write_param};
use crate::ir::{
    Access, Axis, BLOCK, Extent, Kernel, LoopBody, MatMul, MatrixLayout, Op, SUBGROUP_SIZE, Stride,
    Value, ValueType,
};

/// Return the name of the variable that contains the position in a dimension.
pub(super) fn axis_name(axis: Axis) -> &'static str {
    match axis {
        Axis::Row => "row",
        Axis::Column => "col",
        Axis::Depth(_) => "k",
        Axis::ScoreDepth(_) => "score_k",
    }
}

impl Kernel {
    /// Return the matrix multiplication if the kernel uses its result.
    fn used_matmul(&self) -> Option<&MatMul> {
        let is_used = self.values.iter().any(|value| value.op == Op::Product);
        self.matmul.as_ref().filter(|_| is_used)
    }

    /// Return true if the left operand of a matrix multiplication is computed by a softmax.
    fn is_softmax(&self, matmul: &MatMul) -> bool {
        matches!(self.loops[matmul.left].body, LoopBody::Softmax { .. })
    }
}

/// Return the size of the arrays that the workgroup uses to share vectors of the left and right
/// operands, if each thread computes a tile.
fn operand_vecs(kernel: &Kernel) -> [usize; 2] {
    let [rows, cols] = kernel.matrices.as_ref().unwrap().layout.tile();
    // Scores have the same number of columns as the tile.
    let matmuls = kernel.matmul.iter().chain(&kernel.scores);
    let depth = matmuls.map(|matmul| matmul.depth_step).max().unwrap();
    [rows * depth / 4, cols * depth / 4]
}

/// Return the number of threads which compute part of each row, if each thread computes a tile.
fn threads_per_row(layout: MatrixLayout) -> usize {
    match layout {
        MatrixLayout::Threads { tile, thread_tile } => tile[1] / thread_tile[1],
        _ => unreachable!("threads don't compute tiles"),
    }
}

/// Return declarations for the variables and functions that are used by matrix multiplications.
///
/// Arrays that are shared by a workgroup must be declared outside of the kernel in CUDA, and inside
/// the kernel in Metal.
pub(super) fn declarations(kernel: &Kernel, language: Language) -> String {
    let Some(matmul) = kernel.used_matmul() else {
        return String::new();
    };
    let layout = kernel.matrices.as_ref().unwrap().layout;
    match (layout, language) {
        (MatrixLayout::Threads { .. }, Language::Metal) => "
static float4 mul_add(float x, float4 y, float4 z) {
    return fma(float4(x), y, z);
}
"
        .to_string(),
        (MatrixLayout::Threads { .. }, Language::Cuda) => {
            let [left_len, right_len] = operand_vecs(kernel);
            let mut source = format!(
                "
static __shared__ float4 left_vecs[{left_len}];
static __shared__ float4 right_vecs[{right_len}];

__device__ __forceinline__ float4 mul_add(float x, float4 y, float4 z) {{
    return make_float4(fmaf(x, y.x, z.x), fmaf(x, y.y, z.y), fmaf(x, y.z, z.z), fmaf(x, y.w, z.w));
}}

__device__ __forceinline__ float component(float4 value, uint i) {{
    return i == 0 ? value.x : i == 1 ? value.y : i == 2 ? value.z : value.w;
}}
"
            );
            if kernel.is_softmax(matmul) {
                let len = layout.tile()[0] * threads_per_row(layout);
                source += &format!("static __shared__ float row_values[{len}];\n");
            }
            source
        }
        (MatrixLayout::SplitDepth { .. }, Language::Metal) => "
static float4 load4(Floats data) {
    return float4(*(device const packed_float4*)data);
}

static float dot4(float4 x, float4 y) {
    return dot(x, y);
}
"
        .to_string(),
        (MatrixLayout::SplitDepth { cols, parts, .. }, Language::Cuda) => format!(
            "
static __shared__ float partial[{}];

__device__ __forceinline__ float4 load4(Floats data) {{
    return make_float4(data[0], data[1], data[2], data[3]);
}}

__device__ __forceinline__ float dot4(float4 x, float4 y) {{
    return x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
}}
",
            cols * parts
        ),
        _ => String::new(),
    }
}

/// Number of threads which load elements from each row or column of blocks.
const THREADS_PER_LINE: usize = SUBGROUP_SIZE / BLOCK;

/// How to load blocks from an input using matrix instructions.
struct DirectLoad {
    /// Position in [`Kernel::inputs`].
    input: usize,

    /// Distance between contiguous rows or columns.
    stride: String,

    /// Whether columns are contiguous instead of rows.
    transpose: bool,
}

/// Blocks of an operand to load.
struct BlockLoad<'a> {
    /// Name of the array to store the blocks in.
    name: &'a str,

    /// The loop which computes the operand's elements.
    loop_index: usize,

    /// Position of the first element in each dimension.
    start: [&'a str; 2],

    /// Dimension that contains several blocks.
    dim: usize,
    n_blocks: usize,

    /// This is `None` if threads should load each element separately.
    direct: Option<&'a DirectLoad>,
}

impl Writer<'_> {
    fn layout(&self) -> MatrixLayout {
        self.kernel.matrices.as_ref().unwrap().layout
    }

    fn axis_size(&self, axis: Axis) -> String {
        write_param(self.kernel.axis_size(axis))
    }

    /// Return the parameters that contain the size of the output.
    fn matrix_size(&self) -> [String; 2] {
        [Axis::Row, Axis::Column].map(|axis| self.axis_size(axis))
    }

    /// Return the dimensions of the operand that a loop computes.
    fn operand_axes(&self, loop_index: usize) -> [Axis; 2] {
        match self.kernel.loops[loop_index].extent {
            Extent::Operand(axes) => axes,
            _ => unreachable!("loop is not an operand"),
        }
    }

    /// Write the start of a loop whose variable is an integer, starting from `start`.
    fn open_for(&mut self, var: &str, start: &str, end: &str, step: usize) {
        self.open_block(&format!(
            "for (uint {var} = {start}; {var} < {end}; {var} += {step}u)"
        ));
    }

    /// Write the start of a loop with a constant number of iterations, which is unrolled.
    fn open_unrolled(&mut self, var: &str, end: usize) {
        match self.language {
            Language::Metal => self.line("#pragma clang loop unroll(full)"),
            Language::Cuda => self.line("#pragma unroll"),
        }
        self.open_for(var, "0u", &format!("{end}u"), 1);
    }

    /// Wait for all threads in the workgroup.
    fn barrier(&mut self) {
        self.line(match self.language {
            Language::Metal => "threadgroup_barrier(mem_flags::mem_threadgroup);",
            Language::Cuda => "__syncthreads();",
        });
    }

    /// Wait for the other threads in a SIMD group.
    fn subgroup_barrier(&mut self) {
        self.line("simdgroup_barrier(mem_flags::mem_threadgroup);");
    }

    fn negative_infinity(&self) -> &'static str {
        match self.language {
            Language::Metal => "-INFINITY",
            // NVRTC doesn't define `INFINITY`.
            Language::Cuda => "__int_as_float(0xff800000)",
        }
    }

    fn max(&self, x: &str, y: &str) -> String {
        match self.language {
            Language::Metal => format!("fmax({x}, {y})"),
            Language::Cuda => format!("fmaxf({x}, {y})"),
        }
    }

    fn exp(&self, x: &str) -> String {
        match self.language {
            Language::Metal => format!("exp({x})"),
            Language::Cuda => format!("expf({x})"),
        }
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
            let MatrixLayout::Blocks { .. } = self.layout() else {
                self.declare(&format!("first_{dim}"), &start);
                continue;
            };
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
            let threads_per_row = threads_per_row(self.layout());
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
            if let MatrixLayout::SplitDepth { thread_cols, .. } = self.layout() {
                self.write_split_threads(false, thread_cols);
            }
            return Ok(());
        };
        match self.layout() {
            MatrixLayout::Threads { thread_tile, .. } => {
                self.write_shared_matmul(matmul, thread_tile)
            }
            MatrixLayout::Blocks {
                blocks, subgroups, ..
            } => {
                if self.language != Language::Metal {
                    return Err(format!(
                        "matrix blocks are not supported in {:?}",
                        self.language
                    ));
                }
                if self.kernel.is_softmax(matmul) {
                    self.write_block_softmax(matmul, blocks)
                } else {
                    self.write_block_matmul(matmul, blocks, subgroups)
                }
            }
            MatrixLayout::SplitDepth {
                thread_cols, parts, ..
            } => self.write_split_matmul(matmul, thread_cols, parts),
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

    /// Write the element of an operand at the position given by the variables for its
    /// dimensions, to the variable `value`. Elements outside of the matrix are `default`.
    ///
    /// If `is_inside` is true, the position is known to be inside the matrix.
    fn write_operand_element(
        &mut self,
        loop_index: usize,
        default: &str,
        is_inside: bool,
    ) -> Result<(), String> {
        let id = self.kernel.loops[loop_index].body.operand();
        if is_inside {
            self.write_values(Some(loop_index))?;
            let value = self.expressions[&id].clone();
            self.declare("value", &value);
            return Ok(());
        }
        let is_inside = (self.operand_axes(loop_index))
            .map(|axis| format!("{} < {}", axis_name(axis), self.axis_size(axis)));
        let condition = is_inside.join(" && ");
        let uses_position = |value: &Value| {
            value.parent == Some(loop_index) && matches!(value.op, Op::Load(_) | Op::Scores)
        };
        if !self.kernel.values.iter().any(uses_position) {
            // Loads at computed positions are always inside the input, so avoid a branch.
            self.write_values(Some(loop_index))?;
            let value = self.expressions[&id].clone();
            self.declare("value", &format!("{condition} ? {value} : {default}"));
            return Ok(());
        }
        self.line(&format!("float value = {default};"));
        self.open_block(&format!("if ({condition})"));
        self.write_values(Some(loop_index))?;
        let statement = format!("value = {};", self.expressions[&id]);
        self.line(&statement);
        self.close_blocks(1);
        Ok(())
    }

    /// Write a matrix multiplication where the threads copy operands to shared memory, and
    /// then each compute part of the tile.
    ///
    /// The left operand contains a vector for each group of 4 rows and each column. The right
    /// operand contains a vector for each row and group of 4 columns.
    fn write_shared_matmul(
        &mut self,
        matmul: &MatMul,
        thread_tile: [usize; 2],
    ) -> Result<(), String> {
        let [tile_rows, _] = self.layout().tile();
        let is_softmax = self.kernel.is_softmax(matmul);
        let [left_len, right_len] = operand_vecs(self.kernel);
        if self.language == Language::Metal {
            self.line(&format!("threadgroup float4 left_vecs[{left_len}];"));
            self.line(&format!("threadgroup float4 right_vecs[{right_len}];"));
            if is_softmax {
                let len = tile_rows * threads_per_row(self.layout());
                self.line(&format!("threadgroup float row_values[{len}];"));
            }
        }
        for side in ["left", "right"] {
            self.line(&match self.language {
                Language::Metal => {
                    format!("threadgroup float* {side} = (threadgroup float*){side}_vecs;")
                }
                Language::Cuda => format!("float* {side} = (float*){side}_vecs;"),
            });
        }
        self.declare_vecs("product", thread_tile);
        if is_softmax {
            self.declare_softmax_state(thread_tile[0]);
        }

        self.open_for(
            "first_k",
            "0u",
            &write_param(matmul.depth),
            matmul.depth_step,
        );
        if is_softmax {
            self.write_shared_softmax(matmul, thread_tile)?;
        } else {
            // Wait for threads to finish reading the operands for the previous step.
            self.barrier();
            self.write_shared_operand(matmul.left, 1, matmul.depth_step)?;
        }
        self.write_shared_operand(matmul.right, 0, matmul.depth_step)?;
        self.barrier();
        self.write_multiply_vecs("product", matmul.depth_step, thread_tile);
        self.close_blocks(1);
        if is_softmax {
            self.write_shared_row_scale(matmul, thread_tile);
        }
        Ok(())
    }

    /// Declare an array of vectors for a thread's part of a matrix, which contains zeros.
    fn declare_vecs(&mut self, name: &str, [thread_rows, thread_cols]: [usize; 2]) {
        let len = thread_rows * thread_cols / 4;
        self.line(&format!("float4 {name}[{len}];"));
        self.open_unrolled("i", len);
        self.line(&match self.language {
            Language::Metal => format!("{name}[i] = 0.0f;"),
            Language::Cuda => format!("{name}[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);"),
        });
        self.close_blocks(1);
    }

    /// Copy part of an operand to shared memory. `depth_dim` is the dimension which is the
    /// depth of the matrix multiplication.
    fn write_shared_operand(
        &mut self,
        loop_index: usize,
        depth_dim: usize,
        step: usize,
    ) -> Result<(), String> {
        let [tile_rows, tile_cols] = self.layout().tile();
        let names = self.operand_axes(loop_index).map(axis_name);
        let sizes = match depth_dim {
            0 => [step, tile_cols],
            _ => [tile_rows, step],
        };
        let len = format!("{}u", sizes[0] * sizes[1]);
        self.open_for("i", "thread_index", &len, self.layout().threads());
        // Threads which are next to each other load contiguous elements if possible.
        let inner = self.contiguous_dim(loop_index).unwrap_or(1);
        for (dim, op) in [(1 - inner, "/"), (inner, "%")] {
            let name = names[dim];
            self.declare(
                &format!("tile_{name}"),
                &format!("i {op} {}u", sizes[inner]),
            );
            self.declare(name, &format!("first_{name} + tile_{name}"));
        }
        self.write_operand_element(loop_index, "0.0f", false)?;
        let [row, col] = names.map(|name| format!("tile_{name}"));
        self.line(&match depth_dim {
            0 => format!("right[{row} * {tile_cols}u + {col}] = value;"),
            _ => format!("left[({row} / 4u * {step}u + {col}) * 4u + {row} % 4u] = value;"),
        });
        self.close_blocks(1);
        Ok(())
    }

    /// Add the product of operands in shared memory to an array of vectors.
    fn write_multiply_vecs(
        &mut self,
        result: &str,
        step: usize,
        [thread_rows, thread_cols]: [usize; 2],
    ) {
        let [_, tile_cols] = self.layout().tile();
        let col_vecs = thread_cols / 4;
        self.open_unrolled("i", step);
        for col in 0..col_vecs {
            self.declare(
                &format!("right{col}"),
                &format!("right_vecs[(i * {tile_cols}u + thread_col) / 4u + {col}u]"),
            );
        }
        self.open_unrolled("r", thread_rows / 4);
        self.declare(
            "left0",
            &format!("left_vecs[(thread_row / 4u + r) * {step}u + i]"),
        );
        for (row, component) in ["x", "y", "z", "w"].into_iter().enumerate() {
            for col in 0..col_vecs {
                let index = format!(
                    "{result}[r * {}u + {}u]",
                    col_vecs * 4,
                    row * col_vecs + col
                );
                self.line(&format!(
                    "{index} = mul_add(left0.{component}, right{col}, {index});"
                ));
            }
        }
        self.close_blocks(2);
    }

    /// Return an element of an array of vectors, given a row `r` and column `c` in the thread's
    /// tile.
    fn vec_element(&self, name: &str, thread_cols: usize) -> String {
        let vector = format!("{name}[r * {}u + c / 4u]", thread_cols / 4);
        match self.language {
            Language::Metal => format!("{vector}[c % 4u]"),
            Language::Cuda => format!("component({vector}, c % 4u)"),
        }
    }

    /// Declare variables used to compute a softmax, for each row that a thread processes.
    ///
    /// The result of the matrix multiplication for a row is `sum(exp(score) * right) /
    /// sum(exp(score))`. Both sums are updated for each step, so that the scores don't need to be
    /// written to an array which contains whole rows.
    fn declare_softmax_state(&mut self, thread_rows: usize) {
        // Value which is subtracted from the scores, so that the exponentials don't overflow. This
        // is negative infinity until there is a finite score.
        self.line(&format!("float offset[{thread_rows}];"));
        // The thread's part of the sum of exponentials.
        self.line(&format!("float weight_sum[{thread_rows}];"));
        self.open_unrolled("r", thread_rows);
        let infinity = self.negative_infinity();
        self.line(&format!("offset[r] = {infinity};"));
        self.line("weight_sum[r] = 0.0f;");
        self.close_blocks(1);
    }

    /// Write statements which update the offset for row `r`, given the highest score in the
    /// current step. This declares `factor`, which earlier sums must be multiplied by.
    fn write_update_offset(&mut self) {
        // The limit is less than the logarithm of the largest float, as there can be many
        // scores, and elements of the right operand can be large.
        self.declare("change_offset", "highest[r] > offset[r] + 40.0f");
        let factor = self.exp("offset[r] - highest[r]");
        self.declare("factor", &format!("change_offset ? {factor} : 1.0f"));
        self.line("offset[r] = change_offset ? highest[r] : offset[r];");
        self.line("weight_sum[r] *= factor;");
    }

    /// Return the exponential of a score in row `r`.
    fn weight(&self, score: &str) -> String {
        // If the offset is not finite then all scores are negative infinity.
        let infinity = self.negative_infinity();
        self.exp(&format!(
            "{score} - (offset[r] == {infinity} ? 0.0f : offset[r])"
        ))
    }

    /// Return the value to multiply a row of the output by, given the sum of the exponentials
    /// for the row.
    fn row_scale(&self, matmul: &MatMul, sum: &str) -> String {
        match self.kernel.loops[matmul.left].body {
            LoopBody::Softmax {
                flush_nans: true, ..
            } => format!("{sum} == 0.0f ? 0.0f : 1.0f / {sum}"),
            _ => format!("1.0f / {sum}"),
        }
    }

    /// Combine a value for each of a thread's rows with those of other threads that process
    /// the same row. `combine` returns an expression which combines two values.
    fn write_combine_rows(
        &mut self,
        name: &str,
        thread_rows: usize,
        combine: impl Fn(&Self, &str, &str) -> String,
    ) {
        let threads_per_row = threads_per_row(self.layout());
        let index = format!("(thread_row + r) * {threads_per_row}u");
        self.open_unrolled("r", thread_rows);
        self.line(&format!(
            "row_values[{index} + thread_index % {threads_per_row}u] = {name}[r];"
        ));
        self.close_blocks(1);
        self.barrier();
        self.open_unrolled("r", thread_rows);
        self.line(&format!("{name}[r] = row_values[{index}];"));
        self.open_for("i", "1u", &format!("{threads_per_row}u"), 1);
        let combined = combine(
            self,
            &format!("{name}[r]"),
            &format!("row_values[{index} + i]"),
        );
        self.line(&format!("{name}[r] = {combined};"));
        self.close_blocks(2);
    }

    /// Write one step of the softmax that computes the left operand of a matrix multiplication,
    /// and copy the result to shared memory.
    ///
    /// Each thread computes a tile of the scores with the same size as its tile of the output.
    fn write_shared_softmax(
        &mut self,
        matmul: &MatMul,
        thread_tile: [usize; 2],
    ) -> Result<(), String> {
        let [thread_rows, thread_cols] = thread_tile;
        if let Some(scores) = &self.kernel.scores {
            self.declare_vecs("scores", thread_tile);
            let depth = write_param(scores.depth);
            self.open_for("first_score_k", "0u", &depth, scores.depth_step);
            // Wait for threads to finish reading the previous operands.
            self.barrier();
            self.write_shared_operand(scores.left, 1, scores.depth_step)?;
            self.write_shared_operand(scores.right, 0, scores.depth_step)?;
            self.barrier();
            self.write_multiply_vecs("scores", scores.depth_step, thread_tile);
            self.close_blocks(1);
        }

        let infinity = self.negative_infinity();
        self.line(&format!("float weights[{}];", thread_rows * thread_cols));
        self.line(&format!("float highest[{thread_rows}];"));
        self.open_unrolled("r", thread_rows);
        self.line(&format!("highest[r] = {infinity};"));
        self.open_unrolled("c", thread_cols);
        self.declare("row", "first_row + thread_row + r");
        self.declare("k", "first_k + thread_col + c");
        self.write_operand_element(matmul.left, infinity, false)?;
        self.line(&format!("weights[r * {thread_cols}u + c] = value;"));
        let highest = self.max("highest[r]", "value");
        self.line(&format!("highest[r] = {highest};"));
        self.close_blocks(2);
        self.write_combine_rows("highest", thread_rows, |writer, x, y| writer.max(x, y));

        self.open_unrolled("r", thread_rows);
        self.write_update_offset();
        self.open_unrolled("c", thread_cols / 4);
        let vector = format!("product[r * {}u + c]", thread_cols / 4);
        self.line(&match self.language {
            Language::Metal => format!("{vector} *= factor;"),
            Language::Cuda => format!(
                "{vector} = mul_add(factor, {vector}, make_float4(0.0f, 0.0f, 0.0f, 0.0f));"
            ),
        });
        self.close_blocks(2);

        // Wait for threads to finish reading the operands of the scores, and `row_values`.
        self.barrier();
        self.open_unrolled("r", thread_rows);
        self.open_unrolled("c", thread_cols);
        let weight = self.weight(&format!("weights[r * {thread_cols}u + c]"));
        self.declare("weight", &weight);
        self.line("weight_sum[r] += weight;");
        self.line(&format!(
            "left[((thread_row + r) / 4u * {}u + thread_col + c) * 4u + r % 4u] = weight;",
            matmul.depth_step
        ));
        self.close_blocks(2);
        Ok(())
    }

    /// Divide a thread's part of the output by the sum of the weights for each row.
    fn write_shared_row_scale(&mut self, matmul: &MatMul, [thread_rows, _]: [usize; 2]) {
        self.barrier();
        self.write_combine_rows("weight_sum", thread_rows, |_, x, y| format!("{x} + {y}"));
        self.line(&format!("float row_scale[{thread_rows}];"));
        self.open_unrolled("r", thread_rows);
        let scale = self.row_scale(matmul, "weight_sum[r]");
        self.line(&format!("row_scale[r] = {scale};"));
        self.close_blocks(1);
    }

    /// Declare an array which each SIMD group uses to load or store up to `n_blocks` blocks,
    /// and which threads can access the elements of.
    fn declare_block_array(&mut self, name: &str, len: usize, subgroups: usize) {
        self.line(&format!(
            "threadgroup float4 {name}_vecs[{}];",
            len / 4 * subgroups
        ));
        self.line(&format!(
            "threadgroup float* {name} = (threadgroup float*){name}_vecs + subgroup * {len}u;"
        ));
    }

    /// Return the number of elements that each thread loads from a row or column of blocks.
    fn line_len(n_blocks: usize) -> usize {
        n_blocks * BLOCK / THREADS_PER_LINE
    }

    /// Declare the position of element `j` that a thread loads from a row or column of blocks.
    /// `name` is the dimension that contains several blocks and `start` is the first position.
    fn declare_line_position(&mut self, name: &str, start: &str, n_blocks: usize) {
        let thread_len = Self::line_len(n_blocks);
        self.declare(
            "offset",
            &format!("lane % {THREADS_PER_LINE}u * {thread_len}u + j"),
        );
        self.declare(name, &format!("{start} + offset"));
    }

    /// Compute the values of an operand's elements which are the same for each step of the depth,
    /// for the elements that the thread loads from a row or column of blocks.
    ///
    /// These are stored in arrays, which later uses refer to. `dim`, `start` and `n_blocks` have the
    /// same meaning as in [`BlockLoad`].
    fn write_line_values(
        &mut self,
        loop_index: usize,
        dim: usize,
        start: &str,
        n_blocks: usize,
    ) -> Result<(), String> {
        let kernel = self.kernel;
        let axes = self.operand_axes(loop_index);
        let in_loop = |id: usize| kernel.values[id].parent == Some(loop_index) && self.used[id];
        let mut uses_depth = vec![false; kernel.values.len()];
        for id in 0..kernel.values.len() {
            uses_depth[id] = match &kernel.values[id].op {
                Op::AxisPosition(axis) => *axis == axes[1 - dim],
                Op::Load(_) | Op::LoadAt { .. } | Op::Scores => true,
                op => op.operands().into_iter().any(|id| uses_depth[id]),
            };
        }
        let is_constant = |id: usize| {
            matches!(
                kernel.values[id].op,
                Op::Literal(_) | Op::Size(_) | Op::FloatParam(_) | Op::AxisPosition(_)
            )
        };
        let line_values: Vec<_> = (0..kernel.values.len())
            .filter(|id| in_loop(*id) && !uses_depth[*id])
            .collect();
        // Store the values that are used by those which depend on the depth.
        let stored: Vec<_> = (line_values.iter().copied())
            .filter(|id| {
                let is_user = |user: usize| {
                    in_loop(user)
                        && uses_depth[user]
                        && kernel.values[user].op.operands().contains(id)
                };
                !is_constant(*id) && (0..kernel.values.len()).any(is_user)
            })
            .collect();
        if stored.is_empty() {
            return Ok(());
        }

        let thread_len = Self::line_len(n_blocks);
        for id in &stored {
            let ty = match kernel.value_type(*id) {
                ValueType::F32 => "float",
                ValueType::I32 => "int",
                ValueType::U32 => "uint",
                ValueType::Bool => "bool",
            };
            self.line(&format!("{ty} line{id}[{thread_len}];"));
        }
        self.open_unrolled("j", thread_len);
        self.declare_line_position(axis_name(axes[dim]), start, n_blocks);
        for id in &line_values {
            let expression = self.write_value(*id)?;
            self.expressions.insert(*id, expression);
        }
        for id in &stored {
            let statement = format!("line{id}[j] = {};", self.expressions[id]);
            self.line(&statement);
        }
        self.close_blocks(1);
        for id in line_values {
            if !is_constant(id) {
                self.precomputed.insert(id, format!("line{id}[j]"));
            }
        }
        Ok(())
    }

    /// Load blocks of an operand.
    fn write_load_blocks(&mut self, load: BlockLoad) -> Result<(), String> {
        let BlockLoad {
            name,
            loop_index,
            start,
            dim,
            n_blocks,
            direct,
        } = load;
        let names = self.operand_axes(loop_index).map(axis_name);
        self.line(&format!("simdgroup_float8x8 {name}[{n_blocks}];"));

        if let Some(DirectLoad {
            input,
            stride,
            transpose,
        }) = direct
        {
            self.open_unrolled("n", n_blocks);
            self.declare(names[dim], &format!("{} + n * {BLOCK}u", start[dim]));
            self.declare(names[1 - dim], start[1 - dim]);
            let input = &self.kernel.inputs[*input];
            let index = self.element_index(&input.access);
            self.line(&format!(
                "simdgroup_load({name}[n], {} + ({index}), {stride}, 0, {transpose});",
                buffer_name(input)
            ));
            self.close_blocks(1);
            return Ok(());
        }

        // Each thread loads contiguous elements from one row or column. This allows more to
        // be reused if the kernel computes the positions of elements.
        self.open_block("");
        self.declare("line", &format!("lane / {THREADS_PER_LINE}u"));
        self.declare(names[1 - dim], &format!("{} + line", start[1 - dim]));
        self.open_unrolled("j", Self::line_len(n_blocks));
        self.declare_line_position(names[dim], start[dim], n_blocks);
        self.write_operand_element(loop_index, "0.0f", self.is_whole())?;
        let position = match dim {
            0 => format!("offset % {BLOCK}u * {BLOCK}u + line"),
            _ => format!("line * {BLOCK}u + offset % {BLOCK}u"),
        };
        self.line(&format!(
            "block[offset / {BLOCK}u * {}u + {position}] = value;",
            BLOCK * BLOCK
        ));
        self.close_blocks(2);
        self.subgroup_barrier();
        self.open_unrolled("n", n_blocks);
        self.line(&format!(
            "simdgroup_load({name}[n], block + n * {}u, {BLOCK});",
            BLOCK * BLOCK
        ));
        self.close_blocks(1);
        // Finish reading before `block` is used again.
        self.subgroup_barrier();
        Ok(())
    }

    /// Write an expression for whether an operand's blocks are inside the matrix, in a
    /// dimension which contains several.
    fn is_full(&self, loop_index: usize, dim: usize, start: &str, n_blocks: usize) -> String {
        let size = self.axis_size(self.operand_axes(loop_index)[dim]);
        format!("{start} + {}u <= {size}", n_blocks * BLOCK)
    }

    /// Write loops which add the product of two operands to `result`, for depths from `start` to
    /// `end`.
    ///
    /// `cols` is the first column of the right operand.
    fn write_block_product(
        &mut self,
        matmul: &MatMul,
        result: &str,
        [block_rows, block_cols]: [usize; 2],
        cols: &str,
        [start, end]: [&str; 2],
    ) -> Result<(), String> {
        let depth_name = axis_name(self.operand_axes(matmul.left)[1]);
        let first_depth = &format!("first_{depth_name}");
        let loads = [matmul.left, matmul.right].map(|index| self.direct_load(index));

        // Load whole blocks directly from the inputs if possible. This leaves the end of the
        // depth dimension, and tiles that are partly outside of the matrix.
        let is_whole = self.is_whole();
        for (load, index, dim, start, n_blocks) in [
            (&loads[0], matmul.left, 0, "first_row", block_rows),
            (&loads[1], matmul.right, 1, cols, block_cols),
        ] {
            if load.is_none() {
                self.write_line_values(index, dim, start, n_blocks)?;
            }
        }
        let mut start = start;
        let full_end = &format!("full_{depth_name}");
        let is_full: Vec<_> = [
            (&loads[0], matmul.left, 0, "first_row", block_rows),
            (&loads[1], matmul.right, 1, cols, block_cols),
        ]
        .into_iter()
        .filter(|(load, ..)| load.is_some())
        .map(|(_, index, dim, start, n_blocks)| self.is_full(index, dim, start, n_blocks))
        .collect();
        let [left, right] = &loads;
        let direct = [left.as_ref(), right.as_ref()];
        let loops = if is_whole {
            vec![(end, direct)]
        } else if is_full.is_empty() {
            vec![(end, [None, None])]
        } else {
            self.declare(
                full_end,
                &format!(
                    "{} ? {start} + ({end} - {start}) / {BLOCK}u * {BLOCK}u : {start}",
                    is_full.join(" && ")
                ),
            );
            vec![(full_end.as_str(), direct), (end, [None, None])]
        };
        for (end, [left, right]) in loops {
            self.open_for(first_depth, start, end, BLOCK);
            self.write_load_blocks(BlockLoad {
                name: "left",
                loop_index: matmul.left,
                start: ["first_row", first_depth],
                dim: 0,
                n_blocks: block_rows,
                direct: left,
            })?;
            self.write_load_blocks(BlockLoad {
                name: "right",
                loop_index: matmul.right,
                start: [first_depth, cols],
                dim: 1,
                n_blocks: block_cols,
                direct: right,
            })?;
            self.open_unrolled("r", block_rows);
            self.open_unrolled("c", block_cols);
            self.line(&format!(
                "simdgroup_multiply_accumulate({result}[r][c], left[r], right[c], {result}[r][c]);"
            ));
            self.close_blocks(3);
            start = end;
        }
        Ok(())
    }

    /// Return true if the kernel only supports matrices which contain whole blocks.
    fn is_whole(&self) -> bool {
        matches!(self.layout(), MatrixLayout::Blocks { whole: true, .. })
    }

    /// Declare `block`, if threads need it to load elements of operands. `n_blocks` is the
    /// number of blocks for each row or column of an operand.
    fn declare_load_array(&mut self, matmuls: &[&MatMul], n_blocks: usize, subgroups: usize) {
        let mut operands = matmuls
            .iter()
            .flat_map(|matmul| [matmul.left, matmul.right])
            .filter(|index| matches!(self.kernel.loops[*index].body, LoopBody::Operand(_)));
        if !self.is_whole() || operands.any(|index| self.direct_load(index).is_none()) {
            self.declare_block_array("block", n_blocks * BLOCK * BLOCK, subgroups);
        }
    }

    /// Declare an array of blocks which contain zeros.
    fn declare_blocks(&mut self, name: &str, [rows, cols]: [usize; 2]) {
        self.line(&format!("simdgroup_float8x8 {name}[{rows}][{cols}];"));
        self.open_unrolled("r", rows);
        self.open_unrolled("c", cols);
        self.line(&format!("{name}[r][c] = simdgroup_float8x8(0.0f);"));
        self.close_blocks(2);
    }

    /// Copy blocks to an array with contiguous rows.
    fn write_store_blocks(&mut self, blocks: &str, array: &str, [rows, cols]: [usize; 2]) {
        self.open_unrolled("r", rows);
        self.open_unrolled("c", cols);
        let array = block_pointer(array, cols, "r", "c");
        self.line(&format!(
            "simdgroup_store({blocks}[r][c], {array}, {});",
            cols * BLOCK
        ));
        self.close_blocks(2);
    }

    /// Write a matrix multiplication where SIMD groups load 8x8 blocks from the inputs. Each
    /// one computes the whole tile for part of the depth.
    fn write_block_matmul(
        &mut self,
        matmul: &MatMul,
        blocks: [usize; 2],
        subgroups: usize,
    ) -> Result<(), String> {
        let [block_rows, block_cols] = blocks;
        let block_len = BLOCK * BLOCK;
        self.declare_load_array(&[matmul], block_rows.max(block_cols), subgroups);
        self.declare_blocks("blocks", blocks);

        let depth = write_param(matmul.depth);
        let mut range = ["0u", depth.as_str()];
        if subgroups > 1 {
            let size = subgroups * BLOCK;
            self.declare(
                "part_depth",
                &format!("({depth} + {}u) / {size}u * {BLOCK}u", size - 1),
            );
            self.declare("start_k", &format!("min(subgroup * part_depth, {depth})"));
            self.declare("end_k", &format!("min(start_k + part_depth, {depth})"));
            range = ["start_k", "end_k"];
        }
        self.write_block_product(matmul, "blocks", blocks, "first_col", range)?;

        // Copy the result to memory where threads can access each element.
        let tile_len = block_rows * block_cols * block_len;
        self.declare_block_array("product", tile_len, subgroups);
        self.write_store_blocks("blocks", "product", blocks);
        self.barrier();
        Ok(())
    }

    /// Write a matrix multiplication where the left operand is computed by a softmax, using 8x8
    /// blocks.
    fn write_block_softmax(&mut self, matmul: &MatMul, blocks: [usize; 2]) -> Result<(), String> {
        let [block_rows, _] = blocks;
        let [tile_rows, tile_cols] = blocks.map(|n| n * BLOCK);
        let step = matmul.depth_step;
        let step_blocks = step / BLOCK;
        let keys = write_param(matmul.depth);
        let infinity = self.negative_infinity();

        let matmuls: Vec<_> = [matmul].into_iter().chain(&self.kernel.scores).collect();
        self.declare_load_array(&matmuls, block_rows.max(step_blocks), 1);
        self.declare_block_array("weights", tile_rows * step, 1);
        // Keep the result in threadgroup memory between steps, as there are too many blocks to
        // keep in registers.
        self.declare_block_array("product", tile_rows * tile_cols, 1);
        self.line(&format!("threadgroup float row_values[{tile_rows}];"));
        let n_vecs = tile_rows * tile_cols / 4;
        self.open_for("i", "lane", &format!("{n_vecs}u"), SUBGROUP_SIZE);
        self.line("product_vecs[i] = 0.0f;");
        self.close_blocks(1);

        // Several threads process each row of the scores.
        let threads_per_row = SUBGROUP_SIZE / tile_rows;
        let thread_cols = step / threads_per_row;
        self.declare("thread_row", &format!("lane / {threads_per_row}u"));
        self.declare(
            "thread_col",
            &format!("lane % {threads_per_row}u * {thread_cols}u"),
        );
        self.declare_softmax_state(1);
        let shuffles: Vec<_> = std::iter::successors(Some(1), |n| Some(n * 2))
            .take_while(|n| *n < threads_per_row)
            .collect();

        self.open_for("next_k", "0u", &keys, step);
        // Move the last step so that it is inside the matrix, if the matrix is large enough. The
        // weights of columns that were part of the previous step are zero.
        self.declare(
            "first_k",
            &format!("{keys} < {step}u ? 0u : min(next_k, {keys} - {step}u)"),
        );
        if let Some(scores) = &self.kernel.scores {
            let score_blocks = [block_rows, step_blocks];
            self.declare_blocks("scores", score_blocks);
            let depth = write_param(scores.depth);
            self.write_block_product(scores, "scores", score_blocks, "first_k", ["0u", &depth])?;
            self.write_store_blocks("scores", "weights", score_blocks);
            self.subgroup_barrier();
        }

        self.line("const uint r = 0u;");
        self.line(&format!("float values[{thread_cols}];"));
        self.line(&format!("float highest[1] = {{{infinity}}};"));
        self.open_unrolled("c", thread_cols);
        self.declare("row", "first_row + thread_row");
        self.declare("k", "first_k + thread_col + c");
        self.write_operand_element(matmul.left, infinity, self.is_whole())?;
        self.line(&format!("values[c] = k < next_k ? {infinity} : value;"));
        self.line("highest[0] = fmax(highest[0], values[c]);");
        self.close_blocks(1);
        for shuffle in &shuffles {
            self.line(&format!(
                "highest[0] = fmax(highest[0], simd_shuffle_xor(highest[0], {shuffle}));"
            ));
        }

        self.write_update_offset();
        self.open_block("if (simd_any(change_offset))");
        self.line("row_values[thread_row] = factor;");
        self.subgroup_barrier();
        self.open_for("i", "lane", &format!("{n_vecs}u"), SUBGROUP_SIZE);
        self.line(&format!(
            "product_vecs[i] *= row_values[i / {}u];",
            tile_cols / 4
        ));
        self.close_blocks(1);
        self.subgroup_barrier();
        self.close_blocks(1);

        self.open_unrolled("c", thread_cols);
        let weight = self.weight("values[c]");
        self.declare("weight", &weight);
        self.line("weight_sum[0] += weight;");
        self.line(&format!(
            "weights[thread_row * {step}u + thread_col + c] = weight;"
        ));
        self.close_blocks(1);
        self.subgroup_barrier();

        self.write_block_weighted_sum(matmul, blocks)?;
        self.close_blocks(1);

        for shuffle in &shuffles {
            self.line(&format!(
                "weight_sum[0] += simd_shuffle_xor(weight_sum[0], {shuffle});"
            ));
        }
        let scale = self.row_scale(matmul, "weight_sum[0]");
        self.line(&format!("row_values[thread_row] = {scale};"));
        self.subgroup_barrier();
        Ok(())
    }

    /// Add the product of `weights` and the right operand of a matrix multiplication to
    /// `product`, for one step.
    fn write_block_weighted_sum(
        &mut self,
        matmul: &MatMul,
        [block_rows, block_cols]: [usize; 2],
    ) -> Result<(), String> {
        let step_blocks = matmul.depth_step / BLOCK;
        self.line(&format!(
            "simdgroup_float8x8 left[{block_rows}][{step_blocks}];"
        ));
        self.open_unrolled("r", block_rows);
        self.open_unrolled("c", step_blocks);
        let weights = block_pointer("weights", step_blocks, "r", "c");
        self.line(&format!(
            "simdgroup_load(left[r][c], {weights}, {});",
            matmul.depth_step
        ));
        self.close_blocks(2);

        let direct = self.direct_load(matmul.right);
        let mut loads = vec![None];
        if self.is_whole() {
            loads = vec![direct.as_ref()];
        } else if direct.is_some() {
            self.declare(
                "is_full",
                &[
                    self.is_full(matmul.right, 0, "first_k", step_blocks),
                    self.is_full(matmul.right, 1, "first_col", block_cols),
                ]
                .join(" && "),
            );
            loads.insert(0, direct.as_ref());
        }
        let has_branches = loads.len() > 1;
        for (i, direct) in loads.into_iter().enumerate() {
            if has_branches {
                self.open_block(if i == 0 { "if (is_full)" } else { "else" });
            }
            self.open_unrolled("c", block_cols);
            self.line(&format!("simdgroup_float8x8 sum[{block_rows}];"));
            let product = block_pointer("product", block_cols, "r", "c");
            let tile_cols = block_cols * BLOCK;
            self.open_unrolled("r", block_rows);
            self.line(&format!("simdgroup_load(sum[r], {product}, {tile_cols});"));
            self.close_blocks(1);
            self.declare("block_col", &format!("first_col + c * {BLOCK}u"));
            self.write_load_blocks(BlockLoad {
                name: "right",
                loop_index: matmul.right,
                start: ["first_k", "block_col"],
                dim: 0,
                n_blocks: step_blocks,
                direct,
            })?;
            self.open_unrolled("i", step_blocks);
            self.open_unrolled("r", block_rows);
            self.line("simdgroup_multiply_accumulate(sum[r], left[r][i], right[i], sum[r]);");
            self.close_blocks(2);
            self.open_unrolled("r", block_rows);
            self.line(&format!("simdgroup_store(sum[r], {product}, {tile_cols});"));
            self.close_blocks(2);
            if has_branches {
                self.close_blocks(1);
            }
        }
        self.subgroup_barrier();
        Ok(())
    }

    /// Return an expression which loads 4 elements of an operand that are next to each other in
    /// dimension `axis`, if it is an input whose elements are contiguous in that dimension.
    fn vector_load(&self, loop_index: usize, axis: Axis) -> Option<String> {
        let contiguous_dim = self
            .operand_axes(loop_index)
            .iter()
            .position(|x| *x == axis)?;
        let LoopBody::Operand(id) = self.kernel.loops[loop_index].body else {
            return None;
        };
        let Op::Load(input) = self.kernel.values[id].op else {
            return None;
        };
        let input = &self.kernel.inputs[input];
        match &input.access {
            Access::Operand { strides, .. } if strides[contiguous_dim] == Stride::One => {
                let index = self.element_index(&input.access);
                Some(format!("load4({} + ({index}))", buffer_name(input)))
            }
            _ => None,
        }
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

    /// Declare the columns and part of the depth that a thread computes, if the depth is split.
    fn write_split_threads(&mut self, columns_contiguous: bool, thread_cols: usize) {
        let MatrixLayout::SplitDepth { cols, parts, .. } = self.layout() else {
            unreachable!("depth is not split");
        };
        // Threads which are next to each other load contiguous elements if possible.
        let (part, col) = if columns_contiguous {
            (
                format!("thread_index % {parts}u"),
                format!("thread_index / {parts}u"),
            )
        } else {
            let threads_per_row = cols / thread_cols;
            (
                format!("thread_index / {threads_per_row}u"),
                format!("thread_index % {threads_per_row}u"),
            )
        };
        self.declare("part", &part);
        self.declare("thread_col", &format!("{col} * {thread_cols}u"));
    }

    /// Write a matrix multiplication where each thread computes part of the sum for some of the
    /// columns in a row.
    fn write_split_matmul(
        &mut self,
        matmul: &MatMul,
        thread_cols: usize,
        parts: usize,
    ) -> Result<(), String> {
        /// Number of contiguous elements that each thread loads, if columns are contiguous.
        const DEPTH_VEC: usize = 4;

        let [_, tile_cols] = self.layout().tile();
        let columns_contiguous = self.contiguous_dim(matmul.right) == Some(0);
        self.write_split_threads(columns_contiguous, thread_cols);
        self.line(&format!("float product[{thread_cols}];"));
        self.open_unrolled("c", thread_cols);
        self.line("product[c] = 0.0f;");
        self.close_blocks(1);

        let depth = write_param(matmul.depth);
        let [_, cols] = self.matrix_size();
        self.declare("row", "first_row");
        self.open_block(&format!("if (first_col + thread_col < {cols})"));
        if columns_contiguous {
            // Load whole vectors first.
            let step = parts * DEPTH_VEC;
            self.line(&format!("uint first_k = part * {DEPTH_VEC}u;"));
            self.open_block(&format!(
                "for (; first_k + {DEPTH_VEC}u <= {depth}; first_k += {step}u)"
            ));
            let depth_axis = Axis::Depth(matmul.depth);
            let loads =
                [matmul.left, matmul.right].map(|index| self.vector_load(index, depth_axis));
            if let ([Some(left), Some(right)], 1) = (loads, thread_cols) {
                self.declare("k", "first_k");
                self.declare("col", "first_col + thread_col");
                self.declare("left", &left);
                self.declare("right", &right);
                self.line("product[0] += dot4(left, right);");
            } else {
                self.open_unrolled("i", DEPTH_VEC);
                self.declare("k", "first_k + i");
                self.write_split_step(matmul, thread_cols, thread_cols == 1)?;
                self.close_blocks(1);
            }
            self.close_blocks(1);
            self.open_for(
                "k",
                "first_k",
                &format!("min(first_k + {DEPTH_VEC}u, {depth})"),
                1,
            );
            self.write_split_step(matmul, thread_cols, thread_cols == 1)?;
            self.close_blocks(1);
        } else {
            self.declare(
                "part_depth",
                &format!("({depth} + {}u) / {parts}u", parts - 1),
            );
            self.declare("end_k", &format!("min((part + 1u) * part_depth, {depth})"));
            for is_full in [true, false] {
                self.open_block(&match is_full {
                    true => format!("if (first_col + thread_col + {thread_cols}u <= {cols})"),
                    false => "else".to_string(),
                });
                self.open_for("k", "part * part_depth", "end_k", 1);
                self.write_split_step(matmul, thread_cols, is_full)?;
                self.close_blocks(2);
            }
        }
        self.close_blocks(1);

        // Add the results for each part of the depth. The threads for the first part store
        // the output.
        if columns_contiguous && parts == SUBGROUP_SIZE {
            // Each part is a different thread in the same subgroup.
            let sum = match self.language {
                Language::Metal => "simd_sum",
                Language::Cuda => "subgroup_add",
            };
            self.open_unrolled("c", thread_cols);
            self.line(&format!("product[c] = {sum}(product[c]);"));
            self.close_blocks(1);
            return Ok(());
        }
        if self.language == Language::Metal {
            self.line(&format!(
                "threadgroup float partial[{}];",
                tile_cols * parts
            ));
        }
        self.open_unrolled("c", thread_cols);
        self.line(&format!(
            "partial[part * {tile_cols}u + thread_col + c] = product[c];"
        ));
        self.close_blocks(1);
        self.barrier();
        self.open_block("if (part == 0u)");
        self.open_for("i", "1u", &format!("{parts}u"), 1);
        self.open_unrolled("c", thread_cols);
        self.line(&format!(
            "product[c] += partial[i * {tile_cols}u + thread_col + c];"
        ));
        self.close_blocks(3);
        Ok(())
    }

    /// Add the products of elements at one position in the depth to a thread's part of the output.
    ///
    /// `is_full` is true if all of the thread's columns are inside the matrix.
    fn write_split_step(
        &mut self,
        matmul: &MatMul,
        thread_cols: usize,
        is_full: bool,
    ) -> Result<(), String> {
        self.line("float left;");
        self.open_block("");
        self.write_operand_element(matmul.left, "0.0f", true)?;
        self.line("left = value;");
        self.close_blocks(1);
        let load = self.vector_load(matmul.right, Axis::Column);
        if let (Some(right), true, 4) = (load, is_full, thread_cols) {
            self.declare("col", "first_col + thread_col");
            self.declare("right", &right);
            for (i, component) in ["x", "y", "z", "w"].into_iter().enumerate() {
                self.line(&format!("product[{i}] += left * right.{component};"));
            }
            return Ok(());
        }
        self.open_unrolled("c", thread_cols);
        self.declare("col", "first_col + thread_col + c");
        self.write_operand_element(matmul.right, "0.0f", is_full)?;
        self.line("product[c] += left * value;");
        self.close_blocks(1);
        Ok(())
    }

    /// Write the start of a loop over the elements that a thread computes.
    pub(super) fn start_tile_loop(&mut self) {
        let [rows, cols] = self.matrix_size();
        let mut condition = format!("row < {rows} && col < {cols}");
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
                condition += " && row >= start_row && col >= start_col";
            }
            MatrixLayout::SplitDepth { thread_cols, .. } => {
                self.open_unrolled("c", thread_cols);
                self.declare("row", "first_row");
                self.declare("col", "first_col + thread_col + c");
                condition += " && part == 0u";
            }
        }
        self.open_block(&format!("if ({condition})"));
    }

    pub(super) fn end_tile_loop(&mut self) {
        self.close_blocks(match self.layout() {
            MatrixLayout::Threads { .. } => 3,
            MatrixLayout::Blocks { .. } | MatrixLayout::SplitDepth { .. } => 2,
        });
    }

    /// Return the current element of the result of the matrix multiplication.
    pub(super) fn product_element(&self) -> String {
        let is_softmax =
            (self.kernel.matmul.as_ref()).is_some_and(|matmul| self.kernel.is_softmax(matmul));
        match self.layout() {
            MatrixLayout::Threads { thread_tile, .. } => {
                let element = self.vec_element("product", thread_tile[1]);
                if is_softmax {
                    format!("({element} * row_scale[r])")
                } else {
                    element
                }
            }
            MatrixLayout::Blocks { blocks, .. } if is_softmax => {
                format!("(product[i] * row_values[i / {}u])", blocks[1] * BLOCK)
            }
            MatrixLayout::Blocks { subgroups, .. } => {
                let [tile_rows, tile_cols] = self.layout().tile();
                let terms: Vec<_> = (0..subgroups)
                    .map(|part| {
                        let name = "((threadgroup float*)product_vecs)";
                        format!("{name}[i + {}u]", part * tile_rows * tile_cols)
                    })
                    .collect();
                format!("({})", terms.join(" + "))
            }
            MatrixLayout::SplitDepth { .. } => "product[c]".to_string(),
        }
    }

    /// Return the current element of the scores that a softmax is applied to.
    pub(super) fn score_element(&self) -> String {
        match self.layout() {
            MatrixLayout::Threads { thread_tile, .. } => self.vec_element("scores", thread_tile[1]),
            _ => {
                let step = self.kernel.matmul.as_ref().unwrap().depth_step;
                format!("weights[thread_row * {step}u + thread_col + c]")
            }
        }
    }
}

/// Return a pointer to a block in an array with contiguous rows, given the variables which contain
/// its position.
fn block_pointer(array: &str, block_cols: usize, row: &str, col: &str) -> String {
    let row_len = block_cols * BLOCK * BLOCK;
    format!("{array} + {row} * {row_len}u + {col} * {BLOCK}u")
}
