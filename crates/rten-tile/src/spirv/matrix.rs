//! Writes kernels which compute matrices.

use super::builder::{Array, BuiltIn, F32, Type, Value, Variable};
use super::{Writer, combine_op};
use crate::ir::{Axis, BinaryOp, LoopBody, MatMul, MatrixLayout, ReduceOp, UnaryOp};

/// Number of elements in the vectors that operands are stored in.
const VEC: usize = 4;

/// Describes the tile that a workgroup computes, and results which its output depends on.
pub struct MatrixState {
    /// Position of the tile in the matrix.
    first_row: Value,
    first_col: Value,

    /// Position in the tile of the elements that a thread computes.
    thread_row: Value,
    thread_col: Value,

    /// Condition for whether a thread stores part of the output.
    is_output: Option<Value>,

    /// Element that is being computed, as a position in the thread's part of the tile.
    element: [usize; 2],
    result: Product,

    /// Values that the rows of the product are multiplied by.
    row_scale: Vec<Value>,

    /// Vectors that contain the scores for the current part of the depth.
    scores: Vec<Variable>,
}

/// The thread's part of the result of a matrix multiplication.
enum Product {
    Unused,

    /// Contains groups of columns in each row.
    Vecs(Vec<Variable>),

    /// Contains the columns of one row.
    Elements(Vec<Variable>),
}

/// Describes a matrix multiplication where threads copy operands to shared memory.
struct SharedMatMul {
    tile: [usize; 2],

    /// Size of the part of the tile that each thread computes.
    thread_tile: [usize; 2],

    /// Contains a vector for each group of 4 rows, and each column.
    left: Array,

    /// Contains a vector for each row, and each group of 4 columns.
    right: Array,
}

impl SharedMatMul {
    fn threads_per_row(&self) -> usize {
        self.tile[1] / self.thread_tile[1]
    }
}

/// Variables used to compute a softmax, for each row that a thread processes.
///
/// The result of the matrix multiplication for a row is `sum(exp(score) * right) /
/// sum(exp(score))`. Both sums are updated for each step, so that the scores don't need to be
/// written to an array which contains whole rows.
struct SoftmaxState {
    /// Values which are subtracted from the scores, so that the exponentials don't overflow. These
    /// are negative infinity until there is a finite score.
    offset: Vec<Variable>,

    /// The thread's part of the sums of exponentials.
    weight_sum: Vec<Variable>,

    /// Shared array which has a value for each row, and each thread that computes part of it.
    row_values: Array,
}

impl Writer<'_> {
    pub(super) fn write_matrix_kernel(mut self) -> Result<Vec<u32>, String> {
        let layout = self.kernel.matrices.as_ref().unwrap().layout;
        let [tile_rows, tile_cols] = layout.tile();
        let id = self.code.built_in(BuiltIn::WorkgroupId);
        let [x, y, z] = [0, 1, 2].map(|dim| self.code.component(id, dim));
        self.row = Some(z);
        self.write_values(None);

        let first_row = self.code.scale(y, tile_rows);
        let first_col = self.code.scale(x, tile_cols);
        let state = |thread_row, thread_col, is_output| MatrixState {
            first_row,
            first_col,
            thread_row,
            thread_col,
            is_output,
            element: [0, 0],
            result: Product::Unused,
            row_scale: Vec::new(),
            scores: Vec::new(),
        };
        // Ignore the matrix multiplication if its result isn't used.
        let matmul = self.kernel.used_matmul();
        match layout {
            MatrixLayout::Threads { tile, thread_tile } => {
                let [row, col] = (self.code).div_rem(self.thread_index, tile[1] / thread_tile[1]);
                let thread_row = self.code.scale(row, thread_tile[0]);
                let thread_col = self.code.scale(col, thread_tile[1]);
                self.matrix = Some(state(thread_row, thread_col, None));
                if let Some(matmul) = matmul {
                    self.write_shared_matmul(matmul, tile, thread_tile);
                }
            }
            MatrixLayout::SplitDepth {
                cols,
                thread_cols,
                parts,
            } => {
                // Threads which are next to each other load contiguous elements if possible.
                let columns_contiguous = matmul
                    .is_some_and(|matmul| self.kernel.contiguous_dim(matmul.right) == Some(0));
                let [part, col] = if columns_contiguous {
                    let [col, part] = self.code.div_rem(self.thread_index, parts);
                    [part, col]
                } else {
                    self.code.div_rem(self.thread_index, cols / thread_cols)
                };
                let zero = self.code.u32(0);
                let thread_col = self.code.scale(col, thread_cols);
                // The threads for the first part store the output.
                let is_output = self.code.binary(BinaryOp::Equal, part, zero);
                self.matrix = Some(state(zero, thread_col, Some(is_output)));
                if let Some(matmul) = matmul {
                    self.write_split_matmul(
                        matmul,
                        [cols, thread_cols, parts],
                        part,
                        columns_contiguous,
                    );
                }
            }
            MatrixLayout::Blocks { .. } => {
                return Err("matrix blocks are not supported in SPIR-V".to_string());
            }
        }
        self.write_store_loops();
        self.finish()
    }

    fn matrix(&self) -> &MatrixState {
        self.matrix
            .as_ref()
            .expect("kernel should compute matrices")
    }

    fn matrix_mut(&mut self) -> &mut MatrixState {
        self.matrix
            .as_mut()
            .expect("kernel should compute matrices")
    }

    /// Return the thread's part of the tile, as numbers of rows and columns.
    fn thread_tile(&self) -> [usize; 2] {
        match self.kernel.matrices.as_ref().unwrap().layout {
            MatrixLayout::Threads { thread_tile, .. } => thread_tile,
            MatrixLayout::SplitDepth { thread_cols, .. } => [1, thread_cols],
            MatrixLayout::Blocks { .. } => unreachable!("layout is not supported"),
        }
    }

    /// Set the current element, and its position in the output.
    ///
    /// `element` is a position in the thread's part of the tile.
    fn set_element(&mut self, element: [usize; 2]) {
        let &MatrixState {
            first_row,
            first_col,
            thread_row,
            thread_col,
            ..
        } = self.matrix();
        let row = self.code.add(first_row, thread_row);
        let row = self.code.offset(row, element[0]);
        let col = self.code.add(first_col, thread_col);
        let col = self.code.offset(col, element[1]);
        self.matrix_mut().element = element;
        self.axis_positions = vec![(Axis::Row, row), (Axis::Column, col)];
    }

    /// Write `body` for each element of the output that a thread computes.
    pub(super) fn write_tile(&mut self, body: impl Fn(&mut Self)) {
        let [rows, cols] = self.thread_tile();
        for row in 0..rows {
            for col in 0..cols {
                self.set_element([row, col]);
                let mut is_inside = self.is_inside([Axis::Row, Axis::Column]);
                if let Some(is_output) = self.matrix().is_output {
                    is_inside = self.code.binary(BinaryOp::And, is_inside, is_output);
                }
                self.write_if(is_inside, &body);
            }
        }
    }

    /// Return whether the current position is inside a matrix with these dimensions.
    fn is_inside(&mut self, axes: [Axis; 2]) -> Value {
        let [x, y] = axes.map(|axis| {
            let position = self.axis_position(axis);
            let size = self.param(self.kernel.axis_size(axis));
            self.code.less(position, size)
        });
        self.code.binary(BinaryOp::And, x, y)
    }

    /// Return the element of an operand at a position. Elements outside of the matrix are
    /// `default`.
    fn operand_element(&mut self, loop_index: usize, position: [Value; 2], default: f32) -> Value {
        let axes = self.kernel.operand_axes(loop_index);
        self.axis_positions = axes.into_iter().zip(position).collect();
        self.write_values(Some(loop_index));
        let value = self.value(self.kernel.loops[loop_index].body.operand());
        let is_inside = self.is_inside(axes);
        let default = self.code.f32(default);
        self.code.select(is_inside, value, default)
    }

    /// Declare variables which contain vectors of zeros, for a thread's part of a matrix.
    fn zero_vecs(&mut self, [rows, cols]: [usize; 2]) -> Vec<Variable> {
        let zero = self.code.f32(0.);
        let zeros = self.code.vec4([zero; VEC]);
        (0..rows * cols / VEC)
            .map(|_| self.code.variable(zeros))
            .collect()
    }

    /// Write a matrix multiplication where the threads copy operands to shared memory, and
    /// then each compute part of the tile.
    fn write_shared_matmul(&mut self, matmul: &MatMul, tile: [usize; 2], thread_tile: [usize; 2]) {
        let step = matmul.depth_step;
        let [left, right] =
            (self.kernel.operand_vecs()).map(|len| self.code.shared_array(Type::Vec4, len));
        let shared = SharedMatMul {
            tile,
            thread_tile,
            left,
            right,
        };
        let product = self.zero_vecs(thread_tile);
        let softmax = match self.kernel.loops[matmul.left].body {
            LoopBody::Softmax { flush_nans, .. } => {
                let state = self.declare_softmax_state(&shared);
                Some((state, flush_nans))
            }
            _ => None,
        };

        let range = [0, step as u32].map(|value| self.code.u32(value));
        let depth = self.param(matmul.depth);
        self.write_loop([range[0], depth, range[1]], |w, first_k| {
            match &softmax {
                Some((state, _)) => w.write_softmax(matmul, &shared, state, &product, first_k),
                None => {
                    // Wait for threads to finish reading the operands for the previous step.
                    w.code.barrier();
                    w.write_left_operand(&shared, matmul, first_k);
                }
            }
            w.write_right_operand(&shared, matmul, first_k);
            w.code.barrier();
            w.write_multiply(&shared, &product, step);
        });
        if let Some((state, flush_nans)) = &softmax {
            self.write_row_scale(&shared, state, *flush_nans);
        }
        self.matrix_mut().result = Product::Vecs(product);
    }

    /// Copy part of the left operand to shared memory.
    fn write_left_operand(&mut self, shared: &SharedMatMul, matmul: &MatMul, first_k: Value) {
        let step = matmul.depth_step;
        let first_row = self.matrix().first_row;
        self.write_operand_vecs(shared.tile[0] / VEC * step, |w, index| {
            // Each vector has 4 rows of one column. Threads which are next to each other load
            // different columns.
            let [group, k] = w.code.div_rem(index, step);
            let row = w.code.scale(group, VEC);
            let row = w.code.add(first_row, row);
            let k = w.code.add(first_k, k);
            let elements = [0, 1, 2, 3].map(|i| {
                let row = w.code.offset(row, i);
                w.operand_element(matmul.left, [row, k], 0.)
            });
            let vector = w.code.vec4(elements);
            w.code.store(shared.left, index, vector);
        });
    }

    /// Copy part of the right operand to shared memory.
    fn write_right_operand(&mut self, shared: &SharedMatMul, matmul: &MatMul, first_k: Value) {
        let step = matmul.depth_step;
        let row_vecs = shared.tile[1] / VEC;
        let first_col = self.matrix().first_col;
        // Threads which are next to each other load contiguous elements if possible.
        let columns_contiguous = self.kernel.contiguous_dim(matmul.right) == Some(0);
        self.write_operand_vecs(row_vecs * step, |w, index| {
            // Each vector has 4 columns of one row.
            let [group, k] = if columns_contiguous {
                w.code.div_rem(index, step)
            } else {
                let [k, group] = w.code.div_rem(index, row_vecs);
                [group, k]
            };
            let row_start = w.code.scale(k, row_vecs);
            let dest = w.code.add(row_start, group);
            let col = w.code.scale(group, VEC);
            let col = w.code.add(first_col, col);
            let k = w.code.add(first_k, k);
            let elements = [0, 1, 2, 3].map(|i| {
                let col = w.code.offset(col, i);
                w.operand_element(matmul.right, [k, col], 0.)
            });
            let vector = w.code.vec4(elements);
            w.code.store(shared.right, dest, vector);
        });
    }

    /// Write a loop which divides the vectors of an operand between threads.
    fn write_operand_vecs(&mut self, len: usize, body: impl FnOnce(&mut Self, Value)) {
        let len = self.code.u32(len as u32);
        let range = [self.thread_index, len, self.code.workgroup_size()];
        self.write_loop(range, body);
    }

    /// Add the product of operands in shared memory to the thread's part of a matrix.
    fn write_multiply(&mut self, shared: &SharedMatMul, result: &[Variable], step: usize) {
        let [thread_rows, thread_cols] = shared.thread_tile;
        let row_vecs = thread_cols / VEC;
        let &MatrixState {
            thread_row,
            thread_col,
            ..
        } = self.matrix();
        let [first_group, _] = self.code.div_rem(thread_row, VEC);
        let [first_vec, _] = self.code.div_rem(thread_col, VEC);
        self.write_unrolled(step, |w, k| {
            let right_start = w.code.scale(k, shared.tile[1] / VEC);
            let right_start = w.code.add(right_start, first_vec);
            let right: Vec<_> = (0..row_vecs)
                .map(|i| {
                    let index = w.code.offset(right_start, i);
                    w.code.load(shared.right, index)
                })
                .collect();
            for group in 0..thread_rows / VEC {
                let left_start = w.code.offset(first_group, group);
                let left_start = w.code.scale(left_start, step);
                let index = w.code.add(left_start, k);
                let left = w.code.load(shared.left, index);
                for row in 0..VEC {
                    let element = w.code.component(left, row);
                    let element = w.code.vec4([element; VEC]);
                    for (col, right) in right.iter().enumerate() {
                        let variable = result[(group * VEC + row) * row_vecs + col];
                        let previous = w.code.get(variable);
                        let sum = w.code.mul_add(element, *right, previous);
                        w.code.set(variable, sum);
                    }
                }
            }
        });
    }

    /// Return the current element of a matrix whose elements are divided between threads.
    fn vec_element(&mut self, vecs: &[Variable]) -> Value {
        let [row, col] = self.matrix().element;
        let row_vecs = self.thread_tile()[1] / VEC;
        let vector = self.code.get(vecs[row * row_vecs + col / VEC]);
        self.code.component(vector, col % VEC)
    }

    /// Return the current element of the result of the matrix multiplication.
    pub(super) fn product_element(&mut self) -> Value {
        let state = self.matrix();
        let [row, col] = state.element;
        let scale = state.row_scale.get(row).copied();
        let element = match &state.result {
            Product::Vecs(vecs) => {
                let vecs = vecs.clone();
                self.vec_element(&vecs)
            }
            Product::Elements(elements) => {
                let element = elements[col];
                self.code.get(element)
            }
            Product::Unused => unreachable!("matrix multiplication should be computed"),
        };
        match scale {
            Some(scale) => self.code.mul(element, scale),
            None => element,
        }
    }

    /// Return the current element of the scores that a softmax is applied to.
    pub(super) fn score_element(&mut self) -> Value {
        let scores = self.matrix().scores.clone();
        self.vec_element(&scores)
    }

    fn declare_softmax_state(&mut self, shared: &SharedMatMul) -> SoftmaxState {
        let infinity = self.code.f32(f32::NEG_INFINITY);
        let zero = self.code.f32(0.);
        let len = shared.tile[0] * shared.threads_per_row();
        let [offset, weight_sum] = [infinity, zero].map(|value| {
            (0..shared.thread_tile[0])
                .map(|_| self.code.variable(value))
                .collect()
        });
        SoftmaxState {
            offset,
            weight_sum,
            row_values: self.code.shared_array(F32, len),
        }
    }

    /// Combine a value for each of a thread's rows with those of other threads that process
    /// the same row.
    fn write_combine_rows(
        &mut self,
        shared: &SharedMatMul,
        row_values: Array,
        op: ReduceOp,
        values: &[Value],
    ) -> Vec<Value> {
        let threads_per_row = shared.threads_per_row();
        let thread_row = self.matrix().thread_row;
        let [_, thread] = self.code.div_rem(self.thread_index, threads_per_row);
        let starts: Vec<_> = (0..values.len())
            .map(|row| {
                let row = self.code.offset(thread_row, row);
                self.code.scale(row, threads_per_row)
            })
            .collect();
        for (start, value) in starts.iter().zip(values) {
            let index = self.code.add(*start, thread);
            self.code.store(row_values, index, *value);
        }
        self.code.barrier();
        (starts.iter())
            .map(|start| {
                let first = self.code.load(row_values, *start);
                (1..threads_per_row).fold(first, |result, i| {
                    let index = self.code.offset(*start, i);
                    let value = self.code.load(row_values, index);
                    self.code.binary(combine_op(op), result, value)
                })
            })
            .collect()
    }

    /// Write one step of the softmax that computes the left operand of a matrix multiplication,
    /// and copy the result to shared memory.
    ///
    /// Each thread computes a tile of the scores with the same size as its tile of the output.
    fn write_softmax(
        &mut self,
        matmul: &MatMul,
        shared: &SharedMatMul,
        state: &SoftmaxState,
        product: &[Variable],
        first_k: Value,
    ) {
        let [thread_rows, thread_cols] = shared.thread_tile;
        if let Some(scores) = &self.kernel.scores {
            let vecs = self.zero_vecs(shared.thread_tile);
            // Scores have a column for each part of the depth of the outer matrix multiplication.
            let first_col = std::mem::replace(&mut self.matrix_mut().first_col, first_k);
            let range = [0, scores.depth_step as u32].map(|value| self.code.u32(value));
            let depth = self.param(scores.depth);
            self.write_loop([range[0], depth, range[1]], |w, first_score_k| {
                // Wait for threads to finish reading the previous operands.
                w.code.barrier();
                w.write_left_operand(shared, scores, first_score_k);
                w.write_right_operand(shared, scores, first_score_k);
                w.code.barrier();
                w.write_multiply(shared, &vecs, scores.depth_step);
            });
            let matrix = self.matrix_mut();
            matrix.first_col = first_col;
            matrix.scores = vecs;
        }

        let &MatrixState {
            first_row,
            thread_row,
            thread_col,
            ..
        } = self.matrix();
        let mut scores: Vec<Vec<Value>> = Vec::new();
        let mut highest: Vec<Value> = Vec::new();
        for row in 0..thread_rows {
            let position = self.code.add(first_row, thread_row);
            let position = self.code.offset(position, row);
            let row_scores: Vec<_> = (0..thread_cols)
                .map(|col| {
                    let k = self.code.add(first_k, thread_col);
                    let k = self.code.offset(k, col);
                    self.matrix_mut().element = [row, col];
                    self.operand_element(matmul.left, [position, k], f32::NEG_INFINITY)
                })
                .collect();
            let row_highest = (row_scores.iter().copied())
                .reduce(|x, y| self.code.binary(BinaryOp::Max, x, y))
                .expect("tile should not be empty");
            scores.push(row_scores);
            highest.push(row_highest);
        }
        let highest = self.write_combine_rows(shared, state.row_values, ReduceOp::Max, &highest);

        let [zero, one, infinity] = [0., 1., f32::NEG_INFINITY].map(|x| self.code.f32(x));
        let mut weights: Vec<Vec<Value>> = Vec::new();
        for (row, highest) in highest.into_iter().enumerate() {
            // Change the offset if the highest score in this step is much larger. The limit is less
            // than the logarithm of the largest float, as there can be many scores, and elements
            // of the right operand can be large.
            let limit = self.code.f32(40.);
            let offset = self.code.get(state.offset[row]);
            let max_score = self.code.add(offset, limit);
            let is_changed = self.code.binary(BinaryOp::Greater, highest, max_score);
            let difference = self.code.binary(BinaryOp::Sub, offset, highest);
            let factor = self.code.unary(UnaryOp::Exp, difference);
            let factor = self.code.select(is_changed, factor, one);
            let offset = self.code.select(is_changed, highest, offset);
            self.code.set(state.offset[row], offset);

            // Multiply earlier sums, which used the previous offset.
            let factors = self.code.vec4([factor; VEC]);
            let row_vecs = thread_cols / VEC;
            for variable in &product[row * row_vecs..(row + 1) * row_vecs] {
                let value = self.code.get(*variable);
                let value = self.code.mul(value, factors);
                self.code.set(*variable, value);
            }
            let sum = self.code.get(state.weight_sum[row]);
            let mut sum = self.code.mul(sum, factor);

            // If the offset is not finite then all scores are negative infinity.
            let is_infinite = self.code.binary(BinaryOp::Equal, offset, infinity);
            let offset = self.code.select(is_infinite, zero, offset);
            let row_weights = (scores[row].iter())
                .map(|score| {
                    let score = self.code.binary(BinaryOp::Sub, *score, offset);
                    let weight = self.code.unary(UnaryOp::Exp, score);
                    sum = self.code.add(sum, weight);
                    weight
                })
                .collect();
            self.code.set(state.weight_sum[row], sum);
            weights.push(row_weights);
        }

        // Wait for threads to finish reading the operands of the scores, and `row_values`.
        self.code.barrier();
        let [first_group, _] = self.code.div_rem(thread_row, VEC);
        for (group, rows) in weights.as_chunks::<VEC>().0.iter().enumerate() {
            let group = self.code.offset(first_group, group);
            let start = self.code.scale(group, matmul.depth_step);
            let start = self.code.add(start, thread_col);
            let [a, b, c, d] = rows;
            for (col, (((a, b), c), d)) in a.iter().zip(b).zip(c).zip(d).enumerate() {
                let vector = self.code.vec4([*a, *b, *c, *d]);
                let index = self.code.offset(start, col);
                self.code.store(shared.left, index, vector);
            }
        }
    }

    /// Compute the values that divide each row of the output by the sum of its weights.
    fn write_row_scale(&mut self, shared: &SharedMatMul, state: &SoftmaxState, flush_nans: bool) {
        self.code.barrier();
        let sums: Vec<_> = (state.weight_sum.iter())
            .map(|sum| self.code.get(*sum))
            .collect();
        let sums = self.write_combine_rows(shared, state.row_values, ReduceOp::Sum, &sums);
        let [zero, one] = [0., 1.].map(|value| self.code.f32(value));
        let row_scale = (sums.into_iter())
            .map(|sum| {
                let scale = self.code.binary(BinaryOp::Div, one, sum);
                if !flush_nans {
                    return scale;
                }
                let is_zero = self.code.binary(BinaryOp::Equal, sum, zero);
                self.code.select(is_zero, zero, scale)
            })
            .collect();
        self.matrix_mut().row_scale = row_scale;
    }

    /// Write a matrix multiplication where each thread computes one part of the sum, for some of
    /// the columns in a row.
    ///
    /// `cols`, `thread_cols` and `parts` are described by [`MatrixLayout::SplitDepth`]. `part` is
    /// the current thread's part of the depth.
    fn write_split_matmul(
        &mut self,
        matmul: &MatMul,
        [cols, thread_cols, parts]: [usize; 3],
        part: Value,
        columns_contiguous: bool,
    ) {
        /// Number of contiguous elements that each thread loads, if columns are contiguous.
        const DEPTH_VEC: usize = 4;

        let &MatrixState {
            first_row,
            first_col,
            thread_col,
            ..
        } = self.matrix();
        let zero = self.code.f32(0.);
        let product: Vec<_> = (0..thread_cols).map(|_| self.code.variable(zero)).collect();
        let add_step = |w: &mut Self, k: Value| {
            let left = w.operand_element(matmul.left, [first_row, k], 0.);
            for (i, sum) in product.iter().enumerate() {
                let col = w.code.add(first_col, thread_col);
                let col = w.code.offset(col, i);
                let right = w.operand_element(matmul.right, [k, col], 0.);
                let previous = w.code.get(*sum);
                let value = w.code.mul_add(left, right, previous);
                w.code.set(*sum, value);
            }
        };

        let depth = self.param(matmul.depth);
        if columns_contiguous {
            let start = self.code.scale(part, DEPTH_VEC);
            let step = self.code.u32((parts * DEPTH_VEC) as u32);
            self.write_loop([start, depth, step], |w, first_k| {
                for i in 0..DEPTH_VEC {
                    let k = w.code.offset(first_k, i);
                    add_step(w, k);
                }
            });
        } else {
            let one = self.code.u32(1);
            let rounded = self.code.offset(depth, parts - 1);
            let [part_depth, _] = self.code.div_rem(rounded, parts);
            let start = self.code.mul(part, part_depth);
            let end = self.code.add(start, part_depth);
            let end = self.code.binary(BinaryOp::Min, end, depth);
            self.write_loop([start, end, one], add_step);
        }

        // Add the results for each part of the depth.
        let partial = self.code.shared_array(F32, cols * parts);
        let part_start = self.code.scale(part, cols);
        let part_start = self.code.add(part_start, thread_col);
        for (i, sum) in product.iter().enumerate() {
            let index = self.code.offset(part_start, i);
            let value = self.code.get(*sum);
            self.code.store(partial, index, value);
        }
        self.code.barrier();
        let is_output = self.matrix().is_output.expect("condition should be set");
        self.write_if(is_output, |w| {
            let [one, parts] = [1, parts as u32].map(|value| w.code.u32(value));
            w.write_loop([one, parts, one], |w, part| {
                let start = w.code.scale(part, cols);
                let start = w.code.add(start, thread_col);
                for (i, sum) in product.iter().enumerate() {
                    let index = w.code.offset(start, i);
                    let value = w.code.load(partial, index);
                    let previous = w.code.get(*sum);
                    let value = w.code.add(previous, value);
                    w.code.set(*sum, value);
                }
            });
        });
        self.matrix_mut().result = Product::Elements(product);
    }
}
