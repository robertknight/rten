//! Property test for the checks that make kernels safe.
//!
//! This records random kernels, and launches them with random arguments. If a launch passes the
//! checks, running the kernel must not cause undefined behavior. To find out whether it does, an
//! interpreter records which elements each thread accesses.
//!
//! The checks are allowed to reject launches which are safe.

use std::cell::Cell;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use fastrand::Rng;

use crate::ir::{CompareOp, ExprId, ExprKind, GridKind, Source, Stmt, VarId};
use crate::{
    ArrayRef, AtomicOutput, Builder, Expr, Grid, Input, Kernel, Output, SharedArrayRef, Subgroup,
    SubgroupNames,
};

/// Rules which are checked when recording a kernel.
#[derive(Copy, Clone, Debug, PartialEq)]
enum Rule {
    /// Indices for stores are linear.
    LinearStores,

    /// Outputs are only stored by one statement.
    SingleStore,

    /// There is a barrier between uses of a shared array, unless both are loads.
    Barriers,

    /// All threads in a group reach the same barriers and subgroup reductions.
    GroupReachesBarriers,
}

/// Records random statements.
struct Generator<'k, 'r> {
    k: Builder<'k>,
    rng: &'r mut Rng,

    /// A rule to ignore. Recording can panic if this is set.
    ///
    /// Only one is ignored, so that a missing check is not hidden by the others.
    ignored_rule: Option<Rule>,

    /// Parameters and the group size.
    uniforms: Vec<Expr<'k, u32>>,

    /// Positions, and the variables of loops that contain the current statement.
    indices: Vec<Expr<'k, u32>>,

    /// Values which are limited by a condition containing the current statement, and which might
    /// not be linear.
    load_indices: Vec<Expr<'k, u32>>,
    /// Positions in the group.
    local: Vec<Expr<'k, u32>>,
    subgroup: Option<Subgroup<'k>>,

    uses_groups: bool,

    /// The group size, if the kernel can use it.
    group_size: Option<Expr<'k, u32>>,
    input: Input<'k>,

    /// Outputs which have not been stored.
    outputs: Vec<Output<'k>>,

    /// An output which several threads can store to, if it has not been stored.
    atomic_output: Option<AtomicOutput<'k>>,

    /// Shared arrays, and how they have been used since the last barrier.
    arrays: Vec<(SharedArrayRef<'k>, ArrayUsage)>,

    /// The value to store.
    value: Expr<'k, f32>,
    n_names: usize,

    /// Private arrays.
    private_arrays: Vec<ArrayRef<'k>>,

    /// Number of blocks containing the current statement which threads in a group can run a
    /// different number of times.
    varying_depth: usize,
}

/// Later values are more restrictive.
#[derive(Copy, Clone, PartialEq, PartialOrd)]
enum ArrayUsage {
    Unused,
    Loaded,
    Stored,
}

/// Record a random kernel.
fn record_kernel(k: Builder, rng: &mut Rng, ignored_rule: Option<Rule>) {
    let input = k.named_input("input");
    let outputs = ["output0", "output1"]
        .map(|name| k.named_output(name))
        .to_vec();
    let atomic_output = Some(k.add_atomic_output("atomic_output"));
    let value = k.var("value", 1.0);
    let value = k.let_("one", value.get());
    let uniforms = (0..rng.usize(1..=3))
        .map(|i| k.param(&format!("param{i}")))
        .collect();
    let mut generator = Generator {
        k,
        rng,
        ignored_rule,
        uniforms,
        indices: Vec::new(),
        load_indices: Vec::new(),
        local: Vec::new(),
        subgroup: None,
        uses_groups: false,
        group_size: None,
        input,
        outputs,
        atomic_output,
        arrays: Vec::new(),
        value,
        n_names: 0,
        private_arrays: Vec::new(),
        varying_depth: 0,
    };
    for i in 0..generator.rng.usize(0..=1) {
        let array = k.array(&format!("private{i}"), generator.rng.u32(1..=12));
        generator.private_arrays.push(array);
    }
    if generator.ignores(Rule::Barriers) || generator.rng.u8(0..4) > 0 {
        generator.declare_groups();
    } else {
        match generator.rng.u8(0..4) {
            0 => generator.indices.extend(k.thread_position(["x"])),
            1 => generator.indices.extend(k.thread_position(["x", "y", "z"])),
            _ => generator.indices.extend(k.thread_position(["x", "y"])),
        }
    }
    for i in 0..generator.indices.len() {
        let index = generator.indices[i];
        generator.indices[i] = generator.maybe_split(index);
    }
    if generator.ignores(Rule::Barriers) {
        generator.use_array_without_barrier();
    }
    if generator.ignores(Rule::GroupReachesBarriers) && !generator.local.is_empty() {
        generator.wait_in_varying_block();
    }
    generator.block(0);
}

impl<'k> Generator<'k, '_> {
    /// Declare group positions and shared arrays.
    ///
    /// This doesn't always declare all the positions that are needed to identify a thread.
    fn declare_groups(&mut self) {
        let k = self.k;
        match self.rng.u8(0..4) {
            0 => {}
            1 => self.indices.extend(k.group_position(["x", "y"])),
            _ => self.indices.extend(k.group_position(["x"])),
        }
        match self.rng.u8(0..6) {
            0 => {}
            1 | 2 => self.local.extend(k.local_position(["local_x", "local_y"])),
            _ => self.local.extend(k.local_position(["local"])),
        }
        self.indices.extend(&self.local);
        // Subgroups and the group size are not supported if there are several dimensions.
        let has_one_dim = self.local.len() <= 1;
        if has_one_dim && self.rng.bool() {
            let subgroup = k.subgroup(SubgroupNames {
                index: "subgroup",
                lane: "lane",
                count: "n_subgroups",
            });
            self.indices
                .extend([subgroup.index, subgroup.lane, subgroup.count]);
            self.subgroup = Some(subgroup);
        }
        self.uses_groups = true;
        if has_one_dim {
            self.group_size = Some(k.group_size());
            self.uniforms.extend(self.group_size);
        }
        let min_arrays = usize::from(self.ignores(Rule::Barriers));
        for i in 0..self.rng.usize(min_arrays..=2) {
            let array = k.shared_array(&format!("array{i}"), self.rng.u32(1..=12));
            self.arrays.push((array, ArrayUsage::Unused));
        }
    }

    /// Record several statements. `depth` is the number of blocks that contain them.
    fn block(&mut self, depth: usize) {
        let max_len = if depth == 0 { 6 } else { 3 };
        let n_indices = self.indices.len();
        for _ in 0..self.rng.usize(1..=max_len) {
            self.statement(depth);
        }
        // Remove integers that the block declared.
        self.indices.truncate(n_indices);
    }

    fn statement(&mut self, depth: usize) {
        let k = self.k;
        let can_wait = self.uses_groups
            && (self.varying_depth == 0 || self.ignores(Rule::GroupReachesBarriers));
        match self.rng.u8(0..16) {
            0 => {
                let index = self.expr(2);
                let name = self.name();
                k.let_(&name, self.input.load(index));
            }
            1..=3 => {
                let Some(output) = self.outputs.last().copied() else {
                    return;
                };
                if !self.ignores(Rule::SingleStore) {
                    self.outputs.pop();
                }
                let index = self.store_index();
                output.store(index, self.value);
            }
            15 => {
                let Some(output) = self.atomic_output.take() else {
                    return;
                };
                let index = self.expr(2);
                output.store(index, self.value);
            }
            4 => self.use_array(ArrayUsage::Loaded),
            5 | 6 => self.use_array(ArrayUsage::Stored),
            7 if can_wait => {
                k.barrier();
                for (_, usage) in &mut self.arrays {
                    *usage = ArrayUsage::Unused;
                }
            }
            8 if can_wait && self.local.len() <= 1 => {
                let name = self.name();
                k.let_(&name, k.subgroup_sum(self.value));
            }
            9 if depth < 3 => {
                let is_uniform = self.rng.bool();
                let condition = if is_uniform {
                    self.uniform_condition()
                } else {
                    self.condition()
                };
                let arrays = self.arrays.clone();
                self.varying_depth += usize::from(!is_uniform);
                k.if_(condition, || self.block(depth + 1));
                self.varying_depth -= usize::from(!is_uniform);
                self.add_usage(arrays);
            }
            10 | 11 if depth < 3 => self.for_loop(depth),
            12 if depth < 3 => self.bounded_block(depth),
            14 => {
                let value = if self.rng.bool() {
                    self.store_index()
                } else {
                    self.uniform() + self.uniform()
                };
                let name = self.name();
                self.indices.push(k.let_(&name, value));
            }
            13 if !self.private_arrays.is_empty() => {
                let array = self.private_arrays[0];
                let index = self.expr(1);
                if self.rng.bool() {
                    if self.rng.bool() {
                        array.add_assign(index, self.value);
                    } else {
                        array.store(index, self.value);
                    }
                } else {
                    let name = self.name();
                    k.let_(&name, array.load(index));
                }
            }
            _ => {}
        }
    }

    /// Record a block which limits the value of an expression, and which can use it as an index.
    fn bounded_block(&mut self, depth: usize) {
        let kind = self.rng.u8(0..8);
        let mut value = match kind {
            0 | 1 => self.uniform(),
            2 | 3 => self.expr(1),
            _ => self.store_index(),
        };
        if self.rng.u8(0..8) == 0 {
            // This can overflow to a value which is less than the end.
            value = value * (1 << self.rng.u32(30..32));
        }
        let end = self.uniform();
        let arrays = self.arrays.clone();
        self.varying_depth += 1;
        self.k.if_(value.less_than(end), || {
            let [n_uniforms, n_indices, n_load_indices] =
                [&self.uniforms, &self.indices, &self.load_indices].map(|list| list.len());
            let list = match kind {
                0 | 1 => &mut self.uniforms,
                2 | 3 => &mut self.load_indices,
                _ => &mut self.indices,
            };
            // Use this more often than the other values.
            list.extend([value; 2]);
            if kind <= 1 {
                self.store_with_stride(value);
            }
            self.block(depth + 1);
            self.uniforms.truncate(n_uniforms);
            self.indices.truncate(n_indices);
            self.load_indices.truncate(n_load_indices);
        });
        self.varying_depth -= 1;
        self.add_usage(arrays);
    }

    /// Record a loop which uses a value as the stride of its variable in an index for a store.
    fn store_with_stride(&mut self, stride: Expr<'k, u32>) {
        if self.indices.is_empty() || self.rng.bool() {
            return;
        }
        let Some(output) = self.outputs.pop() else {
            return;
        };
        let index = self.indices[self.rng.usize(0..self.indices.len())];
        let name = self.name();
        self.k.for_(&name, self.rng.u32(2..=3), |i| {
            output.store(index + i * stride, self.value);
        });
    }

    /// Record that arrays may have been used in a different way, if a block didn't run.
    fn add_usage(&mut self, arrays: Vec<(SharedArrayRef<'k>, ArrayUsage)>) {
        for ((_, usage), (_, previous)) in self.arrays.iter_mut().zip(arrays) {
            if previous > *usage {
                *usage = previous;
            }
        }
    }

    /// Load or store an element of a shared array, if there is one which can be used.
    fn use_array(&mut self, usage: ArrayUsage) {
        if self.arrays.is_empty() {
            return;
        }
        let i = self.rng.usize(0..self.arrays.len());
        let (array, previous) = self.arrays[i];
        let is_allowed = match previous {
            ArrayUsage::Unused => true,
            ArrayUsage::Loaded => usage == ArrayUsage::Loaded,
            ArrayUsage::Stored => false,
        };
        if !is_allowed && !self.ignores(Rule::Barriers) {
            return;
        }
        self.arrays[i].1 = usage;
        if usage == ArrayUsage::Stored {
            let index = self.store_index();
            array.store(index, self.value);
        } else {
            let index = self.expr(1);
            let name = self.name();
            self.k.let_(&name, array.load(index));
        }
    }

    /// Use a shared array twice, when there might not be a barrier in between.
    ///
    /// This is unlikely to happen by chance in a launch which is otherwise safe.
    fn use_array_without_barrier(&mut self) {
        let k = self.k;
        let (array, _) = self.arrays[0];
        let uses_store = match self.rng.u8(0..3) {
            0 => [true, true],
            1 => [true, false],
            _ => [false, true],
        };
        if self.rng.bool() {
            let n = self.uniform();
            k.for_("iteration", n, |_| {
                self.use_array_twice(array, uses_store);
                if self.rng.bool() {
                    k.barrier();
                }
            });
        } else {
            self.use_array_twice(array, uses_store);
        }
    }

    fn use_array_twice(&mut self, array: SharedArrayRef<'k>, uses_store: [bool; 2]) {
        let k = self.k;
        for (i, is_store) in uses_store.into_iter().enumerate() {
            if i == 1 {
                match self.rng.u8(0..3) {
                    0 => {}
                    1 => k.barrier(),
                    _ => {
                        let condition = self.uniform_condition();
                        k.if_(condition, || k.barrier());
                    }
                }
            }
            if is_store {
                let index = self.store_index();
                array.store(index, self.value);
            } else {
                let index = self.expr(0);
                let name = self.name();
                k.let_(&name, array.load(index));
            }
        }
    }

    /// Record a barrier in a loop or condition, which threads run a different number of times.
    ///
    /// This does nothing in some kernels, so that it doesn't hide other ways to break the rule.
    fn wait_in_varying_block(&mut self) {
        let k = self.k;
        let local = self.local[0];
        let value = self.maybe_named(local);
        let n = self.uniform();
        match self.rng.u8(0..6) {
            0 => k.for_("iteration", value, |_| k.barrier()),
            1 => k.for_step("iteration", value, n, 1, |_| k.barrier()),
            2 => k.if_(value.equals(1), || k.barrier()),
            // Let the other statements break the rule.
            _ => {}
        }
    }

    /// Record a loop where all threads in a group run the same iterations.
    fn uniform_loop(&mut self, depth: usize) {
        let k = self.k;
        let name = self.name();
        let end = self.uniform();
        let arrays = self.arrays.clone();
        // Either the body starts by waiting for the previous iteration, or it ends by waiting so
        // that the next one can use arrays.
        let waits_first = self.rng.bool();
        let step = self.rng.bool().then(|| self.rng.u32(1..=3));
        let body = |index| {
            self.indices.push(index);
            if waits_first {
                k.barrier();
                for (_, usage) in &mut self.arrays {
                    *usage = ArrayUsage::Unused;
                }
            }
            self.block(depth + 1);
            if !waits_first {
                k.barrier();
                for (_, usage) in &mut self.arrays {
                    *usage = ArrayUsage::Unused;
                }
            }
            self.indices.pop();
        };
        match step {
            Some(step) => k.for_step(&name, 0, end, step, body),
            None => k.for_(&name, end, body),
        }
        self.add_usage(arrays);
    }

    fn for_loop(&mut self, depth: usize) {
        if self.uses_groups && self.varying_depth == 0 && self.rng.bool() {
            return self.uniform_loop(depth);
        }
        let k = self.k;
        let name = self.name();
        let end = if self.rng.u8(0..3) > 0 {
            self.uniform()
        } else {
            self.expr(1)
        };
        // Choose the start and step.
        let local = self.local.first().copied();
        if self.rng.u8(0..16) == 0 {
            // The variable overflows after a few iterations.
            let start = self.expr(1);
            let end = u32::MAX - self.rng.u32(0..3);
            let step = 1 << self.rng.u32(29..32);
            k.for_step(&name, start, end, step, |_| {
                self.varying_depth += 1;
                self.block(depth + 1);
                self.varying_depth -= 1;
            });
            return;
        }
        let steps = match (self.rng.u8(0..9), local, self.group_size) {
            (0..=2, Some(local), Some(group_size)) => Some((local, group_size)),
            // Different threads can use the same values.
            (3 | 8, Some(local), _) => Some((local, self.uniform())),
            (4, _, Some(group_size)) => Some((self.expr(1), group_size)),
            (5, ..) => Some((self.expr(1), self.uniform())),
            _ => None,
        };
        let body = |index| {
            let index = self.maybe_named(index);
            let index = self.maybe_split(index);
            self.indices.push(index);
            self.varying_depth += 1;
            self.block(depth + 1);
            self.varying_depth -= 1;
            self.indices.pop();
        };
        match steps {
            Some((start, step)) => k.for_step(&name, start, end, step, body),
            None => k.for_(&name, end, body),
        }
    }

    /// Return a condition which is the same for all threads in a group.
    fn uniform_condition(&mut self) -> Expr<'k, bool> {
        let value = match (self.rng.bool(), self.subgroup) {
            (true, Some(subgroup)) => subgroup.count,
            _ => self.uniform(),
        };
        if self.rng.bool() {
            value.greater_than(self.rng.u32(0..3))
        } else {
            value.equals(self.rng.u32(0..3))
        }
    }

    fn condition(&mut self) -> Expr<'k, bool> {
        if self.rng.u8(0..8) == 0 {
            return self.value.less_than(0.0);
        }
        let value = match (
            self.rng.u8(0..4),
            self.subgroup,
            self.local.first().copied(),
        ) {
            (0 | 1, Some(subgroup), _) => subgroup.lane,
            (0..=2, _, Some(local)) => local,
            _ => self.expr(1),
        };
        match self.rng.u8(0..8) {
            0 => value.equals(1),
            1 | 2 => value.greater_than(0),
            _ => value.equals(0),
        }
    }

    fn ignores(&self, rule: Rule) -> bool {
        self.ignored_rule == Some(rule)
    }

    /// Return an index for a store, which is linear unless this rule is ignored.
    fn store_index(&mut self) -> Expr<'k, u32> {
        if self.ignores(Rule::LinearStores) {
            let [a, b] = [(); 2].map(|_| {
                let index = self.rng.usize(0..self.indices.len().max(1));
                let index = self.indices.get(index).copied();
                let value = index.unwrap_or_else(|| self.uniform()) + self.uniform();
                self.maybe_named(value)
            });
            let index = if self.rng.bool() {
                a * b
            } else {
                a + self.divide(b)
            };
            return self.maybe_named(index);
        }
        let mut indices = self.indices.clone();
        self.rng.shuffle(&mut indices);
        indices.truncate(self.rng.usize(1..=3));
        let mut index = match indices.pop() {
            Some(index) => index,
            None => self.uniform(),
        };
        if self.rng.u8(0..4) == 0 {
            index = if self.rng.bool() {
                index * self.uniform()
            } else {
                index * self.rng.u32(1..=4)
            };
        }
        for other in indices {
            index = if self.rng.bool() {
                index * self.uniform() + other
            } else {
                index + other * self.uniform()
            };
        }
        if self.rng.u8(0..4) == 0 {
            index = index + self.uniform();
        }
        index
    }

    /// Replace a position or loop variable with a sum of its parts in some kernels.
    ///
    /// Each part is multiplied by a stride. Several threads can have the same result, depending on
    /// the strides and the size of each part.
    fn maybe_split(&mut self, index: Expr<'k, u32>) -> Expr<'k, u32> {
        if self.rng.u8(0..4) > 0 {
            return index;
        }
        let index = if self.rng.bool() {
            let offset = self.uniform();
            self.maybe_named(index + offset)
        } else {
            index
        };
        let [rem, quotient] = self.split(index);
        let rest = self.maybe_named(quotient);
        let mut parts = vec![rem];
        match self.rng.u8(0..8) {
            0..4 => parts.extend(self.split(rest)),
            // Use the wrong divisor.
            4 => parts.push(self.split(index)[1]),
            _ => parts.push(rest),
        }
        self.rng.shuffle(&mut parts);
        // Ignore a part in some kernels.
        if self.rng.u8(0..8) == 0 {
            parts.pop();
        }
        let mut stride = self.rng.u32(1..=2);
        let mut sum = None;
        for part in parts {
            let part = self.maybe_named(part) * stride;
            sum = Some(sum.map_or(part, |sum| sum + part));
            stride *= self.rng.u32(1..=4);
        }
        sum.expect("should have at least one part")
    }

    /// Return the remainder and quotient of dividing a value.
    fn split(&mut self, value: Expr<'k, u32>) -> [Expr<'k, u32>; 2] {
        if self.rng.u8(0..4) == 0 {
            let size = self.uniform();
            [value % size, value / size]
        } else {
            let size = self.rng.u32(1..=3);
            [value % size, value / size]
        }
    }

    /// Give an integer a name in some kernels.
    fn maybe_named(&mut self, value: Expr<'k, u32>) -> Expr<'k, u32> {
        if self.rng.bool() {
            return value;
        }
        let name = self.name();
        self.k.let_(&name, value)
    }

    /// Return an integer expression which can be non-linear.
    fn expr(&mut self, depth: usize) -> Expr<'k, u32> {
        if !self.load_indices.is_empty() && self.rng.bool() {
            return self.load_indices[self.rng.usize(0..self.load_indices.len())];
        }
        match self.rng.u8(0..8) {
            0 | 1 if depth > 0 => self.expr(depth - 1) + self.expr(depth - 1),
            2 if depth > 0 => self.expr(depth - 1) * self.expr(depth - 1),
            6 if depth > 0 => {
                let value = self.expr(depth - 1);
                self.divide(value)
            }
            7 if depth > 0 => {
                let value = self.expr(depth - 1);
                let size = self.uniform();
                value.to_i32().clamp_index(size)
            }
            3 => self.uniform(),
            _ if self.indices.is_empty() => self.uniform(),
            _ => self.indices[self.rng.usize(0..self.indices.len())],
        }
    }

    fn uniform(&mut self) -> Expr<'k, u32> {
        let value = self.uniforms[self.rng.usize(0..self.uniforms.len())];
        if self.rng.u8(0..16) == 0 {
            return self.divide(value);
        }
        value
    }

    /// Return the quotient or remainder of dividing a value.
    fn divide(&mut self, value: Expr<'k, u32>) -> Expr<'k, u32> {
        let divisor = self.uniforms[self.rng.usize(0..self.uniforms.len())];
        match self.rng.u8(0..8) {
            0 => value / divisor,
            1 => value % divisor,
            2..5 => value / self.rng.u32(1..=4),
            _ => value % self.rng.u32(1..=4),
        }
    }

    fn name(&mut self) -> String {
        self.n_names += 1;
        format!("v{}", self.n_names)
    }
}

/// Random arguments for a launch, except for the lengths of buffers.
#[derive(Clone, Debug)]
struct Launch {
    /// Number of threads or groups in each dimension.
    count: Vec<u32>,
    /// Number of threads in each dimension of a group.
    group_shape: Vec<u32>,
    group_size: u32,
    min_subgroup_size: u32,

    /// The actual size of subgroups, which can be larger than the smallest one.
    subgroup_size: u32,
    params: Vec<u32>,
}

impl Launch {
    fn random(kernel: &Kernel, rng: &mut Rng) -> Launch {
        let min_subgroup_size = rng.u32(1..=3);
        let group_shape = match kernel.grid_kind {
            Some(GridKind::Groups) if kernel.local_position.len() > 1 => {
                (kernel.local_position.iter())
                    .map(|_| rng.u32(1..=3))
                    .collect()
            }
            // Kernels which use subgroups need a multiple of the smallest size.
            Some(GridKind::Groups) if rng.u8(0..8) > 0 => {
                vec![min_subgroup_size * rng.u32(1..=6 / min_subgroup_size)]
            }
            Some(GridKind::Groups) => vec![rng.u32(1..=6)],
            _ => vec![1],
        };
        let param = |rng: &mut Rng| match rng.u8(0..40) {
            0 => u32::MAX - rng.u32(0..3),
            1 => 1 << rng.u32(15..32),
            2..8 => rng.u32(5..=12),
            _ => rng.u32(0..=4),
        };
        Launch {
            count: kernel
                .grid_position
                .iter()
                .map(|_| rng.u32(1..=3))
                .collect(),
            group_size: group_shape.iter().product(),
            group_shape,
            min_subgroup_size,
            subgroup_size: min_subgroup_size * rng.u32(1..=2),
            params: kernel.params.iter().map(|_| param(rng)).collect(),
        }
    }

    fn grid(&self, kernel: &Kernel) -> Grid<'_> {
        match kernel.grid_kind {
            Some(GridKind::Groups) => Grid::Groups {
                count: &self.count,
                size: &self.group_shape,
                min_subgroup_size: self.min_subgroup_size,
            },
            _ => Grid::Threads(&self.count),
        }
    }
}

/// Memory where threads can access the same element at the same time.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum Memory {
    /// A buffer, given its position in the kernel's list.
    Buffer(usize),

    /// A thread's copy of an array, given the array's position in the kernel's list.
    Private { array: usize, thread: usize },

    /// A shared array, given its position in the kernel's list. Accesses in different groups, or
    /// with a barrier between them, don't conflict.
    Shared {
        array: usize,
        group: usize,
        phase: usize,
    },
}

/// The threads which accessed an element.
struct Accesses {
    first_thread: usize,
    has_other_threads: bool,
    has_store: bool,
}

/// What happened when a kernel was run.
#[derive(Default)]
struct Log {
    accesses: HashMap<(Memory, u32), Accesses>,
    problems: Vec<String>,

    /// Number of statements that have been run.
    n_statements: usize,
}

/// A launch runs too many statements to find out what it does.
struct TooLong;

/// Runs one thread of a kernel.
///
/// Integers don't depend on values in memory, so threads can run one after the other. This doesn't
/// share code with the checks that it is used to test.
struct Thread<'a> {
    kernel: &'a Kernel,
    launch: &'a Launch,
    log: &'a mut Log,
    index: usize,
    group: usize,

    /// Values of integer variables.
    values: Vec<u32>,

    /// Number of barriers and subgroup reductions that the thread has reached.
    n_barriers: usize,
    n_subgroup_reductions: usize,
    has_zero_divisor: Cell<bool>,
}

impl Thread<'_> {
    fn eval(&self, id: ExprId) -> u32 {
        match self.kernel.exprs[id.0] {
            ExprKind::Index(var) | ExprKind::Named(var, _) => self.values[var.0],
            ExprKind::GroupSize => self.launch.group_size,
            ExprKind::Param(param) => self.launch.params[param],
            ExprKind::Integer(value) => value,
            ExprKind::Add(x, y) => self.eval(x).wrapping_add(self.eval(y)),
            ExprKind::Mul(x, y) => self.eval(x).wrapping_mul(self.eval(y)),
            ExprKind::DivInteger(x, y) => self.divide(x, y, u32::checked_div),
            ExprKind::RemInteger(x, y) => self.divide(x, y, u32::checked_rem),
            // This has the same bits. Kernels don't convert conditions.
            ExprKind::ToSigned(x) => self.eval(x),
            ExprKind::ClampIndex { value, size } => self.divide(value, size, |value, size| {
                Some(value.min(size.checked_sub(1)?))
            }),
            _ => panic!("expression is not an integer"),
        }
    }

    fn divide(&self, x: ExprId, y: ExprId, op: fn(u32, u32) -> Option<u32>) -> u32 {
        op(self.eval(x), self.eval(y)).unwrap_or_else(|| {
            self.has_zero_divisor.set(true);
            0
        })
    }

    fn eval_condition(&self, id: ExprId) -> bool {
        let (op, x, y) = match self.kernel.exprs[id.0] {
            ExprKind::Compare(op, x, y) => (op, x, y),
            // Floats could have any value, so use different results for threads in a group.
            ExprKind::CompareValues(..) => return !self.index.is_multiple_of(3),
            _ => panic!("expression is not a condition"),
        };
        let [x, y] = [x, y].map(|id| self.eval(id));
        match op {
            CompareOp::Equal => x == y,
            CompareOp::Greater => x > y,
            CompareOp::Less => x < y,
        }
    }

    fn access(&mut self, memory: Memory, index: ExprId, is_store: bool) {
        let index = self.eval(index);
        let accesses = (self.log.accesses.entry((memory, index))).or_insert(Accesses {
            first_thread: self.index,
            has_other_threads: false,
            has_store: false,
        });
        accesses.has_other_threads |= accesses.first_thread != self.index;
        accesses.has_store |= is_store;
    }

    fn private(&self, array: usize) -> Memory {
        Memory::Private {
            array,
            thread: self.index,
        }
    }

    fn shared(&self, array: usize) -> Memory {
        Memory::Shared {
            array,
            group: self.group,
            phase: self.n_barriers,
        }
    }

    fn run(&mut self, block: &[Stmt]) -> Result<(), TooLong> {
        for stmt in block {
            self.count_statement()?;
            match stmt {
                Stmt::Let { value, .. } => match value {
                    Source::Buffer { buffer, index } => {
                        self.access(Memory::Buffer(buffer.0), *index, false);
                    }
                    Source::Shared { array, index } => {
                        self.access(self.shared(array.0), *index, false);
                    }
                    Source::Array { array, index } => {
                        self.access(self.private(array.0), *index, false);
                    }
                    Source::SubgroupReduce(..) => {
                        self.n_subgroup_reductions += 1;
                        let Launch {
                            group_size,
                            min_subgroup_size,
                            ..
                        } = self.launch;
                        if !group_size.is_multiple_of(*min_subgroup_size) {
                            (self.log.problems).push("subgroup is not complete".to_string());
                        }
                    }
                    Source::Var(_) => {}
                },
                Stmt::LetInteger { var, value } => self.values[var.0] = self.eval(*value),
                Stmt::LetElement { .. } => {}
                Stmt::Store { buffer, index, .. } => {
                    self.access(Memory::Buffer(buffer.0), *index, true);
                }
                Stmt::StoreShared { array, index, .. } => {
                    self.access(self.shared(array.0), *index, true);
                }
                Stmt::StoreArray { array, index, .. }
                | Stmt::AddAssignArray { array, index, .. } => {
                    self.access(self.private(array.0), *index, true);
                }
                Stmt::Barrier => self.n_barriers += 1,
                Stmt::If { condition, body } => {
                    if self.eval_condition(*condition) {
                        self.run(body)?;
                    }
                }
                Stmt::For {
                    index,
                    end,
                    steps,
                    body,
                } => {
                    let start = steps.map_or(0, |steps| self.eval(steps.start));
                    self.values[index.0] = start;
                    while self.values[index.0] < self.eval(*end) {
                        self.count_statement()?;
                        self.run(body)?;
                        let step = steps.map_or(1, |steps| self.eval(steps.step));
                        let value = self.values[index.0];
                        match value.checked_add(step) {
                            Some(next) if next > value => self.values[index.0] = next,
                            _ => {
                                let name = &self.kernel.vars[index.0];
                                (self.log.problems)
                                    .push(format!("loop \"{name}\" may not terminate"));
                                break;
                            }
                        }
                    }
                }
                Stmt::Var { .. }
                | Stmt::Assign { .. }
                | Stmt::Update { .. }
                | Stmt::Array(_)
                | Stmt::Shared(_) => {}
            }
        }
        Ok(())
    }

    fn count_statement(&mut self) -> Result<(), TooLong> {
        self.log.n_statements += 1;
        if self.log.n_statements > 10_000 {
            return Err(TooLong);
        }
        Ok(())
    }
}

/// Run all threads in a launch.
fn run_kernel(kernel: &Kernel, launch: &Launch) -> Result<Log, TooLong> {
    let mut log = Log::default();
    let n_groups: u32 = launch.count.iter().product();
    for group in 0..n_groups {
        // Number of barriers and subgroup reductions that the first thread in the group reached.
        let mut expected = None;
        for local in 0..launch.group_size {
            let mut values = vec![0; kernel.vars.len()];
            let mut set = |var: VarId, value| values[var.0] = value;
            let mut rest = group;
            for (var, size) in kernel.grid_position.iter().zip(&launch.count) {
                set(*var, rest % size);
                rest /= size;
            }
            let mut rest = local;
            for (var, size) in kernel.local_position.iter().zip(&launch.group_shape) {
                set(*var, rest % size);
                rest /= size;
            }
            if let Some(vars) = kernel.subgroup {
                set(vars.index, local / launch.subgroup_size);
                set(vars.lane, local % launch.subgroup_size);
                set(vars.count, launch.group_size.div_ceil(launch.subgroup_size));
            }
            let mut thread = Thread {
                kernel,
                launch,
                log: &mut log,
                index: (group * launch.group_size + local) as usize,
                group: group as usize,
                values,
                n_barriers: 0,
                n_subgroup_reductions: 0,
                has_zero_divisor: Cell::new(false),
            };
            thread.run(&kernel.body)?;
            if thread.has_zero_divisor.get() {
                (thread.log.problems).push("divisor is zero".to_string());
            }
            let reached = (thread.n_barriers, thread.n_subgroup_reductions);
            if *expected.get_or_insert(reached) != reached {
                (log.problems).push("threads reach different barriers".to_string());
            }
        }
    }
    Ok(log)
}

impl Log {
    /// Return lengths which are close to the smallest ones that a launch needs.
    fn random_buffer_lens(&self, kernel: &Kernel, rng: &mut Rng) -> Vec<usize> {
        let mut lens = vec![0; kernel.buffers.len()];
        for (memory, index) in self.accesses.keys() {
            if let Memory::Buffer(buffer) = memory {
                lens[*buffer] = lens[*buffer].max(*index as usize + 1);
            }
        }
        for len in &mut lens {
            match rng.u8(0..10) {
                0 => *len = len.saturating_sub(1),
                1 => *len += rng.usize(1..=4),
                _ => {}
            }
        }
        lens
    }

    /// Return a description of each way that a launch can cause undefined behavior.
    fn find_problems(&self, kernel: &Kernel, buffer_lens: &[usize]) -> Vec<String> {
        let mut problems = self.problems.clone();
        for ((memory, index), accesses) in &self.accesses {
            let len = match memory {
                Memory::Buffer(buffer) => buffer_lens[*buffer],
                Memory::Private { array, .. } => kernel.arrays[*array].len as usize,
                Memory::Shared { array, .. } => kernel.shared_arrays[*array].len as usize,
            };
            if *index as usize >= len {
                problems.push(format!("index {index} is out of bounds for {memory:?}"));
            }
            // Kernels don't load from outputs, so all accesses of an atomic one are atomic.
            let is_atomic =
                matches!(memory, Memory::Buffer(buffer) if kernel.buffers[*buffer].is_atomic);
            if accesses.has_store && accesses.has_other_threads && !is_atomic {
                problems.push(format!("threads race for index {index} of {memory:?}"));
            }
        }
        problems.sort();
        problems
    }

    /// Return true if several threads accessed memory which was stored.
    fn has_parallel_stores(&self) -> bool {
        let mut threads = (self.accesses.iter())
            .filter(|((memory, _), accesses)| {
                accesses.has_store && !matches!(memory, Memory::Private { .. })
            })
            .map(|(_, accesses)| accesses.first_thread);
        let first = threads.next();
        threads.any(|thread| Some(thread) != first)
    }
}

#[test]
fn test_accepted_launches_are_safe() {
    const N_KERNELS: u64 = 4000;

    // Number of launches where several threads store, which are accepted and rejected.
    let mut n_accepted = 0;
    let mut n_rejected = 0;

    // Number of launches which are rejected although they are safe.
    let mut n_safe_rejected = 0;

    // Number of launches where the SPIR-V code was run, and those which load elements of shared
    // arrays before they are stored.
    let mut n_run = 0;
    let mut n_early_loads = 0;

    for seed in 0..N_KERNELS {
        let rng = &mut Rng::with_seed(seed);
        let ignored_rule = match rng.u8(0..12) {
            0 => Some(Rule::LinearStores),
            1 => Some(Rule::SingleStore),
            2 => Some(Rule::Barriers),
            3 => Some(Rule::GroupReachesBarriers),
            _ => None,
        };
        let mut record = || Kernel::record("test", |k| record_kernel(k, rng, ignored_rule));
        let kernel = if ignored_rule.is_some() {
            // A panic means that the kernel broke the rule.
            match catch_unwind(AssertUnwindSafe(record)) {
                Ok(kernel) => kernel,
                Err(_) => continue,
            }
        } else {
            record()
        };
        // Few launches are safe except for the rule that was ignored, so try more of them.
        let n_launches = if ignored_rule.is_some() { 60 } else { 20 };
        for _ in 0..n_launches {
            let launch = Launch::random(&kernel, rng);
            let Ok(log) = run_kernel(&kernel, &launch) else {
                continue;
            };
            let buffer_lens = log.random_buffer_lens(&kernel, rng);
            let problems = log.find_problems(&kernel, &buffer_lens);
            let result = kernel.check_launch(launch.grid(&kernel), &launch.params, &buffer_lens);
            assert!(
                result.is_err() || problems.is_empty(),
                "launch was accepted, but is not safe\n\nproblems: {problems:#?}\nseed: {seed}\n\
                 {launch:?}\nbuffer lengths: {buffer_lens:?}\n\n{}",
                kernel.to_metal()
            );
            // The SPIR-V interpreter uses the smallest subgroups, which can make loops longer.
            let has_short_loops = || {
                let launch = Launch {
                    subgroup_size: launch.min_subgroup_size,
                    ..launch.clone()
                };
                run_kernel(&kernel, &launch).is_ok()
            };
            // Some launches need buffers with billions of elements.
            let has_small_buffers = buffer_lens.iter().all(|len| *len <= 10_000);
            if result.is_ok() && has_small_buffers && has_short_loops() {
                // Check this again using the SPIR-V code. Loading elements of shared arrays before
                // they are stored is allowed, but their values are unspecified.
                let mut buffers: Vec<_> = buffer_lens.iter().map(|len| vec![0.0; *len]).collect();
                let grid = launch.grid(&kernel);
                let result = kernel.run_unchecked(grid, &launch.params, &mut buffers);
                let is_early_load =
                    (result.as_ref()).is_err_and(|err| err.starts_with("load before storing"));
                n_run += 1;
                n_early_loads += u32::from(is_early_load);
                assert!(
                    result.is_ok() || is_early_load,
                    "SPIR-V code is not safe: {result:?}\n\nseed: {seed}\n{launch:?}\n\n{}",
                    kernel.to_metal()
                );
            }
            if log.has_parallel_stores() {
                match result {
                    Ok(()) => n_accepted += 1,
                    Err(_) => n_rejected += 1,
                }
                if result.is_err() && problems.is_empty() {
                    n_safe_rejected += 1;
                }
            }
        }
    }

    println!("accepted {n_accepted}, rejected {n_rejected} ({n_safe_rejected} safe)");
    println!("ran {n_run} as SPIR-V ({n_early_loads} loaded shared arrays before storing)");
    // Make sure that the test can find problems. It can't if most launches are rejected.
    assert!(
        n_accepted > 5000,
        "only {n_accepted} launches were accepted"
    );
}

/// Test that random kernels are valid SPIR-V. This only checks the code, and doesn't run it.
#[test]
#[ignore = "requires spirv-val"]
fn test_validate_spirv() {
    const N_KERNELS: u64 = 1000;
    const N_THREADS: u64 = 4;

    std::thread::scope(|scope| {
        for first in 0..N_THREADS {
            scope.spawn(move || {
                for seed in (first..N_KERNELS).step_by(N_THREADS as usize) {
                    let rng = &mut Rng::with_seed(seed);
                    let kernel = Kernel::record("test", |k| record_kernel(k, rng, None));
                    let result = crate::codegen::spirv::tests::validate(&kernel.to_spirv());
                    assert!(
                        result.is_ok(),
                        "seed: {seed}\n{}\n{}",
                        result.unwrap_err(),
                        kernel.to_metal()
                    );
                }
            });
        }
    });
}
