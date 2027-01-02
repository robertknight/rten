//! Reductions and norms of rows, which are written using [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{
    Builder, Expr, Fields, KernelTemplate, Slots, SubgroupNames, group_max, group_min,
    group_product, group_sum, inputs, params,
};

use crate::options::ReduceOp;

inputs! {
    /// Inputs of [`Reduce`], [`ArgMax`] and [`LpNorm`].
    pub(crate) struct ReduceInputs<T> {
        pub a: T,
    }
}

params! {
    pub(crate) struct ReduceParams {
        pub row_len: u32,
    }
}

/// Reduce each row to one value, using a group of threads for each one.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Reduce {
    pub op: ReduceOp,
}

impl KernelTemplate for Reduce {
    const NAME: &'static str = "reduce";
    type Inputs = ReduceInputs;
    type Params = ReduceParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<ReduceInputs>, p: Fields<'k, ReduceParams>) {
        let a = k.input(inputs.a);
        let output = k.output();
        let [row] = k.group_position(["row"]);
        let [local] = k.local_position(["local"]);
        let subgroup = k.subgroup(SubgroupNames {
            index: "subgroup",
            lane: "lane",
            count: "n_subgroups",
        });

        // Call a function with each element in the row that the thread processes.
        let for_each = |f: &dyn Fn(Expr<'k, f32>)| {
            k.for_step("col", local, p.row_len, k.group_size(), |col| {
                f(k.let_("x", a.load(row * p.row_len + col)));
            });
        };
        let sum = |map: &dyn Fn(Expr<'k, f32>) -> Expr<'k, f32>| {
            let thread_sum = k.var("thread_sum", 0.0);
            for_each(&|x| thread_sum.add_assign(map(x)));
            group_sum(k, "sum", thread_sum, subgroup)
        };
        let max = || {
            let thread_max = k.var("thread_max", f32::MIN);
            for_each(&|x| thread_max.max_assign(x));
            group_max(k, "highest", thread_max, subgroup)
        };

        let result = match self.op {
            ReduceOp::Sum => sum(&|x| x),
            ReduceOp::Mean => sum(&|x| x) / p.row_len.to_f32(),
            ReduceOp::L1 => sum(&|x| x.abs()),
            ReduceOp::L2 => sum(&|x| x * x).sqrt(),
            ReduceOp::SumSquare => sum(&|x| x * x),
            ReduceOp::LogSum => sum(&|x| x).ln(),
            ReduceOp::LogSumExp => {
                // Subtract the highest value to avoid overflow.
                let highest = max();
                sum(&|x| (x - highest).exp()).ln() + highest
            }
            ReduceOp::Max => max(),
            ReduceOp::Min => {
                let thread_min = k.var("thread_min", f32::MAX);
                for_each(&|x| thread_min.min_assign(x));
                group_min(k, "lowest", thread_min, subgroup)
            }
            ReduceOp::Product => {
                let thread_product = k.var("thread_product", 1.0);
                for_each(&|x| thread_product.mul_assign(x));
                group_product(k, "product", thread_product, subgroup)
            }
        };
        k.if_(local.equals(0), || output.store(row, result));
    }
}

/// Find the position of the first maximum or minimum in each row, using a group of threads for each
/// one.
///
/// The result is not specified for rows which contain NaNs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ArgMax {
    /// Find the minimum instead of the maximum.
    pub min: bool,
}

impl KernelTemplate for ArgMax {
    const NAME: &'static str = "arg_max";
    type Inputs = ReduceInputs;
    type Params = ReduceParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<ReduceInputs>, p: Fields<'k, ReduceParams>) {
        let a = k.input(inputs.a);
        let output = k.output();
        let [row] = k.group_position(["row"]);
        let [local] = k.local_position(["local"]);
        let subgroup = k.subgroup(SubgroupNames {
            index: "subgroup",
            lane: "lane",
            count: "n_subgroups",
        });
        // Load an element. Replace infinities with the nearest finite value, because the reduction
        // below returns a finite value for rows which only contain these.
        let load = |col| {
            let x = k.let_("x", a.load(row * p.row_len + col));
            let finite = if self.min {
                x.greater_than(f32::MAX).select(f32::MAX, x)
            } else {
                x.less_than(f32::MIN).select(f32::MIN, x)
            };
            k.let_("finite", finite)
        };

        let thread_best = k.var("thread_best", if self.min { f32::MAX } else { f32::MIN });
        k.for_step("col", local, p.row_len, k.group_size(), |col| {
            if self.min {
                thread_best.min_assign(load(col));
            } else {
                thread_best.max_assign(load(col));
            }
        });
        let best = if self.min {
            group_min(k, "best", thread_best, subgroup)
        } else {
            group_max(k, "best", thread_best, subgroup)
        };

        let thread_first = k.var("thread_first", i32::MAX);
        k.for_step("col", local, p.row_len, k.group_size(), |col| {
            k.if_(load(col).equals(best), || {
                thread_first.min_assign(col.to_i32());
            });
        });
        let first = group_min(k, "first", thread_first, subgroup);
        k.if_(local.equals(0), || output.store(row, first));
    }
}

/// Divide each row by its L1 or L2 norm, using a group of threads for each one. Rows whose norm is
/// zero are set to zero.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LpNorm {
    /// Use the L1 norm instead of the L2 norm.
    pub l1: bool,
}

impl KernelTemplate for LpNorm {
    const NAME: &'static str = "lp_norm";
    type Inputs = ReduceInputs;
    type Params = ReduceParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<ReduceInputs>, p: Fields<'k, ReduceParams>) {
        let a = k.input(inputs.a);
        let output = k.output();
        let [row] = k.group_position(["row"]);
        let [local] = k.local_position(["local"]);
        let subgroup = k.subgroup(SubgroupNames {
            index: "subgroup",
            lane: "lane",
            count: "n_subgroups",
        });
        let load = |col| k.let_("x", a.load(row * p.row_len + col));

        let thread_sum = k.var("thread_sum", 0.0);
        k.for_step("col", local, p.row_len, k.group_size(), |col| {
            let x = load(col);
            thread_sum.add_assign(if self.l1 { x.abs() } else { x * x });
        });
        let sum = group_sum(k, "sum", thread_sum, subgroup);
        let norm = k.let_("norm", if self.l1 { sum } else { sum.sqrt() });
        let scale = k.let_("scale", norm.greater_than(0.0).select(1.0 / norm, 0.0));
        k.for_step("col", local, p.row_len, k.group_size(), |col| {
            output.store(row * p.row_len + col, load(col) * scale);
        });
    }
}

#[cfg(test)]
mod tests {
    use rten_gpu_kernel_ng::args::Params;
    use rten_gpu_kernel_ng::{Grid, Kernel, KernelTemplate};

    use super::{ArgMax, LpNorm, Reduce, ReduceInputs, ReduceParams};
    use crate::options::ReduceOp;

    /// Run a kernel using groups with one or several subgroups.
    fn check<K>(op: &K, a: &[[f32; 5]; 2], expected: &[f32])
    where
        K: KernelTemplate<Inputs = ReduceInputs, Params = ReduceParams> + std::fmt::Debug,
    {
        let kernel = Kernel::from_template(op);
        for min_subgroup_size in [2, 4] {
            let mut buffers = [a.as_flattened().to_vec(), vec![0.; expected.len()]];
            let grid = Grid::Groups {
                count: &[2],
                size: &[4],
                min_subgroup_size,
            };
            let params = ReduceParams { row_len: 5 };
            kernel.run(grid, &params.values(), &mut buffers).unwrap();
            for (actual, expected) in buffers[1].iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "{op:?} {actual} {expected}"
                );
            }
        }
    }

    #[test]
    fn test_reduce() {
        let a = [[1., 2., -3., 4., 2.], [1., 0.5, 3., 4., 1.]];
        let exp_sum = |row: [f32; 5]| row.iter().map(|x| x.exp()).sum::<f32>();
        for (op, expected) in [
            (ReduceOp::Sum, [6., 9.5]),
            (ReduceOp::Mean, [1.2, 1.9]),
            (ReduceOp::L1, [12., 9.5]),
            (ReduceOp::L2, [34f32.sqrt(), 27.25f32.sqrt()]),
            (ReduceOp::SumSquare, [34., 27.25]),
            (ReduceOp::LogSum, [6f32.ln(), 9.5f32.ln()]),
            (ReduceOp::LogSumExp, a.map(|row| exp_sum(row).ln())),
            (ReduceOp::Max, [4., 4.]),
            (ReduceOp::Min, [-3., 0.5]),
            (ReduceOp::Product, [-48., 6.]),
        ] {
            check(&Reduce { op }, &a, &expected);
        }
    }

    #[test]
    fn test_arg_max() {
        const INF: f32 = f32::INFINITY;
        let a = [
            [1., 5., 2., 5., 3.],
            [-3., -2., -1., -4., -1.],
            [-INF, -INF, -4., -INF, -5.],
            [-INF; 5],
            [1., 2., INF, 3., INF],
        ];
        for min in [false, true] {
            let kernel = Kernel::from_template(&ArgMax { min });
            let sign = if min { -1. } else { 1. };
            for (group_size, min_subgroup_size) in [(1, 1), (4, 2), (4, 4), (32, 4)] {
                let a = a.as_flattened().iter().map(|x| (x * sign).to_bits());
                let mut buffers = [a.collect(), vec![0; 5]];
                let grid = Grid::Groups {
                    count: &[5],
                    size: &[group_size],
                    min_subgroup_size,
                };
                let params = ReduceParams { row_len: 5 };
                kernel
                    .run_with_bits(grid, &params.values(), &mut buffers)
                    .unwrap();
                assert_eq!(buffers[1], [1, 2, 2, 0, 2], "{min} {group_size}");
            }
        }
    }

    #[test]
    fn test_lp_norm() {
        let a = [[1., 2., -2., 4., 0.], [0.; 5]];
        for (l1, norm) in [(true, 9.), (false, 5.)] {
            let expected = a.as_flattened().iter().map(|x| x / norm);
            check(&LpNorm { l1 }, &a, &expected.collect::<Vec<_>>());
        }
    }
}
