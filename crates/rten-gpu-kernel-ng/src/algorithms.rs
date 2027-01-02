//! Functions which record several statements.

use crate::builder::{Builder, Element, Expr, Operand, Subgroup};
use crate::ir::ReduceOp;

/// The largest number of subgroups that reductions support.
const MAX_SUBGROUPS: u32 = 32;

/// Return the sum of a value from each thread in a group. The result is a variable called `name`,
/// which is the same in all of these threads.
///
/// This adds the values in each subgroup. If there are several, it then uses a shared array to add
/// the results. Launches fail if a group can have more than 32 subgroups, or if the group size is not a multiple of the
/// smallest subgroup size.
///
/// The names of the other variables that it declares start with `name`, except in its loop.
///
/// Panics if this is used inside a loop or condition, or if a name is already used.
pub fn group_sum<'k>(
    k: Builder<'k>,
    name: &str,
    value: impl Operand<'k, f32>,
    subgroup: Subgroup<'k>,
) -> Expr<'k, f32> {
    group_reduce(k, name, ReduceOp::Sum, 0.0, value, subgroup)
}

/// Return the product of a value from each thread in a group. This works in the same way as
/// [`group_sum`].
pub fn group_product<'k>(
    k: Builder<'k>,
    name: &str,
    value: impl Operand<'k, f32>,
    subgroup: Subgroup<'k>,
) -> Expr<'k, f32> {
    group_reduce(k, name, ReduceOp::Product, 1.0, value, subgroup)
}

/// Return the minimum of a value from each thread in a group. This works in the same way as
/// [`group_sum`].
///
/// The result is not specified if any of the values are NaN.
pub fn group_min<'k, T: Element>(
    k: Builder<'k>,
    name: &str,
    value: impl Operand<'k, T>,
    subgroup: Subgroup<'k>,
) -> Expr<'k, T> {
    group_reduce(k, name, ReduceOp::Min, T::MAX, value, subgroup)
}

/// Return the maximum of a value from each thread in a group. This works in the same way as
/// [`group_sum`].
///
/// The result is not specified if any of the values are NaN.
pub fn group_max<'k, T: Element>(
    k: Builder<'k>,
    name: &str,
    value: impl Operand<'k, T>,
    subgroup: Subgroup<'k>,
) -> Expr<'k, T> {
    group_reduce(k, name, ReduceOp::Max, T::MIN, value, subgroup)
}

/// Combine a value from each thread in a group. `initial` is a value which doesn't change the result.
fn group_reduce<'k, T: Element>(
    k: Builder<'k>,
    name: &str,
    op: ReduceOp,
    initial: T,
    value: impl Operand<'k, T>,
    subgroup: Subgroup<'k>,
) -> Expr<'k, T> {
    let partials = k.shared_array(&format!("{name}_partials"), MAX_SUBGROUPS);
    let partial = k.let_(&format!("{name}_partial"), k.subgroup_reduce(op, value));
    let result = k.var(&format!("{name}_result"), partial);

    // This is faster than waiting for a barrier if there is only one subgroup.
    k.if_(subgroup.count.greater_than(1), || {
        k.if_(subgroup.lane.equals(0), || {
            partials.store(subgroup.index, partial);
        });
        k.barrier();

        result.set(initial);
        k.for_("i", subgroup.count, |i| {
            let partial = k.let_("partial", partials.load(i));
            result.update(op, partial);
        });
    });
    k.let_(name, result.get())
}
