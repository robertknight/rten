//! Functions which record several statements.

use crate::builder::{Builder, Expr, Subgroup};

/// The largest number of subgroups that [`group_sum`] supports.
const MAX_SUBGROUPS: u32 = 32;

/// Add a value from each thread in a group. The result is a variable called `name`, which is the same
/// in all of these threads.
///
/// This adds the values in each subgroup, and then uses a shared array to add the results. Launches
/// fail if a group can have more than 32 subgroups, or if the group size is not a multiple of the
/// smallest subgroup size.
///
/// The names of the other variables that it declares start with `name`, except in its loop.
///
/// Panics if this is used inside a loop or condition, or if a name is already used.
pub fn group_sum<'k>(
    k: Builder<'k>,
    name: &str,
    value: Expr<'k, f32>,
    subgroup: Subgroup<'k>,
) -> Expr<'k, f32> {
    let partials = k.shared_array(&format!("{name}_partials"), MAX_SUBGROUPS);
    let partial = k.let_(&format!("{name}_partial"), k.subgroup_sum(value));
    k.if_(subgroup.lane.equals(0), || {
        partials.store(subgroup.index, partial);
    });
    k.barrier();

    let sum = k.var(&format!("{name}_sum"), 0.0);
    k.for_("i", subgroup.count, |i| {
        let partial = k.let_("partial", partials.load(i));
        sum.add_assign(partial);
    });
    k.let_(name, sum.get())
}
