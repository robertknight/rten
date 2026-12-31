//! Combines operations, so that fewer kernels run.
//!
//! Operations which could be combined with a later one are stored as a
//! [`PendingOp`](pending::PendingOp) until something needs their result.

pub(crate) mod expression;
pub(crate) mod pending;
