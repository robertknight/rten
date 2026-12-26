//! Experimental support for running graphs using MPSGraph, which is part of Apple's Metal
//! Performance Shaders.
//!
//! [`Graph`] describes the operations to run, and [`Program`] compiles and runs it.
//!
//! This only uses the public MPSGraph API, which doesn't provide control over which hardware
//! is used. Depending on [`Options`], MPSGraph can run parts of a graph on the Apple Neural
//! Engine (ANE) as well as the GPU. On an M3 Pro with macOS 27.3, it only did this for graphs
//! which use half precision.
//!
//! MPSGraph ends the process if a graph is invalid, rather than returning an error. Callers
//! must make sure that the shapes and parameters of operations are compatible.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::fmt;

mod f16;
mod graph;
mod program;

pub use graph::{
    BinaryOp, ConvParams, Graph, GruDirection, Op, PoolKind, PoolParams, ReduceOp, ResizeMode,
    UnaryOp, Var,
};
pub use program::{Device, Options, Precision, Program, Weight};

/// An error from Metal or MPSGraph.
#[derive(Clone, Debug, PartialEq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for Error {}
