//! Experimental support for running programs on the Apple Neural Engine (ANE).
//!
//! Programs are written in MIL, the language that Core ML uses. [`Builder`] generates the
//! text of a program, [`WeightsWriter`] writes the file which contains its weights and
//! [`Program`] compiles and runs it.
//!
//! This uses the private `e5rt` API, which is part of macOS's Espresso framework. The API
//! is undocumented and could change in any macOS release.
//!
//! The shapes of all values are fixed when a program is compiled. Values use half
//! precision (fp16), so those with a magnitude above 65504 overflow. The ANE can overflow
//! at half of this in matrix multiplications and convolutions.
//!
//! The compiler has some problems that callers need to be aware of. These were seen with an
//! M3 Pro and macOS 27.3:
//!
//! - A program can be rejected even if each of its operations compiles alone. This happens
//!   for part of the D-FINE nano object detection model, for example.
//! - The compiler runs in a system service. Once, this used 100% of a CPU core for more than
//!   12 minutes while compiling small test programs, and other programs couldn't be compiled
//!   until it finished. The cause is unknown.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::fmt;

mod e5rt;
mod hash;
mod mil;
mod program;
mod weights;

pub use hash::Sha256;
pub use mil::{Builder, Mark, Var, bool_arg, float_arg, int_arg, ints_arg, string_arg};
pub use program::{Program, is_available};
pub use rten_base::f16::{f16_to_f32, f32_to_f16};
pub use weights::{WeightsLayout, WeightsWriter};

/// An error from the ANE's compiler or runtime.
#[derive(Clone, Debug, PartialEq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for Error {}
