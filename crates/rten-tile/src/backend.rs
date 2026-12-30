//! Types used by backends to compile and launch kernels.

pub use crate::ir::ElementType;

/// Languages that kernels can be translated to.
///
/// The source must be combined with definitions of the struct containing the kernel's parameters,
/// and of the names listed here.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Language {
    /// Requires the `Floats`, `Ints`, `OutFloats` and `OutInts` types, the `store_atomic` function
    /// and the `WORKGROUP_SIZE` constant. SIMD groups must have 32 threads for kernels which
    /// compute matrices.
    Metal,

    /// Requires the `Floats`, `Ints`, `OutFloats`, `OutInts`, `uint` and `Grid` types, and the
    /// `grid_position`, `store_atomic`, `subgroup_add`, `subgroup_mul`, `subgroup_max` and
    /// `subgroup_min` functions.
    Cuda,
}

/// How the work done by a kernel is divided when it is launched.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum LaunchGrid {
    /// Number of rows. Each is computed by one workgroup.
    Rows(usize),

    /// Width, height and depth of a grid where each thread computes one element. The depth is
    /// the product of all dimensions after the first two.
    Elements([usize; 3]),

    /// Number of tiles in the columns and rows of each output matrix, and number of matrices.
    /// Each tile is computed by one workgroup.
    Tiles([usize; 3]),
}

impl LaunchGrid {
    pub(crate) fn is_empty(self) -> bool {
        match self {
            LaunchGrid::Rows(count) => count == 0,
            LaunchGrid::Elements(size) | LaunchGrid::Tiles(size) => size.contains(&0),
        }
    }
}
