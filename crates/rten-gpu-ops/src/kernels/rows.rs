//! Operations on rows.

use rten_gpu_kernel::{Fields, KernelBuilder, KernelTemplate, Slots, Stored, params};

use super::elementwise::UnaryInputs;

params! {
    pub(crate) struct ArgMaxParams {
        pub row_len: u32,
    }
}

/// Find the position of the first maximum or minimum in each row.
///
/// The result is not specified for rows which contain NaNs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ArgMax {
    /// Find the minimum instead of the maximum.
    pub min: bool,
}

impl KernelTemplate for ArgMax {
    const NAME: &'static str = "arg_max";
    type Inputs = UnaryInputs;
    type Params = ArgMaxParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let rows = k.rows(p.row_len);
        let a = rows.input(inputs.a);
        let out = rows.output_value();

        // The minimum is the maximum after negating values. The highest value is at least
        // `f32::MIN`, so replace negative infinities in order to find it in rows which only contain
        // these.
        let load = |c| {
            let x = a.load(c);
            let x = if self.min { -x } else { x };
            x.max(f32::MIN)
        };
        let highest = rows.max(load);
        out.store(rows.find(|c| load(c).eq(highest)).to_i32())
    }
}

#[cfg(test)]
mod tests {
    use rten_gpu_kernel::Kernel;
    use rten_gpu_kernel::args::Params;
    use rten_gpu_kernel::backend::LaunchGrid;
    use rten_gpu_kernel::interpreter::{Buffers, InputData, OutputData};

    use super::{ArgMax, ArgMaxParams, UnaryInputs};

    const NEG_INF: f32 = f32::NEG_INFINITY;

    #[test]
    fn test_arg_max() {
        let a = [
            [1., 5., 2., 5., 3.],
            [-3., -2., -1., -4., -5.],
            [NEG_INF, NEG_INF, -4., NEG_INF, -5.],
            [NEG_INF; 5],
        ];
        let kernel = Kernel::from_template(&ArgMax { min: false });
        for threads in [1, 2, 32] {
            let mut result = [-1; 4];
            let mut buffers = Buffers::with_types(
                &kernel,
                UnaryInputs {
                    a: InputData::F32(a.as_flattened()),
                },
                OutputData::I32(&mut result),
            );
            let params = ArgMaxParams { row_len: 5 };
            kernel
                .run(
                    params.as_bytes(),
                    &mut buffers,
                    LaunchGrid::Rows(4),
                    threads,
                )
                .unwrap();
            assert_eq!(result, [1, 2, 2, 0], "{threads} threads");
        }
    }
}
