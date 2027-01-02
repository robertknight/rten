//! Selects entries of a tensor, using a kernel which is written using [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Fields, KernelTemplate, Slots, inputs, params};

inputs! {
    /// Inputs of [`Gather`].
    pub(crate) struct GatherInputs<T> {
        pub a: T,
        pub indices: T,
    }
}

params! {
    pub(crate) struct GatherParams {
        /// Number of elements in each entry that is selected.
        pub entry_len: u32,
        pub n_indices: u32,

        /// Size of the indexed dimension.
        pub axis_size: u32,
    }
}

/// Select entries from the middle dimension of a 3D tensor.
///
/// Indices which are out of range select the last entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Gather;

impl KernelTemplate for Gather {
    const NAME: &'static str = "gather";
    type Inputs = GatherInputs;
    type Params = GatherParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<GatherInputs>, p: Fields<'k, GatherParams>) {
        let a = k.input(inputs.a);
        let indices = k.typed_input::<i32>(inputs.indices);
        let output = k.output();
        let [element, i, outer] = k.thread_position(["element", "i", "outer"]);

        let index = k.let_("index", indices.load(i));
        let entry = k.let_(
            "entry",
            outer * p.axis_size + index.clamp_index(p.axis_size),
        );
        let x = k.let_("x", a.load(entry * p.entry_len + element));
        output.store((outer * p.n_indices + i) * p.entry_len + element, x);
    }
}

#[cfg(test)]
mod tests {
    use rten_gpu_kernel_ng::args::Params;
    use rten_gpu_kernel_ng::{Grid, Kernel};

    use super::{Gather, GatherParams};

    #[test]
    fn test_gather() {
        // Two outer positions, three entries and two elements in each one.
        let a: Vec<u32> = (0..12).map(|x| (x as f32).to_bits()).collect();
        let kernel = Kernel::from_template(&Gather);
        let run = |indices: [i32; 4], axis_size| {
            let indices = indices.map(i32::cast_unsigned).to_vec();
            let mut buffers = [a.clone(), indices, vec![0; 16]];
            let params = GatherParams {
                entry_len: 2,
                n_indices: 4,
                axis_size,
            };
            let grid = Grid::Threads(&[2, 4, 2]);
            kernel.run_with_bits(grid, &params.values(), &mut buffers)?;
            let [_, _, output] = buffers;
            Ok::<_, String>(output.into_iter().map(f32::from_bits).collect::<Vec<_>>())
        };
        let expected = [
            [2., 3., 0., 1., 4., 5., 2., 3.],
            [8., 9., 6., 7., 10., 11., 8., 9.],
        ];
        assert_eq!(run([1, 0, 2, 1], 3).unwrap(), expected.as_flattened());

        // Invalid indices select the last entry for the same outer position.
        let expected = [[4., 5.].repeat(4), [10., 11.].repeat(4)].concat();
        assert_eq!(run([3, -1, i32::MAX, i32::MIN], 3).unwrap(), expected);

        // The launch fails if the input is too short, even if the indices are valid.
        assert!(run([0; 4], 4).unwrap_err().contains("\"a\""));
        assert!(run([0; 4], 0).unwrap_err().contains("zero"));
    }
}
