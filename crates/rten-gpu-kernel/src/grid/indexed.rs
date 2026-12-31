//! Inputs and outputs whose elements are at positions that kernels compute.

use std::marker::PhantomData;

use crate::element::Element;
use crate::io::Input;
use crate::ir::{Coord, Extent, LoopBody, Op, StoreValue};
use crate::recorder::{Chunk, Recorder, Stored};
use crate::size::Size;
use crate::value::{IntoVarying, Uniform, Varying};

/// Return the index of an element, given positions and strides.
pub(super) fn element_index<'r>(
    r: &'r Recorder,
    outer: &[(Coord, Size)],
    dims: impl IntoIterator<Item = (Varying<'r, u32>, Size)>,
) -> Varying<'r, u32> {
    let outer = outer
        .iter()
        .map(|(coord, stride)| (coord.position(r), *stride));
    outer
        .chain(dims)
        .map(|(position, stride)| match stride.as_constant() {
            Some(1) => position,
            _ => position * r.size_value(stride),
        })
        .reduce(|sum, offset| sum + offset)
        .unwrap_or_else(|| r.constant(0).to_varying())
}

/// Return whether positions are inside dimensions with the given sizes and strides, or `None` if
/// there are no dimensions.
fn is_inside<'r, 'd>(
    r: &'r Recorder,
    dims: impl IntoIterator<Item = (Varying<'r, u32>, &'d [Size; 2])>,
) -> Option<Varying<'r, bool>> {
    dims.into_iter()
        .map(|(position, [size, _])| position.lt(r.size_value(*size)))
        .reduce(|x, y| x & y)
}

/// An input whose elements are loaded from positions that the kernel computes.
///
/// Positions can have any value, so each method specifies what happens if one is outside of
/// the input.
#[derive(Clone)]
pub struct IndexedInput<'r, T, const M: usize> {
    pub(crate) input: Input<'r, T>,

    /// Index of the first element that the workgroup's matrix uses, if the kernel computes
    /// matrices.
    pub(crate) start: Option<Uniform<'r, u32>>,
    pub(crate) outer: Vec<(Coord, Size)>,
    pub(crate) dims: [[Size; 2]; M],
}

impl<'r, T: Element, const M: usize> IndexedInput<'r, T, M> {
    fn element_index(
        &self,
        dims: impl IntoIterator<Item = (Varying<'r, u32>, Size)>,
    ) -> Varying<'r, u32> {
        let index = element_index(self.input.recorder, &self.outer, dims);
        match self.start {
            Some(start) => start + index,
            None => index,
        }
    }

    /// Load an element. If a position is too large, the last element in that dimension
    /// is used.
    ///
    /// Launches fail if the input is empty.
    pub fn load_clamped(&self, positions: [Varying<'r, u32>; M]) -> Varying<'r, T> {
        let r = self.input.recorder;
        let dims = std::iter::zip(positions, self.dims).map(|(position, [size, stride])| {
            let is_inside = (size.as_constant().zip(position.as_constant()))
                .is_some_and(|(size, position)| position < size);
            let position = if is_inside {
                position
            } else {
                position.min(r.size_value(size) - r.constant(1))
            };
            (position, stride)
        });
        let index = self.element_index(dims).id;
        r.varying(Op::LoadAt {
            input: self.input.index,
            index,
        })
    }

    /// Load an element, or return `default` if a position is outside of the input.
    ///
    /// Launches fail if the input is empty and this is used in a loop over a range, such as
    /// [`Recorder::sum_over`], or to compute an operand of a matrix multiplication.
    pub fn load_or(&self, positions: [Varying<'r, u32>; M], default: T) -> Varying<'r, T> {
        let r = self.input.recorder;
        let is_inside = is_inside(r, std::iter::zip(positions, &self.dims));
        let strides = self.dims.map(|[_, stride]| stride);
        let dims = std::iter::zip(positions, strides);
        let index = self.element_index(dims).id;
        let default = r.constant(default).id;
        let input = self.input.index;
        r.varying(match is_inside {
            Some(is_inside) => Op::LoadOr {
                input,
                index,
                condition: is_inside.id,
                default,
            },
            None => Op::LoadAt { input, index },
        })
    }
}

/// An output whose elements are stored at positions that the kernel computes.
///
/// Several threads can store to the same element. The result is one of the values, but which one
/// is not specified.
pub struct IndexedOutput<'r, T> {
    pub(super) recorder: &'r Recorder,
    pub(super) outer: Vec<(Coord, Size)>,
    pub(super) dims: Vec<[Size; 2]>,
    pub(super) element: PhantomData<T>,
}

impl<'r, T> IndexedOutput<'r, T> {
    /// Store an element for each position in the grid.
    ///
    /// `f` returns the position in each of the output's `dims`, and the value to store there.
    /// Values are not stored if a position is outside of the output.
    ///
    /// Panics if `f` returns the wrong number of positions.
    pub fn store<V: IntoVarying<'r, T>>(
        self,
        f: impl FnOnce(Chunk) -> (Vec<Varying<'r, u32>>, V),
    ) -> Stored<'r> {
        let r = self.recorder;
        r.record_loop(Extent::Grid, |chunk| {
            let (positions, value) = f(chunk);
            assert_eq!(
                positions.len(),
                self.dims.len(),
                "wrong number of positions for output"
            );
            let value = value.into_varying(r);
            r.check_scope(value.id);
            let is_inside = is_inside(r, std::iter::zip(positions.iter().copied(), &self.dims));
            let strides = self.dims.iter().map(|[_, stride]| *stride);
            let index = element_index(r, &self.outer, std::iter::zip(positions, strides));
            LoopBody::Store(vec![StoreValue {
                index: Some(index.id),
                condition: is_inside.map(|is_inside| is_inside.id),
                value: value.id,
            }])
        });
        Stored::new()
    }
}

#[cfg(test)]
mod tests {
    use crate::args::Params;
    use crate::backend::LaunchGrid;
    use crate::interpreter::{Buffers, InputData, OutputData};
    use crate::{Kernel, Size, inputs, params};

    inputs! {
        struct WindowInputs<T> {
            a: T,
        }

        struct SelectInputs<T> {
            a: T,
            indices: T,
        }
    }

    params! {
        struct WindowParams {
            height: u32,
            width: u32,
            out_h: u32,
            out_w: u32,
            kernel: u32,
            pad: u32,
        }

        struct SelectParams {
            rows: u32,
            cols: u32,
        }

        struct ScatterParams {
            rows: u32,
            cols: u32,
            row_stride: u32,
        }

    }

    /// Return a kernel which computes the sum of each position of a window in an image.
    fn sum_window() -> Kernel {
        Kernel::record::<WindowInputs, WindowParams>(|k, inputs, p| {
            let r = k.recorder();
            let [height, width, out_h, out_w] = [p.height, p.width, p.out_h, p.out_w];
            let grid = k.grid([out_w.into(), out_h.into(), Size::LAUNCH]);
            let [x, y, image] = grid.coords();
            let a = grid.indexed_input(
                inputs.a,
                &[(image, height * width)],
                [[height.into(), width.into()], [width.into(), 1.into()]],
            );
            let out = grid.output([1.into(), out_w.into(), out_h * out_w]);
            out.store(|_| {
                let [x, y] = [x, y].map(|coord| coord.position(r) - r.param(p.pad));
                let kernel = r.param(p.kernel);
                r.sum_over(kernel, |i| {
                    r.sum_over(kernel, |j| a.load_or([y + i, x + j], 0.0))
                })
            })
        })
    }

    #[test]
    fn test_load_or() {
        struct Case {
            in_size: [u32; 2],
            grid: [usize; 3],
            expected: Result<Vec<f32>, &'static str>,
        }
        let cases = [
            Case {
                in_size: [2, 2],
                grid: [3, 3, 2],
                expected: Ok(vec![
                    1., 3., 2., 4., 10., 6., 3., 7., 4., //
                    5., 11., 6., 12., 26., 14., 7., 15., 8.,
                ]),
            },
            Case {
                in_size: [0, 2],
                grid: [3, 3, 2],
                expected: Err("size of zero"),
            },
            Case {
                in_size: [2, 2],
                grid: [3, 3, 3],
                expected: Err("buffer a is too small"),
            },
            Case {
                in_size: [2, 3],
                grid: [3, 3, 2],
                expected: Err("buffer a is too small"),
            },
            Case {
                in_size: [2, 2],
                grid: [2, 3, 2],
                expected: Err("doesn't match shape"),
            },
        ];
        let kernel = sum_window();
        for case in cases {
            let [height, width] = case.in_size;
            let params = WindowParams {
                height,
                width,
                out_h: 3,
                out_w: 3,
                kernel: 2,
                pad: 1,
            };
            let mut out = [f32::NAN; 27];
            let a = [1., 2., 3., 4., 5., 6., 7., 8.];
            let mut buffers = Buffers::new(&kernel, WindowInputs { a: &a[..] }, &mut out);
            let grid = LaunchGrid::Elements(case.grid);
            let result = kernel.run(params.as_bytes(), &mut buffers, grid, 4);
            match (result, case.expected) {
                (Ok(()), Ok(expected)) => assert_eq!(out[..expected.len()], expected),
                (Err(err), Err(expected)) => assert!(err.contains(expected), "{err}"),
                (result, expected) => panic!("expected {expected:?}, got {result:?}"),
            }
        }
    }

    #[test]
    fn test_load_clamped() {
        // Select rows using integers.
        let kernel = Kernel::record::<SelectInputs, SelectParams>(|k, inputs, p| {
            let [rows, cols] = [p.rows, p.cols];
            let grid = k.grid([cols.into(), Size::LAUNCH, 1.into()]);
            let [col, _, _] = grid.coords();
            let a = grid.indexed_input(
                inputs.a,
                &[(col, 1.into())],
                [[Size::from(rows), Size::from(cols)]],
            );
            let indices = grid.input::<i32>(inputs.indices, [0, 1, 0]);
            let out = grid.output::<f32>([Size::from(1), cols.into(), 0.into()]);
            out.store(|c| a.load_clamped([indices.load(c).to_u32()]))
        });
        let run = |rows: u32| {
            let params = SelectParams { rows, cols: 2 };
            let mut out = [0.; 8];
            let a = [1., 2., 3., 4., 5., 6.];
            let inputs = SelectInputs {
                a: InputData::F32(&a),
                indices: InputData::I32(&[2, 0, 3, -1]),
            };
            let mut buffers = Buffers::with_types(&kernel, inputs, OutputData::F32(&mut out));
            let grid = LaunchGrid::Elements([2, 4, 1]);
            kernel
                .run(params.as_bytes(), &mut buffers, grid, 4)
                .map(|_| out)
        };
        assert_eq!(run(3).unwrap(), [5., 6., 1., 2., 5., 6., 5., 6.]);
        assert!(run(0).unwrap_err().contains("size of zero"));
        assert!(run(4).unwrap_err().contains("too small"));
    }

    #[test]
    fn test_indexed_output() {
        // Store rows at positions given by integers.
        let kernel = Kernel::record::<SelectInputs, ScatterParams>(|k, inputs, p| {
            let grid = k.grid([p.cols.into(), Size::LAUNCH, 1.into()]);
            let [col, _, _] = grid.coords();
            let a = grid.input::<f32>(inputs.a, [Size::from(1), p.cols.into(), 0.into()]);
            let indices = grid.input::<i32>(inputs.indices, [0, 1, 0]);
            let out =
                grid.indexed_output(&[(col, 1.into())], &[[p.rows.into(), p.row_stride.into()]]);
            out.store(|c| (vec![indices.load(c).to_u32()], a.load(c)))
        });

        struct Case {
            rows: u32,
            row_stride: u32,
            expected: Result<[f32; 6], &'static str>,
        }
        let cases = [
            // Rows with an index of -1 or 3 are not stored.
            Case {
                rows: 3,
                row_stride: 2,
                expected: Ok([3., 4., 0., 0., 1., 2.]),
            },
            Case {
                rows: 1,
                row_stride: 2,
                expected: Ok([3., 4., 0., 0., 0., 0.]),
            },
            Case {
                rows: 0,
                row_stride: 2,
                expected: Ok([0.; 6]),
            },
            Case {
                rows: 4,
                row_stride: 2,
                expected: Err("buffer result is too small"),
            },
            Case {
                rows: 3,
                row_stride: 3,
                expected: Err("buffer result is too small"),
            },
        ];
        for case in cases {
            let params = ScatterParams {
                rows: case.rows,
                cols: 2,
                row_stride: case.row_stride,
            };
            let mut out = [0.; 6];
            let inputs = SelectInputs {
                a: InputData::F32(&[1., 2., 3., 4., 5., 6., 7., 8.]),
                indices: InputData::I32(&[2, 0, 3, -1]),
            };
            let mut buffers = Buffers::with_types(&kernel, inputs, OutputData::F32(&mut out));
            let grid = LaunchGrid::Elements([2, 4, 1]);
            let result = kernel.run(params.as_bytes(), &mut buffers, grid, 4);
            match (result, case.expected) {
                (Ok(()), Ok(expected)) => assert_eq!(out, expected),
                (Err(err), Err(expected)) => assert!(err.contains(expected), "{err}"),
                (result, expected) => panic!("expected {expected:?}, got {result:?}"),
            }
        }
    }
}
