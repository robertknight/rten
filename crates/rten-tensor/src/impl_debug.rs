use std::fmt::{Debug, Error, Formatter};

use crate::layout::Layout;
use crate::{AsView, Storage, TensorBase};

/// Configuration for debug formatting of a tensor.
#[derive(Clone, Debug)]
struct FormatOptions {
    /// Maximum number of columns to print before eliding.
    pub max_columns: usize,

    /// Maximum number of rows to print before eliding.
    pub max_rows: usize,

    /// Maximum number of sub-matrices to print before eliding.
    pub max_matrices: usize,
}

impl Default for FormatOptions {
    fn default() -> Self {
        FormatOptions {
            max_columns: 10,
            max_rows: 10,
            max_matrices: 10,
        }
    }
}

/// Function which formats the element of a tensor at a given index.
type FormatElement<'a> = dyn Fn(&[usize], &mut Formatter<'_>) -> Result<(), Error> + 'a;

/// A [`Debug`]-implementing wrapper around an element of a tensor.
struct Element<'a> {
    index: &'a [usize],
    fmt_elem: &'a FormatElement<'a>,
}

impl Debug for Element<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), Error> {
        (self.fmt_elem)(self.index, f)
    }
}

/// Format a vector from a tensor as a list (`[0, 1, 2, ... n]`).
///
/// The vector consists of the `len` elements whose index matches `index`
/// except in the last dimension.
fn write_vector(
    opts: &FormatOptions,
    f: &mut Formatter<'_>,
    index: &mut [usize],
    len: usize,
    fmt_elem: &FormatElement,
) -> Result<(), Error> {
    let head_len = opts.max_columns / 2;
    let tail_len = opts.max_columns.div_ceil(2);
    let body_len = len.saturating_sub(head_len + tail_len);
    let last = index.len() - 1;

    let mut data_fmt = f.debug_list();
    for i in (0..head_len.min(len)).chain(head_len + body_len..len) {
        if body_len > 0 && i == head_len + body_len {
            data_fmt.entry(&format_args!("..."));
        }
        index[last] = i;
        data_fmt.entry(&Element { index, fmt_elem });
    }
    data_fmt.finish()
}

/// Format a sub-matrix from a tensor.
///
/// The sub-matrix consists of the elements whose index matches `index`
/// except in the last two dimensions.
///
/// `extra_indent` specifies the amount of additional indentation to
/// apply to rows after the first one. The first row is assumed not to
/// require any indentation.
fn write_matrix(
    opts: &FormatOptions,
    f: &mut Formatter<'_>,
    index: &mut [usize],
    shape: [usize; 2],
    extra_indent: usize,
    fmt_elem: &FormatElement,
) -> Result<(), Error> {
    let [rows, cols] = shape;
    let row_dim = index.len() - 2;

    write!(f, "[")?;
    for row in 0..rows.min(opts.max_rows) {
        index[row_dim] = row;
        write_vector(opts, f, index, cols, fmt_elem)?;

        if row < rows.min(opts.max_rows) - 1 {
            write!(f, ",\n{:>width$}", ' ', width = extra_indent + 1)?;
        } else if rows > opts.max_rows {
            write!(f, ",\n{}...", " ".repeat(extra_indent + 1))?;
        }
    }
    write!(f, "]")?;
    Ok(())
}

/// Format a tensor with a given shape and strides.
fn write_tensor(
    opts: &FormatOptions,
    f: &mut Formatter<'_>,
    shape: &[usize],
    strides: &[usize],
    fmt_elem: &FormatElement,
) -> Result<(), Error> {
    let mut index = vec![0; shape.len()];

    match shape.len() {
        0 => write!(
            f,
            "({:?})",
            Element {
                index: &index,
                fmt_elem
            }
        )?,
        1 => write_vector(opts, f, &mut index, shape[0], fmt_elem)?,
        n => {
            // Format tensors with >= 2 dims as a sequence of matrices.
            let outer_dims = n - 2;
            write!(f, "{}", "[".repeat(outer_dims))?;

            let n_matrices: usize = shape.iter().take(outer_dims).product();
            let matrix_shape = [shape[n - 2], shape[n - 1]];

            for i in 0..n_matrices.min(opts.max_matrices) {
                if i > 0 {
                    write!(f, "{}", " ".repeat(outer_dims))?;

                    // Advance to the index of the next matrix.
                    for dim in (0..outer_dims).rev() {
                        index[dim] += 1;
                        if index[dim] < shape[dim] {
                            break;
                        }
                        index[dim] = 0;
                    }
                }

                write_matrix(opts, f, &mut index, matrix_shape, outer_dims, fmt_elem)?;

                if i < n_matrices.min(opts.max_matrices) - 1 {
                    write!(f, ",\n\n")?;
                } else if n_matrices > opts.max_matrices {
                    write!(f, "\n\n{}...\n\n", " ".repeat(outer_dims))?;
                }
            }

            write!(f, "{}", "]".repeat(outer_dims))?;
        }
    }

    write!(f, ", shape={:?}, strides={:?}", shape, strides)
}

/// A [`Debug`]-implementing wrapper around a tensor reference with custom
/// formatting options.
struct FormatTensor<'a, S: Storage, L: Layout> {
    tensor: &'a TensorBase<S, L>,
    opts: FormatOptions,
}

impl<'a, S: Storage, L: Layout> FormatTensor<'a, S, L> {
    fn new(tensor: &'a TensorBase<S, L>, opts: FormatOptions) -> Self {
        Self { tensor, opts }
    }
}

impl<S: Storage, L: Layout + Clone> Debug for FormatTensor<'_, S, L>
where
    S::Elem: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), Error> {
        // Format elements via a type-erased function, so that only this
        // function is duplicated for each element type.
        let tensor = self.tensor.as_dyn();
        let fmt_elem = |index: &[usize], f: &mut Formatter<'_>| {
            tensor.get(index).expect("index should be valid").fmt(f)
        };
        write_tensor(&self.opts, f, tensor.shape(), tensor.strides(), &fmt_elem)
    }
}

impl<S: Storage, L: Layout + Clone> Debug for TensorBase<S, L>
where
    S::Elem: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), Error> {
        write!(f, "{:?}", FormatTensor::new(self, FormatOptions::default()))
    }
}

#[cfg(test)]
mod tests {
    use rten_testing::TestCases;

    use super::{FormatOptions, FormatTensor};
    use crate::Tensor;
    use crate::prelude::*;

    #[test]
    fn test_debug() {
        #[derive(Clone, Debug)]
        struct Case<'a> {
            tensor: Tensor,
            opts: FormatOptions,
            expected: &'a str,
        }

        let cases = [
            // Scalar
            Case {
                tensor: Tensor::from(2.),
                opts: FormatOptions::default(),
                expected: "(2.0), shape=[], strides=[]",
            },
            // Small and large values
            Case {
                tensor: Tensor::from([1e-8, 1e-7]),
                opts: FormatOptions::default(),
                expected: "[1e-8, 1e-7], shape=[2], strides=[1]",
            },
            // Empty vector
            Case {
                tensor: Tensor::from([0.; 0]),
                opts: FormatOptions::default(),
                expected: "[], shape=[0], strides=[1]",
            },
            // Vector with length less than `max_columns`.
            Case {
                tensor: Tensor::from([1., 2., 3., 4.]),
                opts: FormatOptions {
                    max_columns: 5,
                    ..Default::default()
                },
                expected: "[1.0, 2.0, 3.0, 4.0], shape=[4], strides=[1]",
            },
            // Vector with length `max_columns`
            Case {
                tensor: Tensor::arange(1., 6., None),
                opts: FormatOptions {
                    max_columns: 5,
                    ..Default::default()
                },
                expected: "[1.0, 2.0, 3.0, 4.0, 5.0], shape=[5], strides=[1]",
            },
            // Vector with length `max_columns + 1`
            Case {
                tensor: Tensor::arange(1., 7., None),
                opts: FormatOptions {
                    // nb. max_columns is odd so the tail is longer
                    max_columns: 5,
                    ..Default::default()
                },
                expected: "[1.0, 2.0, ..., 4.0, 5.0, 6.0], shape=[6], strides=[1]",
            },
            // Vector with length `max_columns + N`
            Case {
                tensor: Tensor::arange(1., 22., None),
                opts: FormatOptions {
                    max_columns: 10,
                    ..Default::default()
                },
                expected: "[1.0, 2.0, 3.0, 4.0, 5.0, ..., 17.0, 18.0, 19.0, 20.0, 21.0], shape=[21], strides=[1]",
            },
            // Matrix
            Case {
                tensor: Tensor::from([[1., 2.], [3., 4.]]),
                opts: FormatOptions::default(),
                expected: "
[[1.0, 2.0],
 [3.0, 4.0]], shape=[2, 2], strides=[2, 1]"
                    .trim(),
            },
            // Transposed matrix
            Case {
                tensor: {
                    let mut x = Tensor::from([[1., 2.], [3., 4.]]);
                    x.transpose();
                    x
                },
                opts: FormatOptions::default(),
                expected: "
[[1.0, 3.0],
 [2.0, 4.0]], shape=[2, 2], strides=[1, 2]"
                    .trim(),
            },
            // Tensor with multiple outer dimensions
            Case {
                tensor: Tensor::arange(1., 9., None).into_shape([2, 2, 1, 2].as_slice()),
                opts: FormatOptions::default(),
                expected: "
[[[[1.0, 2.0]],

  [[3.0, 4.0]],

  [[5.0, 6.0]],

  [[7.0, 8.0]]]], shape=[2, 2, 1, 2], strides=[4, 2, 2, 1]"
                    .trim(),
            },
            // Matrix with elided rows
            Case {
                tensor: Tensor::from([[1., 2.], [3., 4.], [5., 6.]]),
                opts: FormatOptions {
                    max_rows: 2,
                    ..Default::default()
                },
                expected: "
[[1.0, 2.0],
 [3.0, 4.0],
 ...], shape=[3, 2], strides=[2, 1]"
                    .trim(),
            },
            // 3D
            Case {
                tensor: Tensor::from([[[1., 2.], [3., 4.]]]),
                opts: FormatOptions::default(),
                expected: "
[[[1.0, 2.0],
  [3.0, 4.0]]], shape=[1, 2, 2], strides=[4, 2, 1]"
                    .trim(),
            },
            // 3D
            Case {
                tensor: Tensor::from([
                    [[1., 2.], [3., 4.]],
                    [[1., 2.], [3., 4.]],
                    [[1., 2.], [3., 4.]],
                ]),
                opts: FormatOptions {
                    max_matrices: 2,
                    ..Default::default()
                },
                expected: "
[[[1.0, 2.0],
  [3.0, 4.0]],

 [[1.0, 2.0],
  [3.0, 4.0]]

 ...

], shape=[3, 2, 2], strides=[4, 2, 1]"
                    .trim(),
            },
            // 4D
            Case {
                tensor: Tensor::from([[[1., 2.], [3., 4.]]]).into_shape([1, 1, 2, 2].as_slice()),
                opts: FormatOptions::default(),
                expected: "
[[[[1.0, 2.0],
   [3.0, 4.0]]]], shape=[1, 1, 2, 2], strides=[4, 4, 2, 1]"
                    .trim(),
            },
        ];

        cases.test_each_clone(|case| {
            let debug_str = format!("{:?}", FormatTensor::new(&case.tensor, case.opts));
            assert_eq!(debug_str, case.expected);
        })
    }
}
