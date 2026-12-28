//! Sizes and strides that are calculated from a kernel's parameters.

use std::ops::{Add, Mul};

use crate::ir::Param;

/// Name of the parameter used for [`Size::LAUNCH`].
const LAUNCH: &str = "<launch>";

/// Maximum number of products in a [`Size`].
const MAX_TERMS: usize = 2;

/// Maximum number of parameters in each product.
const MAX_FACTORS: usize = 6;

/// The product of a constant and some parameters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Term {
    pub constant: u32,

    /// Parameters, followed by `None` for unused entries.
    params: [Option<Param>; MAX_FACTORS],
}

impl Term {
    pub fn params(&self) -> impl Iterator<Item = Param> + '_ {
        self.params.iter().flatten().copied()
    }
}

/// A size or stride which is a sum of products of parameters and constants.
///
/// These are created by adding and multiplying [`Param`]s, for example `rows * cols`. Launches
/// fail if a size doesn't fit in a `u32`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Size {
    first: Term,
    rest: [Option<Term>; MAX_TERMS - 1],
}

impl Size {
    /// A dimension of a grid whose size is given by the launch, instead of parameters.
    ///
    /// This can only be used in the shape of a grid, for the first two dimensions and the last
    /// one.
    pub const LAUNCH: Size = Size {
        first: Term {
            constant: 1,
            params: [
                Some(Param {
                    name: LAUNCH,
                    index: None,
                }),
                None,
                None,
                None,
                None,
                None,
            ],
        },
        rest: [None; MAX_TERMS - 1],
    };

    fn from_term(first: Term) -> Size {
        Size {
            first,
            rest: [None; MAX_TERMS - 1],
        }
    }

    /// Return the products whose sum is this size.
    pub(crate) fn terms(&self) -> impl Iterator<Item = Term> + '_ {
        std::iter::once(self.first).chain(self.rest.iter().flatten().copied())
    }

    /// Return the parameters that this is calculated from.
    fn params(&self) -> impl Iterator<Item = Param> + '_ {
        let params: Vec<_> = self.terms().flat_map(|term| term.params).collect();
        params.into_iter().flatten()
    }

    /// Return the value if it doesn't depend on parameters.
    pub(crate) fn as_constant(&self) -> Option<u32> {
        let is_constant = self.params().next().is_none();
        is_constant.then(|| self.terms().map(|term| term.constant).sum())
    }

    /// Return true if this depends on the size of the launch.
    pub(crate) fn is_launch(&self) -> bool {
        self.params().any(|param| param.name == LAUNCH)
    }

    /// Return the size of dimension `dim` if this is [`LAUNCH`](Self::LAUNCH), or this
    /// size otherwise.
    pub(crate) fn for_dim(self, dim: usize) -> Size {
        if self == Self::LAUNCH {
            Self::from(launch_param(dim))
        } else {
            self
        }
    }

    /// Return this if it can be calculated in a kernel. Panics otherwise.
    pub(crate) fn known(self) -> Size {
        assert!(
            !self.is_launch(),
            "the size of the launch can only be used in the shape of a grid"
        );
        self
    }

    /// Return the value, given a function which returns the value of a parameter.
    pub(crate) fn eval(&self, get: impl Fn(Param) -> Result<u32, String>) -> Result<u32, String> {
        const ERROR: &str = "size is too large";
        let mut sum = 0u32;
        for term in self.terms() {
            let mut product = Some(term.constant);
            // Continue after an overflow in case another factor is zero.
            for param in term.params() {
                let value = get(param)?;
                product = match value {
                    0 => Some(0),
                    _ => product.and_then(|product| product.checked_mul(value)),
                };
            }
            sum = product
                .and_then(|product| sum.checked_add(product))
                .ok_or(ERROR)?;
        }
        Ok(sum)
    }

    /// Return an expression for this, given a function which returns one for a parameter.
    pub(crate) fn write(&self, write_param: impl Fn(Param) -> String) -> String {
        let terms: Vec<_> = self
            .terms()
            .map(|term| {
                let mut factors: Vec<_> = term.params().map(&write_param).collect();
                if term.constant != 1 || factors.is_empty() {
                    factors.push(format!("{}u", term.constant));
                }
                factors.join(" * ")
            })
            .collect();
        let sum = terms.join(" + ");
        if sum.contains(' ') {
            format!("({sum})")
        } else {
            sum
        }
    }
}

/// Return the parameter which contains the size of a dimension of the launch.
pub(crate) fn launch_param(dim: usize) -> Param {
    Param {
        name: LAUNCH,
        index: Some(dim),
    }
}

impl From<u32> for Size {
    fn from(constant: u32) -> Size {
        Size::from_term(Term {
            constant,
            params: [None; MAX_FACTORS],
        })
    }
}

impl From<Param> for Size {
    fn from(param: Param) -> Size {
        let mut params = [None; MAX_FACTORS];
        params[0] = Some(param);
        Size::from_term(Term {
            constant: 1,
            params,
        })
    }
}

impl<T: Into<Size>> Mul<T> for Size {
    type Output = Size;

    /// Panics if there are too many parameters.
    fn mul(self, other: T) -> Size {
        let other = other.into();
        let mut product: Option<Size> = None;
        for x in self.terms() {
            for y in other.terms() {
                let mut term = Term {
                    constant: x.constant.checked_mul(y.constant).expect("size overflow"),
                    params: [None; MAX_FACTORS],
                };
                for (i, param) in x.params().chain(y.params()).enumerate() {
                    assert!(i < MAX_FACTORS, "size has too many factors");
                    term.params[i] = Some(param);
                }
                let term = Size::from_term(term);
                product = Some(product.map_or(term, |sum| sum + term));
            }
        }
        product.unwrap()
    }
}

impl<T: Into<Size>> Add<T> for Size {
    type Output = Size;

    /// Panics if there are too many terms.
    fn add(mut self, other: T) -> Size {
        for term in other.into().terms() {
            let unused = self.rest.iter_mut().find(|entry| entry.is_none());
            *unused.expect("size has too many terms") = Some(term);
        }
        self
    }
}

impl<T: Into<Size>> Mul<T> for Param {
    type Output = Size;

    fn mul(self, other: T) -> Size {
        Size::from(self) * other
    }
}

impl<T: Into<Size>> Add<T> for Param {
    type Output = Size;

    fn add(self, other: T) -> Size {
        Size::from(self) + other
    }
}

#[cfg(test)]
mod tests {
    use super::Size;
    use crate::Param;

    #[test]
    fn test_size() {
        let [a, b] = ["a", "b"].map(|name| Param { name, index: None });
        struct Case {
            size: Size,
            values: [u32; 2],
            expected: Option<u32>,
            source: &'static str,
        }
        let cases = [
            Case {
                size: a.into(),
                values: [3, 5],
                expected: Some(3),
                source: "a",
            },
            Case {
                size: 4.into(),
                values: [3, 5],
                expected: Some(4),
                source: "4u",
            },
            Case {
                size: (a * b + 2) * 3,
                values: [3, 5],
                expected: Some(51),
                source: "(a * b * 3u + 6u)",
            },
            Case {
                size: a * a * b,
                values: [1 << 16, 5],
                expected: None,
                source: "(a * a * b)",
            },
            Case {
                size: a * a * b,
                values: [1 << 16, 0],
                expected: Some(0),
                source: "(a * a * b)",
            },
        ];
        for Case {
            size,
            values,
            expected,
            source,
        } in cases
        {
            let get = |param: Param| Ok(values[(param.name == "b") as usize]);
            assert_eq!(size.eval(get).ok(), expected);
            assert_eq!(size.write(|param| param.name.to_string()), source);
        }
    }
}
