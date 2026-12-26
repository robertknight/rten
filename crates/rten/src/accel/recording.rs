//! Shared parts of accelerators which record operators and compile them into programs.

use std::ops::Range;
use std::sync::Mutex;

use rten_tensor::TensorView;
use rten_tensor::layout::is_valid_permutation;
use rten_tensor::prelude::*;
use rustc_hash::FxHashMap;

use super::support::{OpSupport, promote_light_ops};
use super::{RunOpError, debug_enabled};
use crate::graph::{Graph, NodeId, OperatorNode};
use crate::operator::Operator;
use crate::ops;
use crate::ops::slice::slice_ranges;
use crate::ops::split::SplitSizes;
use crate::ops::transform_inputs::TransformInputs;
use crate::value::ValueView;

/// Maximum number of compiled programs to keep for each graph.
///
/// This must be at least the number of programs used by each run of the graph, otherwise
/// every run has to compile them all again. For example CLIP ViT-B/32 uses 28 with the ANE
/// backend, because of operators which are not supported yet. The system limits the total
/// number of ANE programs for a process to about 128.
pub const MAX_PROGRAMS: usize = 64;

/// Maximum number of ranges to split an input into for a `Gather` operator.
const MAX_GATHER_RANGES: usize = 16;

/// Smallest positive half precision value.
pub const MIN_POSITIVE_F16: f32 = 1. / (1 << 24) as f32;

/// Largest finite half precision value.
pub const MAX_F16: f32 = 65504.;

pub type Result<T> = std::result::Result<T, RunOpError>;

pub fn unsupported<T>(reason: &'static str) -> Result<T> {
    Err(RunOpError::unsupported(reason))
}

/// Return true if all elements of a tensor are finite after converting them to half
/// precision.
pub fn fits_half_precision(value: &TensorView) -> bool {
    // This is used for all of a model's weights, so check whole chunks at a time to allow
    // the compiler to use SIMD.
    value.to_contiguous().data().chunks(1024).all(|chunk| {
        chunk
            .iter()
            .fold(true, |fits, x| fits & (x.abs() <= MAX_F16))
    })
}

/// Return the operators in a graph which an accelerator supports.
///
/// `check_op` returns an error if an operator is not supported. `name` is the accelerator's
/// name, for debug info.
pub fn supported_ops(
    graph: &Graph,
    name: &str,
    check_op: impl Fn(&OperatorNode) -> Result<OpSupport>,
) -> FxHashMap<NodeId, OpSupport> {
    let debug = debug_enabled();
    let mut ops = FxHashMap::default();
    for (op_id, node) in graph.iter() {
        let Some(op_node) = node.as_operator() else {
            continue;
        };
        match check_op(op_node) {
            Ok(support) => {
                ops.insert(op_id, support);
            }
            Err(err) if debug => {
                eprintln!("{name}: {} unsupported: {err}", op_node.operator().name());
            }
            Err(_) => {}
        }
    }
    promote_light_ops(graph, &mut ops, |support| support);
    ops
}

/// Compiled programs which are not in use.
pub struct ProgramCache<T> {
    /// The most recently used program is last.
    pub programs: Mutex<Vec<T>>,
}

impl<T> ProgramCache<T> {
    pub fn new() -> Self {
        ProgramCache {
            programs: Mutex::new(Vec::new()),
        }
    }

    /// Remove and return a program for which `matches` returns true.
    pub fn take(&self, matches: impl Fn(&T) -> bool) -> Option<T> {
        let mut programs = self.programs.lock().unwrap();
        let index = programs.iter().position(matches)?;
        Some(programs.remove(index))
    }

    /// Make a program available to use again.
    pub fn put(&self, program: T) {
        let mut programs = self.programs.lock().unwrap();
        programs.push(program);
        let removed = (programs.len() > MAX_PROGRAMS).then(|| programs.remove(0));
        // Release the lock before unloading the program.
        drop(programs);
        drop(removed);
    }
}

/// An operator, after separating it from transformations of its inputs.
pub struct UnwrappedOp<'a> {
    pub op: &'a dyn Operator,

    /// Index and permutation of each input which is permuted, in the order that they are
    /// applied. Dimensions are reversed if the permutation is `None`.
    pub perms: Vec<(usize, Option<&'a [usize]>)>,
}

impl<'a> UnwrappedOp<'a> {
    pub fn new(mut op: &'a dyn Operator) -> Self {
        let mut perms = Vec::new();
        while let Some(transform) = op.downcast_ref::<TransformInputs>() {
            perms.extend(transform.permutations());
            op = transform.inner();
        }
        UnwrappedOp { op, perms }
    }

    pub fn is_matmul(&self) -> bool {
        self.op.downcast_ref::<ops::MatMul>().is_some()
            || self.op.downcast_ref::<ops::FusedMatMul>().is_some()
    }
}

#[derive(Copy, Clone, PartialEq)]
pub enum ReduceKind {
    L2,
    Max,
    Mean,
    Min,
    Sum,
}

/// A reduction over some of an input's dimensions.
pub struct Reduce<'a> {
    pub kind: ReduceKind,
    axes: Option<&'a [i32]>,
    pub keep_dims: bool,
    noop_with_empty_axes: bool,
}

pub fn reduce_op(op: &dyn Operator) -> Option<Reduce<'_>> {
    macro_rules! reduce {
        ($op:ty, $kind:expr) => {
            if let Some(op) = op.downcast_ref::<$op>() {
                return Some(Reduce {
                    kind: $kind,
                    axes: op.axes.as_deref(),
                    keep_dims: op.keep_dims,
                    noop_with_empty_axes: op.noop_with_empty_axes,
                });
            }
        };
    }
    reduce!(ops::ReduceL2, ReduceKind::L2);
    reduce!(ops::ReduceMax, ReduceKind::Max);
    reduce!(ops::ReduceMean, ReduceKind::Mean);
    reduce!(ops::ReduceMin, ReduceKind::Min);
    reduce!(ops::ReduceSum, ReduceKind::Sum);
    None
}

/// Return the order of dimensions for a transpose. They are reversed if `perm` is `None`.
pub fn resolve_perm(ndim: usize, perm: Option<&[usize]>) -> Result<Vec<usize>> {
    let perm = perm.map_or_else(|| (0..ndim).rev().collect(), |perm| perm.to_vec());
    if !is_valid_permutation(ndim, &perm) {
        return unsupported("invalid permutation");
    }
    Ok(perm)
}

/// Return the shape after concatenating `xs`, which must not be empty.
pub fn concat_shape(xs: &[impl Shaped], axis: usize) -> Result<Vec<usize>> {
    let mut shape = xs[0].shape().to_vec();
    shape[axis] = 0;
    for x in xs {
        let compatible = x.shape().len() == shape.len()
            && (0..shape.len()).all(|dim| dim == axis || x.shape()[dim] == shape[dim]);
        if !compatible {
            return unsupported("incompatible shapes");
        }
        shape[axis] += x.shape()[axis];
    }
    Ok(shape)
}

/// Return the shape after selecting a range from each dimension, with a given step.
pub fn sliced_shape(ranges: &[(Range<usize>, usize)]) -> Result<Vec<usize>> {
    let shape: Vec<usize> = ranges
        .iter()
        .map(|(range, step)| range.len().div_ceil(*step))
        .collect();
    if shape.contains(&0) {
        return unsupported("output is empty");
    }
    Ok(shape)
}

/// A value in a program.
pub trait Shaped {
    fn shape(&self) -> &[usize];
}

/// Adds an operator to a program.
///
/// Backends implement a few operations. The default methods use these to implement operators
/// which select or rearrange elements.
pub trait RecordOp {
    type Var: Shaped + Clone;

    fn op_node(&self) -> &OperatorNode;

    /// Return the value of an input, if it is in the CPU's memory.
    fn host_value(&self, id: NodeId) -> Option<ValueView<'_>>;

    /// Return an input which contains floats, after transforming it.
    fn float(&mut self, index: usize) -> Result<Self::Var>;

    /// Change the shape of `x` without changing the order of its elements.
    fn set_shape(&mut self, x: &Self::Var, shape: &[usize]) -> Result<Self::Var>;

    /// Concatenate `xs`, which must not be empty.
    fn concat_vars(&mut self, xs: &[Self::Var], axis: usize) -> Result<Self::Var>;

    /// Add `value` before and after each dimension of `x`.
    ///
    /// `pads` contains the start and end padding for each dimension.
    fn pad_constant(
        &mut self,
        x: &Self::Var,
        pads: &[(usize, usize)],
        value: f32,
    ) -> Result<Self::Var>;

    /// Select elements from each dimension of `x`.
    ///
    /// `ranges` contains the range and step for each dimension. The ranges must be in
    /// bounds.
    fn slice_ranges(
        &mut self,
        x: &Self::Var,
        ranges: &[(Range<usize>, usize)],
    ) -> Result<Self::Var>;

    fn input_id(&self, index: usize) -> Option<NodeId> {
        self.op_node().input_ids().get(index).copied().flatten()
    }

    /// Return the value of an optional input which contains one float.
    fn scalar(&self, index: usize, default: f32) -> Result<f32> {
        let Some(id) = self.input_id(index) else {
            return Ok(default);
        };
        match self.host_value(id) {
            Some(ValueView::FloatTensor(value)) if value.len() == 1 => {
                Ok(value.iter().copied().next().unwrap_or(default))
            }
            _ => unsupported("expected scalar"),
        }
    }

    /// Return an input which is a vector of integers.
    fn ints(&self, index: usize) -> Result<Vec<i32>> {
        match self.input_id(index).and_then(|id| self.host_value(id)) {
            Some(ValueView::Int32Tensor(value)) if value.ndim() == 1 => Ok(value.to_vec()),
            _ => unsupported("expected integer vector"),
        }
    }

    fn optional_ints(&self, index: usize) -> Result<Option<Vec<i32>>> {
        self.input_id(index).map(|_| self.ints(index)).transpose()
    }

    /// Return the axes for a reduction of an input with `ndim` dimensions.
    fn reduced_axes(&self, op: &Reduce, ndim: usize) -> Result<Vec<usize>> {
        if op.noop_with_empty_axes {
            return unsupported("`noop_with_empty_axes` is not supported");
        }
        let axes = match (self.optional_ints(1)?, op.axes) {
            (Some(axes), _) => ops::resolve_axes(ndim, axes.iter())?.to_vec(),
            (None, Some(axes)) => ops::resolve_axes(ndim, axes.iter())?.to_vec(),
            (None, None) => Vec::new(),
        };
        Ok(if axes.is_empty() {
            (0..ndim).collect()
        } else {
            axes
        })
    }

    /// Select several ranges from one dimension of `x`.
    fn select_ranges(
        &mut self,
        x: &Self::Var,
        axis: usize,
        selected: impl IntoIterator<Item = Range<usize>>,
    ) -> Result<Vec<Self::Var>> {
        let mut ranges: Vec<_> = x.shape().iter().map(|size| (0..*size, 1)).collect();
        selected
            .into_iter()
            .map(|range| {
                ranges[axis].0 = range;
                self.slice_ranges(x, &ranges)
            })
            .collect()
    }

    fn gather(&mut self, op: &ops::Gather) -> Result<Self::Var> {
        let x = self.float(0)?;
        let axis = ops::resolve_axis(x.shape().len(), op.axis)?;
        let size = x.shape()[axis];
        let mut shape = x.shape().to_vec();

        // Slice each range of consecutive indices. The ANE doesn't support selecting
        // arbitrary elements.
        let mut selected: Vec<Range<usize>> = Vec::new();
        {
            let indices = match self.input_id(1).and_then(|id| self.host_value(id)) {
                Some(ValueView::Int32Tensor(indices)) => indices,
                _ => return unsupported("expected integer indices"),
            };
            shape.splice(axis..axis + 1, indices.shape().iter().copied());
            for index in indices.iter() {
                let index = ops::resolve_axis(size, *index as isize)?;
                match selected.last_mut() {
                    Some(range) if range.end == index => range.end += 1,
                    _ => selected.push(index..index + 1),
                }
                if selected.len() > MAX_GATHER_RANGES {
                    return unsupported("too many ranges of indices");
                }
            }
        }
        let slices = self.select_ranges(&x, axis, selected)?;
        let result = match slices.as_slice() {
            [] => return unsupported("output is empty"),
            [slice] => slice.clone(),
            _ => self.concat_vars(&slices, axis)?,
        };
        self.set_shape(&result, &shape)
    }

    fn pad(&mut self, op: &ops::Pad) -> Result<Self::Var> {
        if !matches!(op.mode, ops::PadMode::Constant) || self.input_id(3).is_some() {
            return unsupported("padding mode is not supported");
        }
        let x = self.float(0)?;
        let padding = self.ints(1)?;
        if padding.len() != x.shape().len() * 2 {
            return unsupported("invalid padding length");
        }
        let (starts, ends) = padding.split_at(x.shape().len());
        let mut pads = Vec::new();
        for (start, end) in starts.iter().zip(ends) {
            let (Ok(start), Ok(end)) = (usize::try_from(*start), usize::try_from(*end)) else {
                return unsupported("negative padding is not supported");
            };
            pads.push((start, end));
        }
        let value = self.scalar(2, 0.)?;
        self.pad_constant(&x, &pads, value)
    }

    fn squeeze(&mut self) -> Result<Self::Var> {
        let x = self.float(0)?;
        let axes = match self.optional_ints(1)? {
            Some(axes) => ops::resolve_axes(x.shape().len(), axes.iter())?.to_vec(),
            None => (0..x.shape().len())
                .filter(|dim| x.shape()[*dim] == 1)
                .collect(),
        };
        if axes.iter().any(|axis| x.shape()[*axis] != 1) {
            return unsupported("axis doesn't have a size of one");
        }
        let shape: Vec<usize> = (0..x.shape().len())
            .filter(|dim| !axes.contains(dim))
            .map(|dim| x.shape()[dim])
            .collect();
        self.set_shape(&x, &shape)
    }

    fn unsqueeze(&mut self) -> Result<Self::Var> {
        let x = self.float(0)?;
        let axes = self.ints(1)?;
        let resolved = ops::resolve_axes(x.shape().len() + axes.len(), axes.iter())?;
        if resolved.len() != axes.len() {
            return unsupported("axes are not unique");
        }
        let mut shape = x.shape().to_vec();
        for axis in resolved {
            shape.insert(axis, 1);
        }
        self.set_shape(&x, &shape)
    }

    fn concat(&mut self, op: &ops::Concat) -> Result<Self::Var> {
        let xs = (0..self.op_node().input_ids().len())
            .map(|index| self.float(index))
            .collect::<Result<Vec<_>>>()?;
        let Some(first) = xs.first() else {
            return unsupported("missing input");
        };
        let axis = ops::resolve_axis(first.shape().len(), op.axis)?;
        self.concat_vars(&xs, axis)
    }

    fn slice(&mut self) -> Result<Self::Var> {
        let x = self.float(0)?;
        let (starts, ends) = (self.ints(1)?, self.ints(2)?);
        let (axes, steps) = (self.optional_ints(3)?, self.optional_ints(4)?);
        let ranges = slice_ranges(
            x.shape(),
            &starts.as_slice().into(),
            &ends.as_slice().into(),
            axes.as_ref().map(|axes| axes.as_slice().into()).as_ref(),
            steps.as_ref().map(|steps| steps.as_slice().into()).as_ref(),
        )?;
        let ranges = ranges
            .into_iter()
            .zip(x.shape())
            .map(|(range, size)| match usize::try_from(range.step()) {
                Ok(step) => Ok((range.resolve_clamped(*size), step)),
                Err(_) => unsupported("negative steps are not supported"),
            })
            .collect::<Result<Vec<_>>>()?;
        self.slice_ranges(&x, &ranges)
    }

    fn split(&mut self, op: &ops::Split) -> Result<Vec<Self::Var>> {
        let n_outputs = self.op_node().output_ids().len();
        if op
            .num_outputs
            .is_some_and(|num_outputs| num_outputs as usize != n_outputs)
        {
            return unsupported("some outputs are unused");
        }
        let x = self.float(0)?;
        let axis = ops::resolve_axis(x.shape().len(), op.axis)?;
        let sizes = self.optional_ints(1)?;
        let sizes = match &sizes {
            Some(sizes) => SplitSizes::from(sizes.as_slice()),
            None => SplitSizes::NumSplits(n_outputs as u32),
        };
        let ranges = sizes.get_ranges(x.shape(), axis)?;
        if ranges.len() < n_outputs {
            return unsupported("too few split sizes");
        }
        self.select_ranges(&x, axis, ranges.into_iter().take(n_outputs))
    }
}
