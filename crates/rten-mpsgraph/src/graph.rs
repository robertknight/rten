//! Descriptions of graphs, which can be compared cheaply.

/// An operation with one output, or a source of data.
///
/// The shape of the output is specified by [`Graph::op`]. Compiling a graph fails if this
/// differs from the shape that MPSGraph infers.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// An input of the graph. Use [`Graph::input`] to add these.
    Input,

    /// A constant tensor. The value is the key to pass to the function which returns weights.
    Weight(u32),

    /// A constant which is broadcast to the output shape.
    Scalar(f32),

    Unary(UnaryOp),
    LeakyRelu {
        alpha: f32,
    },
    Binary(BinaryOp),
    Softmax {
        axis: usize,
    },
    /// Combine values along some axes, which are kept with a size of one.
    Reduce {
        kind: ReduceOp,
        axes: Vec<usize>,
    },
    MatMul,

    /// Convolution of an NCHW input with an OIHW kernel.
    Conv(ConvParams),

    /// Transposed convolution of an NCHW input. The kernel's first dimension is the number
    /// of input channels.
    ConvTranspose(ConvParams),

    /// Pooling of an NCHW input.
    Pool(PoolParams),

    /// Resize the last two dimensions of an NCHW input.
    Resize {
        mode: ResizeMode,
        /// Sample at the center of each pixel rather than the top left corner.
        half_pixel: bool,
        align_corners: bool,
    },

    Reshape,
    Transpose {
        perm: Vec<usize>,
    },
    Broadcast,
    Concat {
        axis: usize,
    },
    Slice {
        starts: Vec<usize>,
        ends: Vec<usize>,
        steps: Vec<usize>,
    },
    Pad {
        starts: Vec<usize>,
        ends: Vec<usize>,
        value: f32,
    },

    /// Gated recurrent unit, which applies the reset gate after the recurrent weights.
    ///
    /// With `H` hidden units and `D` directions, the inputs are:
    ///
    /// - Input sequence, with shape `[steps, batch, input_size]`
    /// - Recurrent weights, `[3H, H]` or `[2, 3H, H]`
    /// - Input weights, `[D * 3H, input_size]`
    /// - Bias, `[D * 3H]`
    /// - Bias which is added before applying the reset gate, `[D * H]`
    /// - Optional initial state, `[batch, D * H]`
    ///
    /// The output has shape `[steps, batch, D * H]`.
    Gru(GruDirection),
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum UnaryOp {
    Abs,
    Ceil,
    Cos,
    Erf,
    Exp,
    Floor,
    Log,
    Neg,
    Reciprocal,
    Relu,
    Sigmoid,
    Sin,
    Sqrt,
    Square,
    Tanh,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum BinaryOp {
    Add,
    Div,
    Max,
    Min,
    Mul,
    Pow,
    Sub,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ReduceOp {
    Max,
    Mean,
    Min,
    Sum,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ResizeMode {
    Nearest,
    Bilinear,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum GruDirection {
    Forward,
    Reverse,
    Bidirectional,
}

/// Parameters of a 2D convolution.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvParams {
    pub strides: [usize; 2],
    pub dilations: [usize; 2],

    /// Padding in the order top, left, bottom, right.
    pub pads: [usize; 4],
    pub groups: usize,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PoolKind {
    Average { include_padding: bool },
    Max,
}

/// Parameters of a 2D pooling operation.
#[derive(Clone, Debug, PartialEq)]
pub struct PoolParams {
    pub kind: PoolKind,
    pub kernel: [usize; 2],
    pub strides: [usize; 2],

    /// Padding in the order top, left, bottom, right.
    pub pads: [usize; 4],
}

/// A tensor in a [`Graph`].
#[derive(Clone, Debug, PartialEq)]
pub struct Var {
    index: usize,
    shape: Vec<usize>,
}

impl Var {
    /// Return the size of each dimension.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Return the number of elements.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Return true if there are no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn from_parts(index: usize, shape: &[usize]) -> Var {
        Var {
            index,
            shape: shape.to_vec(),
        }
    }

    pub(crate) fn index(&self) -> usize {
        self.index
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Node {
    pub op: Op,
    pub inputs: Vec<usize>,
    pub shape: Vec<usize>,
}

/// A list of operations, in the order that they are run.
///
/// Values are floats, and shapes are fixed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Graph {
    nodes: Vec<Node>,
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an input. Inputs are passed to the compiled graph in the order they are added.
    pub fn input(&mut self, shape: &[usize]) -> Var {
        self.op(Op::Input, &[], shape)
    }

    /// Add an operation whose output has a size of `shape`.
    ///
    /// Panics if `inputs` contains a value from a different graph which has more nodes.
    pub fn op(&mut self, op: Op, inputs: &[&Var], shape: &[usize]) -> Var {
        let index = self.nodes.len();
        assert!(inputs.iter().all(|input| input.index < index));
        self.nodes.push(Node {
            op,
            inputs: inputs.iter().map(|input| input.index).collect(),
            shape: shape.to_vec(),
        });
        Var::from_parts(index, shape)
    }

    /// Return the number of nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Return true if the graph has no nodes.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Remove all except the first `len` nodes.
    pub fn truncate(&mut self, len: usize) {
        self.nodes.truncate(len);
    }

    pub(crate) fn nodes(&self) -> &[Node] {
        &self.nodes
    }
}
