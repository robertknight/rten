use std::error::Error;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};

use rten_base::bit_set::BitSet;
use rten_tensor::prelude::*;
use rten_tensor::rng::XorShiftRng;
use rten_tensor::test_util::{expect_equal, expect_equal_with_tolerance};
use rten_tensor::{Tensor, TensorView};
use rten_testing::TestCases;

use smallvec::{SmallVec, smallvec};

use super::{CachedPlan, CaptureEnv, PlanOptions};
use crate::graph::{
    Dimension, DuplicateNodeName, Graph, Node, NodeId, RunError, RunErrorKind, RunOptions,
    TypedConstant,
};
use crate::infer_shapes::InferShapes;
use crate::operator::{
    InPlaceInputs, IntoOpResult, OpError, OpRunContext, Operator, OutputList, OutputMask,
    OutputTypeList, OutputTypesContext, PrepackedInput, SubgraphOperator,
};
use crate::ops::{Add, Concat, Conv, Identity, If, MatMul, MatMulInteger, Mul, Relu, Shape};
use crate::timing::Profiler;
use crate::value::{DataType, Value, ValueType, ValueView};
use crate::weight_cache::{PrepackKey, WeightCache};

mod accelerator;

#[derive(Clone, Debug, Default)]
struct Metrics {
    run_count: u32,
    run_in_place_count: u32,
}

/// Operator adapter that wraps an underlying operator in order to track
/// uses of it.
#[derive(Debug)]
struct TrackUsage<Op: Operator> {
    inner: Op,
    metrics: Arc<Mutex<Metrics>>,
}

impl<Op: Operator> TrackUsage<Op> {
    /// Construct a new adapter that wraps `inner`.
    fn new(inner: Op) -> Self {
        TrackUsage {
            inner,
            metrics: Default::default(),
        }
    }

    /// Return a shared reference to the operator's usage counters.
    fn metrics(&self) -> Arc<Mutex<Metrics>> {
        self.metrics.clone()
    }
}

impl<Op: Operator> Operator for TrackUsage<Op> {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        self.inner.in_place_inputs()
    }

    fn is_commutative(&self) -> bool {
        self.inner.is_commutative()
    }

    fn is_associative(&self) -> bool {
        self.inner.is_associative()
    }

    fn max_inputs(&self) -> Option<usize> {
        self.inner.max_inputs()
    }

    fn max_outputs(&self) -> Option<usize> {
        self.inner.max_outputs()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        self.inner.output_types(_ctx)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        {
            let mut m = self.metrics.lock().unwrap();
            m.run_count += 1;
        }
        self.inner.run(ctx)
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        {
            let mut m = self.metrics.lock().unwrap();
            m.run_in_place_count += 1;
        }
        self.inner.run_in_place(in_place, ctx)
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        self.inner.as_infer_shapes()
    }
}

/// Operator that wraps a function.
///
/// Useful for tests that want to inspect operator inputs.
struct RunFn<F: Fn(&OpRunContext) -> Result<OutputList, OpError> + 'static> {
    run: F,
}

impl<F: Fn(&OpRunContext) -> Result<OutputList, OpError>> RunFn<F> {
    fn new(run: F) -> Self {
        Self { run }
    }
}

impl<F: Fn(&OpRunContext) -> Result<OutputList, OpError>> std::fmt::Debug for RunFn<F> {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(fmt, "RunFn")
    }
}

impl<F: Fn(&OpRunContext) -> Result<OutputList, OpError>> Operator for RunFn<F> {
    fn name(&self) -> &str {
        "RunFn"
    }

    fn max_inputs(&self) -> Option<usize> {
        None
    }

    fn max_outputs(&self) -> Option<usize> {
        None
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        None
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        (self.run)(ctx)
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        None
    }
}

// Test of a very simple graph with a typical structure (one input, one
// output, Conv + Relu operation).
#[test]
fn test_graph_run() -> Result<(), Box<dyn Error>> {
    let mut g = Graph::new();

    let weights = Tensor::from_data(
        &[1, 1, 3, 3],
        vec![
            0.3230, 0.7632, 0.4616, 0.8837, 0.5898, 0.3424, 0.2101, 0.7821, 0.6861,
        ],
    )
    .into_arc();
    let weights_id = g.add_constant(Some("weight"), weights).unwrap();
    let input_id = g.add_value(Some("input"), None, None).unwrap();

    let (_, conv_out) = g
        .add_simple_op(
            "conv",
            Conv {
                dilations: vec![1, 1],
                groups: 1,
                padding: [1, 1, 1, 1].into(),
                strides: vec![1, 1],
            },
            &[input_id, weights_id],
        )
        .unwrap();
    let (_, relu_out) = g.add_simple_op("relu", Relu {}, &[conv_out]).unwrap();

    let input = Tensor::from_data(
        &[1, 1, 3, 3],
        vec![
            0.5946, 0.8249, 0.0448, 0.9552, 0.2041, 0.2501, 0.2693, 0.1007, 0.8862,
        ],
    );

    let results = g
        .run(vec![(input_id, input.into())], &[relu_out], None, None)
        .unwrap();

    let expected = Tensor::from_data(
        &[1, 1, 3, 3],
        vec![
            1.5202, 1.5592, 0.9939, 1.7475, 2.6358, 1.3428, 1.0165, 1.1806, 0.8685,
        ],
    );
    assert_eq!(results.len(), 1);
    expect_equal_with_tolerance(
        &results[0].as_tensor_view().unwrap(),
        &expected.view(),
        1e-4,
        0.,
    )?;

    Ok(())
}

#[test]
fn test_op_node_trailing_unused_outputs() {
    let mut g = Graph::new();

    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let relu_out_id = g.add_value(Some("relu_out"), None, None).unwrap();

    g.add_op(
        Some("relu"),
        Arc::new(Relu {}),
        &[Some(input_id)],
        // Add operator with unused output IDs. When checking actual vs
        // expected outputs at runtime, these should be ignored.
        &[Some(relu_out_id), None, None],
    )
    .unwrap();

    g.run(
        vec![(input_id, Tensor::from(1.).into())],
        &[relu_out_id],
        None,
        None,
    )
    .unwrap();
}

#[test]
fn test_graph_node_debug_names() {
    let mut g = Graph::new();

    let weights = Tensor::from([0.3230]).into_arc();
    let weights_id = g.add_constant(Some("weights"), weights.clone()).unwrap();
    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let relu_out_id = g.add_value(Some("relu_out"), None, None).unwrap();
    let relu_op_id = g
        .add_op(
            Some("relu"),
            Arc::new(Relu {}),
            &[Some(input_id)],
            &[Some(relu_out_id)],
        )
        .unwrap();

    assert_eq!(g.node_name(weights_id), "weights");
    assert_eq!(g.node_name(input_id), "input");
    assert_eq!(g.node_name(relu_op_id), "relu");

    let anon_weights_id = g.add_constant(None, weights).unwrap();
    let anon_input_id = g.add_value(None, None, None).unwrap();
    let anon_out_id = g.add_value(None, None, None).unwrap();
    let anon_op_id = g
        .add_op(
            None,
            Arc::new(Relu {}),
            &[Some(input_id)],
            &[Some(anon_out_id)],
        )
        .unwrap();

    assert_eq!(
        g.node_name(anon_weights_id),
        format!("[ID: {}]", anon_weights_id)
    );
    assert_eq!(
        g.node_name(anon_input_id),
        format!("[ID: {}]", anon_input_id)
    );
    assert_eq!(g.node_name(anon_op_id), format!("[ID: {}]", anon_op_id));
}

#[test]
fn test_add_node_with_duplicate_name() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("x"), None, None).unwrap();
    let weights = Tensor::from([0.5]).into_arc();
    let expected_err = Err(DuplicateNodeName::new("x"));

    // Each node type shares the same namespace.
    assert_eq!(g.add_value(Some("x"), None, None), expected_err);
    assert_eq!(g.add_constant(Some("x"), weights.clone()), expected_err);
    let relu_out = g.add_value(Some("relu_out"), None, None).unwrap();
    assert_eq!(
        g.add_op(
            Some("x"),
            Arc::new(Relu {}),
            &[Some(input_id)],
            &[Some(relu_out)]
        ),
        expected_err
    );

    // A failed add leaves the existing node in place.
    assert_eq!(g.get_node_id("x"), Some(input_id));
    assert!(g.get_consumers(input_id).is_none_or(|ids| ids.is_empty()));

    // Anonymous nodes never conflict.
    let anon_a = g.add_constant(None, weights.clone()).unwrap();
    let anon_b = g.add_constant(None, weights).unwrap();
    assert_ne!(anon_a, anon_b);

    // The name can be reused after the node is removed.
    g.remove_nodes(&[input_id]);
    let new_id = g.add_value(Some("x"), None, None).unwrap();
    assert_eq!(g.get_node_id("x"), Some(new_id));
}

#[test]
fn test_graph_node_shapes() {
    let mut g = Graph::new();

    let weights = Tensor::from_data(&[1, 1, 2], vec![0.3230, 0.5]).into_arc();
    let weights_id = g.add_constant(Some("weights"), weights.clone()).unwrap();
    let input_id = g
        .add_value(
            Some("input"),
            Some(
                [
                    Dimension::Symbolic("batch".to_string()),
                    Dimension::Fixed(3),
                    Dimension::Fixed(5),
                    Dimension::Fixed(5),
                ]
                .to_vec(),
            ),
            None,
        )
        .unwrap();
    let (relu_op_id, _) = g.add_simple_op("relu", Relu {}, &[input_id]).unwrap();

    assert_eq!(
        g.get_node(weights_id).and_then(|n| n.shape()),
        Some([1, 1, 2].map(Dimension::Fixed).as_slice().into())
    );
    assert_eq!(
        g.get_node(input_id).and_then(|n| n.shape()),
        Some(
            [
                Dimension::Symbolic("batch".to_string()),
                Dimension::Fixed(3),
                Dimension::Fixed(5),
                Dimension::Fixed(5),
            ]
            .as_slice()
            .into()
        )
    );
    assert_eq!(g.get_node(relu_op_id).and_then(|n| n.shape()), None);
}

#[test]
fn test_graph_run_invalid_input() {
    #[derive(Debug)]
    struct Case {
        expected_shape: Option<Vec<Dimension>>,
        expected_dtype: Option<ValueType>,
        input: Value,
        expected_error: Option<&'static str>,
    }

    let cases = [
        // Input matches expected shape and dtype.
        Case {
            expected_shape: Some(vec![
                Dimension::Symbolic("N".to_string()),
                Dimension::Fixed(2),
            ]),
            expected_dtype: Some(ValueType::Tensor(DataType::Float)),
            input: Tensor::<f32>::zeros(&[3, 2]).into(),
            expected_error: None,
        },
        // Input node has no shape or dtype metadata.
        Case {
            expected_shape: None,
            expected_dtype: None,
            input: Tensor::<f32>::zeros(&[3]).into(),
            expected_error: None,
        },
        // Wrong dtype.
        Case {
            expected_shape: None,
            expected_dtype: Some(ValueType::Tensor(DataType::Float)),
            input: Tensor::<i32>::zeros(&[3, 2]).into(),
            expected_error: Some(
                "input \"input\" is invalid: expected type tensor(f32) but got tensor(i32)",
            ),
        },
        // Wrong rank.
        Case {
            expected_shape: Some(vec![
                Dimension::Symbolic("N".to_string()),
                Dimension::Fixed(2),
            ]),
            expected_dtype: None,
            input: Tensor::<f32>::zeros(&[3]).into(),
            expected_error: Some(
                "input \"input\" is invalid: expected tensor with 2 dims but got 1",
            ),
        },
        // Wrong size for fixed dimension.
        Case {
            expected_shape: Some(vec![
                Dimension::Symbolic("N".to_string()),
                Dimension::Fixed(2),
            ]),
            expected_dtype: None,
            input: Tensor::<f32>::zeros(&[3, 4]).into(),
            expected_error: Some(
                "input \"input\" is invalid: expected dim 1 to have size 2 but got 4",
            ),
        },
        // Dimension size exceeds i32::MAX.
        //
        // On 32-bit platforms such tensors exceed the layout size limit, so
        // cannot be created.
        #[cfg(target_pointer_width = "64")]
        Case {
            expected_shape: None,
            expected_dtype: None,
            input: Tensor::<f32>::zeros(&[0, 1 << 31]).into(),
            expected_error: Some(
                "input \"input\" is invalid: dimension size 2147483648 exceeds i32::MAX",
            ),
        },
        // Dimension size of a tensor in a sequence exceeds i32::MAX.
        #[cfg(target_pointer_width = "64")]
        Case {
            expected_shape: None,
            expected_dtype: None,
            input: crate::value::Sequence::from(vec![Tensor::<f32>::zeros(&[0, 1 << 31])]).into(),
            expected_error: Some(
                "input \"input\" is invalid: dimension size 2147483648 exceeds i32::MAX",
            ),
        },
    ];

    cases.test_each(|case| {
        let mut g = Graph::new();
        let input_id = g
            .add_value(
                Some("input"),
                case.expected_shape.clone(),
                case.expected_dtype,
            )
            .unwrap();
        let (_, op_out) = g.add_simple_op("relu", Relu {}, &[input_id]).unwrap();

        let result = g.run(
            vec![(input_id, case.input.as_view().into())],
            &[op_out],
            None,
            None,
        );

        match (&result, case.expected_error) {
            (Ok(_), None) => {}
            (Err(err), Some(expected_error)) => {
                assert_eq!(err.kind(), RunErrorKind::InvalidInput);
                assert_eq!(err.to_string(), expected_error);
            }
            (Ok(_), Some(_)) => panic!("expected run to fail"),
            (Err(err), None) => panic!("expected run to succeed but got error: {}", err),
        }
    })
}

#[test]
fn test_graph_value_dtype() {
    let mut g = Graph::new();
    for dtype in [
        DataType::Float,
        DataType::Int32,
        DataType::UInt8,
        DataType::Int8,
    ] {
        let input_id = g
            .add_value(None, None, Some(ValueType::Tensor(dtype)))
            .unwrap();
        let input_dtype = g.get_node(input_id).and_then(|n| n.dtype());
        assert_eq!(input_dtype, Some(ValueType::Tensor(dtype)));
    }
}

#[derive(Debug)]
struct AddOne {}
impl Operator for AddOne {
    fn name(&self) -> &str {
        "AddOne"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(1)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        None
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let input: TensorView<f32> = ctx.inputs().require_as(0)?;
        let output_data: Vec<f32> = input.iter().map(|x| x + 1.0).collect();
        Tensor::<f32>::from_data(input.shape(), output_data).into_op_result()
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        None
    }
}

#[test]
fn test_graph_planning_order() -> Result<(), Box<dyn Error>> {
    let mut g = Graph::new();

    let input_id = g.add_value(Some("input"), None, None).unwrap();

    let (_, op_a_out) = g.add_simple_op("op_a", AddOne {}, &[input_id]).unwrap();
    let (_, op_b_out) = g.add_simple_op("op_b", AddOne {}, &[op_a_out]).unwrap();

    // op_c has both op_a and op_b as inputs. Since op_b depends on op_a,
    // execution must run op_a, then op_b, then op_c.
    let (_, op_c_out) = g
        .add_simple_op("op_c", Concat { axis: 0 }, &[op_a_out, op_b_out])
        .unwrap();

    // op_d is the same as op_c, but input order is reversed
    let (_, op_d_out) = g
        .add_simple_op("op_d", Concat { axis: 0 }, &[op_b_out, op_a_out])
        .unwrap();

    let input = Tensor::from([1.]);

    let results = g
        .run(
            vec![(input_id, input.view().into())],
            &[op_c_out],
            None,
            None,
        )
        .unwrap();
    let expected = Tensor::from([2., 3.]);
    expect_equal(&results[0].as_tensor_view().unwrap(), &expected.view())?;

    let results = g
        .run(vec![(input_id, input.into())], &[op_d_out], None, None)
        .unwrap();
    let expected = Tensor::from([3., 2.]);
    expect_equal(&results[0].as_tensor_view().unwrap(), &expected.view())?;

    Ok(())
}

#[test]
fn test_runs_non_in_place_ops_first() -> Result<(), Box<dyn Error>> {
    let mut g = Graph::new();

    let input_a_id = g.add_value(Some("input_a"), None, None).unwrap();
    let input_b_id = g.add_value(Some("input_b"), None, None).unwrap();

    let (add_op, add_out) = g
        .add_simple_op("add", Add {}, &[input_a_id, input_b_id])
        .unwrap();
    let (shape_op, shape_out) = g
        .add_simple_op("shape", Shape::default(), &[input_a_id])
        .unwrap();

    // The execution plan could run operators in either order and produce
    // the correct output. Since the `Add` op has the _potential_ to run in
    // place (if the input is passed as an owned value) and the `Shape` op
    // does not, the Shape op should be run first.
    let plan = g.execution_plan(
        &[input_a_id, input_b_id],
        &[add_out, shape_out],
        PlanOptions::default(),
    )?;
    assert_eq!(plan, &[shape_op, add_op]);

    // Make sure the results are the same if the order of outputs is
    // swapped.
    let plan = g.execution_plan(
        &[input_a_id, input_b_id],
        &[shape_out, add_out],
        PlanOptions::default(),
    )?;
    assert_eq!(plan, &[shape_op, add_op]);

    Ok(())
}

// Perform a graph run where one of the outputs is also an input for other
// steps of the run.
#[test]
fn test_graph_intermediate_output() {
    let mut g = Graph::new();

    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let (_, op_a_out) = g.add_simple_op("op_a", AddOne {}, &[input_id]).unwrap();
    let (_, op_b_out) = g.add_simple_op("op_b", AddOne {}, &[op_a_out]).unwrap();

    let input = Tensor::from(0.);
    let results = g
        .run(
            vec![(input_id, input.into())],
            &[op_a_out, op_b_out],
            None,
            None,
        )
        .unwrap();
    assert_eq!(
        &results[0].as_tensor_view().unwrap(),
        &Tensor::from(1.).view()
    );
    assert_eq!(
        &results[1].as_tensor_view().unwrap(),
        &Tensor::from(2.).view()
    );
}

#[test]
fn test_graph_many_steps() -> Result<(), Box<dyn Error>> {
    let mut g = Graph::new();

    let input = Tensor::from([1., 2., 3., 4., 5.]);
    let input_id = g.add_value(Some("input"), None, None).unwrap();

    let mut prev_output = input_id;
    for _ in 0..100 {
        let next_output = g.add_value(None, None, None).unwrap();
        g.add_op(
            None,
            Arc::new(AddOne {}),
            &[Some(prev_output)],
            &[Some(next_output)],
        )
        .unwrap();
        prev_output = next_output;
    }

    let results = g
        .run(vec![(input_id, input.into())], &[prev_output], None, None)
        .unwrap();

    let expected = Tensor::from([101., 102., 103., 104., 105.]);
    expect_equal(&results[0].as_tensor_view().unwrap(), &expected.view())?;

    Ok(())
}

#[test]
fn test_noop_graph() -> Result<(), Box<dyn Error>> {
    let mut g = Graph::new();

    let input = Tensor::from([1., 2., 3., 4., 5.]);
    let input_id = g.add_value(Some("input"), None, None).unwrap();

    let results = g
        .run(
            vec![(input_id, input.view().into())],
            &[input_id],
            None,
            None,
        )
        .unwrap();

    expect_equal(&results[0].as_tensor_view().unwrap(), &input.view())?;

    Ok(())
}

#[test]
fn test_constant_graph() -> Result<(), Box<dyn Error>> {
    let mut g = Graph::new();

    let value = Tensor::from([1., 2., 3., 4., 5.]).into_arc();
    let const_id = g.add_constant(Some("weight"), value.clone()).unwrap();

    let results = g.run(vec![], &[const_id], None, None).unwrap();

    expect_equal(&results[0].as_tensor_view().unwrap(), &value.view())?;

    Ok(())
}

#[test]
fn test_typed_constant() {
    let mut g = Graph::new();
    let scalar_id = g.add_constant(None, Tensor::from(42.).into_arc()).unwrap();
    let vec_id = g
        .add_constant(None, Tensor::from([1, 2, 3]).into_arc())
        .unwrap();

    let scalar_node = match g.get_node(scalar_id) {
        Some(Node::Constant(c)) => Some(c),
        _ => None,
    }
    .unwrap();
    let vec_node = match g.get_node(vec_id) {
        Some(Node::Constant(c)) => Some(c),
        _ => None,
    }
    .unwrap();

    assert_eq!(scalar_node.as_scalar(), Some(42.0));
    assert_ne!(scalar_node.as_scalar(), Some(42));
    assert_eq!(vec_node.as_scalar(), None::<i32>);

    assert_eq!(vec_node.as_vector(), Some([1, 2, 3].as_slice()));
    assert_eq!(vec_node.as_scalar(), None::<f32>);
}

#[test]
fn test_total_params() {
    let mut g = Graph::new();
    g.add_constant(Some("floats"), Tensor::<f32>::zeros(&[10, 10]).into_arc())
        .unwrap();
    g.add_constant(Some("ints"), Tensor::<i32>::zeros(&[10, 10]).into_arc())
        .unwrap();

    let mut subgraph = Graph::new();
    subgraph
        .add_constant(
            Some("sg_floats"),
            Tensor::<f32>::zeros(&[10, 10]).into_arc(),
        )
        .unwrap();
    g.add_simple_op("Subgraph", Subgraph { graph: subgraph }, &[])
        .unwrap();

    assert_eq!(g.total_params(), 300);
}

#[test]
fn test_no_outputs() {
    let g = Graph::new();
    let results = g.run(vec![], &[], None, None).unwrap();
    assert_eq!(results.len(), 0);
}

#[test]
fn test_duplicate_inputs() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let input = Tensor::from([1.]);
    let err = g
        .run(
            vec![
                (input_id, input.view().into()),
                (input_id, input.view().into()),
            ],
            &[input_id],
            None,
            None,
        )
        .err()
        .unwrap();
    assert_eq!(err.kind(), RunErrorKind::PlanningError);
    assert_eq!(
        err.to_string(),
        "planning error: Inputs are not unique. Input \"input\" is duplicated."
    );
}

#[test]
fn test_duplicate_outputs() {
    let mut g = Graph::new();

    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let (_, op_a_out) = g.add_simple_op("op_a", AddOne {}, &[input_id]).unwrap();

    let input = Tensor::from([1.]);

    let err = g
        .run(
            vec![(input_id, input.into())],
            &[op_a_out, op_a_out],
            None,
            None,
        )
        .err()
        .unwrap();

    assert_eq!(err.kind(), RunErrorKind::PlanningError);
    assert_eq!(
        err.to_string(),
        "planning error: Outputs are not unique. Output \"op_a_out\" is duplicated."
    );
}

#[test]
fn test_no_source_for_output() {
    let mut g = Graph::new();
    let output_id = g.add_value(Some("output"), None, None).unwrap();
    let err = g.run(vec![], &[output_id], None, None).err().unwrap();
    assert_eq!(err.kind(), RunErrorKind::PlanningError);
    assert_eq!(
        err.to_string(),
        "planning error: Source node not found for output \"output\""
    );
}

#[test]
fn test_graph_input_as_output() -> Result<(), Box<dyn Error>> {
    // Graph with a value that is both an input and an output.
    let mut g = Graph::new();
    let val = g.add_value(Some("x"), None, None).unwrap();

    // A partial run with no inputs, as used for constant propagation, should
    // succeed and produce no values for the pass-through output.
    let partial_outs = g.partial_run(vec![], &[val], None)?;
    assert_eq!(partial_outs.len(), 0);

    // A full run providing the input should pass the value through.
    let input = Tensor::from([1., 2.]);
    let result = g.run(vec![(val, input.view().into())], &[val], None, None)?;
    assert_eq!(result, [Value::FloatTensor(input)]);

    Ok(())
}

#[test]
fn test_invalid_input_id() {
    let mut g = Graph::new();

    let (op_id, op_out) = g.add_simple_op("op", AddOne {}, &[]).unwrap();
    let input = Tensor::from([1.]);
    let invalid_id = NodeId::from_u32(1234);

    for wrong_input_id in [op_id, invalid_id] {
        let err = g
            .run(
                [(wrong_input_id, input.view().into())].into(),
                &[op_out],
                None,
                None,
            )
            .err()
            .unwrap();
        let name = g.node_name(wrong_input_id);
        assert_eq!(err.kind(), RunErrorKind::PlanningError);
        assert_eq!(
            err.to_string(),
            format!(
                "planning error: Input 0 (\"{}\") is not a value node in the graph.",
                name
            )
        );
    }
}

#[test]
fn test_invalid_output_id() {
    let mut g = Graph::new();

    let input_id = g.add_value(None, None, None).unwrap();
    let (op_id, _op_out) = g.add_simple_op("op", AddOne {}, &[input_id]).unwrap();
    let input = Tensor::from([1.]);
    let invalid_id = NodeId::from_u32(1234);

    for wrong_output_id in [op_id, invalid_id] {
        let err = g
            .run(
                [(input_id, input.view().into())].into(),
                &[wrong_output_id],
                None,
                None,
            )
            .err()
            .unwrap();
        let name = g.node_name(wrong_output_id);
        assert_eq!(err.kind(), RunErrorKind::PlanningError);
        assert_eq!(
            err.to_string(),
            format!(
                "planning error: Output 0 (\"{}\") is not a value node in the graph.",
                name
            )
        );
    }
}

#[test]
fn test_cycle() {
    let mut g = Graph::new();

    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let output_id = g.add_value(Some("output"), None, None).unwrap();

    // Add an operator which depends on its own output, creating a cycle.
    let _op_id = g
        .add_op(
            Some("identity_0"),
            Arc::new(Identity {}),
            &[Some(output_id)],
            &[Some(output_id)],
        )
        .unwrap();

    let input = Tensor::from([1.]);
    let err = g
        .run(
            [(input_id, input.view().into())].into(),
            &[output_id],
            None,
            None,
        )
        .err()
        .unwrap();

    assert_eq!(err.kind(), RunErrorKind::PlanningError);
    assert_eq!(
        err.to_string(),
        "planning error: Encountered cycle visiting dependency \"output\" of operator \"identity_0\"".to_string()
    );
}

#[test]
fn test_call_op_with_missing_input() {
    let mut g = Graph::new();

    // Call an operator with an input omitted by setting it to `None`,
    // as opposed to passing a shorter input list. This enables omitting
    // an input but still providing subsequent ones.
    let output = g.add_value(None, None, None).unwrap();
    g.add_op(
        Some("shape"),
        Arc::new(Shape::default()),
        &[None],
        &[Some(output)],
    )
    .unwrap();

    let err = g.run(vec![], &[output], None, None).err().unwrap();

    assert_eq!(err.kind(), RunErrorKind::OperatorError);
    assert_eq!(err.node_path(), [Some("shape")]);
}

#[test]
fn test_err_if_missing_operator_input() {
    let mut g = Graph::new();
    let (_, output) = g
        .add_simple_op("op", Relu {}, &[NodeId::from_u32(42)])
        .unwrap();
    let err = g.run(vec![], &[output], None, None).err().unwrap();
    assert_eq!(err.kind(), RunErrorKind::PlanningError);
    assert_eq!(
        err.to_string(),
        "planning error: Missing input \"[ID: 42]\" for op \"op\""
    );
}

#[derive(Debug)]
struct AddOneInPlace {}
impl Operator for AddOneInPlace {
    fn name(&self) -> &str {
        "AddOneInPlace"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(1)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        None
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        BitSet::from_indices([0])
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        // An operator should normally have the same behavior in `run`
        // and `run_in_place`. Here we use different behavior to make it
        // possible to distinguish which path was used.
        let input: TensorView<f32> = ctx.inputs().require_as(0)?;
        input.to_tensor().into_op_result()
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        _ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let mut output = in_place.into_single().into_tensor::<f32>().unwrap();
        for x in output.iter_mut() {
            *x += 1.0;
        }
        output.into_op_result()
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        None
    }
}

#[test]
fn test_runs_op_in_place() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();

    let (_, op1_out) = g
        .add_simple_op("op1", AddOneInPlace {}, &[input_id])
        .unwrap();
    let (_, op2_out) = g
        .add_simple_op("op2", AddOneInPlace {}, &[op1_out])
        .unwrap();
    let (_, op3_out) = g
        .add_simple_op("op3", AddOneInPlace {}, &[op2_out])
        .unwrap();
    let (_, op4_out) = g
        .add_simple_op("op4", AddOneInPlace {}, &[op2_out])
        .unwrap();
    let input = Tensor::<f32>::zeros(&[1, 1]);

    // First operator should not be run in-place, since it has an
    // immutable input. The result should be the same as the input.
    let results = g
        .run(
            vec![(input_id, input.view().into())],
            &[op1_out],
            None,
            None,
        )
        .unwrap();
    assert_eq!(results[0].as_tensor_view::<f32>().unwrap()[[0, 0]], 0.0);

    // Second operator should be run in-place, as it meets all the
    // requirements for this optimization.
    let results = g
        .run(
            vec![(input_id, input.view().into())],
            &[op2_out],
            None,
            None,
        )
        .unwrap();
    assert_eq!(results[0].as_tensor_view::<f32>().unwrap()[[0, 0]], 1.0);

    // Third op should not be run in place, because its input is re-used
    // for fourth op. Fourth op can run in place as by then, it is the
    // only consumer of its input.
    let results = g
        .run(
            vec![(input_id, input.view().into())],
            &[op3_out, op4_out],
            None,
            None,
        )
        .unwrap();
    assert_eq!(results[0].as_tensor_view::<f32>().unwrap()[[0, 0]], 1.0);
    assert_eq!(results[1].as_tensor_view::<f32>().unwrap()[[0, 0]], 2.0);
}

// Test that the graph executor will swap inputs to commutative ops if
// necessary to enable running in-place.
#[test]
fn test_runs_commutative_op_in_place() {
    use crate::ops::Add; // A commutative operator

    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let bias_id = g.add_value(Some("bias"), None, None).unwrap();

    let op1 = TrackUsage::new(Add {});
    let op1_metrics = op1.metrics();

    let op2 = TrackUsage::new(Add {});
    let op2_metrics = op2.metrics();

    let (_, op1_out) = g.add_simple_op("op1", op1, &[input_id, bias_id]).unwrap();
    let (_, op2_out) = g
        .add_simple_op(
            "op2",
            op2,
            // Note here the input ordering. The bias value is smaller, but
            // is the first argument. This operator can run in place, but only
            // if the inputs are swapped.
            &[bias_id, op1_out],
        )
        .unwrap();
    let input = Tensor::<f32>::zeros(&[2, 2]);
    let bias = Tensor::from(1.5);

    let results = g
        .run(
            vec![(input_id, input.view().into()), (bias_id, bias.into())],
            &[op2_out],
            None,
            None,
        )
        .unwrap();

    // Bias value should be added twice to every input.
    assert_eq!(
        results[0]
            .as_tensor_view::<f32>()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        &[3., 3., 3., 3.]
    );

    // The first operator must copy its input because it is a view.
    let op1_metrics = op1_metrics.lock().unwrap();
    assert_eq!(op1_metrics.run_count, 1);
    assert_eq!(op1_metrics.run_in_place_count, 0);

    // The second operator should run in-place.
    let op2_metrics = op2_metrics.lock().unwrap();
    assert_eq!(op2_metrics.run_count, 0);
    assert_eq!(op2_metrics.run_in_place_count, 1);
}

/// Operator that runs in-place on its second input.
#[derive(Debug)]
struct InPlaceSecondInput {}

impl Operator for InPlaceSecondInput {
    fn name(&self) -> &str {
        "InPlaceSecondInput"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(2)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        None
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        BitSet::from_indices([1])
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let second: TensorView<f32> = ctx.inputs().require_as(1)?;
        second.to_tensor().into_op_result()
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        _ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let mut output = in_place.into_single().into_tensor::<f32>().unwrap();
        for x in output.iter_mut() {
            *x += 1.0;
        }
        output.into_op_result()
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        None
    }
}

#[test]
fn test_runs_non_commutative_op_in_place_with_non_first_input() {
    let mut g = Graph::new();
    let first_id = g.add_value(Some("first"), None, None).unwrap();
    let second_id = g.add_value(Some("second"), None, None).unwrap();

    let (_, second_temp) = g
        .add_simple_op("identity", Identity {}, &[second_id])
        .unwrap();
    let op = TrackUsage::new(InPlaceSecondInput {});
    let op_metrics = op.metrics();
    let (_, op_out) = g.add_simple_op("op", op, &[first_id, second_temp]).unwrap();

    let first = Tensor::from([1.0f32, 2.0, 3.0]);
    let second = Tensor::from([10.0f32, 20.0, 30.0]);
    let results = g
        .run(
            vec![
                (first_id, first.view().into()),
                (second_id, second.view().into()),
            ],
            &[op_out],
            None,
            None,
        )
        .unwrap();

    assert_eq!(
        results[0]
            .as_tensor_view::<f32>()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        &[11., 21., 31.]
    );

    let op_metrics = op_metrics.lock().unwrap();
    assert_eq!(op_metrics.run_count, 0);
    assert_eq!(op_metrics.run_in_place_count, 1);
}

/// Test operator that can modify both of its inputs in-place.
#[derive(Debug)]
struct AddTwoInPlace {}
impl Operator for AddTwoInPlace {
    fn name(&self) -> &str {
        "AddTwoInPlace"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(2)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        None
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        BitSet::from_indices([0, 1])
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let first: TensorView<f32> = ctx.inputs().require_as(0)?;
        first.to_tensor().into_op_result()
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        _ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let mut inputs: Vec<(usize, Tensor<f32>)> = in_place
            .into_iter()
            .map(|(index, value)| (index, value.into_tensor::<f32>().unwrap()))
            .collect();
        inputs.sort_by_key(|(index, _)| *index);
        let (_, mut a) = inputs.remove(0);
        let (_, b) = inputs.remove(0);
        for (x, y) in a.iter_mut().zip(b.iter()) {
            *x += *y;
        }
        a.into_op_result()
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        None
    }
}

// Test that an operator with multiple in-place inputs runs in-place only when
// all of those inputs are available to take as owned values.
#[test]
fn test_runs_op_in_place_with_multiple_inputs() {
    let first = Tensor::from([1.0f32, 2.0, 3.0]);
    let second = Tensor::from([10.0f32, 20.0, 30.0]);

    // Both inputs are owned temporaries, so the operator runs in-place.
    {
        let mut g = Graph::new();
        let first_id = g.add_value(Some("first"), None, None).unwrap();
        let second_id = g.add_value(Some("second"), None, None).unwrap();
        let (_, first_temp) = g.add_simple_op("id1", Identity {}, &[first_id]).unwrap();
        let (_, second_temp) = g.add_simple_op("id2", Identity {}, &[second_id]).unwrap();

        let op = TrackUsage::new(AddTwoInPlace {});
        let op_metrics = op.metrics();
        let (_, op_out) = g
            .add_simple_op("op", op, &[first_temp, second_temp])
            .unwrap();

        let results = g
            .run(
                vec![
                    (first_id, first.view().into()),
                    (second_id, second.view().into()),
                ],
                &[op_out],
                None,
                None,
            )
            .unwrap();
        assert_eq!(
            results[0]
                .as_tensor_view::<f32>()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            &[11., 22., 33.]
        );

        let op_metrics = op_metrics.lock().unwrap();
        assert_eq!(op_metrics.run_count, 0);
        assert_eq!(op_metrics.run_in_place_count, 1);
    }

    // The first input is a graph input passed by view, so it cannot be taken.
    // With the all-or-nothing approach the operator does not run in-place.
    {
        let mut g = Graph::new();
        let first_id = g.add_value(Some("first"), None, None).unwrap();
        let second_id = g.add_value(Some("second"), None, None).unwrap();
        let (_, second_temp) = g.add_simple_op("id2", Identity {}, &[second_id]).unwrap();

        let op = TrackUsage::new(AddTwoInPlace {});
        let op_metrics = op.metrics();
        let (_, op_out) = g.add_simple_op("op", op, &[first_id, second_temp]).unwrap();

        let results = g
            .run(
                vec![
                    (first_id, first.view().into()),
                    (second_id, second.view().into()),
                ],
                &[op_out],
                None,
                None,
            )
            .unwrap();
        assert_eq!(
            results[0]
                .as_tensor_view::<f32>()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            &[1., 2., 3.]
        );

        let op_metrics = op_metrics.lock().unwrap();
        assert_eq!(op_metrics.run_count, 1);
        assert_eq!(op_metrics.run_in_place_count, 0);
    }
}

/// Test operator that produces multiple outputs
#[derive(Debug)]
struct Split {
    run_count: Arc<Mutex<u32>>,
}

impl Split {
    fn new() -> Split {
        Split {
            run_count: Arc::new(Mutex::new(0)),
        }
    }
}

impl Operator for Split {
    fn name(&self) -> &str {
        "Split"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(1)
    }

    fn max_outputs(&self) -> Option<usize> {
        Some(2)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        None
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        {
            let mut rc = self.run_count.lock().unwrap();
            *rc += 1;
        }

        let input: TensorView<f32> = ctx.inputs().require_as(0)?;
        let left_split_len = input.len() / 2;
        let left_split = Tensor::from_vec(input.iter().take(left_split_len).copied().collect());
        let right_split = Tensor::from_vec(input.iter().skip(left_split_len).copied().collect());
        Ok(smallvec![left_split.into(), right_split.into()])
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        None
    }
}

#[test]
fn test_multiple_outputs() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let left_split_out = g.add_value(Some("left_split"), None, None).unwrap();
    let right_split_out = g.add_value(Some("right_split"), None, None).unwrap();

    let split_op = Arc::new(Split::new());
    let run_count = split_op.run_count.clone();

    g.add_op(
        Some("split"),
        split_op,
        &[Some(input_id)],
        &[left_split_out, right_split_out].map(Some),
    )
    .unwrap();

    let input = Tensor::from([1.0, 2.0, 3.0, 4.0, 5.0]);
    let mut results = g
        .run(
            vec![(input_id, input.into())],
            &[left_split_out, right_split_out],
            None,
            None,
        )
        .unwrap();

    assert_eq!(*run_count.lock().unwrap(), 1);

    assert_eq!(results.len(), 2);
    let left_split = results.remove(0).into_tensor::<f32>().unwrap();
    let right_split = results.remove(0).into_tensor::<f32>().unwrap();
    assert_eq!(left_split.to_vec(), &[1.0, 2.0]);
    assert_eq!(right_split.to_vec(), &[3.0, 4.0, 5.0]);
}

#[test]
fn test_ignore_unused_outputs() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let left_split_out = g.add_value(Some("left_split"), None, None).unwrap();

    // Add an operator which produces two outputs, but the graph only has one
    // output.
    let split_op = Split::new();

    g.add_op(
        Some("split"),
        Arc::new(split_op),
        &[Some(input_id)],
        &[Some(left_split_out)],
    )
    .unwrap();

    let input = Tensor::from([1.0, 2.0, 3.0, 4.0, 5.0]);
    let mut results = g
        .run(
            vec![(input_id, input.into())],
            &[left_split_out],
            None,
            None,
        )
        .unwrap();

    assert_eq!(results.len(), 1);
    let left_split = results.remove(0).into_tensor::<f32>().unwrap();
    assert_eq!(left_split.to_vec(), &[1.0, 2.0]);
}

#[test]
fn test_not_enough_outputs() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let out_1 = g.add_value(Some("out-1"), None, None).unwrap();
    let out_2 = g.add_value(Some("out-2"), None, None).unwrap();
    let out_3 = g.add_value(Some("out-3"), None, None).unwrap();

    // Add an operator which produces two outputs, but the graph node expects
    // three.
    let split_op = Split::new();

    g.add_op(
        Some("split"),
        Arc::new(split_op),
        &[Some(input_id)],
        &[out_1, out_2, out_3].map(Some),
    )
    .unwrap();

    let input = Tensor::from([1.0, 2.0, 3.0, 4.0, 5.0]);
    let err = g
        .run(
            vec![(input_id, input.into())],
            &[out_1, out_2, out_3],
            None,
            None,
        )
        .err()
        .unwrap();

    assert_eq!(err.kind(), RunErrorKind::OperatorError);
    assert_eq!(err.node_path(), [Some("split")]);
    assert!(
        err.to_string()
            .contains("operator returned 2 outputs but expected 3")
    );
}

// On 32-bit platforms the output exceeds the layout size limit, so the operator
// fails before the output dimension check.
#[cfg(target_pointer_width = "64")]
#[test]
fn test_output_dim_exceeds_i32_max() {
    let mut g = Graph::new();
    let input_a = g.add_value(Some("a"), None, None).unwrap();
    let input_b = g.add_value(Some("b"), None, None).unwrap();
    let (_, concat_out) = g
        .add_simple_op("concat", Concat { axis: 1 }, &[input_a, input_b])
        .unwrap();

    // Each input is within the dimension size limit, but the output is not.
    let a = Tensor::<f32>::zeros(&[0, i32::MAX as usize]);
    let b = Tensor::<f32>::zeros(&[0, 1]);
    let err = g
        .run(
            vec![(input_a, a.into()), (input_b, b.into())],
            &[concat_out],
            None,
            None,
        )
        .err()
        .unwrap();

    assert_eq!(err.kind(), RunErrorKind::OperatorError);
    assert_eq!(err.node_path(), [Some("concat")]);
    assert!(
        err.to_string()
            .contains("output dimension size 2147483648 exceeds i32::MAX")
    );
}

#[test]
fn test_partial_run() -> Result<(), Box<dyn Error>> {
    // Set up graph like:
    //
    // C0, V0 --> Op0 --> Op2 --> [Output]
    // C1, V1 --> Op1 --^
    //
    // Where `Cn` are constants, `Vn` are input values and `OpN` are
    // operators.
    let mut g = Graph::new();
    let const_0 = g
        .add_constant(Some("c0"), Tensor::from(3.).into_arc())
        .unwrap();
    let val_0 = g.add_value(Some("i0"), None, None).unwrap();
    let const_1 = g
        .add_constant(Some("c1"), Tensor::from(4.).into_arc())
        .unwrap();
    let val_1 = g.add_value(Some("i1"), None, None).unwrap();

    let (_, op_0_out) = g.add_simple_op("Add_0", Add {}, &[const_0, val_0]).unwrap();
    let (_, op_1_out) = g.add_simple_op("Add_1", Add {}, &[const_1, val_1]).unwrap();
    let (_, op_2_out) = g
        .add_simple_op("Add_2", Add {}, &[op_0_out, op_1_out])
        .unwrap();

    // Run graph with no inputs. This is equivalent to constant evaluation.
    // In this case no operators can be evaluated with graph constants
    // alone, so the output is empty.
    let partial_outs = g.partial_run(vec![], &[op_2_out], None)?;
    assert_eq!(partial_outs.len(), 0);

    // Run graph with just the `V0` input. This will compute the result of
    // `Op0` but not other nodes which depend on `V1`.
    let input = Tensor::from(2.);
    let partial_outs = g.partial_run(vec![(val_0, input.view().into())], &[op_2_out], None)?;
    assert_eq!(partial_outs.len(), 1);
    assert_eq!(partial_outs[0].0, op_0_out);
    assert_eq!(partial_outs[0].1, Value::FloatTensor(Tensor::from(5.)));

    // Run graph with just the `V1` input. This will compute the result of
    // `Op1` but not other nodes which depend on `V0`.
    let input = Tensor::from(2.);
    let partial_outs = g.partial_run(vec![(val_1, input.view().into())], &[op_2_out], None)?;
    assert_eq!(partial_outs.len(), 1);
    assert_eq!(partial_outs[0].0, op_1_out);
    assert_eq!(partial_outs[0].1, Value::FloatTensor(Tensor::from(6.)));

    // Run graph with all inputs. This should behave like `Graph::run`.
    let partial_outs = g.partial_run(
        vec![(val_1, input.view().into()), (val_0, input.view().into())],
        &[op_2_out],
        None,
    )?;
    assert_eq!(partial_outs.len(), 1);
    assert_eq!(partial_outs[0].0, op_2_out);
    assert_eq!(partial_outs[0].1, Value::FloatTensor(Tensor::from(11.)));

    Ok(())
}

#[derive(Debug)]
struct Counter {
    count: AtomicI32,
}

impl Operator for Counter {
    fn name(&self) -> &str {
        "Counter"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(0)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        None
    }

    fn is_deterministic(&self) -> bool {
        false
    }

    fn run(&self, _ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let count = self.count.fetch_add(1, Ordering::SeqCst);
        Ok([Tensor::from(count).into()].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        None
    }
}

#[test]
fn test_partial_run_non_deterministic_ops() -> Result<(), Box<dyn Error>> {
    let mut g = Graph::new();
    let const_val = g
        .add_constant(Some("c0"), Tensor::from(3).into_arc())
        .unwrap();

    // Add deterministic op with constant inputs.
    let (_, add_op_0_out) = g
        .add_simple_op("Add_0", Add {}, &[const_val, const_val])
        .unwrap();

    // Add non-deterministic op.
    let (_, count_op_out) = g
        .add_simple_op(
            "Count",
            Counter {
                count: AtomicI32::new(0),
            },
            &[],
        )
        .unwrap();

    // Add final op that combines outputs from other ops.
    let (_, add_op_1_out) = g
        .add_simple_op("Add_1", Add {}, &[add_op_0_out, count_op_out])
        .unwrap();

    // Do a partial run with no inputs. This should propagate constants
    // though all the deterministic operators, but skip any
    // non-deterministic ops.
    let partial_outs = g.partial_run(vec![], &[add_op_1_out], None)?;
    assert_eq!(partial_outs.len(), 1);
    assert_eq!(partial_outs[0].0, add_op_0_out);

    Ok(())
}

#[test]
fn test_cached_plan_matches() {
    let input_ids = &[3, 1, 2].map(NodeId::from_u32);
    let output_ids = &[6, 4, 5].map(NodeId::from_u32);
    let op_ids = &[10, 11, 12].map(NodeId::from_u32);

    let plan = CachedPlan::new(input_ids, output_ids, op_ids.to_vec());

    assert!(plan.matches(input_ids, output_ids));

    // Same input and output IDs, different orders.
    assert!(plan.matches(
        &[1, 2, 3].map(NodeId::from_u32),
        &[4, 5, 6].map(NodeId::from_u32)
    ));
    assert!(plan.matches(
        &[3, 2, 1].map(NodeId::from_u32),
        &[6, 5, 4].map(NodeId::from_u32)
    ));

    // Different input and output IDs
    assert!(!plan.matches(&[20, 21, 22].map(NodeId::from_u32), output_ids));
    assert!(!plan.matches(input_ids, &[20, 21, 22].map(NodeId::from_u32)));
}

/// A trivial control flow operator which just forwards inputs to a subgraph
/// and returns its outputs.
struct Subgraph {
    graph: Graph,
}

impl std::fmt::Debug for Subgraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        write!(f, "Subgraph {{ ... }}")
    }
}

impl Operator for Subgraph {
    fn name(&self) -> &str {
        "Subgraph"
    }

    fn max_inputs(&self) -> Option<usize> {
        None
    }

    fn max_outputs(&self) -> Option<usize> {
        None
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        None
    }

    fn run(&self, _ctx: &OpRunContext) -> Result<OutputList, OpError> {
        Err(OpError::invalid_value(
            "operator must be run with `run_subgraph`",
        ))
    }

    fn as_subgraph_op(&self) -> Option<&dyn SubgraphOperator> {
        Some(self as &dyn SubgraphOperator)
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        None
    }
}

impl SubgraphOperator for Subgraph {
    fn subgraphs(&self) -> SmallVec<[&Graph; 2]> {
        SmallVec::from_slice(&[&self.graph])
    }

    fn run_subgraph<'a>(
        &'a self,
        ctx: &OpRunContext,
        captures: CaptureEnv,
        weight_caches: Option<&[WeightCache]>,
        profiler: Option<&mut Profiler<'a>>,
        options: Option<RunOptions>,
    ) -> Result<OutputList, RunError> {
        let inputs = self
            .graph
            .input_ids()
            .iter()
            .copied()
            .zip(ctx.inputs().iter().flatten().map(|i| i.into()))
            .collect();
        self.graph
            .run_subgraph(
                inputs,
                self.graph.output_ids(),
                captures,
                ctx.pool(),
                weight_caches.map(|wcs| &wcs[0]),
                profiler,
                options,
            )
            .map(|xs| xs.into_iter().collect())
    }
}

#[test]
fn test_subgraph() {
    let mut g = Graph::new();
    let input = g.add_value(Some("input"), None, None).unwrap();

    // Add subgraphs for `If` operation. These capture `input`.
    let mut then_branch = Graph::new();
    let tb_input = then_branch.add_value(Some("input"), None, None).unwrap();
    let two = then_branch
        .add_constant(None, Tensor::from(2.).into_arc())
        .unwrap();
    let (_, tb_output) = then_branch
        .add_simple_op("Mul", Mul {}, &[tb_input, two])
        .unwrap();
    then_branch.set_captures(&[tb_input]);
    then_branch.set_output_ids(&[tb_output]);

    let mut else_branch = Graph::new();
    let eb_input = else_branch.add_value(Some("input"), None, None).unwrap();
    let three = else_branch
        .add_constant(None, Tensor::from(3.).into_arc())
        .unwrap();
    let (_, eb_output) = else_branch
        .add_simple_op("Mul", Mul {}, &[eb_input, three])
        .unwrap();
    else_branch.set_captures(&[eb_input]);
    else_branch.set_output_ids(&[eb_output]);

    // Add `If` operator that runs one of two subgraphs.
    let cond = g.add_value(Some("cond"), None, None).unwrap();
    let branch = If {
        then_branch,
        else_branch,
    };
    let (_, if_out) = g.add_simple_op("If", branch, &[cond]).unwrap();

    // Evaluate `then` branch
    let mut result = g
        .run(
            vec![
                (input, Tensor::from(2.).into()),
                (cond, Tensor::from(1).into()),
            ],
            &[if_out],
            None,
            None,
        )
        .unwrap();
    let result: Tensor<f32> = result.remove(0).try_into().unwrap();
    assert_eq!(result, Tensor::from(4.));

    // Evaluate `else` branch
    let mut result = g
        .run(
            vec![
                (input, Tensor::from(2.).into()),
                (cond, Tensor::from(0).into()),
            ],
            &[if_out],
            None,
            None,
        )
        .unwrap();
    let result: Tensor<f32> = result.remove(0).try_into().unwrap();
    assert_eq!(result, Tensor::from(6.));
}

#[test]
fn test_nested_subgraph() {
    let mut g = Graph::new();
    let input = g.add_value(Some("input"), None, None).unwrap();

    let mut subgraph = Graph::new();

    let mut nested_subgraph = Graph::new();
    let ns_input = nested_subgraph
        .add_value(Some("input"), None, None)
        .unwrap();
    nested_subgraph.set_captures(&[ns_input]);
    nested_subgraph.set_output_ids(&[ns_input]);

    let (_, ns_out) = subgraph
        .add_simple_op(
            "Subgraph",
            Subgraph {
                graph: nested_subgraph,
            },
            &[],
        )
        .unwrap();
    subgraph.set_output_ids(&[ns_out]);

    let (_, sg_out) = g
        .add_simple_op("Subgraph", Subgraph { graph: subgraph }, &[])
        .unwrap();

    let mut result = g
        .run(
            vec![(input, Tensor::from(2.).into())],
            &[sg_out],
            None,
            None,
        )
        .unwrap();
    let result: Tensor<f32> = result.remove(0).try_into().unwrap();
    assert_eq!(result, Tensor::from(2.));
}

#[test]
fn test_captures_not_available_when_subgraph_is_run_directly() {
    let mut subgraph = Graph::new();
    let sg_input = subgraph.add_value(Some("input"), None, None).unwrap();
    subgraph.set_captures(&[sg_input]);
    let (_, sg_add) = subgraph
        .add_simple_op("Id", Identity {}, &[sg_input])
        .unwrap();
    subgraph.set_output_ids(&[sg_add]);

    // When a subgraph is run via `run_subgraph` the planner will assume
    // that captured values are available. If the graph is run directly
    // however, this is not the case.
    //
    // Cases where subgraphs are run directly include the constant
    // propagation pass of graph optimization.

    let result = subgraph.partial_run(Vec::new(), &[sg_add], None).unwrap();
    assert_eq!(result.len(), 0);

    let err = subgraph
        .run(Vec::new(), &[sg_add], None, None)
        .err()
        .unwrap();
    assert_eq!(err.kind(), RunErrorKind::PlanningError);
    assert_eq!(
        err.to_string(),
        "planning error: Missing input \"input\" for op \"Id\""
    );
}

#[test]
fn test_partial_run_considers_subgraph_captures() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();

    let mut subgraph = Graph::new();
    let sg_input = subgraph.add_value(Some("input"), None, None).unwrap();
    subgraph.set_captures(&[sg_input]);
    let (_, sg_add) = subgraph
        .add_simple_op("Id", Identity {}, &[sg_input])
        .unwrap();
    subgraph.set_output_ids(&[sg_add]);

    let (_, out) = g
        .add_simple_op("Subgraph", Subgraph { graph: subgraph }, &[])
        .unwrap();

    // `partial_run` should skip operators that can't be evaluated due to
    // missing captures.
    let result = g.partial_run(Vec::new(), &[out], None).unwrap();
    assert_eq!(result.len(), 0);

    // When the captures are available, `partial_run` should evaluate the
    // operator as normal.
    let result = g
        .partial_run([(input_id, Tensor::from(4.).into())].into(), &[out], None)
        .unwrap();
    assert_eq!(result.len(), 1);
}

#[test]
fn test_plan_considers_capture_dependencies() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();

    let (_, _) = g
        .add_simple_op("Add", Add {}, &[input_id, input_id])
        .unwrap();

    // Add a subgraph with a captured value that is the output of an
    // operation in the parent graph.
    let mut subgraph = Graph::new();
    let sg_input = subgraph.add_value(Some("Add_out"), None, None).unwrap();
    subgraph.set_captures(&[sg_input]);
    let (_, sg_out) = subgraph
        .add_simple_op("Id", Identity {}, &[sg_input])
        .unwrap();
    subgraph.set_output_ids(&[sg_out]);

    let (_, out) = g
        .add_simple_op("Subgraph", Subgraph { graph: subgraph }, &[])
        .unwrap();

    // Run the graph. The planner must account for captured dependencies
    // in the `Subgraph` op.
    let input = Tensor::from(3.);
    let mut result = g
        .run(vec![(input_id, input.into())], &[out], None, None)
        .unwrap();
    let result: Tensor<f32> = result.remove(0).try_into().unwrap();
    assert_eq!(result.item(), Some(&6.));
}

#[test]
fn test_plan_considers_transitive_capture_dependencies() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();

    let (_, _) = g
        .add_simple_op("Add", Add {}, &[input_id, input_id])
        .unwrap();

    // Add nested subgraphs where an operation in the innermost graph has
    // a dependency on an operator output in the top-level graph.
    let mut subgraph = Graph::new();
    let mut nested_subgraph = Graph::new();
    let ns_input = nested_subgraph
        .add_value(Some("Add_out"), None, None)
        .unwrap();
    nested_subgraph.set_captures(&[ns_input]);
    let (_, ns_out) = nested_subgraph
        .add_simple_op("Id", Identity {}, &[ns_input])
        .unwrap();
    nested_subgraph.set_output_ids(&[ns_out]);

    let (_, sg_out) = subgraph
        .add_simple_op(
            "Subgraph",
            Subgraph {
                graph: nested_subgraph,
            },
            &[],
        )
        .unwrap();
    subgraph.set_output_ids(&[sg_out]);

    let (_, out) = g
        .add_simple_op("Subgraph", Subgraph { graph: subgraph }, &[])
        .unwrap();

    // Run the graph. The planner must account for captured dependencies
    // from the innermost graph in the `Subgraph` op.
    let input = Tensor::from(3.);
    let mut result = g
        .run(vec![(input_id, input.into())], &[out], None, None)
        .unwrap();
    let result: Tensor<f32> = result.remove(0).try_into().unwrap();
    assert_eq!(result.item(), Some(&6.));
}

#[test]
fn test_keeps_temp_value_needed_as_subgraph_capture() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();

    // Compute a temporary `id_out` value and use it in the main graph.
    let (_, id_out) = g.add_simple_op("Id", Identity {}, &[input_id]).unwrap();
    let (_, mul_out) = g.add_simple_op("Mul", Mul {}, &[id_out, id_out]).unwrap();

    // Add a subgraph which depends on the temporary `id_out` value via a
    // capture. Graph execution must keep the `id_out` value around until
    // this has run, even though no ops in the main graph need it as inputs.
    let mut subgraph = Graph::new();
    let sg_input = subgraph.add_value(Some("Id_out"), None, None).unwrap();
    subgraph.set_captures(&[sg_input]);
    let (_, sg_out) = subgraph
        .add_simple_op("SubgraphId", Identity {}, &[sg_input])
        .unwrap();
    subgraph.set_output_ids(&[sg_out]);

    // Add op to main graph which runs the subgraph. This has a dummy
    // dependency on `mul_out`.
    let (_, out) = g
        .add_simple_op("Subgraph", Subgraph { graph: subgraph }, &[mul_out])
        .unwrap();

    let input = Tensor::from(3.);
    let mut result = g
        .run(vec![(input_id, input.into())], &[out], None, None)
        .unwrap();
    let result: Tensor<f32> = result.remove(0).try_into().unwrap();
    assert_eq!(result.item(), Some(&3.));
}

#[test]
fn test_captures_by_value_if_possible() {
    // Set up a graph that runs a subgraph and passes captures by value,
    // if the value is passed to the graph as an owned value.
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();

    let mut subgraph = Graph::new();
    let sg_input = subgraph.add_value(Some("input"), None, None).unwrap();
    subgraph.set_captures(&[sg_input]);

    let id_op = TrackUsage::new(Identity {});
    let id_op_metrics = id_op.metrics();
    let (_, id_out) = subgraph.add_simple_op("Id", id_op, &[sg_input]).unwrap();
    subgraph.set_output_ids(&[id_out]);
    let (_, out) = g
        .add_simple_op("Subgraph", Subgraph { graph: subgraph }, &[])
        .unwrap();

    // Run graph with an owned value as input.
    let input = Tensor::from(42.);
    let mut result = g
        .run(vec![(input_id, input.into())], &[out], None, None)
        .unwrap();

    // Check result and that Identity operation was run in-place.
    let result: Tensor<f32> = result.remove(0).try_into().unwrap();
    assert_eq!(result.item(), Some(&42.));

    {
        let id_op_metrics = id_op_metrics.lock().unwrap();
        assert_eq!(id_op_metrics.run_count, 0);
        assert_eq!(id_op_metrics.run_in_place_count, 1);
    }

    // Run graph with view as input.
    let input = Tensor::from(42.);
    let mut result = g
        .run(vec![(input_id, input.view().into())], &[out], None, None)
        .unwrap();

    // Check result and that Identity operation was not run in-place.
    let result: Tensor<f32> = result.remove(0).try_into().unwrap();
    assert_eq!(result.item(), Some(&42.));

    {
        let id_op_metrics = id_op_metrics.lock().unwrap();
        assert_eq!(id_op_metrics.run_count, 1);
        assert_eq!(id_op_metrics.run_in_place_count, 1);
    }
}

// MatMul wrapper that verifies its B input (ie. the weights) are prepacked.
#[derive(Debug)]
struct MatMulExpectPacked {
    inner: MatMul,
}

impl MatMulExpectPacked {
    fn new() -> Self {
        MatMulExpectPacked { inner: MatMul {} }
    }
}

impl Operator for MatMulExpectPacked {
    fn name(&self) -> &str {
        "MatMulExpectPacked"
    }

    fn max_inputs(&self) -> Option<usize> {
        self.inner.max_inputs()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        None
    }

    fn prepack_inputs(&self) -> SmallVec<[usize; 1]> {
        [1].into()
    }

    fn prepack(
        &self,
        index: usize,
        input: ValueView,
        zero_point: Option<ValueView>,
    ) -> Option<PrepackedInput> {
        self.inner.prepack(index, input, zero_point)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let prepacked = ctx.inputs().get_prepacked(1);
        assert!(prepacked.is_some());
        self.inner.run(ctx)
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        self.inner.as_infer_shapes()
    }
}

#[test]
fn test_prepack_weights() {
    // Create a graph and a subgraph, both with operators that can
    // use prepacked weights.
    let mut graph = Graph::new();
    let mut cache = WeightCache::new();

    let input = graph.add_value(Some("input"), None, None).unwrap();
    let weights = graph
        .add_constant(None, Tensor::<f32>::zeros(&[10, 7]).into_arc())
        .unwrap();
    let (_, matmul_out) = graph
        .add_simple_op("MatMul", MatMulExpectPacked::new(), &[input, weights])
        .unwrap();

    let mut subgraph = Graph::new();
    let sg_input = subgraph.add_value(Some("sg-input"), None, None).unwrap();
    let sg_weights = subgraph
        .add_constant(None, Tensor::<f32>::zeros(&[7, 5]).into_arc())
        .unwrap();
    let (_, sg_matmul_out) = subgraph
        .add_simple_op(
            "sg-MatMul",
            MatMulExpectPacked::new(),
            &[sg_input, sg_weights],
        )
        .unwrap();
    subgraph.set_input_ids(&[sg_input]);
    subgraph.set_output_ids(&[sg_matmul_out]);

    let (subgraph_op, subgraph_out) = graph
        .add_simple_op("Subgraph", Subgraph { graph: subgraph }, &[matmul_out])
        .unwrap();
    graph.set_input_ids(&[input]);
    graph.set_output_ids(&[subgraph_out]);

    // Prepack weights and verify that the cache was populated.
    graph.prepack_weights(&mut cache);
    assert_eq!(cache.len(), 2);
    assert!(cache.get(&PrepackKey::new((1, weights), None)).is_some());

    let sg_cache = cache
        .get_subgraph_caches(subgraph_op)
        .map(|caches| &caches[0])
        .unwrap();
    assert!(
        sg_cache
            .get(&PrepackKey::new((1, sg_weights), None))
            .is_some()
    );

    // Run the graph, passing the cache. The MatMul wrapper will verify
    // that the B / RHS inputs were passed from the cache.
    let input_value = Tensor::<f32>::zeros(&[3, 10]);
    graph
        .run(
            [(input, input_value.into())].into(),
            &[subgraph_out],
            Some(&cache),
            None,
        )
        .unwrap();
}

#[test]
fn test_prepack_weights_shared_with_different_inputs() {
    // Create a graph with several operators that share the same weights.
    // Operators with the same weight zero point share prepacked weights. An
    // operator with a different weight zero point needs separately prepacked
    // weights.
    let mut graph = Graph::new();
    let mut rng = XorShiftRng::new(1234);

    let input = graph.add_value(Some("input"), None, None).unwrap();
    let weights = graph
        .add_constant(None, Tensor::<i8>::rand(&[10, 7], &mut rng).into_arc())
        .unwrap();
    let input_zero = graph
        .add_constant(None, Tensor::from(3u8).into_arc())
        .unwrap();
    let input_zero_2 = graph
        .add_constant(None, Tensor::from(4u8).into_arc())
        .unwrap();
    let zero_a = graph
        .add_constant(None, Tensor::from(5i8).into_arc())
        .unwrap();
    let zero_b = graph
        .add_constant(None, Tensor::from(-7i8).into_arc())
        .unwrap();

    let (_, out_a) = graph
        .add_simple_op(
            "matmul_a",
            MatMulInteger {},
            &[input, weights, input_zero, zero_a],
        )
        .unwrap();
    let (_, out_a2) = graph
        .add_simple_op(
            "matmul_a2",
            MatMulInteger {},
            &[input, weights, input_zero_2, zero_a],
        )
        .unwrap();
    let (_, out_b) = graph
        .add_simple_op(
            "matmul_b",
            MatMulInteger {},
            &[input, weights, input_zero, zero_b],
        )
        .unwrap();
    graph.set_input_ids(&[input]);
    graph.set_output_ids(&[out_a, out_a2, out_b]);

    let mut cache = WeightCache::new();
    graph.prepack_weights(&mut cache);
    assert_eq!(cache.len(), 2);

    // Check that results using the cache match results without it.
    let input_value = Tensor::<u8>::rand(&[3, 10], &mut rng);
    let run = |cache| {
        graph
            .run(
                [(input, input_value.view().into())].into(),
                &[out_a, out_a2, out_b],
                cache,
                None,
            )
            .unwrap()
    };
    let expected = run(None);
    let actual = run(Some(&cache));
    assert_eq!(actual, expected);
}

#[test]
fn test_run_context_outputs() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let out_0 = g.add_value(Some("out_0"), None, None).unwrap();
    let out_1 = g.add_value(Some("out_1"), None, None).unwrap();
    g.add_op(
        Some("test_op"),
        Arc::new(RunFn::new(|ctx| {
            assert_eq!(
                ctx.outputs(),
                OutputMask::new(BitSet::from_indices([0, 3]), 4)
            );
            Ok([
                // Expected output.
                Tensor::from(1.).into(),
                // Dummy values for unused outputs. This should use `None`,
                // but `OutputList` can't represent non-present values yet.
                Tensor::from(0.).into(),
                Tensor::from(0.).into(),
                // Expected output.
                Tensor::from(2.).into(),
            ]
            .into_iter()
            .collect())
        })),
        &[Some(input_id)],
        // Operator has 4 outputs, only two are used.
        &[Some(out_0), None, None, Some(out_1)],
    )
    .unwrap();
    let input = Tensor::from([1, 2, 3]);
    g.run(vec![(input_id, input.into())], &[out_0, out_1], None, None)
        .unwrap();
}

#[test]
fn test_remove_operator_output() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let out_0 = g.add_value(Some("out_0"), None, None).unwrap();
    let out_1 = g.add_value(Some("out_1"), None, None).unwrap();
    g.add_op(
        Some("test_op"),
        Arc::new(RunFn::new(|ctx| {
            assert_eq!(ctx.outputs(), OutputMask::new(BitSet::from_indices([0]), 2));

            // Values only have to be returned for outputs which are used.
            Ok([Tensor::from(1.).into()].into_iter().collect())
        })),
        &[Some(input_id)],
        &[Some(out_0), Some(out_1)],
    )
    .unwrap();

    g.remove_nodes(&[out_1]);

    let (_, op) = g.get_source_node(out_0).unwrap();
    assert_eq!(op.output_ids(), [Some(out_0), None]);
    assert!(g.get_source_node(out_1).is_none());

    let input = Tensor::from([1, 2, 3]);
    g.run(vec![(input_id, input.into())], &[out_0], None, None)
        .unwrap();
}

#[test]
fn test_operator_with_many_outputs() {
    // Operators can have more outputs than the mask tracks individually. All
    // outputs beyond the first 32 are treated as used.
    let n_outputs = 65;

    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let output_ids: Vec<_> = (0..n_outputs)
        .map(|i| {
            Some(
                g.add_value(Some(&format!("out_{}", i)), None, None)
                    .unwrap(),
            )
        })
        .collect();
    g.add_op(
        Some("test_op"),
        Arc::new(RunFn::new(move |ctx| {
            assert_eq!(ctx.outputs(), OutputMask::all_used(n_outputs));
            Ok((0..n_outputs)
                .map(|i| Tensor::from(i as i32).into())
                .collect())
        })),
        &[Some(input_id)],
        &output_ids,
    )
    .unwrap();

    let input = Tensor::from([1, 2, 3]);
    let last_out = output_ids.last().copied().flatten().unwrap();
    let mut results = g
        .run(vec![(input_id, input.into())], &[last_out], None, None)
        .unwrap();
    let result: Tensor<i32> = results.remove(0).try_into().unwrap();
    assert_eq!(result, Tensor::from(n_outputs as i32 - 1));
}

#[test]
fn test_run_context_name() {
    let mut g = Graph::new();
    let input_id = g.add_value(Some("input"), None, None).unwrap();
    let (_, op_out) = g
        .add_simple_op(
            "test_op",
            RunFn::new(|ctx| {
                assert_eq!(ctx.name(), Some("test_op"));
                Ok([Tensor::from_scalar(0.).into()].into_iter().collect())
            }),
            &[input_id],
        )
        .unwrap();
    let input = Tensor::from([1, 2, 3]);
    g.run(vec![(input_id, input.into())], &[op_out], None, None)
        .unwrap();
}

#[test]
fn test_remove_nodes() {
    let mut g = Graph::new();
    let val_id = g.add_value(Some("value"), None, None).unwrap();
    g.set_input_ids(&[val_id]);
    g.set_output_ids(&[val_id]);

    assert!(g.get_node(val_id).is_some());
    assert!(g.get_node_id("value").is_some());

    g.remove_nodes(&[val_id]);

    assert!(g.get_node(val_id).is_none());
    assert!(g.get_node_id("value").is_none());
    assert!(g.input_ids().is_empty());
    assert!(g.output_ids().is_empty());

    // Removing an operator should remove it as the source node for its outputs.
    let val_id = g.add_value(Some("value2"), None, None).unwrap();
    let (op_id, out_id) = g.add_simple_op("Mul", Mul {}, &[val_id, val_id]).unwrap();
    assert!(g.get_source_node(out_id).is_some());

    g.remove_nodes(&[op_id]);

    assert!(g.get_source_node(out_id).is_none());
}

/// Create a graph which outputs a random vector of length `len` from a
/// `RandomUniform` node named `name`.
#[cfg(feature = "random")]
fn random_uniform_graph(name: &str, len: usize) -> (Graph, NodeId) {
    use crate::ops::RandomUniform;

    let mut g = Graph::new();
    let op = RandomUniform {
        low: 0.,
        high: 1.,
        shape: vec![len],
        seed: None,
    };
    let (_, out) = g.add_simple_op(name, op, &[]).unwrap();
    g.set_output_ids(&[out]);
    (g, out)
}

#[cfg(feature = "random")]
#[test]
fn test_run_seed() {
    use crate::ops::RandomUniform;

    let mut g = Graph::new();
    let make_op = || RandomUniform {
        low: 0.,
        high: 1.,
        shape: vec![10],
        seed: None,
    };
    let (_, out_a) = g.add_simple_op("rand_a", make_op(), &[]).unwrap();
    let (_, out_b) = g.add_simple_op("rand_b", make_op(), &[]).unwrap();

    let run = |seed: Option<u64>| -> [Tensor<f32>; 2] {
        let opts = RunOptions::default().with_seed(seed);
        let outputs = g.run(vec![], &[out_a, out_b], None, Some(opts)).unwrap();
        let [a, b] = outputs.try_into().unwrap();
        [a.try_into().unwrap(), b.try_into().unwrap()]
    };

    // Runs with the same seed produce the same outputs.
    let [a, b] = run(Some(1));
    assert_eq!(run(Some(1)), [a.clone(), b.clone()]);

    // Nodes with different names produce different outputs.
    assert_ne!(a, b);

    // Runs with different seeds produce different outputs.
    let [a_2, _] = run(Some(2));
    assert_ne!(a, a_2);

    // Without a seed, each run produces different outputs.
    assert_ne!(run(None), run(None));
}

#[cfg(feature = "random")]
#[test]
fn test_subgraph_run_seed() {
    use crate::ops::Loop;

    let mut g = Graph::new();

    // Add two `If` nodes whose branches contain random nodes with the same
    // name.
    let cond = g
        .add_constant(Some("cond"), Tensor::from(1i32).into_arc())
        .unwrap();
    let mut if_outputs = Vec::new();
    for if_name in ["if_a", "if_b"] {
        let op = If {
            then_branch: random_uniform_graph("rand", 4).0,
            else_branch: random_uniform_graph("rand", 4).0,
        };
        let (_, out) = g.add_simple_op(if_name, op, &[cond]).unwrap();
        if_outputs.push(out);
    }

    // Add a `Loop` whose body contains a random node.
    let body = {
        let (mut body, rand_out) = random_uniform_graph("rand", 4);
        let iter_num = body.add_value(Some("iter_num"), None, None).unwrap();
        let cond = body.add_value(Some("cond"), None, None).unwrap();
        body.set_input_ids(&[iter_num, cond]);
        body.set_output_ids(&[cond, rand_out]);
        body
    };
    let trip_count = g
        .add_constant(Some("trip_count"), Tensor::from(3i32).into_arc())
        .unwrap();
    let (_, loop_out) = g
        .add_simple_op("loop", Loop { body }, &[trip_count, cond])
        .unwrap();

    let run = || -> [Tensor<f32>; 3] {
        let opts = RunOptions::default().with_seed(Some(1));
        let outputs = g
            .run(
                vec![],
                &[if_outputs[0], if_outputs[1], loop_out],
                None,
                Some(opts),
            )
            .unwrap();
        let [a, b, c] = outputs.try_into().unwrap();
        [
            a.try_into().unwrap(),
            b.try_into().unwrap(),
            c.try_into().unwrap(),
        ]
    };

    // Runs with the same seed produce the same outputs.
    let outputs = run();
    assert_eq!(run(), outputs);
    let [if_a, if_b, loop_out] = outputs;

    // Nodes with the same name in different subgraphs produce different
    // outputs.
    assert_ne!(if_a, if_b);

    // Each loop iteration produces different outputs.
    assert_eq!(loop_out.shape(), [3, 4]);
    let iters: Vec<_> = loop_out.axis_iter(0).collect();
    assert_ne!(iters[0], iters[1]);
    assert_ne!(iters[1], iters[2]);
}
