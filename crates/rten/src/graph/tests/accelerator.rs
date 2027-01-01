//! Tests for running graphs with an accelerator.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use rten_tensor::Tensor;
use rten_tensor::prelude::*;
use rustc_hash::FxHashMap;

use crate::accel::{
    Accelerator, AcceleratorError, AcceleratorRun, HostValues, IsLastUse, RunOpError,
};
use crate::buffer_pool::BufferPool;
use crate::graph::accelerator_session::ACCELERATOR_OVERHEAD;
use crate::graph::{Graph, NodeId, OperatorNode, RunError, RunErrorKind, RunOptions};
use crate::operator::{InputList, OpRunContext};
use crate::ops::{Add, If, Mul, Relu, Shape};
use crate::timing::{Device, Profiler};
use crate::value::{DataType, Value, ValueMeta, ValueType};

/// A call to [`FakeAccelerator`].
#[derive(Clone, Debug, PartialEq)]
enum Event {
    RunOp(NodeId),
    Read(Vec<NodeId>),
    Remove(NodeId),
}

/// Time that [`FakeAccelerator`] reports for each operator.
const OP_TIME: Duration = Duration::from_millis(1);

/// Time that [`FakeAccelerator::run_op`](AcceleratorRun::run_op) takes.
const RUN_OP_TIME: Duration = Duration::from_millis(3);

/// Accelerator which uses the CPU to run operators, and records how it is used.
#[derive(Debug, Default)]
struct FakeAccelerator {
    /// Result of trying to run each operator. Others are unsupported.
    ops: FxHashMap<NodeId, Result<(), RunOpError>>,

    /// Fail when values are read.
    fail_reads: bool,

    events: Mutex<Vec<Event>>,
}

impl FakeAccelerator {
    fn new(ops: &[(NodeId, Result<(), RunOpError>)]) -> Self {
        Self {
            ops: ops.iter().cloned().collect(),
            ..Default::default()
        }
    }

    fn add_event(&self, event: Event) {
        self.events.lock().unwrap().push(event);
    }

    /// Return calls since this was last used.
    fn take_events(&self) -> Vec<Event> {
        std::mem::take(&mut self.events.lock().unwrap())
    }
}

impl Accelerator for FakeAccelerator {
    fn start_run(&self, _profile: bool) -> Result<Box<dyn AcceleratorRun + '_>, AcceleratorError> {
        Ok(Box::new(FakeRun {
            accelerator: self,
            values: FxHashMap::default(),
            timings: Vec::new(),
        }))
    }
}

struct FakeRun<'a> {
    accelerator: &'a FakeAccelerator,
    values: FxHashMap<NodeId, Value>,
    timings: Vec<(NodeId, Duration)>,
}

impl AcceleratorRun for FakeRun<'_> {
    fn run_op(
        &mut self,
        op_id: NodeId,
        op_node: &OperatorNode,
        host_values: &HostValues,
        _is_last_use: &IsLastUse,
        pool: &BufferPool,
    ) -> Result<(), RunOpError> {
        self.accelerator
            .ops
            .get(&op_id)
            .cloned()
            .unwrap_or(Err(RunOpError::unsupported("not supported")))?;

        let mut inputs = InputList::new();
        for id in op_node.input_ids() {
            inputs.push_optional(id.map(|id| match self.values.get(&id) {
                Some(value) => value.as_view(),
                None => host_values(id).expect("input should be available"),
            }));
        }
        let ctx = OpRunContext::new(pool, &inputs, op_node.output_mask());
        let outputs = op_node.operator().run(&ctx).unwrap();
        for (id, output) in op_node.output_ids().iter().zip(outputs) {
            self.values.insert(id.unwrap(), output);
        }
        std::thread::sleep(RUN_OP_TIME);
        self.timings.push((op_id, OP_TIME));
        self.accelerator.add_event(Event::RunOp(op_id));
        Ok(())
    }

    fn dtype_and_shape(&self, id: NodeId) -> Option<(DataType, &[usize])> {
        Some(match self.values.get(&id)? {
            Value::FloatTensor(value) => (DataType::Float, value.shape()),
            Value::Int32Tensor(value) => (DataType::Int32, value.shape()),
            _ => panic!("unexpected type"),
        })
    }

    fn read(
        &mut self,
        ids: &[NodeId],
        _pool: &BufferPool,
    ) -> Result<Vec<(NodeId, Value)>, AcceleratorError> {
        let values: Vec<_> = ids
            .iter()
            .filter_map(|id| Some((*id, self.values.get(id)?.clone())))
            .collect();
        if !values.is_empty() {
            if self.accelerator.fail_reads {
                return Err(AcceleratorError("read failed".to_string()));
            }
            let ids = values.iter().map(|(id, _)| *id).collect();
            self.accelerator.add_event(Event::Read(ids));
        }
        Ok(values)
    }

    fn take_timings(&mut self) -> Result<Vec<(NodeId, Duration)>, AcceleratorError> {
        Ok(std::mem::take(&mut self.timings))
    }

    fn remove(&mut self, id: NodeId) {
        if self.values.remove(&id).is_some() {
            self.accelerator.add_event(Event::Remove(id));
        }
    }
}

/// A graph which computes `sum = relu(x) * relu(x) + x` and the shape of `relu(x)`.
struct TestGraph {
    graph: Graph,
    x: NodeId,

    relu_op: NodeId,
    relu: NodeId,
    mul_op: NodeId,
    product: NodeId,
    shape_op: NodeId,
    shape: NodeId,
    add_op: NodeId,
    sum: NodeId,
}

impl TestGraph {
    fn new() -> TestGraph {
        let mut graph = Graph::new();
        let x = graph.add_value(Some("x"), None, None).unwrap();
        let (relu_op, relu) = graph.add_simple_op("relu", Relu {}, &[x]).unwrap();
        let (mul_op, product) = graph.add_simple_op("mul", Mul {}, &[relu, relu]).unwrap();
        let shape = Shape {
            start: None,
            end: None,
        };
        let (shape_op, shape) = graph.add_simple_op("shape", shape, &[relu]).unwrap();
        let (add_op, sum) = graph.add_simple_op("add", Add {}, &[product, x]).unwrap();
        TestGraph {
            graph,
            x,
            relu_op,
            relu,
            mul_op,
            product,
            shape_op,
            shape,
            add_op,
            sum,
        }
    }

    /// Run the operators in a fixed order.
    fn run<'a>(
        &'a self,
        outputs: &[NodeId],
        profiler: Option<&mut Profiler<'a>>,
        opts: &RunOptions,
    ) -> Result<Vec<Value>, RunError> {
        self.graph.run_plan(
            vec![(self.x, Tensor::from([-1f32, 2.]).into())],
            &[self.relu_op, self.mul_op, self.shape_op, self.add_op],
            outputs,
            None, /* captures */
            &BufferPool::new(),
            None, /* weight_cache */
            profiler,
            opts,
        )
    }
}

#[test]
fn test_accelerator_and_cpu_ops() {
    for cpu_reason in [
        RunOpError::unsupported("not supported"),
        RunOpError::NotWorthwhile,
    ] {
        let test = TestGraph::new();
        let accelerator = Arc::new(FakeAccelerator::new(&[
            (test.relu_op, Ok(())),
            (test.mul_op, Ok(())),
            (test.add_op, Err(cpu_reason)),
        ]));
        test.graph.set_accelerator(accelerator.clone());

        let opts = RunOptions::default();
        let outputs = test.run(&[test.shape, test.sum], None, &opts).unwrap();
        assert_eq!(
            outputs,
            [
                Value::from(Tensor::from([2i32])),
                Value::from(Tensor::from([-1f32, 6.])),
            ]
        );
        assert_eq!(
            accelerator.take_events(),
            [
                Event::RunOp(test.relu_op),
                Event::RunOp(test.mul_op),
                // `relu` is not read, because the CPU only needs its shape.
                Event::Remove(test.relu),
                Event::Read(vec![test.product]),
                Event::Remove(test.product),
            ]
        );

        // Outputs are read at the end, unless the CPU already needed them.
        let outputs = test
            .run(&[test.relu, test.product, test.sum], None, &opts)
            .unwrap();
        assert_eq!(
            outputs,
            [[0., 2.], [0., 4.], [-1., 6.]].map(|x| Value::from(Tensor::from(x)))
        );
        assert_eq!(
            accelerator.take_events(),
            [
                Event::RunOp(test.relu_op),
                Event::RunOp(test.mul_op),
                Event::Read(vec![test.product]),
                Event::Read(vec![test.relu]),
            ]
        );
    }
}

#[test]
fn test_accelerator_with_subgraph() {
    let mut graph = Graph::new();
    let x = graph.add_value(Some("x"), None, None).unwrap();
    let (relu_op, relu) = graph.add_simple_op("relu", Relu {}, &[x]).unwrap();
    let cond = graph
        .add_constant(Some("cond"), Tensor::from(1i32).into_arc())
        .unwrap();
    let relu_name = graph.node_name(relu);
    let branch = || {
        let mut branch = Graph::new();
        let value = branch.add_value(Some(&relu_name), None, None).unwrap();
        let (_, output) = branch
            .add_simple_op("mul", Mul {}, &[value, value])
            .unwrap();
        branch.set_captures(&[value]);
        branch.set_output_ids(&[output]);
        branch
    };
    let if_op = If {
        then_branch: branch(),
        else_branch: branch(),
    };
    let (_, output) = graph.add_simple_op("if", if_op, &[cond]).unwrap();
    let accelerator = Arc::new(FakeAccelerator::new(&[(relu_op, Ok(()))]));
    graph.set_accelerator(accelerator.clone());

    let input = Tensor::from([-1f32, 2.]);
    let outputs = graph
        .run(vec![(x, input.into())], &[output], None, None)
        .unwrap();

    assert_eq!(outputs, [Value::from(Tensor::from([0f32, 4.]))]);
    // Values that are captured by subgraphs are copied to the CPU. This happens once
    // although both branches use the value.
    assert_eq!(
        accelerator.take_events(),
        [
            Event::RunOp(relu_op),
            Event::Read(vec![relu]),
            Event::Remove(relu),
        ]
    );
}

/// Test an operator which only uses the shape of an accelerated value that doesn't
/// contain floats.
#[test]
fn test_accelerator_with_int_value() {
    let mut graph = Graph::new();
    let x = graph.add_value(Some("x"), None, None).unwrap();
    let shape = || Shape {
        start: None,
        end: None,
    };
    let (shape_op, x_shape) = graph.add_simple_op("shape", shape(), &[x]).unwrap();
    let (rank_op, rank) = graph.add_simple_op("rank", shape(), &[x_shape]).unwrap();
    let accelerator = Arc::new(FakeAccelerator::new(&[(shape_op, Ok(()))]));
    graph.set_accelerator(accelerator.clone());

    let mut profiler = Profiler::with_capacity(0);
    let opts = RunOptions {
        timing_by_shape: true,
        ..Default::default()
    };
    let outputs = graph
        .run_plan(
            vec![(x, Tensor::<f32>::zeros(&[3, 4, 5]).into())],
            &[shape_op, rank_op],
            &[rank, x_shape],
            None, /* captures */
            &BufferPool::new(),
            None, /* weight_cache */
            Some(&mut profiler),
            &opts,
        )
        .unwrap();

    assert_eq!(
        outputs,
        [
            Value::from(Tensor::from([3i32])),
            Value::from(Tensor::from([3i32, 4, 5])),
        ]
    );
    assert_eq!(
        accelerator.take_events(),
        [Event::RunOp(shape_op), Event::Read(vec![x_shape])]
    );
    let expected_meta = ValueMeta {
        dtype: ValueType::Tensor(DataType::Int32),
        shape: vec![3],
    };
    let rank_record = &profiler.records()[0];
    assert_eq!(rank_record.node_name, "rank");
    assert_eq!(
        rank_record.input_meta,
        [(Some(x_shape), Some(expected_meta))]
    );
}

#[test]
fn test_accelerator_errors() {
    struct Case {
        mul_result: Result<(), RunOpError>,
        fail_reads: bool,
        expected_node: Option<&'static str>,
        expected_message: &'static str,
    }

    let failure = AcceleratorError("out of memory".to_string());
    let cases = [
        Case {
            mul_result: Err(failure.into()),
            fail_reads: false,
            expected_node: Some("mul"),
            expected_message: "operator \"mul\" failed on accelerator: out of memory",
        },
        // Failure when reading an operator's input
        Case {
            mul_result: Ok(()),
            fail_reads: true,
            expected_node: None,
            expected_message: "accelerator error: read failed",
        },
    ];

    for Case {
        mul_result,
        fail_reads,
        expected_node,
        expected_message,
    } in cases
    {
        let test = TestGraph::new();
        let ops = [(test.relu_op, Ok(())), (test.mul_op, mul_result)];
        test.graph.set_accelerator(Arc::new(FakeAccelerator {
            fail_reads,
            ..FakeAccelerator::new(&ops)
        }));

        let err = test
            .run(&[test.sum], None, &RunOptions::default())
            .unwrap_err();

        assert_eq!(err.kind(), RunErrorKind::AcceleratorError);
        assert_eq!(err.node_path(), [expected_node]);
        assert_eq!(err.to_string(), expected_message);
    }
}

#[test]
fn test_accelerator_profile() {
    let test = TestGraph::new();
    let ops = [(test.relu_op, Ok(())), (test.mul_op, Ok(()))];
    test.graph
        .set_accelerator(Arc::new(FakeAccelerator::new(&ops)));

    for verbose in [false, true] {
        let mut profiler = Profiler::with_capacity(0);
        let opts = RunOptions {
            timing_by_shape: true,
            verbose,
            ..Default::default()
        };
        test.run(&[test.shape, test.sum], Some(&mut profiler), &opts)
            .unwrap();

        let records = profiler.records();
        let names: Vec<_> = records.iter().map(|record| record.name).collect();
        assert_eq!(names, ["Shape", "Add", "Relu", "Mul", ACCELERATOR_OVERHEAD]);
        let [shape, add, relu, mul, overhead] = records else {
            unreachable!();
        };
        let devices: Vec<_> = records.iter().map(|record| record.device).collect();
        let (cpu, gpu) = (Some(Device::Cpu), Some(Device::Gpu));
        assert_eq!(devices, [cpu, cpu, gpu, gpu, None]);

        // Shape doesn't wait, as it only uses the shape of its input.
        let usage = profiler.gpu_usage().unwrap();
        let mut gpu_ops = usage.ops.clone();
        gpu_ops.sort();
        assert_eq!(gpu_ops, ["Mul", "Relu"]);
        assert_eq!(usage.waits, ["Add"]);

        let meta = |id| {
            let meta = ValueMeta {
                dtype: ValueType::Tensor(DataType::Float),
                shape: vec![2],
            };
            (Some(id), Some(meta))
        };
        assert_eq!(shape.input_meta, [meta(test.relu)]);
        assert_eq!(add.input_meta, [meta(test.product), meta(test.x)]);
        assert_eq!(relu.input_meta, [meta(test.x)]);
        assert_eq!(mul.input_meta, [meta(test.relu), meta(test.relu)]);

        assert_eq!([relu.elapsed, mul.elapsed], [OP_TIME; 2]);
        assert!(overhead.elapsed >= 2 * (RUN_OP_TIME - OP_TIME));
    }
}
