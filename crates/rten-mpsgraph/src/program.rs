use std::ffi::c_void;
use std::fmt;
use std::ptr::NonNull;

use objc2::AnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSData, NSDictionary, NSNumber};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions,
};
use objc2_metal_performance_shaders::{MPSCommandBuffer, MPSDataType};
use objc2_metal_performance_shaders_graph::{
    MPSGraph, MPSGraphCompilationDescriptor, MPSGraphConvolution2DOpDescriptor, MPSGraphDevice,
    MPSGraphExecutable, MPSGraphGRUDescriptor, MPSGraphOptimization, MPSGraphPaddingMode,
    MPSGraphPaddingStyle, MPSGraphPooling2DOpDescriptor, MPSGraphRNNActivation, MPSGraphResizeMode,
    MPSGraphShapedType, MPSGraphTensor, MPSGraphTensorData, MPSGraphTensorNamedDataLayout,
};

use crate::Error;
use crate::graph::{
    BinaryOp, ConvParams, Graph, GruDirection, Op, PoolKind, PoolParams, ReduceOp, ResizeMode,
    UnaryOp, Var,
};
use rten_base::f16::{f16_to_f32, f32_to_f16};

type Tensor = Retained<MPSGraphTensor>;

/// Format of values in a compiled graph.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Precision {
    /// Half precision. Values with a magnitude above 65504 overflow.
    Half,
    Single,
}

impl Precision {
    fn data_type(self) -> MPSDataType {
        match self {
            Precision::Half => MPSDataType::Float16,
            Precision::Single => MPSDataType::Float32,
        }
    }

    fn element_size(self) -> usize {
        match self {
            Precision::Half => 2,
            Precision::Single => 4,
        }
    }
}

/// Options for compiling graphs.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Options {
    pub precision: Precision,

    /// Only use the GPU, rather than letting MPSGraph choose which hardware to use.
    pub gpu_only: bool,
}

/// A connection to the GPU.
#[derive(Clone)]
pub struct Device {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

// Safety: `MTLDevice` and `MTLCommandQueue` can be used from any thread.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl Device {
    /// Connect to the default GPU.
    pub fn new() -> Result<Device, Error> {
        let error = |details: &str| Error(details.to_string());
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| error("no GPU available"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| error("failed to create queue"))?;
        Ok(Device { device, queue })
    }
}

/// Values of a constant.
#[derive(Clone)]
pub struct Weight(Retained<NSData>);

// Safety: The data is never modified.
unsafe impl Send for Weight {}
unsafe impl Sync for Weight {}

impl Weight {
    /// Copy `data`, after converting it to the given precision.
    pub fn new(data: &[f32], precision: Precision) -> Weight {
        Weight(match precision {
            Precision::Half => {
                let mut halves = vec![0u16; data.len()];
                f32_to_f16(data, &mut halves);
                // Safety: Any initialized memory can be read as bytes.
                let bytes = unsafe {
                    std::slice::from_raw_parts(halves.as_ptr().cast(), size_of_val(&halves[..]))
                };
                NSData::with_bytes(bytes)
            }
            Precision::Single => {
                // Safety: As above.
                let bytes =
                    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), size_of_val(data)) };
                NSData::with_bytes(bytes)
            }
        })
    }
}

/// Memory for an input or output of a [`Program`].
struct IoBuffer {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    data: Retained<MPSGraphTensorData>,
    len: usize,
}

impl IoBuffer {
    fn new(device: &Device, var: &Var, precision: Precision) -> Result<IoBuffer, Error> {
        let byte_len = var.len() * precision.element_size();
        let buffer = device
            .device
            .newBufferWithLength_options(byte_len.max(1), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error("out of memory".to_string()))?;
        // Safety: The buffer has the size needed for this shape and type.
        let data = unsafe {
            MPSGraphTensorData::initWithMTLBuffer_shape_dataType(
                MPSGraphTensorData::alloc(),
                &buffer,
                &numbers(var.shape()),
                precision.data_type(),
            )
        };
        Ok(IoBuffer {
            buffer,
            data,
            len: var.len(),
        })
    }
}

/// A compiled [`Graph`], and memory for its inputs and outputs.
pub struct Program {
    executable: Retained<MPSGraphExecutable>,
    inputs: Vec<IoBuffer>,
    outputs: Vec<IoBuffer>,

    /// Inputs and outputs in the order that the executable expects.
    input_data: Retained<NSArray<MPSGraphTensorData>>,
    output_data: Retained<NSArray<MPSGraphTensorData>>,

    device: Device,
    precision: Precision,
}

// Safety: The objects are not tied to the thread which created them.
unsafe impl Send for Program {}

impl fmt::Debug for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Program")
            .field("n_inputs", &self.inputs.len())
            .field("n_outputs", &self.outputs.len())
            .finish_non_exhaustive()
    }
}

impl Program {
    /// Compile a graph.
    ///
    /// `outputs` are the values to compute. `weights` returns the value for the key in each
    /// [`Op::Weight`]. It must use the precision specified in `options`.
    pub fn compile(
        device: &Device,
        graph: &Graph,
        outputs: &[Var],
        weights: &dyn Fn(u32) -> Option<Weight>,
        options: Options,
    ) -> Result<Program, Error> {
        autoreleasepool(|_| Self::compile_inner(device, graph, outputs, weights, options))
    }

    fn compile_inner(
        device: &Device,
        graph: &Graph,
        outputs: &[Var],
        weights: &dyn Fn(u32) -> Option<Weight>,
        options: Options,
    ) -> Result<Program, Error> {
        let data_type = options.precision.data_type();
        // Safety: This has no preconditions.
        let builder = GraphBuilder {
            graph: unsafe { MPSGraph::new() },
            data_type,
        };

        let mut tensors: Vec<Tensor> = Vec::with_capacity(graph.len());
        let mut inputs = Vec::new();
        for (index, node) in graph.nodes().iter().enumerate() {
            let node_inputs: Vec<&MPSGraphTensor> =
                node.inputs.iter().map(|input| &*tensors[*input]).collect();
            let tensor = match node.op {
                Op::Weight(key) => {
                    let Some(Weight(data)) = weights(key) else {
                        return Err(Error(format!("missing weight {key}")));
                    };
                    let len: usize = node.shape.iter().product();
                    if data.len() != len * options.precision.element_size() {
                        return Err(Error(format!("weight {key} has the wrong size")));
                    }
                    // Safety: The data has the size needed for this shape and type.
                    unsafe {
                        builder.graph.constantWithData_shape_dataType(
                            &data,
                            &numbers(&node.shape),
                            data_type,
                        )
                    }
                }
                _ => builder.op(&node.op, &node_inputs, &node.shape)?,
            };

            // Safety: This has no preconditions.
            let shape: Option<Vec<usize>> = unsafe { tensor.shape() }
                .map(|shape| shape.iter().map(|size| size.as_usize()).collect());
            if shape.as_ref() != Some(&node.shape) {
                return Err(Error(format!(
                    "expected output of {:?} to have shape {:?}, but got {shape:?}",
                    node.op, node.shape
                )));
            }
            if node.op == Op::Input {
                inputs.push((index, node.shape.as_slice()));
            }
            tensors.push(tensor);
        }

        // Each output must be a different tensor, and not an input.
        let targets: Vec<Tensor> = outputs
            .iter()
            // Safety: The tensor belongs to the graph.
            .map(|output| unsafe {
                builder
                    .graph
                    .identityWithTensor_name(&tensors[output.index()], None)
            })
            .collect();

        let feed_tensors: Vec<&MPSGraphTensor> =
            inputs.iter().map(|(index, _)| &*tensors[*index]).collect();
        let feed_types: Vec<Retained<MPSGraphShapedType>> = inputs
            .iter()
            // Safety: This has no preconditions.
            .map(|(_, shape)| unsafe {
                MPSGraphShapedType::initWithShape_dataType(
                    MPSGraphShapedType::alloc(),
                    Some(&numbers(shape)),
                    data_type,
                )
            })
            .collect();
        let feeds = NSDictionary::from_retained_objects(&feed_tensors, &feed_types);

        // Safety: The tensors belong to the graph.
        let executable = unsafe {
            let descriptor = MPSGraphCompilationDescriptor::new();
            descriptor.setOptimizationLevel(if options.gpu_only {
                MPSGraphOptimization::Level0
            } else {
                MPSGraphOptimization::Level1
            });
            descriptor.setWaitForCompilationCompletion(true);
            builder
                .graph
                .compileWithDevice_feeds_targetTensors_targetOperations_compilationDescriptor(
                    Some(&MPSGraphDevice::deviceWithMTLDevice(&device.device)),
                    &feeds,
                    &NSArray::from_retained_slice(&targets),
                    None,
                    Some(&descriptor),
                )
        };

        let precision = options.precision;
        let inputs = inputs
            .iter()
            .map(|(index, shape)| {
                let buffer = IoBuffer::new(device, &Var::from_parts(*index, shape), precision)?;
                Ok((&*tensors[*index], buffer))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let outputs = outputs
            .iter()
            .zip(&targets)
            .map(|(var, target)| Ok((&**target, IoBuffer::new(device, var, precision)?)))
            .collect::<Result<Vec<_>, Error>>()?;

        // The executable's inputs can be in a different order from the graph's.
        let (input_data, output_data) = unsafe {
            (
                in_order(executable.feedTensors().as_deref(), &inputs)?,
                in_order(executable.targetTensors().as_deref(), &outputs)?,
            )
        };
        Ok(Program {
            executable,
            inputs: inputs.into_iter().map(|(_, buffer)| buffer).collect(),
            outputs: outputs.into_iter().map(|(_, buffer)| buffer).collect(),
            input_data,
            output_data,
            device: device.clone(),
            precision,
        })
    }

    /// Set the values of an input.
    ///
    /// Panics if `data` has the wrong length.
    pub fn set_input(&mut self, index: usize, data: &[f32]) {
        let input = &self.inputs[index];
        assert_eq!(data.len(), input.len);
        let dst = input.buffer.contents();
        // Safety: The buffer has space for `len` elements. It isn't used by the device,
        // because `run` waits for it to finish.
        unsafe {
            match self.precision {
                Precision::Half => f32_to_f16(
                    data,
                    std::slice::from_raw_parts_mut(dst.cast().as_ptr(), input.len),
                ),
                Precision::Single => std::slice::from_raw_parts_mut(dst.cast().as_ptr(), input.len)
                    .copy_from_slice(data),
            }
        }
    }

    /// Copy the values of an output to `data`.
    ///
    /// Panics if `data` has the wrong length.
    pub fn read_output(&self, index: usize, data: &mut [f32]) {
        let output = &self.outputs[index];
        assert_eq!(data.len(), output.len);
        let src: NonNull<c_void> = output.buffer.contents();
        // Safety: As for `set_input`. New buffers are filled with zeros.
        unsafe {
            match self.precision {
                Precision::Half => f16_to_f32(
                    std::slice::from_raw_parts(src.cast().as_ptr(), output.len),
                    data,
                ),
                Precision::Single => data
                    .copy_from_slice(std::slice::from_raw_parts(src.cast().as_ptr(), output.len)),
            }
        }
    }

    /// Run the program and wait for it to finish.
    pub fn run(&mut self) -> Result<(), Error> {
        autoreleasepool(|_| {
            // Safety: The inputs and outputs have the expected order, shapes and types.
            let commands = unsafe {
                let commands = MPSCommandBuffer::commandBufferFromCommandQueue(&self.device.queue);
                self.executable
                    .encodeToCommandBuffer_inputsArray_resultsArray_executionDescriptor(
                        &commands,
                        &self.input_data,
                        Some(&self.output_data),
                        None,
                    );
                // MPSGraph can replace the command buffer while encoding, so get the last one.
                commands.rootCommandBuffer()
            };
            commands.commit();
            commands.waitUntilCompleted();
            if commands.status() != MTLCommandBufferStatus::Completed {
                let details = commands
                    .error()
                    .map(|err| err.localizedDescription().to_string());
                return Err(Error(
                    details.unwrap_or_else(|| "unknown error".to_string()),
                ));
            }
            Ok(())
        })
    }
}

/// Return the data for each of an executable's inputs or outputs.
fn in_order(
    tensors: Option<&NSArray<MPSGraphTensor>>,
    buffers: &[(&MPSGraphTensor, IoBuffer)],
) -> Result<Retained<NSArray<MPSGraphTensorData>>, Error> {
    let Some(tensors) = tensors else {
        return Err(Error("unable to get inputs and outputs".to_string()));
    };
    let data = tensors
        .iter()
        .map(|tensor| {
            buffers
                .iter()
                .find(|(other, _)| std::ptr::eq(*other, &*tensor))
                .map(|(_, buffer)| buffer.data.clone())
                .ok_or_else(|| Error("unknown input or output".to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(NSArray::from_retained_slice(&data))
}

/// Convert sizes or indices to an array of numbers.
fn numbers(values: &[usize]) -> Retained<NSArray<NSNumber>> {
    let values: Vec<_> = values.iter().map(|x| NSNumber::new_usize(*x)).collect();
    NSArray::from_retained_slice(&values)
}

/// Adds operations to an `MPSGraph`.
struct GraphBuilder {
    graph: Retained<MPSGraph>,
    data_type: MPSDataType,
}

impl GraphBuilder {
    /// Add an operation, other than [`Op::Weight`].
    fn op(&self, op: &Op, inputs: &[&MPSGraphTensor], shape: &[usize]) -> Result<Tensor, Error> {
        let graph = &self.graph;
        let expected_inputs = match op {
            Op::Input | Op::Weight(_) | Op::Scalar(_) => 0..=0,
            Op::Binary(_) | Op::MatMul | Op::Conv(_) | Op::ConvTranspose(_) => 2..=2,
            Op::Concat { .. } => 1..=usize::MAX,
            Op::Gru(_) => 5..=6,
            _ => 1..=1,
        };
        if !expected_inputs.contains(&inputs.len()) {
            return Err(Error(format!("wrong number of inputs for {op:?}")));
        }

        // Safety: The inputs belong to the graph. MPSGraph checks that the shapes and
        // parameters are valid.
        Ok(unsafe {
            match op {
                Op::Input => graph.placeholderWithShape_dataType_name(
                    Some(&numbers(shape)),
                    self.data_type,
                    None,
                ),
                Op::Weight(_) => return Err(Error("unexpected weight".to_string())),
                Op::Scalar(value) => graph.constantWithScalar_shape_dataType(
                    f64::from(*value),
                    &numbers(shape),
                    self.data_type,
                ),
                Op::Unary(op) => self.unary(*op, inputs[0]),
                Op::LeakyRelu { alpha } => {
                    graph.leakyReLUWithTensor_alpha_name(inputs[0], f64::from(*alpha), None)
                }
                Op::Binary(op) => self.binary(*op, inputs[0], inputs[1]),
                Op::Softmax { axis } => {
                    graph.softMaxWithTensor_axis_name(inputs[0], *axis as isize, None)
                }
                Op::Reduce { kind, axes } => {
                    let (x, axes) = (inputs[0], numbers(axes));
                    match kind {
                        ReduceOp::Max => {
                            graph.reductionMaximumWithTensor_axes_name(x, Some(&axes), None)
                        }
                        ReduceOp::Mean => graph.meanOfTensor_axes_name(x, &axes, None),
                        ReduceOp::Min => {
                            graph.reductionMinimumWithTensor_axes_name(x, Some(&axes), None)
                        }
                        ReduceOp::Sum => {
                            graph.reductionSumWithTensor_axes_name(x, Some(&axes), None)
                        }
                    }
                }
                Op::MatMul => graph.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(
                    inputs[0], inputs[1], None,
                ),
                Op::Conv(params) => graph.convolution2DWithSourceTensor_weightsTensor_descriptor_name(
                    inputs[0],
                    inputs[1],
                    &*conv_descriptor(params)?,
                    None,
                ),
                Op::ConvTranspose(params) => graph
                    .convolutionTranspose2DWithSourceTensor_weightsTensor_outputShape_descriptor_name(
                        inputs[0],
                        inputs[1],
                        &numbers(shape),
                        &*conv_descriptor(params)?,
                        None,
                    ),
                Op::Pool(params) => self.pool(inputs[0], params)?,
                Op::Resize {
                    mode,
                    half_pixel,
                    align_corners,
                } => graph.resizeTensor_size_mode_centerResult_alignCorners_layout_name(
                    inputs[0],
                    &numbers(shape.get(2..).unwrap_or_default()),
                    match mode {
                        ResizeMode::Nearest => MPSGraphResizeMode::Nearest,
                        ResizeMode::Bilinear => MPSGraphResizeMode::Bilinear,
                    },
                    *half_pixel,
                    *align_corners,
                    MPSGraphTensorNamedDataLayout::NCHW,
                    None,
                ),
                Op::Reshape => graph.reshapeTensor_withShape_name(inputs[0], &numbers(shape), None),
                Op::Transpose { perm } => {
                    graph.transposeTensor_permutation_name(inputs[0], &numbers(perm), None)
                }
                Op::Broadcast => {
                    graph.broadcastTensor_toShape_name(inputs[0], &numbers(shape), None)
                }
                Op::Concat { axis } => graph.concatTensors_dimension_name(
                    &NSArray::from_slice(inputs),
                    *axis as isize,
                    None,
                ),
                Op::Slice {
                    starts,
                    ends,
                    steps,
                } => graph.sliceTensor_starts_ends_strides_name(
                    inputs[0],
                    &numbers(starts),
                    &numbers(ends),
                    &numbers(steps),
                    None,
                ),
                Op::Pad {
                    starts,
                    ends,
                    value,
                } => graph
                    .padTensor_withPaddingMode_leftPadding_rightPadding_constantValue_name(
                        inputs[0],
                        MPSGraphPaddingMode::Constant,
                        &numbers(starts),
                        &numbers(ends),
                        f64::from(*value),
                        None,
                    ),
                Op::Gru(direction) => self.gru(*direction, inputs)?,
            }
        })
    }

    /// # Safety
    ///
    /// `x` must belong to the graph.
    unsafe fn unary(&self, op: UnaryOp, x: &MPSGraphTensor) -> Tensor {
        let graph = &self.graph;
        // Safety: Checked by caller.
        unsafe {
            match op {
                UnaryOp::Abs => graph.absoluteWithTensor_name(x, None),
                UnaryOp::Ceil => graph.ceilWithTensor_name(x, None),
                UnaryOp::Cos => graph.cosWithTensor_name(x, None),
                UnaryOp::Erf => graph.erfWithTensor_name(x, None),
                UnaryOp::Exp => graph.exponentWithTensor_name(x, None),
                UnaryOp::Floor => graph.floorWithTensor_name(x, None),
                UnaryOp::Log => graph.logarithmWithTensor_name(x, None),
                UnaryOp::Neg => graph.negativeWithTensor_name(x, None),
                UnaryOp::Reciprocal => graph.reciprocalWithTensor_name(x, None),
                UnaryOp::Relu => graph.reLUWithTensor_name(x, None),
                UnaryOp::Sigmoid => graph.sigmoidWithTensor_name(x, None),
                UnaryOp::Sin => graph.sinWithTensor_name(x, None),
                UnaryOp::Sqrt => graph.squareRootWithTensor_name(x, None),
                UnaryOp::Square => graph.squareWithTensor_name(x, None),
                UnaryOp::Tanh => graph.tanhWithTensor_name(x, None),
            }
        }
    }

    /// # Safety
    ///
    /// `x` and `y` must belong to the graph.
    unsafe fn binary(&self, op: BinaryOp, x: &MPSGraphTensor, y: &MPSGraphTensor) -> Tensor {
        let graph = &self.graph;
        // Safety: Checked by caller.
        unsafe {
            match op {
                BinaryOp::Add => graph.additionWithPrimaryTensor_secondaryTensor_name(x, y, None),
                BinaryOp::Div => graph.divisionWithPrimaryTensor_secondaryTensor_name(x, y, None),
                BinaryOp::Max => graph.maximumWithPrimaryTensor_secondaryTensor_name(x, y, None),
                BinaryOp::Min => graph.minimumWithPrimaryTensor_secondaryTensor_name(x, y, None),
                BinaryOp::Mul => {
                    graph.multiplicationWithPrimaryTensor_secondaryTensor_name(x, y, None)
                }
                BinaryOp::Pow => graph.powerWithPrimaryTensor_secondaryTensor_name(x, y, None),
                BinaryOp::Sub => {
                    graph.subtractionWithPrimaryTensor_secondaryTensor_name(x, y, None)
                }
            }
        }
    }

    /// # Safety
    ///
    /// `x` must belong to the graph.
    unsafe fn pool(&self, x: &MPSGraphTensor, params: &PoolParams) -> Result<Tensor, Error> {
        let ([kernel_h, kernel_w], [stride_h, stride_w]) = (params.kernel, params.strides);
        let [top, left, bottom, right] = params.pads;
        // Safety: Checked by caller.
        unsafe {
            let descriptor = MPSGraphPooling2DOpDescriptor::descriptorWithKernelWidth_kernelHeight_strideInX_strideInY_dilationRateInX_dilationRateInY_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout(
                kernel_w,
                kernel_h,
                stride_w,
                stride_h,
                1,
                1,
                left,
                right,
                top,
                bottom,
                MPSGraphPaddingStyle::Explicit,
                MPSGraphTensorNamedDataLayout::NCHW,
            )
            .ok_or_else(|| Error("invalid pooling parameters".to_string()))?;
            Ok(match params.kind {
                PoolKind::Average { include_padding } => {
                    descriptor.setIncludeZeroPadToAverage(include_padding);
                    self.graph
                        .avgPooling2DWithSourceTensor_descriptor_name(x, &descriptor, None)
                }
                PoolKind::Max => {
                    self.graph
                        .maxPooling2DWithSourceTensor_descriptor_name(x, &descriptor, None)
                }
            })
        }
    }

    /// # Safety
    ///
    /// `inputs` must belong to the graph and contain at least 5 tensors.
    unsafe fn gru(
        &self,
        direction: GruDirection,
        inputs: &[&MPSGraphTensor],
    ) -> Result<Tensor, Error> {
        // Safety: Checked by caller.
        unsafe {
            let descriptor = MPSGraphGRUDescriptor::descriptor()
                .ok_or_else(|| Error("unable to create descriptor".to_string()))?;
            descriptor.setResetAfter(true);
            // These default to no activation, although the documentation says that the
            // defaults are the same as these (macOS 27.3).
            descriptor.setUpdateGateActivation(MPSGraphRNNActivation::Sigmoid);
            descriptor.setResetGateActivation(MPSGraphRNNActivation::Sigmoid);
            descriptor.setOutputGateActivation(MPSGraphRNNActivation::Tanh);
            descriptor.setReverse(direction == GruDirection::Reverse);
            descriptor.setBidirectional(direction == GruDirection::Bidirectional);
            let outputs = self
                .graph
                .GRUWithSourceTensor_recurrentWeight_inputWeight_bias_initState_mask_secondaryBias_descriptor_name(
                    inputs[0],
                    inputs[1],
                    Some(inputs[2]),
                    Some(inputs[3]),
                    inputs.get(5).copied(),
                    None,
                    Some(inputs[4]),
                    &descriptor,
                    None,
                );
            let states = outputs
                .firstObject()
                .ok_or_else(|| Error("missing output".to_string()))?;
            if direction == GruDirection::Reverse {
                // Steps are returned in the order that they were processed. This isn't the
                // case for the reverse direction of a bidirectional GRU.
                return Ok(self
                    .graph
                    .reverseTensor_axes_name(&states, &numbers(&[0]), None));
            }
            Ok(states)
        }
    }
}

fn conv_descriptor(
    params: &ConvParams,
) -> Result<Retained<MPSGraphConvolution2DOpDescriptor>, Error> {
    let ([stride_h, stride_w], [dilation_h, dilation_w]) = (params.strides, params.dilations);
    let [top, left, bottom, right] = params.pads;
    // Safety: This has no preconditions.
    let descriptor = unsafe {
        MPSGraphConvolution2DOpDescriptor::descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout(
            stride_w,
            stride_h,
            dilation_w,
            dilation_h,
            params.groups,
            left,
            right,
            top,
            bottom,
            MPSGraphPaddingStyle::Explicit,
            MPSGraphTensorNamedDataLayout::NCHW,
            MPSGraphTensorNamedDataLayout::OIHW,
        )
    };
    descriptor.ok_or_else(|| Error("invalid convolution parameters".to_string()))
}

#[cfg(test)]
mod tests {
    use super::{Device, Options, Precision, Program, Weight};
    use crate::graph::{BinaryOp, Graph, Op, UnaryOp};

    #[test]
    fn test_program() {
        let device = Device::new().unwrap();
        let mut graph = Graph::new();
        let bias = graph.input(&[2]);
        let x = graph.input(&[2, 3]);
        let y = graph.op(Op::Weight(7), &[], &[3, 2]);
        let product = graph.op(Op::MatMul, &[&x, &y], &[2, 2]);
        let sum = graph.op(Op::Binary(BinaryOp::Add), &[&product, &bias], &[2, 2]);
        let relu = graph.op(Op::Unary(UnaryOp::Relu), &[&sum], &[2, 2]);

        for precision in [Precision::Half, Precision::Single] {
            for gpu_only in [false, true] {
                let options = Options {
                    precision,
                    gpu_only,
                };
                let weight = Weight::new(&[1., 0., 0., -1., 2., 0.], precision);
                let weights = |key| (key == 7).then(|| weight.clone());
                let outputs = [sum.clone(), relu.clone(), x.clone()];
                let mut program =
                    Program::compile(&device, &graph, &outputs, &weights, options).unwrap();

                // Run more than once to check that inputs can be changed.
                for scale in [1., -2.] {
                    let input = [1., 2., 3., 4., 5., 6.].map(|x| x * scale);
                    program.set_input(0, &[1., 2.]);
                    program.set_input(1, &input);
                    program.run().unwrap();
                    let expected = [7., -2., 16., -5.].map(|x| x * scale);
                    let expected: [f32; 4] = std::array::from_fn(|i| expected[i] + [1., 2.][i % 2]);
                    let mut output = [0.; 4];
                    program.read_output(0, &mut output);
                    assert_eq!(output, expected);
                    program.read_output(1, &mut output);
                    assert_eq!(output, expected.map(|x| x.max(0.)));
                    let mut output = [0.; 6];
                    program.read_output(2, &mut output);
                    assert_eq!(output, input);
                }
            }
        }
    }

    #[test]
    fn test_unexpected_shape() {
        let device = Device::new().unwrap();
        let mut graph = Graph::new();
        let x = graph.input(&[2, 3]);
        let y = graph.op(Op::Transpose { perm: vec![1, 0] }, &[&x], &[2, 3]);
        let options = Options {
            precision: Precision::Half,
            gpu_only: false,
        };
        let err = Program::compile(&device, &graph, &[y], &|_| None, options).unwrap_err();
        assert!(err.0.contains("[3, 2]"), "unexpected error: {err}");
    }
}
