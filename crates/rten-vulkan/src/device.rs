use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use ash::vk;
use rten_gpu::{Buffer, Commands, Device, GpuError, Kernel};

use crate::commands::{Queue, VulkanCommands};
use crate::context::{Context, MAX_BUFFERS, MAX_PUSH_CONSTANTS, vk_error};

macro_rules! shaders {
    ($($name:literal),* $(,)?) => {
        [$(($name, include_bytes!(concat!("shaders/spv/", $name, ".spv")))),*]
    };
}

/// Names and SPIR-V code of kernels, in alphabetical order.
const SHADERS: [(&str, &[u8]); 21] = shaders![
    "attention",
    "binary",
    "col2im",
    "conv_depthwise",
    "fill",
    "gather",
    "grid_sample",
    "gru_step",
    "im2col",
    "layer_norm",
    "matmul",
    "matmul_output",
    "pool",
    "reduce",
    "resize_linear",
    "select",
    "softmax",
    "unary",
    "winograd_input",
    "winograd_output",
    "winograd_weights",
];

/// A kernel and the number of invocations in each workgroup.
type PipelineKey = (Kernel, u32);

/// A connection to a GPU and a cache of compiled kernels.
pub struct VulkanDevice {
    context: Arc<Context>,
    descriptor_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipelines: Mutex<HashMap<PipelineKey, vk::Pipeline>>,

    /// Queues that are not in use.
    queues: Mutex<Vec<Queue>>,
}

impl fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanDevice")
            .field("name", &self.name())
            .field("unified_memory", &self.context.unified_memory)
            .finish_non_exhaustive()
    }
}

impl VulkanDevice {
    /// Connect to the most capable GPU.
    pub fn new() -> Result<VulkanDevice, GpuError> {
        Self::with_context(Context::new(true /* use_unified_memory */)?)
    }

    fn with_context(context: Context) -> Result<VulkanDevice, GpuError> {
        // Kernels which use fewer buffers ignore the remaining bindings.
        let bindings: [_; MAX_BUFFERS] = std::array::from_fn(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // Safety: Arguments are valid.
        let descriptor_layout = unsafe { context.device.create_descriptor_set_layout(&info, None) }
            .map_err(vk_error)?;

        let push_constants = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(MAX_PUSH_CONSTANTS as u32);
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&descriptor_layout))
            .push_constant_ranges(std::slice::from_ref(&push_constants));
        // Safety: Arguments are valid.
        let pipeline_layout =
            unsafe { context.device.create_pipeline_layout(&info, None) }.map_err(vk_error)?;
        Ok(VulkanDevice {
            context: Arc::new(context),
            descriptor_layout,
            pipeline_layout,
            pipelines: Mutex::new(HashMap::new()),
            queues: Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        &self.context
    }

    pub(crate) fn pipeline_layout(&self) -> vk::PipelineLayout {
        self.pipeline_layout
    }

    /// Return a compiled kernel.
    pub(crate) fn pipeline(
        &self,
        kernel: Kernel,
        workgroup_size: u32,
    ) -> Result<vk::Pipeline, GpuError> {
        let key = (kernel, workgroup_size);
        let mut pipelines = self.pipelines.lock().unwrap();
        if let Some(pipeline) = pipelines.get(&key) {
            return Ok(*pipeline);
        }

        let (_, code) = SHADERS
            .iter()
            .find(|(name, _)| *name == kernel.name)
            .ok_or(GpuError::Unsupported("kernel is not available"))?;
        let code: Vec<u32> = code
            .as_chunks()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();

        // Values for `VARIANT` and `local_size_x_id` in `common.glsl`.
        let constants = [kernel.variant as u32, workgroup_size];
        let entries = [0, 1].map(|id| {
            vk::SpecializationMapEntry::default()
                .constant_id(id)
                .offset(id * 4)
                .size(4)
        });
        let constant_data: Vec<u8> = constants
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        let specialization = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&constant_data);

        let device = &self.context.device;
        // Safety: The code was compiled for the features that are enabled. The
        // module is not used after creating the pipeline.
        let pipeline = unsafe {
            let info = vk::ShaderModuleCreateInfo::default().code(&code);
            let module = device.create_shader_module(&info, None).map_err(vk_error)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&specialization);
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.pipeline_layout);
            let result = device.create_compute_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&info),
                None,
            );
            device.destroy_shader_module(module, None);
            result.map_err(|(_, err)| vk_error(err))?[0]
        };
        pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    fn new_commands(&self) -> Result<VulkanCommands<'_>, GpuError> {
        let unused = self.queues.lock().unwrap().pop();
        let queue = match unused {
            Some(queue) => queue,
            None => Queue::new(&self.context)?,
        };
        Ok(VulkanCommands::new(self, queue))
    }

    /// Return a queue which can be used by later commands.
    pub(crate) fn release_queue(&self, queue: Queue) {
        self.queues.lock().unwrap().push(queue);
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        let device = &self.context.device;
        // Safety: Commands which use these have completed. Usually they already have,
        // but the wait is needed if `VulkanCommands` was leaked. The lock prevents the
        // queue being used by other threads.
        unsafe {
            let queue = self.context.queue.lock().unwrap();
            let _ = device.queue_wait_idle(*queue);
            for pipeline in self.pipelines.lock().unwrap().values() {
                device.destroy_pipeline(*pipeline, None);
            }
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.descriptor_layout, None);
        }
    }
}

// Safety: Buffers are newly allocated, and are initialized from `data`.
unsafe impl Device for VulkanDevice {
    fn name(&self) -> String {
        self.context.name.clone()
    }

    fn alloc(&self, byte_len: usize) -> Result<Arc<dyn Buffer>, GpuError> {
        Ok(Arc::new(self.context.alloc(byte_len)?))
    }

    fn alloc_with_data(&self, data: &[u8]) -> Result<Arc<dyn Buffer>, GpuError> {
        let buffer = self.context.alloc(data.len())?;
        if let Some(ptr) = buffer.mapped() {
            // Safety: The buffer is at least as large as `data`, and is not used by
            // any commands yet.
            unsafe { ptr.copy_from_nonoverlapping(data.as_ptr(), data.len()) };
        } else {
            // Copy large buffers in parts to limit the size of the staging buffer.
            const CHUNK_SIZE: usize = 16 << 20;
            let mut commands = self.new_commands()?;
            for (i, chunk) in data.chunks(CHUNK_SIZE).enumerate() {
                commands.copy_to_buffer(chunk, &buffer, i * CHUNK_SIZE)?;
                commands.finish()?;
            }
        }
        Ok(Arc::new(buffer))
    }

    fn commands(&self) -> Result<Box<dyn Commands + '_>, GpuError> {
        Ok(Box::new(self.new_commands()?))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

    use rten_gpu::{BufferPool, Device, Encoder, UnaryOp, kernel_signatures, testing};

    use super::{SHADERS, VulkanDevice};
    use crate::context::Context;

    /// Return devices which do and don't use unified memory, if it is available.
    ///
    /// Tests take turns to use the devices, because MoltenVK 1.4.2 can lose the
    /// device if it is used by several threads.
    fn devices() -> MutexGuard<'static, [VulkanDevice; 2]> {
        static DEVICES: LazyLock<Mutex<[VulkanDevice; 2]>> = LazyLock::new(|| {
            Mutex::new([true, false].map(|use_unified_memory| {
                VulkanDevice::with_context(Context::new(use_unified_memory).unwrap()).unwrap()
            }))
        });
        DEVICES.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn run_test(test: fn(&dyn Device)) {
        devices().iter().for_each(|device| test(device));
    }

    rten_gpu::device_tests!(run_test);

    #[test]
    #[should_panic(expected = "buffer should be from the same device")]
    fn test_buffer_from_other_device() {
        let devices = devices();
        let x = (&devices[0] as &dyn Device).tensor(&[1f32], &[1]).unwrap();
        let mut encoder = Encoder::new(&devices[1], BufferPool::new()).unwrap();
        let _ = encoder.unary(UnaryOp::Exp, &x);
    }

    #[test]
    fn test_all_kernels_have_shaders() {
        let shared = kernel_signatures().into_iter().map(|kernel| kernel.name);
        let mut names: Vec<_> = shared.chain(["attention", "matmul"]).collect();
        names.sort();
        assert_eq!(SHADERS.map(|(name, _)| name).as_slice(), names);
    }

    #[test]
    #[cfg_attr(
        target_os = "macos",
        ignore = "MoltenVK 1.4.2 loses the device if it is used by several threads"
    )]
    fn test_concurrent_encoders() {
        run_test(testing::test_concurrent_encoders);
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_matmul_few_rows() {
        testing::bench_matmul_few_rows(&devices()[0]);
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_attention() {
        testing::bench_attention(&devices()[0]);
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_matmul() {
        testing::bench_matmul(&devices()[0]);
    }
}
