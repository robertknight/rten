use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;
use std::sync::{Arc, Mutex};

use ash::vk;
use rten_gpu::backend::{
    Buffer, CachedKernel, Commands, KernelFormat, KernelId, ShaderCode, dump_shader,
};
use rten_gpu::{Device, GpuError};

use crate::commands::{ELEMENTS_WORKGROUP_SIZE, Queue, VulkanCommands};
use crate::context::{Context, MAX_BUFFERS, MAX_PUSH_CONSTANTS, vk_error};

/// Range of sizes for workgroups in kernels which process rows.
const MIN_ROW_WORKGROUP_SIZE: usize = 32;
const MAX_ROW_WORKGROUP_SIZE: usize = 256;

/// Maximum number of subgroups in each workgroup for kernels which process rows.
///
/// This is the limit for reductions in kernels that are written using rten-gpu-kernel-ng.
const MAX_ROW_SUBGROUPS: usize = 32;

/// A kernel and the number of invocations in each dimension of a workgroup.
type PipelineKey = (KernelId, [u32; 3]);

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
        kernel: &CachedKernel,
        workgroup_size: [u32; 3],
    ) -> Result<vk::Pipeline, GpuError> {
        let key = (kernel.id(), workgroup_size);
        let existing = self.pipelines.lock().unwrap().get(&key).copied();
        if let Some(pipeline) = existing {
            return Ok(pipeline);
        }
        // Unlock the map, so that other threads can use and compile kernels at the same time.
        let use_full_subgroups = kernel.uses_subgroups();
        if use_full_subgroups && !workgroup_size[0].is_multiple_of(self.context.max_subgroup_size) {
            return Err(GpuError::Unsupported("GPU has a different subgroup size"));
        }
        let code = kernel.to_spirv()?;
        dump_shader(kernel, ShaderCode::SpirV(&code))?;
        let pipeline = self.compile_pipeline(&code, workgroup_size, use_full_subgroups)?;
        match self.pipelines.lock().unwrap().entry(key) {
            Entry::Vacant(entry) => Ok(*entry.insert(pipeline)),
            Entry::Occupied(entry) => {
                // Another thread compiled the same kernel.
                //
                // Safety: This pipeline has not been used.
                unsafe { self.context.device.destroy_pipeline(pipeline, None) };
                Ok(*entry.get())
            }
        }
    }

    /// Compile a shader.
    ///
    /// If `use_full_subgroups` is true, the width of workgroups must be a multiple of the maximum
    /// subgroup size.
    fn compile_pipeline(
        &self,
        code: &[u32],
        workgroup_size: [u32; 3],
        use_full_subgroups: bool,
    ) -> Result<vk::Pipeline, GpuError> {
        // Constants which the shader doesn't have are ignored.
        let entries = [0, 1, 2].map(|dim| {
            vk::SpecializationMapEntry::default()
                .constant_id(dim)
                .offset(dim * size_of::<u32>() as u32)
                .size(size_of::<u32>())
        });
        let constants = workgroup_size.map(u32::to_ne_bytes);
        let specialization = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(constants.as_flattened());
        let flags = if use_full_subgroups {
            vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
        } else {
            vk::PipelineShaderStageCreateFlags::empty()
        };

        let device = &self.context.device;
        // Safety: The code only uses features that are enabled. The module is not used after
        // creating the pipeline.
        unsafe {
            let info = vk::ShaderModuleCreateInfo::default().code(code);
            let module = device.create_shader_module(&info, None).map_err(vk_error)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .flags(flags)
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
            Ok(result.map_err(|(_, err)| vk_error(err))?[0])
        }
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

// Safety: Buffers are newly allocated, and are cleared or initialized from `data`.
unsafe impl Device for VulkanDevice {
    fn name(&self) -> String {
        self.context.name.clone()
    }

    fn kernel_format(&self) -> KernelFormat {
        KernelFormat::SpirV
    }

    fn row_group_size(&self, row_len: usize) -> usize {
        // Subgroup sizes are powers of two, so the result is a multiple of them.
        let max_size = MAX_ROW_WORKGROUP_SIZE.min(MAX_ROW_SUBGROUPS * self.min_subgroup_size());
        let min_size = MIN_ROW_WORKGROUP_SIZE.max(self.context.max_subgroup_size as usize);
        (row_len / 4)
            .min(max_size)
            .max(min_size)
            .next_power_of_two()
    }

    fn min_subgroup_size(&self) -> usize {
        self.context.min_subgroup_size as usize
    }

    fn compile(&self, kernel: &CachedKernel) -> Result<(), GpuError> {
        // The size used for a launch can be different, but this checks that the kernel is valid.
        let workgroup_size =
            kernel
                .required_group_size()
                .unwrap_or([ELEMENTS_WORKGROUP_SIZE, 1, 1]);
        self.pipeline(kernel, workgroup_size.map(|size| size as u32))?;
        Ok(())
    }

    fn alloc(&self, byte_len: usize) -> Result<Arc<dyn Buffer>, GpuError> {
        let buffer = self.context.alloc_uninit(byte_len)?;
        if let Some(ptr) = buffer.mapped() {
            // Safety: The buffer has this length, and is not used by any commands yet.
            unsafe { ptr.write_bytes(0, buffer.byte_len()) };
        } else {
            let mut commands = self.new_commands()?;
            commands.clear_buffer(&buffer)?;
            commands.finish()?;
        }
        Ok(Arc::new(buffer))
    }

    fn alloc_with_data(&self, data: &[u8]) -> Result<Arc<dyn Buffer>, GpuError> {
        let buffer = self.context.alloc_uninit(data.len())?;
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
    use std::sync::LazyLock;

    use rten_gpu::Device;

    use super::VulkanDevice;
    use crate::context::Context;

    /// Run a test on devices which do and don't use unified memory, if it is available.
    fn run_test(test: fn(&dyn Device)) {
        static DEVICES: LazyLock<[VulkanDevice; 2]> = LazyLock::new(|| {
            [true, false].map(|use_unified_memory| {
                VulkanDevice::with_context(Context::new(use_unified_memory).unwrap()).unwrap()
            })
        });
        DEVICES.iter().for_each(|device| test(device));
    }

    rten_gpu::device_tests!(run_test);
    rten_gpu::device_tests!(run_test: test_alloc_zeros);
}
