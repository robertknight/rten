use std::ffi::CStr;
use std::fmt;
use std::sync::{Arc, Mutex};

use ash::{khr, vk};
use rten_gpu::util::HostMemory;
use rten_gpu::{Buffer, GpuError};

/// Maximum size of push constants, which contain the arguments for kernels.
///
/// All Vulkan 1.4 devices support this, and most others do.
pub const MAX_PUSH_CONSTANTS: usize = 256;

pub fn vk_error(result: vk::Result) -> GpuError {
    GpuError::Framework(result.to_string())
}

struct Instance {
    instance: ash::Instance,

    // The library must not be unloaded before the instance is destroyed.
    _entry: ash::Entry,
}

impl Drop for Instance {
    fn drop(&mut self) {
        // Safety: Objects created from the instance no longer exist.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// Connection to a GPU's driver.
pub struct Context {
    // This is dropped after the device is destroyed.
    _instance: Instance,
    pub device: ash::Device,
    pub name: String,

    /// PCI vendor ID.
    pub vendor_id: u32,

    /// Queue which runs all commands, and the index of its family.
    pub queue: Mutex<vk::Queue>,
    pub queue_family: u32,

    pub limits: vk::PhysicalDeviceLimits,
    memory: vk::PhysicalDeviceMemoryProperties,

    /// Whether buffers can be accessed directly by the CPU, without this making
    /// them slower for the GPU.
    pub unified_memory: bool,
}

/// Properties of a device that supports the features this crate needs.
struct Candidate {
    device: vk::PhysicalDevice,
    properties: vk::PhysicalDeviceProperties,
    queue_family: u32,
}

/// Check whether a device is supported.
fn check_device(instance: &ash::Instance, device: vk::PhysicalDevice) -> Option<Candidate> {
    // Safety: The device is from this instance. Structs for Vulkan 1.3 are only
    // used if the device supports it.
    unsafe {
        let properties = instance.get_physical_device_properties(device);
        if properties.api_version < vk::API_VERSION_1_3
            || (properties.limits.max_push_constants_size as usize) < MAX_PUSH_CONSTANTS
            || properties.limits.max_compute_work_group_invocations < 256
        {
            return None;
        }

        let mut subgroups = vk::PhysicalDeviceSubgroupProperties::default();
        let mut floats = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut properties2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroups)
            .push_next(&mut floats);
        instance.get_physical_device_properties2(device, &mut properties2);
        let has_subgroups = subgroups
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC)
            && subgroups
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE);
        if !has_subgroups || floats.shader_signed_zero_inf_nan_preserve_float32 == vk::FALSE {
            return None;
        }

        // Other features that are used are required by Vulkan 1.3.
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut features12);
        instance.get_physical_device_features2(device, &mut features2);
        if features2.features.shader_int64 == vk::FALSE
            || features12.scalar_block_layout == vk::FALSE
        {
            return None;
        }

        let queue_family = instance
            .get_physical_device_queue_family_properties(device)
            .iter()
            .enumerate()
            .filter(|(_, family)| {
                family.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && family.timestamp_valid_bits == 64
            })
            // Prefer queues which are not shared with graphics.
            .min_by_key(|(_, family)| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .map(|(index, _)| index)?;
        Some(Candidate {
            device,
            properties,
            queue_family: queue_family as u32,
        })
    }
}

impl Context {
    /// Connect to a GPU.
    ///
    /// Discrete GPUs are preferred, followed by integrated ones. If
    /// `use_unified_memory` is false, buffers are not accessed directly by the
    /// CPU even if this is possible.
    pub fn new(use_unified_memory: bool) -> Result<Context, GpuError> {
        // Safety: Loading the library has no preconditions.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|_| GpuError::Framework("Vulkan is not installed".to_string()))?;

        // Safety: Arguments are valid.
        let instance = unsafe {
            // Devices which don't fully support Vulkan, such as Apple GPUs, are only
            // listed if this is enabled.
            let extensions = entry
                .enumerate_instance_extension_properties(None)
                .map_err(vk_error)?;
            let portability = extensions.iter().any(|extension| {
                extension.extension_name_as_c_str() == Ok(khr::portability_enumeration::NAME)
            });
            let (flags, extensions) = if portability {
                (
                    vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR,
                    vec![khr::portability_enumeration::NAME.as_ptr()],
                )
            } else {
                (vk::InstanceCreateFlags::empty(), Vec::new())
            };
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let info = vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_extension_names(&extensions)
                .flags(flags);
            entry.create_instance(&info, None).map_err(vk_error)?
        };

        let instance = Instance {
            instance,
            _entry: entry,
        };
        Self::with_instance(instance, use_unified_memory)
    }

    fn with_instance(owner: Instance, use_unified_memory: bool) -> Result<Context, GpuError> {
        let instance = &owner.instance;
        // Safety: The instance is valid.
        let devices = unsafe { instance.enumerate_physical_devices() }.map_err(vk_error)?;
        let Candidate {
            device: physical_device,
            properties,
            queue_family,
        } = devices
            .into_iter()
            .filter_map(|device| check_device(instance, device))
            .min_by_key(|candidate| match candidate.properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                _ => 3,
            })
            .ok_or_else(|| GpuError::Framework("no supported GPU".to_string()))?;

        // Safety: The features were checked above, and extensions are only enabled
        // if they are available.
        let (device, memory) = unsafe {
            let portability_subset = c"VK_KHR_portability_subset";
            let extensions: Vec<_> = instance
                .enumerate_device_extension_properties(physical_device)
                .map_err(vk_error)?
                .iter()
                .filter(|ext| ext.extension_name_as_c_str() == Ok(portability_subset))
                .map(|_| portability_subset.as_ptr())
                .collect();
            let queue = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&[1.]);
            let features = vk::PhysicalDeviceFeatures::default().shader_int64(true);
            let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .host_query_reset(true)
                .scalar_block_layout(true)
                .timeline_semaphore(true);
            let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
                .maintenance4(true)
                .synchronization2(true);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue))
                .enabled_extension_names(&extensions)
                .enabled_features(&features)
                .push_next(&mut features12)
                .push_next(&mut features13);
            (
                instance
                    .create_device(physical_device, &info, None)
                    .map_err(vk_error)?,
                instance.get_physical_device_memory_properties(physical_device),
            )
        };
        // Safety: The queue was requested above.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        let name = properties
            .device_name_as_c_str()
            .map(CStr::to_string_lossy)
            .unwrap_or_default()
            .into_owned();
        let unified_memory = use_unified_memory
            && properties.device_type != vk::PhysicalDeviceType::DISCRETE_GPU
            && find_memory_type(&memory, u32::MAX, UNIFIED_MEMORY).is_some();
        Ok(Context {
            _instance: owner,
            device,
            name,
            vendor_id: properties.vendor_id,
            queue: Mutex::new(queue),
            queue_family,
            limits: properties.limits,
            memory,
            unified_memory,
        })
    }

    /// Return a new buffer which commands can use.
    pub fn alloc(self: &Arc<Self>, byte_len: usize) -> Result<VulkanBuffer, GpuError> {
        let properties = if self.unified_memory {
            UNIFIED_MEMORY
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        VulkanBuffer::new(self, byte_len, properties)
    }

    /// Return a new buffer for copying data between the CPU and GPU.
    pub fn alloc_host(self: &Arc<Self>, byte_len: usize) -> Result<HostBuffer, GpuError> {
        let cached = HOST_MEMORY | vk::MemoryPropertyFlags::HOST_CACHED;
        VulkanBuffer::new(self, byte_len, cached)
            .or_else(|_| VulkanBuffer::new(self, byte_len, HOST_MEMORY))
            .map(HostBuffer)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // Safety: Objects created from the device hold a reference to this, so
        // they no longer exist.
        unsafe { self.device.destroy_device(None) };
    }
}

const HOST_MEMORY: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);

const UNIFIED_MEMORY: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    HOST_MEMORY.as_raw()
        | vk::MemoryPropertyFlags::HOST_CACHED.as_raw()
        | vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw(),
);

/// Find a memory type with some properties, from those with a bit set in `types`.
fn find_memory_type(
    memory: &vk::PhysicalDeviceMemoryProperties,
    types: u32,
    properties: vk::MemoryPropertyFlags,
) -> Option<u32> {
    memory
        .memory_types_as_slice()
        .iter()
        .enumerate()
        .find(|(i, ty)| types & (1 << i) != 0 && ty.property_flags.contains(properties))
        .map(|(i, _)| i as u32)
}

/// Memory that the GPU can access.
pub struct VulkanBuffer {
    context: Arc<Context>,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    byte_len: usize,

    /// Address used by shaders.
    address: vk::DeviceAddress,

    /// Address used by the CPU, if it can access the memory.
    mapped: Option<*mut u8>,
}

// Safety: The handles can be used from any thread. The content is only modified
// by commands, or when the buffer is created.
unsafe impl Send for VulkanBuffer {}
unsafe impl Sync for VulkanBuffer {}

impl VulkanBuffer {
    fn new(
        context: &Arc<Context>,
        byte_len: usize,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<VulkanBuffer, GpuError> {
        // Buffers can't be empty.
        let byte_len = byte_len.max(16);
        let device = &context.device;
        let info = vk::BufferCreateInfo::default().size(byte_len as u64).usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        );
        // Safety: Arguments are valid. If this fails, dropping `result` frees the
        // objects which were created.
        unsafe {
            let mut result = VulkanBuffer {
                context: context.clone(),
                buffer: device.create_buffer(&info, None).map_err(vk_error)?,
                memory: vk::DeviceMemory::null(),
                byte_len,
                address: 0,
                mapped: None,
            };
            let requirements = device.get_buffer_memory_requirements(result.buffer);
            let memory_type =
                find_memory_type(&context.memory, requirements.memory_type_bits, properties)
                    .ok_or(GpuError::Unsupported("no suitable type of memory"))?;
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type)
                .push_next(&mut flags);
            result.memory = device.allocate_memory(&info, None).map_err(vk_error)?;
            device
                .bind_buffer_memory(result.buffer, result.memory, 0)
                .map_err(vk_error)?;
            let info = vk::BufferDeviceAddressInfo::default().buffer(result.buffer);
            result.address = device.get_buffer_device_address(&info);
            if properties.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                let ptr = device
                    .map_memory(
                        result.memory,
                        0,
                        vk::WHOLE_SIZE,
                        vk::MemoryMapFlags::empty(),
                    )
                    .map_err(vk_error)?;
                result.mapped = Some(ptr.cast());
            }
            Ok(result)
        }
    }

    /// Return the address of a byte in the buffer for use by shaders.
    ///
    /// Panics if the offset is past the end of the buffer.
    pub fn address(&self, byte_offset: usize) -> vk::DeviceAddress {
        assert!(byte_offset <= self.byte_len);
        self.address + byte_offset as vk::DeviceAddress
    }

    /// Return a pointer to the content, if the CPU can access it.
    pub fn mapped(&self) -> Option<*mut u8> {
        self.mapped
    }
}

impl fmt::Debug for VulkanBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "VulkanBuffer({} bytes)", self.byte_len)
    }
}

impl Buffer for VulkanBuffer {
    fn byte_len(&self) -> usize {
        self.byte_len
    }
}

impl Drop for VulkanBuffer {
    fn drop(&mut self) {
        // Safety: Commands which use the buffer have completed. Destroying null
        // handles has no effect.
        unsafe {
            self.context.device.destroy_buffer(self.buffer, None);
            self.context.device.free_memory(self.memory, None);
        }
    }
}

/// A buffer that the CPU can access.
pub struct HostBuffer(VulkanBuffer);

impl HostBuffer {
    pub fn buffer(&self) -> vk::Buffer {
        self.0.buffer
    }
}

// Safety: The buffer is mapped until it is dropped.
unsafe impl HostMemory for HostBuffer {
    fn ptr(&self) -> *mut u8 {
        self.0.mapped.expect("buffer should be mapped")
    }

    fn byte_len(&self) -> usize {
        self.0.byte_len
    }
}
