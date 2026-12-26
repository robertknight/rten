use std::mem::MaybeUninit;
use std::sync::Arc;

use ash::vk;
use rten_gpu::util::{HostMemory, Staging, Timer, conv_with_im2col};
use rten_gpu::winograd::{conv_winograd, use_winograd};
use rten_gpu::{
    Attention, AttentionParams, Buffer, BufferPool, BufferSlice, Commands, Conv, GpuError, Grid,
    Kernel, MatMul, MatMulBias, Params,
};

use crate::context::{Context, HostBuffer, MAX_PUSH_CONSTANTS, VulkanBuffer, vk_error};
use crate::device::VulkanDevice;

/// Number of commands to record before starting to run them.
///
/// Smaller values allow the GPU to start sooner, but add overhead.
const COMMANDS_PER_BUFFER: usize = 64;

/// Number of invocations in each workgroup for kernels where each invocation
/// computes one element.
const ELEMENTS_WORKGROUP_SIZE: usize = 256;

/// Range of sizes for workgroups in kernels which process rows.
const MIN_ROW_WORKGROUP_SIZE: usize = 32;
const MAX_ROW_WORKGROUP_SIZE: usize = 256;

/// Size of the tiles computed by each workgroup in the `matmul` kernel.
const MATMUL_TILE: usize = 64;
const MATMUL_WORKGROUP_SIZE: u32 = 128;

/// Number of output rows computed by each workgroup in the `attention` kernel.
const ATTENTION_TILE: usize = 64;

/// Number of invocations in each workgroup in the `attention` kernel.
const ATTENTION_WORKGROUP_SIZE: u32 = 128;

/// Shared memory used by the `attention` kernel.
const ATTENTION_SHARED_BYTES: usize = 32 * 1024;

/// Maximum number of columns in the inputs for the `attention` kernel.
const ATTENTION_MAX_DEPTH: u32 = 64;

/// Flags for the `matmul` kernel, indicating which optional inputs are used.
///
/// The flags in [`MatMulParams::contiguous_rows`](rten_gpu::MatMulParams::contiguous_rows)
/// use the first two bits.
const MATMUL_HAS_ROW_BIAS: i32 = 4;
const MATMUL_HAS_COLUMN_BIAS: i32 = 8;
const MATMUL_HAS_ADDEND: i32 = 16;

/// Size of the elements in all buffers used by kernels.
const ELEMENT_SIZE: usize = 4;

/// Number of timestamps in each query pool.
const QUERIES_PER_POOL: usize = 1024;

/// Resources for running commands, which can be reused once they complete.
pub(crate) struct Queue {
    context: Arc<Context>,
    command_pool: vk::CommandPool,

    /// Command buffers allocated from `command_pool`. The first `n_used` have
    /// been used since the pool was last reset.
    command_buffers: Vec<vk::CommandBuffer>,
    n_used: usize,

    /// Semaphore whose value is increased when each submission completes.
    semaphore: vk::Semaphore,

    /// Value of `semaphore` when all submissions have completed.
    submitted: u64,

    /// Pools of timestamps, of which the first `n_timestamps` are in use.
    query_pools: Vec<vk::QueryPool>,
    n_timestamps: usize,

    staging: Staging<HostBuffer>,
}

impl Queue {
    pub fn new(context: &Arc<Context>) -> Result<Queue, GpuError> {
        let mut queue = Queue {
            context: context.clone(),
            command_pool: vk::CommandPool::null(),
            command_buffers: Vec::new(),
            n_used: 0,
            semaphore: vk::Semaphore::null(),
            submitted: 0,
            query_pools: Vec::new(),
            n_timestamps: 0,
            staging: Staging::default(),
        };
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(context.queue_family);
        let mut semaphore_type =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let semaphore_info = vk::SemaphoreCreateInfo::default().push_next(&mut semaphore_type);
        // Safety: Arguments are valid. If this fails, dropping `queue` destroys
        // objects which were created.
        unsafe {
            queue.command_pool = context
                .device
                .create_command_pool(&info, None)
                .map_err(vk_error)?;
            queue.semaphore = context
                .device
                .create_semaphore(&semaphore_info, None)
                .map_err(vk_error)?;
        }
        Ok(queue)
    }

    /// Return a command buffer which is ready to record commands.
    fn begin_command_buffer(&mut self) -> Result<vk::CommandBuffer, GpuError> {
        let device = &self.context.device;
        // Safety: Command buffers are not used again until the pool is reset.
        unsafe {
            if self.n_used == self.command_buffers.len() {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .command_buffer_count(1);
                let buffers = device.allocate_command_buffers(&info).map_err(vk_error)?;
                self.command_buffers.extend(buffers);
            }
            let commands = self.command_buffers[self.n_used];
            let info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            device
                .begin_command_buffer(commands, &info)
                .map_err(vk_error)?;
            self.n_used += 1;
            Ok(commands)
        }
    }

    fn submit(&mut self, commands: vk::CommandBuffer) -> Result<(), GpuError> {
        let device = &self.context.device;
        let commands_info = vk::CommandBufferSubmitInfo::default().command_buffer(commands);
        let signal = vk::SemaphoreSubmitInfo::default()
            .semaphore(self.semaphore)
            .value(self.submitted + 1)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let info = vk::SubmitInfo2::default()
            .command_buffer_infos(std::slice::from_ref(&commands_info))
            .signal_semaphore_infos(std::slice::from_ref(&signal));
        // Safety: The command buffer is valid, and the lock prevents the queue being
        // used by other threads.
        unsafe {
            device.end_command_buffer(commands).map_err(vk_error)?;
            let queue = self.context.queue.lock().unwrap();
            device
                .queue_submit2(*queue, std::slice::from_ref(&info), vk::Fence::null())
                .map_err(vk_error)?;
        }
        self.submitted += 1;
        Ok(())
    }

    /// Record the time when earlier commands complete, and return an ID for the
    /// timestamp.
    fn write_timestamp(&mut self, commands: vk::CommandBuffer) -> Result<usize, GpuError> {
        let device = &self.context.device;
        let id = self.n_timestamps;
        let (pool, query) = (id / QUERIES_PER_POOL, (id % QUERIES_PER_POOL) as u32);
        // Safety: The query is unused.
        unsafe {
            if pool == self.query_pools.len() {
                let info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(QUERIES_PER_POOL as u32);
                let pool = device.create_query_pool(&info, None).map_err(vk_error)?;
                device.reset_query_pool(pool, 0, QUERIES_PER_POOL as u32);
                self.query_pools.push(pool);
            }
            device.cmd_write_timestamp2(
                commands,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                self.query_pools[pool],
                query,
            );
        }
        self.n_timestamps += 1;
        Ok(id)
    }

    /// Return the value of a timestamp. The commands before it must have
    /// completed.
    fn read_timestamp(&self, id: usize) -> Result<u64, GpuError> {
        let mut value = [0u64];
        // Safety: The timestamp was written by a command that has completed.
        unsafe {
            self.context.device.get_query_pool_results(
                self.query_pools[id / QUERIES_PER_POOL],
                (id % QUERIES_PER_POOL) as u32,
                &mut value,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .map_err(vk_error)?;
        Ok(value[0])
    }

    /// Wait for all submissions to complete.
    fn wait(&self) -> Result<(), GpuError> {
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&self.semaphore))
            .values(std::slice::from_ref(&self.submitted));
        // Safety: The semaphore is valid.
        unsafe { self.context.device.wait_semaphores(&info, u64::MAX) }.map_err(vk_error)
    }

    /// Allow resources to be reused, after all submissions have completed.
    fn reset(&mut self) -> Result<(), GpuError> {
        self.staging.reset();
        let device = &self.context.device;
        // Safety: The command buffers and queries are not in use.
        unsafe {
            let n_pools = self.n_timestamps.div_ceil(QUERIES_PER_POOL);
            for pool in &self.query_pools[..n_pools] {
                device.reset_query_pool(*pool, 0, QUERIES_PER_POOL as u32);
            }
            self.n_timestamps = 0;
            self.n_used = 0;
            device
                .reset_command_pool(self.command_pool, vk::CommandPoolResetFlags::empty())
                .map_err(vk_error)
        }
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        let device = &self.context.device;
        // Safety: Submissions have completed. Destroying null handles has no
        // effect.
        unsafe {
            for pool in &self.query_pools {
                device.destroy_query_pool(*pool, None);
            }
            device.destroy_semaphore(self.semaphore, None);
            device.destroy_command_pool(self.command_pool, None);
        }
    }
}

struct CurrentCommandBuffer {
    commands: vk::CommandBuffer,
    n_commands: usize,
}

pub(crate) struct VulkanCommands<'a> {
    device: &'a VulkanDevice,

    /// This is only `None` while dropping.
    queue: Option<Queue>,
    current: Option<CurrentCommandBuffer>,

    /// Measures time using IDs of timestamps.
    timer: Timer<usize>,
}

impl<'a> VulkanCommands<'a> {
    /// Create commands for a queue with no pending submissions.
    pub fn new(device: &'a VulkanDevice, queue: Queue) -> VulkanCommands<'a> {
        VulkanCommands {
            device,
            queue: Some(queue),
            current: None,
            timer: Timer::default(),
        }
    }

    fn queue(&mut self) -> &mut Queue {
        self.queue.as_mut().expect("queue should exist")
    }

    /// Return the current command buffer, creating it if necessary.
    fn command_buffer(&mut self) -> Result<vk::CommandBuffer, GpuError> {
        if let Some(current) = &self.current {
            return Ok(current.commands);
        }
        let commands = self.queue().begin_command_buffer()?;
        self.current = Some(CurrentCommandBuffer {
            commands,
            n_commands: 0,
        });
        Ok(commands)
    }

    /// Make commands which are recorded later wait for earlier ones, and see the
    /// changes that they make to memory.
    fn barrier(
        &mut self,
        dest_stage: vk::PipelineStageFlags2,
        dest_access: vk::AccessFlags2,
    ) -> Result<(), GpuError> {
        let commands = self.command_buffer()?;
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::COPY)
            .src_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
            )
            .dst_stage_mask(dest_stage)
            .dst_access_mask(dest_access);
        let info = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
        // Safety: The command buffer is being recorded.
        unsafe {
            self.device
                .context()
                .device
                .cmd_pipeline_barrier2(commands, &info)
        };
        Ok(())
    }

    /// Prepare to record a command, and return the command buffer to use.
    fn begin_command(&mut self) -> Result<vk::CommandBuffer, GpuError> {
        self.barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE,
        )?;
        let commands = self.command_buffer()?;
        let queue = self.queue.as_mut().expect("queue should exist");
        self.timer
            .begin_command(|| queue.write_timestamp(commands))?;
        Ok(commands)
    }

    /// Submit the current command buffer if it contains enough commands.
    fn end_command(&mut self) -> Result<(), GpuError> {
        if let Some(current) = &mut self.current {
            current.n_commands += 1;
            if current.n_commands >= COMMANDS_PER_BUFFER {
                return self.submit();
            }
        }
        Ok(())
    }

    /// Record the end of commands with the current label.
    fn end_section(&mut self) -> Result<(), GpuError> {
        // Don't start a new command buffer if there is nothing to measure.
        if !self.timer.in_section() {
            return Ok(());
        }
        let commands = self.command_buffer()?;
        let queue = self.queue.as_mut().expect("queue should exist");
        self.timer.end_section(|| queue.write_timestamp(commands))
    }

    /// Start running the commands recorded so far.
    fn submit(&mut self) -> Result<(), GpuError> {
        match self.current.take() {
            Some(current) => self.queue().submit(current.commands),
            None => Ok(()),
        }
    }

    /// Wait for submitted commands, and measure the time they took.
    fn wait(&mut self) -> Result<f64, GpuError> {
        let period = self.device.context().limits.timestamp_period as f64 * 1e-9;
        // If commands could not be submitted, discard them before their command buffer is
        // reset.
        self.current = None;
        let queue = self.queue.as_mut().expect("queue should exist");
        let result = queue.wait();
        let is_complete = result.is_ok();
        let time = self.timer.complete(|start, end| {
            if !is_complete {
                return Ok(0.);
            }
            let ticks = queue
                .read_timestamp(end)?
                .saturating_sub(queue.read_timestamp(start)?);
            Ok(ticks as f64 * period)
        });
        let reset = queue.reset();
        result.and(reset).and(time)
    }

    /// Run a kernel with a given number of workgroups, which can be zero.
    fn launch(
        &mut self,
        kernel: Kernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: [u32; 3],
        n_workgroups: usize,
        workgroup_size: u32,
    ) -> Result<(), GpuError> {
        const ERROR: GpuError = GpuError::Unsupported("tensor is too large");
        if n_workgroups == 0 {
            return Ok(());
        }
        let context = self.device.context();

        // Kernels use 32-bit invocation indices.
        if n_workgroups > (u32::MAX / workgroup_size) as usize {
            return Err(ERROR);
        }
        let [max_width, max_height, _] = context.limits.max_compute_work_group_count;
        let width = n_workgroups.min(max_width as usize);
        let height = n_workgroups.div_ceil(width);
        // Kernels calculate the index as `y * width + x`, which must not overflow.
        if height > max_height as usize || width * height > (u32::MAX / workgroup_size) as usize {
            return Err(ERROR);
        }

        let mut args = Vec::with_capacity(MAX_PUSH_CONSTANTS);
        let mut descriptors = Vec::with_capacity(buffers.len());
        for slice in buffers {
            let (descriptor, start) = slice
                .downcast::<VulkanBuffer>()
                .check_context(context)
                .descriptor(slice.byte_offset)?;
            assert!(start.is_multiple_of(ELEMENT_SIZE));
            args.extend(((start / ELEMENT_SIZE) as u32).to_ne_bytes());
            descriptors.push(descriptor);
        }
        let writes: Vec<_> = descriptors
            .iter()
            .enumerate()
            .map(|(i, descriptor)| {
                vk::WriteDescriptorSet::default()
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(descriptor))
            })
            .collect();
        args.extend_from_slice(params);
        for size in grid {
            args.extend(size.to_ne_bytes());
        }
        assert!(args.len() <= MAX_PUSH_CONSTANTS);

        let pipeline = self.device.pipeline(kernel, workgroup_size)?;
        let layout = self.device.pipeline_layout();
        let commands = self.begin_command()?;
        // Safety: The arguments match the kernel's bindings and push constants. The
        // caller keeps the buffers alive until the command has completed.
        unsafe {
            let device = &context.device;
            device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::COMPUTE, pipeline);
            context.push_descriptor.cmd_push_descriptor_set(
                commands,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &writes,
            );
            device.cmd_push_constants(commands, layout, vk::ShaderStageFlags::COMPUTE, 0, &args);
            device.cmd_dispatch(commands, width as u32, height as u32, 1);
        }
        self.end_command()
    }

    /// Copy data to part of a buffer, using a staging buffer.
    pub fn copy_to_buffer(
        &mut self,
        data: &[u8],
        dest: &VulkanBuffer,
        byte_offset: usize,
    ) -> Result<(), GpuError> {
        dest.check_context(self.device.context());
        assert!(byte_offset + data.len() <= dest.byte_len());
        if data.is_empty() {
            return Ok(());
        }
        let commands = self.begin_command()?;
        let context = self.device.context();
        let (src, src_offset) = self
            .queue()
            .staging
            .push(data, |byte_len| context.alloc_host(byte_len))?;
        let region = vk::BufferCopy::default()
            .src_offset(src_offset as u64)
            .dst_offset(byte_offset as u64)
            .size(data.len() as u64);
        // Safety: The region is inside both buffers. The staging buffer is not
        // reused until the command has completed.
        unsafe {
            context.device.cmd_copy_buffer(
                commands,
                src.buffer(),
                dest.buffer,
                std::slice::from_ref(&region),
            )
        };
        self.end_command()
    }
}

// Safety: `finish`, `cancel` and `drop` wait for submitted commands, and `read` copies
// to the whole destination.
unsafe impl Commands for VulkanCommands<'_> {
    unsafe fn upload(
        &mut self,
        data: &[u8],
        pool: &mut BufferPool,
    ) -> Result<Arc<dyn Buffer>, GpuError> {
        let buffer = pool.alloc(self.device, data.len())?;
        self.copy_to_buffer(data, buffer.downcast(), 0)?;
        Ok(buffer)
    }

    unsafe fn dispatch(
        &mut self,
        kernel: Kernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError> {
        const ERROR: GpuError = GpuError::Unsupported("tensor is too large");
        match grid {
            Grid::Elements(size) => {
                let n_elements = size
                    .iter()
                    .try_fold(1usize, |len, size| len.checked_mul(*size))
                    .filter(|len| *len <= u32::MAX as usize)
                    .ok_or(ERROR)?;
                self.launch(
                    kernel,
                    buffers,
                    params,
                    size.map(|size| size as u32),
                    n_elements.div_ceil(ELEMENTS_WORKGROUP_SIZE),
                    ELEMENTS_WORKGROUP_SIZE as u32,
                )
            }
            Grid::Rows { count, row_len } => {
                let n_rows = u32::try_from(count).map_err(|_| ERROR)?;
                let workgroup_size = (row_len / 4)
                    .clamp(MIN_ROW_WORKGROUP_SIZE, MAX_ROW_WORKGROUP_SIZE)
                    .next_power_of_two();
                self.launch(
                    kernel,
                    buffers,
                    params,
                    [n_rows, 1, 1],
                    count,
                    workgroup_size as u32,
                )
            }
        }
    }

    fn supports_matrix(&self, _rows: usize, _cols: usize, _strides: [usize; 2]) -> bool {
        true
    }

    fn supports_combined_ops(&self) -> bool {
        true
    }

    unsafe fn matmul(&mut self, op: &MatMul, _pool: &mut BufferPool) -> Result<(), GpuError> {
        let params = &op.params;
        let grid = [
            (params.cols as usize).div_ceil(MATMUL_TILE),
            (params.rows as usize).div_ceil(MATMUL_TILE),
            params.batch_size(),
        ];
        // Pass any buffer in place of the bias and addend if they are not used.
        let (bias_flag, bias) = match op.bias {
            Some(MatMulBias::Rows(bias)) => (MATMUL_HAS_ROW_BIAS, bias),
            Some(MatMulBias::Columns(bias)) => (MATMUL_HAS_COLUMN_BIAS, bias),
            None => (0, op.a),
        };
        let kernel = Kernel {
            name: "matmul",
            variant: params.contiguous_rows()
                | bias_flag
                | (op.addend.is_some() as i32 * MATMUL_HAS_ADDEND)
                | (op.activation.code() << 8),
        };
        let mut push_constants = params.as_bytes().to_vec();
        for arg in op.activation.args() {
            push_constants.extend(arg.to_ne_bytes());
        }
        self.launch(
            kernel,
            &[op.a, op.b, op.out, bias, op.addend.unwrap_or(op.a)],
            &push_constants,
            grid.map(|size| size as u32),
            grid.iter().product(),
            MATMUL_WORKGROUP_SIZE,
        )
    }

    unsafe fn conv(&mut self, op: &Conv, pool: &mut BufferPool) -> Result<(), GpuError> {
        let device = self.device;
        if use_winograd(op) {
            // Safety: The caller ensures that this is safe.
            return unsafe { conv_winograd(self, device, op, pool) };
        }
        // Safety: The caller ensures that this is safe.
        unsafe { conv_with_im2col(self, device, op, pool) }
    }

    fn use_attention(&self, params: &AttentionParams) -> bool {
        let limits = &self.device.context().limits;
        limits.max_compute_shared_memory_size as usize >= ATTENTION_SHARED_BYTES
            && params.depth.is_multiple_of(4)
            && (4..=ATTENTION_MAX_DEPTH).contains(&params.depth)
            && [params.q_strides, params.k_strides, params.v_strides]
                .iter()
                .all(|strides| strides.contains(&1))
    }

    unsafe fn attention(&mut self, op: &Attention) -> Result<(), GpuError> {
        let params = &op.params;
        if !self.use_attention(params) {
            return Err(GpuError::Unsupported("attention with these shapes"));
        }
        let mut variant = ((op.bias.is_some() as i32) << 3)
            | ((op.flush_nans as i32) << 4)
            | ((params.depth as i32) << 8);

        // To fit in the push constants, only pass the strides which are not one.
        let mut push_constants = Vec::new();
        push_constants.extend(params.scale.to_ne_bytes());
        push_constants.extend(params.out_scale.to_ne_bytes());
        let mut push = |values: &[u32]| {
            push_constants.extend(values.iter().flat_map(|value| value.to_ne_bytes()));
        };
        push(&[params.rows, params.keys]);
        let strides = [params.q_strides, params.k_strides, params.v_strides];
        for (i, [row_stride, col_stride]) in strides.into_iter().enumerate() {
            if col_stride == 1 {
                variant |= 1 << i;
                push(&[row_stride]);
            } else {
                push(&[col_stride]);
            }
        }
        push(&params.bias_strides);
        push(&params.batch_shape);
        push(&params.q_batch_strides);
        push(&params.k_batch_strides);
        push(&params.v_batch_strides);
        push(&params.bias_batch_strides);

        let batch = params.batch_shape.iter().map(|size| *size as usize);
        let grid = [
            (params.rows as usize).div_ceil(ATTENTION_TILE),
            batch.product(),
            1,
        ];
        // Pass any buffer in place of the bias if there isn't one.
        self.launch(
            Kernel {
                name: "attention",
                variant,
            },
            &[op.q, op.k, op.v, op.bias.unwrap_or(op.q), op.out],
            &push_constants,
            grid.map(|size| size as u32),
            grid.iter().product(),
            ATTENTION_WORKGROUP_SIZE,
        )
    }

    fn set_label(&mut self, label: Option<u32>) {
        if label != self.timer.label() {
            // If this fails then later commands will fail too.
            let _ = self.end_section();
            self.timer.set_label(label);
        }
    }

    fn finish(&mut self) -> Result<f64, GpuError> {
        if self.queue().n_used == 0 {
            // Nothing has been recorded since the last call.
            return Ok(0.);
        }
        let ended = self.end_section().and_then(|_| {
            // Make changes visible to the CPU.
            self.barrier(vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ)?;
            self.submit()
        });
        let time = self.wait();
        ended.and(time)
    }

    fn cancel(&mut self) {
        let _ = self.finish();
    }

    fn take_timings(&mut self) -> Vec<(u32, f64)> {
        self.timer.take_timings()
    }

    fn read(&mut self, src: BufferSlice, dest: &mut [MaybeUninit<u8>]) -> Result<(), GpuError> {
        let buffer = src
            .downcast::<VulkanBuffer>()
            .check_context(self.device.context());
        assert!(src.byte_offset + dest.len() <= buffer.byte_len());
        self.finish()?;

        let copy = |ptr: *mut u8, dest: &mut [MaybeUninit<u8>]| {
            // Safety: Both pointers are valid for this length, and commands which
            // write to the memory have completed.
            unsafe {
                dest.as_mut_ptr()
                    .copy_from_nonoverlapping(ptr.cast(), dest.len())
            };
        };
        if let Some(ptr) = buffer.mapped() {
            // Safety: The offset is inside the buffer.
            copy(unsafe { ptr.add(src.byte_offset) }, dest);
            return Ok(());
        }

        // Copies recorded in a command buffer can't be empty.
        if dest.is_empty() {
            return Ok(());
        }
        let context = self.device.context();
        let staging = context.alloc_host(dest.len())?;
        let commands = self.begin_command()?;
        let region = vk::BufferCopy::default()
            .src_offset(src.byte_offset as u64)
            .size(dest.len() as u64);
        // Safety: The region is inside both buffers, and `finish` waits for the
        // command to complete.
        unsafe {
            context.device.cmd_copy_buffer(
                commands,
                buffer.buffer,
                staging.buffer(),
                std::slice::from_ref(&region),
            )
        };
        self.finish()?;
        copy(staging.ptr(), dest);
        Ok(())
    }
}

impl Drop for VulkanCommands<'_> {
    fn drop(&mut self) {
        self.cancel();
        if let Some(queue) = self.queue.take() {
            self.device.release_queue(queue);
        }
    }
}
