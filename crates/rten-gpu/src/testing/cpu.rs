use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use rten_gpu_kernel::interpreter::{InputData, OutputData};

use crate::backend::{
    Buffer, BufferSlice, CachedKernel, Commands, KernelFormat, ThreadGrid, Timer,
};
use crate::{BufferPool, DataType, Device, GpuError};

/// Runs kernels on the CPU by interpreting them, for use in tests when there is no GPU.
///
/// This is slow.
#[derive(Debug, Default)]
pub struct CpuDevice;

/// Elements are atomic so that they can be modified by a shared reference.
#[derive(Debug)]
struct CpuBuffer(Vec<AtomicU32>);

impl CpuBuffer {
    fn new(data: &[u8]) -> CpuBuffer {
        let to_element = |bytes: &[u8]| {
            let mut element = [0; 4];
            element[..bytes.len()].copy_from_slice(bytes);
            AtomicU32::new(u32::from_ne_bytes(element))
        };
        CpuBuffer(data.chunks(4).map(to_element).collect())
    }
}

impl Buffer for CpuBuffer {
    fn byte_len(&self) -> usize {
        self.0.len() * 4
    }
}

/// Return the elements in a slice of a [`CpuBuffer`].
fn elements<'a>(slice: &BufferSlice<'a>) -> &'a [AtomicU32] {
    &slice.downcast::<CpuBuffer>().0[slice.byte_offset / 4..][..slice.byte_len / 4]
}

fn load(slice: &BufferSlice) -> impl Iterator<Item = u32> {
    (elements(slice).iter()).map(|element| element.load(Ordering::Relaxed))
}

// Safety: Buffers are new allocations, which are always initialized.
unsafe impl Device for CpuDevice {
    fn name(&self) -> String {
        "CPU".to_string()
    }

    fn kernel_format(&self) -> KernelFormat {
        KernelFormat::Recorded
    }

    fn row_group_size(&self, _row_len: usize) -> usize {
        32
    }

    fn min_subgroup_size(&self) -> usize {
        // Use several subgroups in each group, as kernels need to combine their results.
        16
    }

    fn compile(&self, _kernel: &CachedKernel) -> Result<(), GpuError> {
        Ok(())
    }

    fn alloc(&self, byte_len: usize) -> Result<Arc<dyn Buffer>, GpuError> {
        // Use NaNs, so that tests fail if a kernel reads elements before they are written.
        let element = || AtomicU32::new(f32::NAN.to_bits());
        let elements = std::iter::repeat_with(element).take(byte_len.div_ceil(4));
        Ok(Arc::new(CpuBuffer(elements.collect())))
    }

    fn alloc_with_data(&self, data: &[u8]) -> Result<Arc<dyn Buffer>, GpuError> {
        Ok(Arc::new(CpuBuffer::new(data)))
    }

    fn commands(&self) -> Result<Box<dyn Commands + '_>, GpuError> {
        Ok(Box::new(CpuCommands {
            min_subgroup_size: self.min_subgroup_size(),
            timer: Timer::default(),
        }))
    }
}

/// Runs commands as soon as they are recorded.
struct CpuCommands {
    min_subgroup_size: usize,
    timer: Timer<Instant>,
}

// Safety: Commands have completed when the methods which record them return. `read` initializes
// all of the destination.
unsafe impl Commands for CpuCommands {
    unsafe fn upload(
        &mut self,
        data: &[u8],
        _pool: &mut BufferPool,
    ) -> Result<Arc<dyn Buffer>, GpuError> {
        Ok(Arc::new(CpuBuffer::new(data)))
    }

    unsafe fn dispatch(
        &mut self,
        kernel: &CachedKernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: ThreadGrid,
    ) -> Result<(), GpuError> {
        enum Data {
            Floats(Vec<f32>),
            Ints(Vec<i32>),
        }

        self.timer.begin_command(|| Ok(Instant::now()))?;
        let (output, inputs) = buffers.split_last().expect("kernel should have an output");
        let dtypes = kernel.dtypes();
        let (output_dtype, input_dtypes) = dtypes.split_last().unwrap();
        let load_data = |slice: &BufferSlice, dtype: &DataType| match dtype {
            DataType::Float32 => Data::Floats(load(slice).map(f32::from_bits).collect()),
            DataType::Int32 => Data::Ints(load(slice).map(|x| x as i32).collect()),
        };
        // Copy the inputs, because the output can overlap them.
        let inputs: Vec<Data> = (inputs.iter().zip(input_dtypes))
            .map(|(input, dtype)| load_data(input, dtype))
            .collect();
        let inputs: Vec<InputData> = (inputs.iter())
            .map(|data| match data {
                Data::Floats(data) => InputData::F32(data),
                Data::Ints(data) => InputData::I32(data),
            })
            .collect();
        let mut result = load_data(output, output_dtype);
        let result_data = match &mut result {
            Data::Floats(data) => OutputData::F32(data),
            Data::Ints(data) => OutputData::I32(data),
        };
        kernel.run(self.min_subgroup_size, inputs, result_data, params, grid)?;
        let bits: Vec<u32> = match result {
            Data::Floats(data) => data.into_iter().map(f32::to_bits).collect(),
            Data::Ints(data) => data.into_iter().map(|x| x as u32).collect(),
        };
        for (element, bits) in elements(output).iter().zip(bits) {
            element.store(bits, Ordering::Relaxed);
        }
        Ok(())
    }

    fn set_label(&mut self, label: Option<u32>) {
        if label != self.timer.label() {
            // Recording the time can't fail.
            let _ = self.timer.end_section(|| Ok(Instant::now()));
            self.timer.set_label(label);
        }
    }

    fn finish(&mut self) -> Result<f64, GpuError> {
        self.timer.end_section(|| Ok(Instant::now()))?;
        self.timer
            .complete(|start, end| Ok(end.duration_since(start).as_secs_f64()))
    }

    fn cancel(&mut self) {}

    fn take_timings(&mut self) -> Vec<(u32, f64)> {
        self.timer.take_timings()
    }

    fn read(&mut self, src: BufferSlice, dest: &mut [MaybeUninit<u8>]) -> Result<(), GpuError> {
        let src = BufferSlice {
            byte_len: dest.len(),
            ..src
        };
        let (dest, rest) = dest.as_chunks_mut::<4>();
        assert!(rest.is_empty());
        for (dest, element) in dest.iter_mut().zip(load(&src)) {
            dest.write_copy_of_slice(&element.to_ne_bytes());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::CpuDevice;
    use crate::Device;

    fn run_test(test: fn(&dyn Device)) {
        test(&CpuDevice);
    }

    crate::device_tests!(run_test);
    crate::device_tests!(run_test: test_ng_kernels test_ng_invalid_launches);
}
