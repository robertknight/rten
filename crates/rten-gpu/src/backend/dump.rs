use std::path::Path;

use super::{CachedKernel, Language};
use crate::GpuError;

/// The code of a kernel that a device compiles.
pub enum ShaderCode<'a> {
    Source(Language, &'a str),
    SpirV(&'a [u32]),
}

/// Write the code of a kernel to a file, if the environment variable `RTEN_DUMP_GPU_SHADERS` is set
/// to the path of a directory.
///
/// Devices should call this before compiling a kernel, so that the code is available if this
/// fails. The directory is created if needed. Existing files are replaced.
pub fn dump_shader(kernel: &CachedKernel, code: ShaderCode) -> Result<(), GpuError> {
    let Some(dir) = std::env::var_os("RTEN_DUMP_GPU_SHADERS") else {
        return Ok(());
    };
    let (extension, content) = match code {
        ShaderCode::Source(language, source) => {
            let extension = match language {
                Language::Metal => "metal",
                Language::Cuda => "cu",
            };
            (extension, format!("// {kernel:?}\n{source}").into_bytes())
        }
        ShaderCode::SpirV(words) => {
            let bytes = words.iter().flat_map(|word| word.to_le_bytes());
            ("spv", bytes.collect())
        }
    };
    let dir = Path::new(&dir);
    // Variants of a kernel have the same name.
    let path = dir.join(format!(
        "{}_{}.{extension}",
        kernel.kernel().name(),
        kernel.id()
    ));
    std::fs::create_dir_all(dir)
        .and_then(|_| std::fs::write(&path, content))
        .map_err(|err| GpuError::Framework(format!("failed to write {}: {err}", path.display())))
}
