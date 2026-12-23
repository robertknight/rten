//! Checks the kernels in rten-gpu.

use rten_gpu::{kernel_signatures, wgsl_sources};
use rten_wgsl::Kernel;

fn parse_kernels() -> Vec<Kernel> {
    wgsl_sources()
        .iter()
        .map(|source| Kernel::parse(source).unwrap_or_else(|err| panic!("{err}")))
        .collect()
}

/// Check that kernels match their declarations in rten-gpu.
#[test]
fn test_signatures() {
    let kernels = parse_kernels();
    let signatures = kernel_signatures();
    assert_eq!(kernels.len(), signatures.len());
    for signature in signatures {
        let name = signature.name;
        let kernel = kernels
            .iter()
            .find(|kernel| kernel.name() == name)
            .unwrap_or_else(|| panic!("{name} is missing"));
        let buffers: Vec<_> = signature.buffers.iter().map(|ty| ty.name()).collect();
        assert_eq!(kernel.buffer_types().unwrap(), buffers, "{name}");
        assert_eq!(kernel.params_type().unwrap(), signature.params, "{name}");
    }
}
