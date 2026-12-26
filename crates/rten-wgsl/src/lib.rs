//! Translates compute kernels from WGSL to the languages used by rten's GPU backends.
//!
//! This uses [naga](https://docs.rs/naga) to parse and validate WGSL. It has its own
//! writers because naga doesn't support CUDA, and because the output needs to match
//! how backends pass buffers and choose variants of kernels.
//!
//! Only the parts of WGSL which rten's kernels need are supported. Translation fails
//! if a kernel uses anything else.
//!
//! # Differences from WGSL
//!
//! - Kernels don't check that indices are in bounds, or that integers are not
//!   divided by zero.
//! - Overflow of signed integers is undefined in some languages.
//! - `global_invocation_id` is always inside the grid that was requested. In WebGPU
//!   the size of the grid is rounded up to a whole number of workgroups.
//!
//! # Limitations of validation
//!
//! naga doesn't report barriers that only some of the threads in a workgroup reach,
//! which can make the GPU hang. WGSL requires this to be an error.
//!
//! # Interface of kernels
//!
//! Each module has one entry point. Its buffers have consecutive bindings in group 0,
//! starting from zero.
//!
//! Its parameters are a struct in group 1. This is declared as a storage buffer because
//! WGSL doesn't allow arrays in `var<immediate>`, but backends pass it to the kernel
//! directly. The definition of the struct is not included in the output.
//!
//! Modules can use two overrides. `VARIANT` selects a version of the kernel and
//! `WORKGROUP_SIZE` is the number of threads in each workgroup.

mod writer;

use naga::compact::{KeepUnused, compact};
use naga::valid::{
    Capabilities, ModuleInfo, ShaderStages, SubgroupOperationSet, ValidationFlags, Validator,
};
use naga::{AddressSpace, GlobalVariable, Handle, ScalarKind, StorageAccess, TypeInner};

/// Languages which kernels can be translated to.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Language {
    Metal,
    Cuda,
    Glsl,
}

/// A valid WGSL module which contains one kernel.
pub struct Kernel {
    module: naga::Module,
    info: ModuleInfo,

    /// Storage buffers, in the order they are passed to the kernel.
    buffers: Vec<Handle<GlobalVariable>>,
    params: Handle<GlobalVariable>,
}

impl Kernel {
    /// Parse and validate a module.
    pub fn parse(source: &str) -> Result<Kernel, String> {
        let mut module =
            naga::front::wgsl::parse_str(source).map_err(|err| err.emit_to_string(source))?;
        let capabilities = Capabilities::SUBGROUP;
        let validate = |module: &naga::Module| {
            Validator::new(ValidationFlags::all(), capabilities)
                .subgroup_stages(ShaderStages::COMPUTE)
                .subgroup_operations(SubgroupOperationSet::BASIC | SubgroupOperationSet::ARITHMETIC)
                .validate(module)
                .map_err(|err| err.emit_to_string(source))
        };
        validate(&module)?;
        // Remove unused functions and variables from code which is shared by kernels.
        compact(&mut module, KeepUnused::No);
        let info = validate(&module)?;

        if module.entry_points.len() != 1 {
            return Err("module must have one entry point".to_string());
        }
        let bindings = |group| {
            let mut bindings: Vec<_> = module
                .global_variables
                .iter()
                .filter_map(|(handle, var)| Some((var.binding?, handle)))
                .filter(|(binding, _)| binding.group == group)
                .map(|(binding, handle)| (binding.binding, handle))
                .collect();
            bindings.sort_by_key(|(binding, _)| *binding);
            bindings
        };
        let buffers = bindings(0);
        if !buffers.iter().map(|(i, _)| *i).eq(0..buffers.len() as u32) {
            return Err("bindings must be consecutive".to_string());
        }
        let buffers = buffers.into_iter().map(|(_, handle)| handle).collect();
        let [(_, params)] = bindings(1)[..] else {
            return Err("module must have one parameter struct".to_string());
        };
        Ok(Kernel {
            module,
            info,
            buffers,
            params,
        })
    }

    pub fn name(&self) -> &str {
        &self.module.entry_points[0].name
    }

    /// Return the type of each buffer that is passed to the kernel.
    pub fn buffer_types(&self) -> Result<Vec<&'static str>, String> {
        self.buffers
            .iter()
            .map(|buffer| self.buffer_type(*buffer))
            .collect()
    }

    /// Return the name of the kernel's parameter struct.
    pub fn params_type(&self) -> Result<&str, String> {
        let ty = self.module.global_variables[self.params].ty;
        let name = self.module.types[ty].name.as_deref();
        name.ok_or_else(|| "parameters must be a struct".to_string())
    }

    /// Return the type of a buffer. Backends define types with these names.
    fn buffer_type(&self, buffer: Handle<GlobalVariable>) -> Result<&'static str, String> {
        let var = &self.module.global_variables[buffer];
        let is_mutable = var.space
            == AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            };
        let kind = match self.module.types[var.ty].inner {
            TypeInner::Array { base, .. } => self.module.types[base].inner.scalar_kind(),
            _ => None,
        };
        match (kind, is_mutable) {
            (Some(ScalarKind::Float), false) => Ok("Floats"),
            (Some(ScalarKind::Float), true) => Ok("OutFloats"),
            (Some(ScalarKind::Sint), false) => Ok("Ints"),
            _ => Err(format!("unsupported type for buffer {:?}", var.name)),
        }
    }

    /// Translate the kernel to another language.
    pub fn write(&self, language: Language) -> Result<String, String> {
        writer::write_kernel(self, language)
    }
}

#[cfg(test)]
mod tests {
    use super::{Kernel, Language};

    const HEADER: &str = "
        override VARIANT: i32;
        override WORKGROUP_SIZE: u32;
        struct Params { len: u32 }
        @group(0) @binding(0) var<storage, read> a: array<f32>;
        @group(0) @binding(1) var<storage, read_write> result: array<f32>;
        @group(1) @binding(0) var<storage, read> params: Params;
    ";

    fn translate(source: &str, language: Language) -> Result<String, String> {
        Kernel::parse(&format!("{HEADER}{source}"))?.write(language)
    }

    #[test]
    fn test_write() {
        let source = "
            fn scale(x: f32, kernel: f32) -> f32 {
                return (x + 1.0) * -kernel;
            }

            @compute @workgroup_size(WORKGROUP_SIZE)
            fn test(@builtin(global_invocation_id) pos: vec3<u32>) {
                var sum = 0.0;
                for (var i = pos.y; i < params.len; i += 2u) {
                    let x = a[i];
                    if x == 0.0 {
                        continue;
                    }
                    sum += scale(x, 2.0) - (x - x);
                }
                result[pos.x] = select(sum, sqrt(sum), VARIANT == 1);
            }
        ";

        let metal = translate(source, Language::Metal).unwrap();
        assert_eq!(
            metal,
            "
FUNCTION float test_scale(float x, float kernel_) {
    return (x + 1.0f) * -kernel_;
}

kernel void test(
    Floats a [[buffer(0)]],
    OutFloats result [[buffer(1)]],
    constant Params& params [[buffer(2)]],
    uint3 pos [[thread_position_in_grid]]
) {
    float sum = 0.0f;
    uint i = 0u;
    i = pos.y;
    for (; i < params.len; i = i + 2u) {
        float x = a[i];
        if (x == 0.0f) {
            continue;
        }
        float v0 = sum;
        float v1 = test_scale(x, 2.0f);
        sum = v0 + (v1 - (x - x));
    }
    result[pos.x] = VARIANT == 1 ? sqrt(sum) : sum;
}
"
        );

        let cuda = translate(source, Language::Cuda).unwrap();
        for expected in [
            "extern \"C\" __global__ void test(\n    Floats a,\n    OutFloats result,\n    \
             const Params params,\n    int variant,\n    Grid grid\n) {",
            "    Grid pos;\n    if (!grid_position(grid, pos)) {\n        return;\n    }\n",
            "result[pos.x] = variant == 1 ? sqrtf(sum) : sum;",
        ] {
            assert!(cuda.contains(expected), "{cuda}");
        }

        let glsl = translate(source, Language::Glsl).unwrap();
        for expected in [
            "BUFFER(0, Floats, a);\nBUFFER(1, OutFloats, result);\n\
             layout(push_constant, scalar) uniform Push {\n    uint START_a;\n    \
             uint START_result;\n    Params params;\n    uvec3 grid;\n};",
            "float x = load(a, i);",
            "store(result, pos.x, VARIANT == 1 ? sqrt(sum) : sum);",
        ] {
            assert!(glsl.contains(expected), "{glsl}");
        }
    }

    #[test]
    fn test_evaluation_order() {
        // Values must be read before they are modified.
        let source = "
            @compute @workgroup_size(WORKGROUP_SIZE)
            fn test(@builtin(global_invocation_id) pos: vec3<u32>) {
                var x = a[pos.x];
                let previous = x;
                let next = x + f32(params.len);
                x = 5.0;
                result[pos.x] = previous + next + x;

                var i = pos.x;
                result[i + 1u] = scale(x);
            }

            fn scale(x: f32) -> f32 { return x * 2.0; }
        ";
        let metal = translate(source, Language::Metal).unwrap();
        let expected = "    x = a[pos.x];
    float previous = x;
    float next = x + float(params.len);
    x = 5.0f;
    result[pos.x] = previous + next + x;
    i = pos.x;
    uint v0 = i + 1u;
    float v1 = test_scale(x);
    result[v0] = v1;
";
        assert!(metal.contains(expected), "{metal}");
    }

    #[test]
    fn test_switch() {
        let source = "
            fn unused(x: f32) -> f32 { return x; }

            fn apply(x: f32) -> f32 {
                var y = x;
                switch VARIANT {
                    case 1, 2: { y = fma(x, 2.0, 1.0); }
                    default: { return round(x); }
                }
                return y;
            }

            @compute @workgroup_size(WORKGROUP_SIZE)
            fn test(@builtin(global_invocation_id) pos: vec3<u32>) {
                result[pos.x] = apply(a[pos.x]) + f32(params.len);
            }
        ";
        let glsl = translate(source, Language::Glsl).unwrap();
        let expected = "
FUNCTION precise float test_apply(float x) {
    precise float y = 0.0f;
    y = x;
    switch (VARIANT) {
        case 1:
        case 2: {
            y = fma(x, 2.0f, 1.0f);
            break;
        }
        default: {
            return roundEven(x);
        }
    }
    return y;
}
";
        assert!(glsl.contains(expected), "{glsl}");
        assert!(!glsl.contains("unused"), "{glsl}");

        // The variant is an argument of the kernel in CUDA.
        let cuda = translate(source, Language::Cuda).unwrap();
        for expected in [
            "FUNCTION float test_apply(float x, int variant) {",
            "test_apply(a[pos.x], variant)",
        ] {
            assert!(cuda.contains(expected), "{cuda}");
        }
    }

    #[test]
    fn test_local_array() {
        let source = "
            @compute @workgroup_size(WORKGROUP_SIZE)
            fn test(@builtin(global_invocation_id) pos: vec3<u32>) {
                var values: array<f32, 2>;
                values[pos.x % 2] = a[params.len];
                let first = values[0];
                values[0] = values[1];
                result[0] = first;
            }
        ";
        for (language, declaration) in [
            (Language::Metal, "float values[2] = {};"),
            (Language::Cuda, "float values[2] = {};"),
            (Language::Glsl, "float values[2] = float[2](0.0f, 0.0f);"),
        ] {
            let translated = translate(source, language).unwrap();
            assert!(translated.contains(declaration), "{translated}");
            // The value is loaded before it is replaced.
            let load = translated.find("first = values[0];");
            let store = translated.find("values[0] = values[1];");
            assert!(load.is_some() && load < store, "{translated}");
        }
    }

    #[test]
    fn test_errors() {
        struct Case {
            body: &'static str,
            expected: &'static str,
        }
        let cases = [
            // Invalid WGSL.
            Case {
                body: "let x = 1u + 1i;",
                expected: "invalid",
            },
            Case {
                body: "a[0] = 1.0;",
                expected: "invalid",
            },
            // Valid WGSL which is not supported.
            Case {
                body: "result[len] = atan2(a[0], a[1]);",
                expected: "unsupported",
            },
            Case {
                body: "loop { if a[0] == 1.0 { result[len] = 1.0; break; } }",
                expected: "unsupported",
            },
        ];
        for Case { body, expected } in cases {
            let source = format!(
                "@compute @workgroup_size(WORKGROUP_SIZE)
                fn test(@builtin(global_invocation_id) pos: vec3<u32>) {{
                    let len = params.len;
                    {body}
                }}"
            );
            let err = translate(&source, Language::Metal)
                .err()
                .unwrap_or_default();
            assert!(
                err.to_lowercase().contains(expected),
                "{body}: expected {expected:?}, got {err:?}"
            );
        }
    }
}
