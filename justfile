# Set to "y" to enable the WASM relaxed-simd extension in WASM builds and tests.
relaxed := "n"

wasm_target_features := if relaxed == "y" {
  "-C target-feature=+simd128,+relaxed-simd"
} else {
  "-C target-feature=+simd128"
}

# Runner for WASM tests and benchmarks. Cargo runs test binaries from the
# package directory. Access to the repository root is granted so that tests can
# read fixtures from other crates via `CARGO_MANIFEST_DIR`.
wasm_runner := "wasmtime --dir . --dir " + justfile_directory()

model_schema := "crates/rten-model-file/src/schema.fbs"

# List available recipes.
_default:
    @just --list

# Build all crates in the workspace.
all:
    cargo build --workspace

# Build the CLI in release mode.
cli:
    cargo build -p rten-cli --release

# Build the CLI with ThinLTO disabled.
cli-no-lto:
    # Disabling ThinLTO makes the build faster but the binary will be larger and
    # slower. Performance is still usable though, unlike a debug build.
    CARGO_PROFILE_RELEASE_LTO=off cargo build -p rten-cli --release

# Generate Rust and Python code for reading the model schema.
schema:
    flatc -o crates/rten-model-file/src/ --rust {{model_schema}}
    cargo fmt
    flatc -o rten-convert/rten_convert --gen-onefile --gen-object-api --python {{model_schema}}

# Remove build outputs.
clean:
    rm -rf dist/*
    rm -rf target/

# Run all checks that CI performs.
check: checkformatting test lint docs

# Check that source code is formatted correctly.
checkformatting:
    cargo fmt --check

# Build API docs, treating warnings as errors.
docs:
    RUSTDOCFLAGS='-D warnings' cargo doc -p rten --features mmap,random

# Lint all crates in the workspace.
lint:
    # `-D warnings` triggers non-zero exit on warnings. `-A unknown_lints` allows
    # for compiling with an older Rust version (eg. MSRV) that doesn't know about
    # some lints referenced in config/attributes.
    cargo clippy --all-targets --workspace -- -D warnings -A unknown_lints
    # Code which uses accelerators, and tests which need them, are disabled by default.
    cargo clippy --all-targets -p rten-gpu-ops --features test-cuda,test-metal,test-vulkan -- -D warnings -A unknown_lints
    cargo clippy --all-targets -p rten -p rten-cli --features rten-cli/cuda,rten-cli/metal,rten-cli/vulkan -- -D warnings -A unknown_lints

# Run tests under Miri.
miri:
    # - Only the tensor lib is currently tested. Testing the main crate will
    #   require changes to prevent tests taking too long to run.
    cargo +nightly miri test -p rten-tensor

# Run tests for all crates, with all features that work on stable Rust.
test:
    # Accelerator backends are excluded because their tests need supported hardware. Use
    # `just test-gpu` for these.
    cargo test --no-fail-fast --workspace --exclude rten-cuda --exclude rten-metal --exclude rten-vulkan --features rten/all-ops,rten/mmap,rten-generate/text-decoder,rten-tensor/serde,rten-serialize/npy,rten-serialize/npz

# Run tests for a GPU backend ("cuda", "metal" or "vulkan"). Requires supported hardware.
test-gpu backend:
    cargo test --no-fail-fast -p rten-{{backend}}
    cargo test --no-fail-fast -p rten-gpu-ops --features test-{{backend}}
    cargo test --no-fail-fast -p rten --features {{backend}} --lib accel::

# Generate the C API header from the rten-capi crate. Requires cbindgen
# (`cargo install cbindgen`).
capi-header:
    cbindgen --quiet --config crates/rten-capi/cbindgen.toml --crate rten-capi --output crates/rten-capi/include/rten.h

# Build the Python bindings.
build-py profile="release":
    # The profile defaults to release because debug builds are too slow for most
    # uses.
    #
    # `--reinstall-package rten` forces the extension module to be rebuilt if the
    # Rust sources changed.
    cd crates/rten-py && MATURIN_PEP517_ARGS="--profile {{profile}}" uv sync --reinstall-package rten

# Build the Python bindings and run their tests.
test-py: (build-py "dev")
    cd crates/rten-py && uv run --no-sync pytest tests

# Build the WASM library and JS bindings.
wasm:
    RUSTFLAGS="{{wasm_target_features}}" cargo build -p rten --features=wasm_api --release --target wasm32-unknown-unknown
    wasm-bindgen target/wasm32-unknown-unknown/release/rten.wasm --out-dir dist/ --target web --weak-refs
    # This makes the binary smaller but also removes all symbols. Comment this
    # out to get a release WASM build with symbols.
    tools/optimize-wasm.sh dist/rten_bg.wasm

# Build the WASM library without SIMD support.
wasm-nosimd:
    cargo build --release --target wasm32-unknown-unknown
    wasm-bindgen target/wasm32-unknown-unknown/release/rten.wasm --out-dir dist/ --out-name rten-nosimd --target web --weak-refs
    tools/optimize-wasm.sh dist/rten-nosimd_bg.wasm

# Build both the SIMD and non-SIMD WASM libraries.
wasm-all: wasm wasm-nosimd

# Build API docs for the WASM target.
wasm-docs:
    RUSTDOCFLAGS="-D warnings {{wasm_target_features}}" cargo doc -p rten-simd --target wasm32-unknown-unknown

# Run tests for a package under WASM. Use `just relaxed=y wasm-test` for relaxed-simd.
wasm-test package="rten":
    # WASM tests run with `--nocapture` as otherwise assertion failure panic
    # messages are not printed if a test assert fails.
    RUSTFLAGS="{{wasm_target_features}}" \
    CARGO_TARGET_WASM32_WASIP1_RUNNER="{{wasm_runner}}" \
    cargo test --target wasm32-wasip1 -p {{package}} --lib -- --nocapture

# Run a benchmark for a package under WASM.
wasm-bench package="rten" bench="":
    RUSTFLAGS="{{wasm_target_features}}" \
    CARGO_TARGET_WASM32_WASIP1_RUNNER="{{wasm_runner}}" \
    cargo test --target wasm32-wasip1 -p {{package}} --lib -r -- --nocapture --ignored {{bench}}

# Generate reference outputs for RNN tests using PyTorch.
gen-pytorch-references:
    python -m pytorch-ref-tests.rnn
