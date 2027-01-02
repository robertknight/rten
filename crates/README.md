# Crates

This directory contains all the Rust crates in the RTen workspace.

## Dependencies of `rten`

These crates provide the building blocks used by the main `rten` crate.

| Crate | Description |
| --- | --- |
| [rten-base](rten-base/) | Common utilities shared by other RTen crates |
| [rten-gpu](rten-gpu/) | Runs kernels on GPUs, using a backend for each type of GPU |
| [rten-gpu-kernel](rten-gpu-kernel/) | Portable library for writing GPU kernels |
| [rten-gpu-kernel-ng](rten-gpu-kernel-ng/) | Experimental successor to `rten-gpu-kernel` |
| [rten-gpu-ops](rten-gpu-ops/) | Machine learning operations for GPUs |
| [rten-metal](rten-metal/) | Runs kernels on Apple GPUs using Metal |
| [rten-cuda](rten-cuda/) | Runs kernels on NVIDIA GPUs using CUDA |
| [rten-vulkan](rten-vulkan/) | Runs kernels on GPUs using Vulkan |
| [rten-fft](rten-fft/) | SIMD-vectorized Fast Fourier Transform |
| [rten-gemm](rten-gemm/) | Matrix multiplication kernels optimized for machine learning workloads |
| [rten-model-file](rten-model-file/) | Low-level parser for `.rten` model files |
| [rten-onnx](rten-onnx/) | Parser for `.onnx` model files |
| [rten-parallel](rten-parallel/) | Parallel processing utilities |
| [rten-shape-inference](rten-shape-inference/) | Shape inference for ONNX graphs |
| [rten-simd](rten-simd/) | Portable SIMD for stable Rust |
| [rten-tensor](rten-tensor/) | N-dimensional tensor library |
| [rten-vecmath](rten-vecmath/) | SIMD-vectorized implementations of math functions used in ML models |
| [rten-bench](rten-bench/) | Benchmarking utilities for RTen development |
| [rten-testing](rten-testing/) | Testing utilities for RTen development |

## Main crate

| Crate | Description |
| --- | --- |
| [rten](rten/) | Machine learning runtime that loads and runs ONNX models |

## Extra crates

These crates are not dependencies of `rten`. They provide functionality
commonly needed when building applications on top of `rten`, or are tools and
bindings for using RTen outside of Rust.

| Crate | Description |
| --- | --- |
| [rten-capi](rten-capi/) | C API for using RTen from C and other languages |
| [rten-cli](rten-cli/) | CLI tool for inspecting, running and benchmarking models |
| [rten-examples](rten-examples/) | Example applications for a variety of models and tasks |
| [rten-generate](rten-generate/) | Utilities for running auto-regressive models, such as LLM text generation |
| [rten-imageio](rten-imageio/) | Loading and saving images as tensors |
| [rten-imageproc](rten-imageproc/) | Image tensor processing and geometry functions |
| [rten-py](rten-py/) | Python bindings for RTen |
| [rten-sequence](rten-sequence/) | Algorithms for decoding sequences from model outputs |
| [rten-serialize](rten-serialize/) | Reading and writing tensors in formats such as NumPy `.npy`/`.npz` and Safetensors |
| [rten-text](rten-text/) | Text tokenization and other pre/post-processing for text models |
