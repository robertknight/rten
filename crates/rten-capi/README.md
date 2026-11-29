# rten-capi

C API for the [RTen](https://github.com/robertknight/rten) machine learning
runtime.

The API is declared in [`include/rten.h`](include/rten.h), which also documents
ownership, error handling and thread-safety conventions.

## Building

```sh
cargo build --release -p rten-capi
```

This produces a shared library (`librten_capi.so`, `librten_capi.dylib` or
`rten_capi.dll`) and a static library in `target/release/`.

## Example

[`examples/classify.c`](examples/classify.c) classifies an image using the
MobileNetV2 ImageNet model. It uses
[stb_image](https://github.com/nothings/stb) to decode the image.

To build and run it on macOS or Linux, starting from the root of the
repository:

```sh
cargo build --release -p rten-capi
cd crates/rten-capi/examples

# Download the model, test image and image decoder.
curl -LO https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx
curl -LO https://github.com/pytorch/hub/raw/master/images/dog.jpg
curl -LO https://raw.githubusercontent.com/nothings/stb/master/stb_image.h

cc -I../include classify.c -L../../../target/release -lrten_capi -lm -o classify
LD_LIBRARY_PATH=../../../target/release ./classify
```

On macOS, use `DYLD_LIBRARY_PATH` instead of `LD_LIBRARY_PATH`.

This should print:

```
Predictions for dog.jpg:
  Samoyed: 0.838
  Pomeranian: 0.066
  keeshond: 0.013
  collie: 0.010
  Great Pyrenees: 0.010
```

## Development

The header is generated from the Rust sources using
[cbindgen](https://github.com/mozilla/cbindgen). After changing the API,
regenerate it with:

```sh
just capi-header
```
