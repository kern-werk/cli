# kw

Kernwerk's command-line tool. More on https://kernwerk.org !

This CLI is voluntarily kept thin, with few dependencies.

Download `kw` for Linux, macOS or Windows (x86_64 or arm64) from the [releases](https://github.com/kern-werk/cli/releases), or build it:

```sh
cargo install --git https://github.com/kern-werk/cli
```

Release archives are signed with [cosign](https://github.com/sigstore/cosign) (keyless, from the release workflow). To verify one, download the archive and its `.sigstore.json` next to it:

```sh
cosign verify-blob kw-v0.1.0-x86_64-unknown-linux-musl.tar.gz \
  --bundle kw-v0.1.0-x86_64-unknown-linux-musl.tar.gz.sigstore.json \
  --certificate-identity-regexp '^https://github.com/kern-werk/cli/\.github/workflows/ci\.yml@refs/tags/v' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

## kw estimator

Test if an AI model would run on an embedded system, and how much of it would run on the accelerator. This runs against our statistical evaluation of all the hardware platforms we work on. The weights are automatically stripped beforehand. 

```sh
kw estimator model.onnx
kw estimator model.onnx --json    # machine readable
```

```
tinyyolov2.onnx · 63.5 MB
weights stripped on this machine · 11 kB of graph sent to platform.kernwerk.org

Model
  Takes         Image · colour image, 416 × 416
  Returns       A feature map · feature map [1, 125, 13, 13]
  Compute       15.9 M parameters · 3.49 G MACs per call
  Weights       FP32 63.5 MB · FP16 31.7 MB · INT8 15.9 MB · INT4 8.0 MB
  ...

Edge hardware
  72 of the 76 edge devices in our catalogue can hold its weights · 10 testable in our lab

Lab hardware · predicted layer placement
  Hardware                  Runs on   Fits as           On accel.   Accel · CPU · fused   Accuracy   Price    Power
  Rockchip RK3588           NPU       FP32                   100%            33 · 0 · 0        96%    $149    4.8 W
  NXP i.MX 8M Plus          NPU       FP16, converted         76%            25 · 8 · 0        98%    $170    1.9 W
  ...
```

## kw model-strip

Writes a copy of a model without its weights, using [onnx-stripper](https://github.com/kern-werk/onnx-stripper). Output is a valid ONNX model of a few kB, keeping the structure, but stripping the weights.

```sh
kw model-strip model.onnx                  # output at model.stripped.onnx 
kw model-strip model.onnx -o graph.onnx    # or somewhere else
```

Doc strings and metadata are removed. The stripped copy can go to `kw estimator` or our [website estimator](https://kernwerk.org/estimator) and gets the same answer as the full model.

## Development

```sh
cargo test    
```
