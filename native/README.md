# Whisper native crates

[Build and run the service](../README.md#start-from-source) with Docker
Compose. Each crate below has its own lockfile. See
[contributing](../CONTRIBUTING.md) for local checks and the GPU smoke test.

## Preparation

- [whisper-builder](whisper-builder/README.md) prepares Whisper weights,
  compiles the four TensorRT plans and writes a version 1 checkpoint.
  It can also validate a compatible existing checkpoint or ONNX bundle.
- [whisper-mel](whisper-mel/src/lib.rs) prepares the CUDA kernel for the
  target GPU. The serving image can load the kernel without shipping NVRTC.
- [wtrt](wtrt/README.md) inspects memory-mapped engine archives. The
  builder and server share its manifest and integrity checks. Only map
  completed files that remain immutable while open.

## Serving

- [whisper-server](whisper-server/README.md) loads TensorRT Lean, runs
  greedy decoding on a GPU worker and handles Wyoming clients. A small
  C++ adapter provides the TensorRT interface.
- [whisper-text](whisper-text/src/lib.rs) encodes prompts and decodes output
  token IDs. The build script packs Whisper vocabularies into read-only
  token and offset tables.
- [wyoming-wire](wyoming-wire/src/lib.rs) reads and writes bounded Wyoming
  events on blocking streams. It is also used by Wyoming GLaDOS. A header
  can occupy 64 KiB including the newline, detached JSON 1 MiB and a binary
  payload 16 MiB. Split larger audio into chunks. From the crate directory,
  `cargo run --locked --example relay` round-trips frames from standard
  input to standard output until EOF.

## Measurements

The [original server comparison](../docs/benchmarks/rust-2.0.md) used
matched engines on an RTX 3050. The [builder comparison](../docs/benchmarks/rust-builder.md)
separates cache reuse, builds with matching timing data and independent
cold builds on an RTX 4080. Linux resident memory includes mapped pages
and GPU driver mappings. Measure the host working set and device memory
separately to avoid double counting.
