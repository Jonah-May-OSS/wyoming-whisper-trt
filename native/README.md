# Rust prototypes for Whisper 2.0.0 and GLaDOS 3.0.0

These crates are separate from the deployed Python services. They do not
perform inference. Each directory has a lockfile and runs independently.

- [wyoming-wire](wyoming-wire/src/lib.rs) reads and writes one event at a
  time on blocking streams. Share this crate across both servers. A header
  can occupy 64 KiB including the newline, detached JSON 1 MiB and a binary
  payload 16 MiB. Split larger audio into chunks.
- [wtrt](wtrt/README.md) inspects existing Whisper engine archives. Only
  map completed files that stay immutable while open. CRCs detect damage
  but do not authenticate downloaded plans.
- [whisper-text](whisper-text/src/lib.rs) turns output token IDs into text.
  Its build script packs the same two vocabulary files into read-only byte
  and offset tables. No rank hash map is needed for decoding. Initial
  prompt encoding still requires BPE.

From each crate, run `cargo fmt --check`,
`cargo clippy --locked --all-targets -- -D warnings` and `cargo test --locked`.
For a Python interoperability check, use
`cargo run --locked --example relay` from wyoming-wire with binary Wyoming
events on stdin and decode stdout with Python's `wyoming.event.read_event`.
The relay runs until EOF.

## Lab checks

On glados-02 the 1.5.0 server's Python client round-tripped transcribe,
audio-start, audio-chunk (95,684 PCM bytes), audio-stop, synthesize with
Unicode text and describe through the Rust relay. All event types, data
and payloads matched. The stripped Linux amd64 checkpoint inspector was
711,592 bytes. Its JSON matched the full manifest read by Python from
the base.en FP16 checkpoint built for the RTX 3050 with TensorRT 11.5.0.63.

### Transcript decoding

From the repository root, build and compare the decoder using the project
virtual environment. The check needs no GPU.

```sh
cargo build --release --locked --manifest-path native/whisper-text/Cargo.toml --example decode
PYTHONPATH=. .venv/bin/python native/whisper-text/check.py native/whisper-text/target/release/examples/decode
```

On glados-02 all 156,916 comparisons passed across English and both
multilingual configurations. They cover every vocabulary ID, markers,
concatenated rank batches and partial Unicode sequences. In a fresh
1.5.0 container process, loading the English tokenizer and encoding the
lamp text raised RSS from 29.50 to 58.15 MiB after GC and malloc_trim.
The stripped Rust example used 2.32 MiB RSS decoding the same IDs and
2.66 MiB after visiting every English rank. These /proc smaps_rollup
measurements compare an incremental full tokenizer with a standalone
decoder. A full server still needs prompt encoding and GPU execution.

## Builder experiment

The published amd64 builder manifest totals 11.62 GB compressed. Its
development base contributes about 6.94 GB and the installation layer
4.68 GB. The released server totals 154 MB. These are registry bytes,
distinct from peak build RAM, GPU memory and build time.

Keep Whisper weights, tokenization and decoding semantics. The serving
image already omits openai-whisper. The current builder uses it to load
the model and exports four graphs via torch2trt. On glados-02 an init container copied
the published builder's application and virtual environment to an empty
volume. A fresh Ubuntu 24.04 server container mounted it over the application
directory, unset WHISPER_TRT_RUNTIME_ONLY and built base.en FP16 without
/usr/local/cuda. A second invocation reused the checkpoint. An unmodified
lean server read the new checkpoint. Both builds returned the same lamp
transcript on all 30 timed runs after five warmups (16.38 ms original,
16.20 ms experimental in-process p50). One clip and one GPU cannot establish
a latency improvement or general parity. This tests execution only. The
experiment still pulled the original builder. Measure a separately packaged
image on both architectures before claiming a pull-size reduction.

For a torch-free target builder, first test exporting the final ONNX graphs
once per model and precision. Include external weights, positional data,
shape profiles, precision rules and checksums. Compile on the target GPU
through TensorRT's native parser and builder, preserving flags, timing cache
identity and the checkpoint format. Charge artifact downloads to the first
deployment. Compare compressed bytes, peak RSS, VRAM, cold and cached time,
then verify transcripts and latency across models before adopting the split.
