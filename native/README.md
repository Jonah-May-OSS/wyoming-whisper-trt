# Rust prototypes for Whisper 2.0.0 and GLaDOS 3.0.0

The experimental [Whisper server](whisper-server/README.md) runs the four
TensorRT plans directly with the lean runtime. The published 1.5.0 server
remains available for comparison. Each crate has a separate lockfile.

- [wyoming-wire](wyoming-wire/src/lib.rs) reads and writes one event at a
  time on blocking streams. Share this crate across both servers. A header
  can occupy 64 KiB including the newline, detached JSON 1 MiB and a binary
  payload 16 MiB. Split larger audio into chunks.
- [wtrt](wtrt/README.md) inspects existing Whisper engine archives. Only
  map completed files that stay immutable while open. CRCs detect damage
  but do not authenticate downloaded plans.
- [whisper-text](whisper-text/src/lib.rs) turns output token IDs into text.
  Its build script packs the same two vocabulary files into read-only byte
  and offset tables. No rank hash map is needed for decoding. Prompt
  encoding uses byte-pair merges with sorted, file-backed token indices.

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

### System RAM and GPU memory

On glados-02, after eight Wyoming requests per released server, Linux
`/proc/1/smaps_rollup` showed the following MiB. Anonymous memory includes
the native heap. Clean pages can often be reclaimed under pressure.
GPU driver mappings can count toward RSS. Do not add RSS to VRAM to
estimate physical system RAM use.

| Server | RSS | Anonymous | Shared and private clean |
| --- | ---: | ---: | ---: |
| Whisper 1.5.0, base.en, first mel compile | 344.7 | 163.3 | 152.2 |
| GLaDOS 2.3.0, p2 | 1235.6 | 790.2 | 403.6 |

In a separate GLaDOS Python probe, cumulative RSS rose to 50 MiB after
importing ORT, 143 MiB with a CUDA context, 285 MiB after loading TensorRT
and 451 MiB after loading cuBLASLt. Preparing the session and warming the
voice took it to 1344 MiB. After allocator trimming it settled at 1228 MiB.
These are order-dependent observations. Loading the session initializes
multiple providers. The difference cannot be attributed to any one library.
The [native replay](https://github.com/Jonah-May-OSS/wyoming-glados/blob/66c5d0fc84f1c125f00b31902dafd3370ad7c056/docs/language-evaluation.md)
also kept ORT and measured 1223 MiB under Rust.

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
experiment still pulled the original builder. A separate Linux amd64 build using the release workflow's zstd level 3
settings measured 4.70 GB compressed for the builder and 154 MB for the
server (`docker image ls --tree`, content size). The RTX 4080 built the
engines and mel kernel from scratch, then reused the checkpoint. The lean
runtime loaded them read-only and returned the expected lamp transcript
for all 30 timed runs after five warmups. NVRTC was absent from its maps.
ARM64 packaging and additional models remain unverified.

The [native target builder](whisper-builder/README.md) tests exporting the final ONNX graphs
once per model and precision. Include external weights, positional data,
shape profiles, precision rules and checksums. Compile on the target GPU
through TensorRT's native parser and builder, preserving flags, timing cache
identity and the checkpoint format. Charge artifact downloads to the first
deployment. Compare compressed bytes, peak RSS, VRAM, cold and cached time,
then verify transcripts and latency across models before adopting the split.
