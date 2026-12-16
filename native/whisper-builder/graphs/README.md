# Whisper FP16 graph templates

Each ZIP contains the four ONNX graph definitions for one model, small
inline initializers, two position ranges, the NumPy header for the audio
position array, a reference manifest and a storage layout. The large
external tensors come from the original OpenAI checkpoint at build time.
See the [Whisper license](../../assets/LICENSE-Whisper).

The reference is the [Phase 7 exporter](https://github.com/Jonah-May-OSS/wyoming-whisper-trt/blob/6f0db00500113e8523ee9e7d174bc4f3944af778/whisper_trt/export_onnx.py)
with its default profiles, CPU export, four OpenMP threads, hash seed 0
and the pinned 1.5.0 builder toolchain on Linux amd64. The manifest keeps
the exporter's version and SHA-256 digests so rebuilding the same graphs
can reuse a verified Phase 7 checkpoint. Server discovery reports the
release version from the root VERSION file.

## Inspecting a template

```sh
unzip -l base.en.zip
unzip -p base.en.zip manifest.json | jq '.meta, .files'
unzip -p base.en.zip layout.json | jq '.sha256, (.files | keys)'
```

The layout pins the complete OpenAI archive by SHA-256. Each output file
lists storage entries in byte offset order. Each entry gives the ZIP path,
source and destination element sizes in bytes, and the original matrix
width for a transpose (zero for a contiguous copy). Widths of zero for
both element sizes denote a graph constant in the template. The positional
array widens FP16 to FP32. The vocabulary projection transposes FP16
embeddings. No pickle or model code is loaded.

To review a new template, match external initializers against raw storage
entries by content, including their transposed and widened representations.
Only the two integer position ranges should need separate constants.
Preserve the original ONNX files, array header and manifest. Verify each
result against the original file hashes with the
[offline builder check](../README.md#offline-weights), then compare real
transcripts with the same TensorRT timings. A new checkpoint digest requires
a new review even when the model name is unchanged.
