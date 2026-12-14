# Decisions

Choices someone might later be tempted to "fix", with the reason they were made.
Newest first.

## 2026-12-14: Phase 2 runtime choices

Accepted as recommended in `docs/PLAN.md` (Phase 2, Decided).

- **Checkpoint format: an uncompressed zip (or directory) of `manifest.json` plus one
  `.engine` file per engine. No pickle.** The manifest holds dims, version,
  decoder mode, engine names, TRT version and the version-compatible flag.
  Why: the torch-free runtime cannot use `torch.load`. Plain JSON plus raw plans
  also removes unpickling from the load path, and lets engines be mmapped or
  streamed into `deserialize_cuda_engine`. Don't go back to a pickle, even
  a `weights_only` one.
- **Mel spectrogram: numpy on the CPU.** Why: a real FFT over at most 30 s of
  audio takes a few milliseconds, and the audio already arrives as numpy. Move it
  to a TensorRT engine only if Phase 2 timing shows it on the critical path.
- **CUDA access: `cuda-python` (`cuda.bindings.runtime`).** Used for streams,
  `cudaMalloc`, pinned host buffers, events and stream-capture graphs. Why: it is
  small, it is NVIDIA's own binding, and it already worked in the lean-runtime
  A/B. Don't swap in CuPy or keep torch just for allocation.
