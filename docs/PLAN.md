# Plan: torch-free lean runtime image + separate engine-builder image

**Goal:** The server image that runs in production carries no torch, no torch2trt,
no ONNX/ModelOpt toolchain and no full TensorRT builder. It loads prebuilt engines
with the TensorRT **lean** runtime (`tensorrt-lean`), does everything else with
numpy and cuda-python, and transcribes exactly what today's image transcribes at
the same or better latency. Engines are built by a second, torch-carrying
**builder image**, run as a k8s initContainer or a compose one-shot service. Done
means both images publish from CI, the lab k3s deployment runs on them, and the
savings below are measured on the real images.

**Why:** smaller images pull faster on updates, and every MiB of host RAM / VRAM
freed is room for a larger model, which matters most on unified-memory Jetson.

**Out of scope:**
- Rewriting the server in Go/Rust *before* the torch-free runtime lands (measured
  earlier: the Python server is not the bottleneck today). Revisit Phase 3 on the slimmed
  stack after Wyoming-GLaDOS. Any port would ship as a major version.
- Changing model quality, decoding strategy (greedy stays greedy) or the Wyoming
  protocol surface.
- Jetson/iGPU getting the *lean* runtime (JetPack ships its own TensorRT; see
  Phase 6, which only makes it torch-free if JetPack allows it).

**Status:** Whisper 2 uses the [Rust builder and server](../DEPLOYMENT.md)
by default from source. Version 1.5.0 remains available for rollback.
The original Python architecture and measurements below are historical.
Phases 3 and 7 are complete. Phase 6 awaits Jetson hardware.

### Baseline and measured potential (lab k3s pod, 12 GB sm89 GPU, TRT 11.5.0.63, base.en kv_graph fp16, 2026-12-14)

| | Today | Target | Saving |
|---|---|---|---|
| TRT runtime libs on disk | ~838 MB (libnvinfer + plugin + onnxparser + bindings) | ~110 MB (`tensorrt_lean_libs`) | −728 MB (−87%) |
| TRT builder resources (sm75–sm120 + ptx) | 1,844 MB in the runtime image | 0 (builder image only) | −1,844 MB |
| torch + CUDA wheels, ONNX/ModelOpt stack | in the runtime image | 0 (builder image only) | measured in P4 |
| RSS, engines loaded, TRT only (no torch) | 546 MiB (full TRT) | 280 MiB (lean) | −266 MiB (−49%) |
| Engine step latency (p50) | enc 1.06 ms, step 0.58, prefill 0.51, cross 0.21 | same (within noise) | 0 |
| Engine outputs, lean vs full on same VC engine | — | bit-identical | — |

Whole-process RSS/VRAM with torch removed (torch's CUDA context, caching
allocator and cuBLAS workspace) is not yet measured end to end; P2 measures it.

---

## Phase 1: Engines own the whole decode step

Today torch still runs part of every decode step *outside* the TensorRT engines:
token + positional embedding, the final LayerNorm, the logits matmul against the
tied embedding, argmax, and the KV-cache scatter. A torch-free runtime cannot
exist until those live inside the engines. This phase is the riskiest unknown
(graph capture, numerics, latency), so it goes first, and it ships on its own with
the current torch runtime.

**Milestone:** The kv_graph decoder engines take token ids + position and return
the next token id (and grown KV); the Python decode loop does no torch math.
Transcripts are unchanged and step latency is no worse. Check:
`uv run pytest tests -q` passes, and `.venv/bin/python script/parity --ref <live ckpt> --new <new ckpt>`
(written in T1) reports identical text on every fixture clip and a step p50 within
+3% of baseline on the lab pod.

**Decide:**
- **Argmax inside the engine vs logits out.** Recommend: argmax in-engine (TopK k=1)
  for the step graph, and **also** return the SOT-position logits from prefill only,
  because the no-speech gate needs a softmax over them
  (`whisper_trt/model.py:1014`). Returning logits every step costs a 51,864-wide
  readback per token.
- **Engine-file compatibility.** New engines change I/O, so old cached checkpoints
  must be rebuilt. Recommend: bump `whisper_trt_version` in the checkpoint and the
  cache filename tag so old files are ignored, not misread.

### Interfaces

- Prefill today: embeddings + mask in torch, engine, then `ln` + logits matmul in
  torch — `whisper_trt/_decoder.py:379-396`.
- Step today: same shape for one token — `whisper_trt/_decoder.py:398-415`.
- Graph step body: engine enqueue, then `index_copy_` KV scatter, `ln`, `matmul`,
  `argmax`, `pos += 1` in torch, all captured — `whisper_trt/_decoder.py:556-568`;
  capture `whisper_trt/_decoder.py:570-584`.
- Decoder non-engine state (embedding, positional, `ln`, mask) loaded from
  `text_decoder_extra_state` — `whisper_trt/model.py:1713-1733` (kv/simple only since T4).
- Engine builders (torch2trt, `use_onnx=True`) — `whisper_trt/model.py:1273-1519`.
- Decode loops that consume logits — `whisper_trt/model.py:688-727` (graph),
  `760-767` (simple), `813-829` (kv); no-speech gate `1014-1015`.

### Tasks

- [x] **T1 — Parity + latency harness**
  Changes: `script/parity` (new): load two checkpoints, transcribe the fixture
  clips (resampling correctly — the lamp clip is not 16 kHz), diff texts, report
  per-engine and per-transcribe p50/p90 · Check: run it live-vs-live on the pod →
  identical, two runs agree within noise · Depends on: —
  > **Summary:** `script/parity` (extensionless, like the other scripts). Each checkpoint
  > runs in its own child process, ref/new alternated per round; audio is decoded by
  > ffmpeg to 16 kHz mono (no whisper/torch), so it keeps working in Phase 2. Exits 1 on
  > any text diff, nondeterminism, or `--max-slowdown-pct` breach. Live-vs-live on the pod
  > (4 clips × 20 runs × 2 rounds): all texts identical, the lamp clip now reads
  > correctly, p50 deltas −0.6…+1.6 %, total +0.4 %. Not done: per-engine timings (only
  > per-transcribe) and VRAM (child pids aren't visible to nvidia-smi in the container);
  > T2 adds a per-engine step timing if the transcribe total is too coarse for the +3 % gate.
- [x] **T2 — Fold embed + LN + logits + argmax into the step engine**
  Changes: the step module wrapped for export in `whisper_trt/model.py` /
  `_decoder.py`; inputs `token_id:int32[1,1]`, `pos:int32[1]`, `self_kv`, `cross_kv`;
  outputs `next_token:int32[1]`, `new_kv`. KV scatter by device-side `pos` moves
  into the graph (ScatterElements) if TRT builds it cleanly, else stays a separate
  tiny kernel noted in the summary · Check: parity harness identical on the pod,
  step p50 ≤ +3% · Depends on: T1
  > **Summary:** `FusedGraphDecoderStep` (tag `kvgraph2`): token+pos in; next token,
  > new K/V and logits out (logits kept for the no-speech check); the mask is derived
  > from `pos` in-engine. Deviations: I/O is int64 (`index_copy_` needs it); the K/V
  > scatter stays a torch kernel (TRT can't alias the cache in/out). Needed a torch2trt
  > fix (flattener dropped int tensors), submodule bumped (Jonah-May-OSS/torch2trt#20).
  > A/B on glados-02 (RTX 3050, sm86; both engines built there, 3×30 runs, 4 clips):
  > texts identical; p50 73.41 → 70.26 ms (−3.15 ms, −4.3%), no-prefill 91.73 → 84.29
  > (−7.44, −8.1%). Costs until T4 drops the torch copy of the embedding: step engine
  > 44.9 → 94.8 MB, ckpt 305.0 → 336.7 MB (+31.7, +10.4%), VRAM 540 → 550 MiB (+10,
  > +1.9%); steady RSS 1568 → 1547 MiB (−21, −1.3%), load peak 1581 → 1752 (+171).
- [x] **T3 — Same for prefill (token ids in; first token + SOT logits out)**
  Changes: prefill export + `KVDecoder.prefill` · Check: parity identical incl. the
  no-speech gate on silence · Depends on: T2
  > **Summary:** `FusedPrefillDecoder` (tags `kv5`/`kvgraph3`): int64 token ids + cross K/V
  > in; next token, self K/V, last-row logits and SOT-row logits out. Positions and the
  > causal mask are built in-engine, so the mask buffers are gone. Callers prefill once
  > and gate on the SOT row, which removes the second prefill when the no-speech gate is
  > on. Needed int64 in torch2trt's dtype map (Jonah-May-OSS/torch2trt#20, bumped).
  > A/B on glados-02 (3×30 runs, 4 clips, both modes): texts identical; graph p50 70.20
  > → 69.11 ms (−1.09, −1.6%), kv 77.20 → 76.14 (−1.06, −1.4%). The no-speech gate makes
  > the same call on all 6 inputs in both modes (silence 0.937, noise 0.838, speech ≤
  > 0.024; probabilities within 9e-4 of REF). Costs until T4/T5 drop the torch copy of
  > the embedding: prefill engine 44.9 → 96.0 MB; ckpt 336.7 → 420.2 MB (+83.5, +24.8%;
  > engine blobs pickle at ~1.56× their size, a Phase 2 converter item); VRAM 550 → 594
  > MiB graph (+44, +8.0%), 500 → 532 kv (+32, +6.4%).
- [x] **T4 — Simplify decode loops and drop torch math from them**
  Changes: `whisper_trt/model.py` decode loops, `_decoder.py` graph decoder;
  remove `text_decoder_extra_state` from new checkpoints (bump version) ·
  Check: `uv run pytest tests -q`; parity identical · Depends on: T3
  > **Summary:** `TextDecoderTRTKVGraph.prime()` is the one prefill entry (engine, or the
  > step-by-step fallback when a checkpoint has no prefill engine); the graph decoder holds
  > no torch embedding/LN/state, and graph checkpoints (tag `kvgraph4`, so graph engines
  > rebuild on first start) no longer carry `text_decoder_extra_state`. A/B on glados-02:
  > texts and no-speech gate identical (graph); ckpt 420.2 → 367.9 MB (−52.3, −12.4%);
  > VRAM graph 594 → 492 MiB (−102, −17.2%; torch alloc 152.6 → 49.7); p50 69.18 → 69.25
  > ms (noise). kv/simple unchanged (still carry the extra state, see T5); one kv clip
  > first read "Liam" vs "Leo", traced to TensorRT tactic nondeterminism (rebuilds of both
  > REF and T4 matched REF exactly). pytest: same results as REF.
- [x] **T5 — Decide simple/kv (non-graph) modes**
  Changes: either port them to the new engines or retire them (they exist as
  fallbacks) · Check: chosen modes pass parity · Depends on: T4
  > **Summary:** Both retired; `TextDecoderTRTKVGraph` is the only decoder. `--no-cuda-graphs`
  > now runs the same `kvgraph4` engines with plain per-step launches (`use_graph=False`),
  > so it shares the checkpoint and never rebuilds. Measured base.en on glados-02 (device
  > delta / p50, one short command): graph 492 MiB / 16.3 ms; graph no-prefill 372 / 20.1;
  > no-graphs 492 / 17.0; old kv 532 / ~; simple 364 / 20.5. Simple saved only 8 MiB (2%)
  > over `--no-prefill-engine`, under the 100 MiB bar, so `DECODER_MODE=simple` now warns
  > and runs kv with prefill off; `kv`/`simple` alias to `kv_graph`. Texts and no-speech
  > identical across all modes. −550 lines (old decoders, builders, scripts' simple paths).
  > Fixed the build-OOM hint, which wrongly suggested `--no-prefill-engine` (prefill is
  > always built). pytest: 172 passed (version tests need the full tree; pass on REF).

### Close recap

Closed 2026-12-14. The decoder engines now run the whole decode step: they take
token ids and a position and return the next token, so the Python loop does no torch
math per token. Against the pre-Phase-1 build on the lab RTX 3050 (base.en), every
fixture clip transcribes identically. At fp16, the production setting, step time fell
6.9% (summed p50 over four clips, 76.6 → 71.3 ms). At fp32 it rose 2.3%, inside the
3% limit. Memory once loaded fell 91 MiB (−5.8%), but the peak while loading rose
389 MiB (+25%) because more engines are read in at once; that moves to Phase 2, whose
new checkpoint format can stream engines. Beyond the plan, the old simple and non-graph
decoders were retired (about 550 lines). One engine set now serves every mode,
`--no-cuda-graphs` included, and old cached engines rebuild by themselves on first start.

Milestone check (2026-12-14, glados-02): pytest 173 passed, 1 skipped. `script/parity`
gave PARITY OK on fp16 and fp32 pairs. Two lessons for later parity runs. Each side
must run from its own code tree, because new code refuses old checkpoints. The
baseline also has to be built at the same precision: `WhisperTRTBuilder.fp16_mode`
defaults to False, and mixing fp32 with fp16 changed one word ("Liam"/"Leo").

---

## Phase 2: Torch-free inference runtime

**Milestone:** With torch, torch2trt and `whisper` uninstalled from a venv, the
server loads a converted checkpoint and transcribes every fixture identically to
Phase 1. Check: `.venv/bin/python script/parity --ref <Phase 1 ckpt> --new <new ckpt>` against the Phase 1 checkpoint →
identical, and `python -c "import wyoming_whisper_trt.__main__, sys; assert not {'torch','torch2trt','whisper'} & sys.modules.keys()"`;
whole-process RSS and VRAM recorded vs Phase 1.

**Decided** (2026-12-14, all three as recommended; reasons in `docs/decisions.md`):
- **Checkpoint format.** Today it is a torch pickle (`torch.load(..., weights_only=True)`,
  `whisper_trt/model.py:1807`). Decided: an uncompressed zip (or directory)
  holding `manifest.json` (dims, version, decoder mode, engine names, TRT version,
  VC flag) plus one `.engine` file per engine. No pickle at all, so it is also
  safer than today, and engines can be mmapped/streamed into deserialize.
- **Mel spectrogram on CPU (numpy) vs a small TRT engine.** Decided: numpy on CPU
  first (real-FFT over ≤30 s is a few ms; audio already arrives as numpy from
  `handler.py:33-87`); move to an engine only if T3's timing says it is on the
  critical path.
- **CUDA access.** Decided: `cuda-python` (`cuda.bindings.runtime`) for streams,
  `cudaMalloc`, pinned host buffers, events and stream-capture graphs. It was
  already used for the lean A/B and is small.

### Interfaces

- Engine loading via torch2trt `TRTModule.load_state_dict` + `SharedDeviceMemory` —
  `whisper_trt/model.py:76-127, 229-239, 1693-1700, 1751-1784`. The replacement
  deserializes plans with `trt.Runtime(...).deserialize_cuda_engine` and keeps one
  shared scratch allocation via `context.device_memory` /
  `create_execution_context(ExecutionContextAllocationStrategy.USER_MANAGED)`.
- Tokenizer: `whisper.tokenizer.get_tokenizer` is tiktoken-backed but
  `import whisper` imports torch — `whisper_trt/model.py:50, 546-585, 1677-1683, 1841-1846`.
  Vendor the tokenizer (MIT) + its `.tiktoken` vocab files.
- Mel: `whisper.audio.log_mel_spectrogram(..., device="cuda")` —
  `whisper_trt/model.py:848-855`; needs the `mel_filters.npz` asset vendored.
- Streams/graphs: `whisper_trt/model.py:522, 875-881, 946`;
  `whisper_trt/_decoder.py:570-584, 756-793`.
- Startup torch use: `wyoming_whisper_trt/__main__.py:23-25, 250, 266-267, 495-506, 564, 648`;
  arch tag `whisper_trt/model.py:180-182`; workspace pick `whisper_trt/model.py:1103`.

### Tasks

- [x] **T0 — Two-tree parity** (`script/parity`): `--ref-tree`/`--new-tree` so each
  checkpoint's child runs from its own checkout (and its own `PYTHONPATH`), since new
  code can't read the old format. The Phase 1 close used a pod-only patch for this.
  Check: parity of the Phase 1 tree against itself via two trees reports OK.
  - *Done:* each child runs `<tree>/script/parity` from the tree with the tree and its
    `torch2trt` submodule first on `PYTHONPATH`; `--ref`/`--new` are resolved before
    children change directory; unit tests in `tests/test_parity_trees.py`. GPU check on
    glados-02 (main at d5ab71a, two checkouts, one base.en checkpoint): PARITY OK, text
    identical on all 4 clips, p50 total 160.8 vs 161.1 ms (+0.2%), load 4.98 vs 5.01 s,
    RSS 1,448 vs 1,450 MiB. The JSON records both trees. The pod-only patch is retired.
- [x] **T1 — Checkpoint converter + reader** (`whisper_trt/ckpt.py`): write the new
  format from the builder; read it with no torch. Stream engines into deserialize
  rather than holding every engine's bytes at once: the Phase 1 load peak is 389 MiB
  over steady RSS at fp16 (1,959 vs 1,479 MiB on base.en). Check: round-trip test,
  and T5 shows the load peak no higher than steady RSS + one engine.
  - *Done:* `.wtrt` is an uncompressed zip (`manifest.json`, raw engine plans, `.npy`
    arrays); the reader mmaps one engine at a time, CRC-checks it and loads numpy with
    `allow_pickle=False`. `python -m whisper_trt.ckpt convert|info` converts Phase 1
    `.pth` files; a legacy `.pth` at load raises `IncompatibleEngineError` (rebuild path),
    and the new filename means old caches are never misread. GPU check on glados-02
    (base.en): PARITY OK on all 4 clips; p50 69.9 → 69.8 ms; load 2.76 → 0.98 s (−65%);
    load peak 1,958 → 1,474 MiB (−484 MiB, now equal to steady RSS); steady RSS −49 MiB;
    disk 386 → 252 MB (−35%). A converted `.pth` also passes parity. Gotcha: on Windows
    `mmap()` moves the mapped handle's file pointer, so engines map via their own handle.
- [x] **T2 — Vendored tokenizer + numpy mel** (`whisper_trt/text.py`, `whisper_trt/audio.py`).
  Check: unit tests match `whisper`'s tokens and mel to fp tolerance on fixtures.
  > `text.py` is whisper 20250625's `tokenizer.py` with style-only changes; its vocab
  > files and `mel_filters.npz` live in `whisper_trt/assets` (packaged in setup.py).
  > `audio.py` frames with `sliding_window_view` + `rfft`, matching `torch.stft(center=True)`
  > to 2e-4 for 80/128 mels on speech, noise, silence and short clips. Neither imports
  > torch, but the package `__init__` still does (via `.model`), so the tests load the
  > modules by path until T4 makes the package import torch-free. Not wired into
  > `model.py` yet: T4 does that, and drops the builder's `load_model` call that exists
  > only to size the tokenizer.
- [x] **T3 — cuda-python engine runner + graph capture** (`whisper_trt/runtime.py`):
  buffers, shared scratch, stream capture of the step. Check: same token ids as
  Phase 1 for each fixture.
  > `runtime.py` drives the engines through `cuda.bindings.runtime` (pinned
  > `cuda-bindings~=13.5.0`): one USER_MANAGED scratch shared by every context, device
  > and pinned buffers, events, and a CUDA graph holding just the step enqueue and the
  > next-token copy (the position copy and the K/V scatter, one `cudaMemcpy2DAsync`,
  > stay outside it); at most 2 steps in flight. GPU check on glados-02 (base.en, 4
  > fixtures): greedy token ids identical to the torch runtime in all 16 runs (prefill
  > + graph, steps + graph, steps eager, numpy mel), numpy mel within 3.1e-5. Per
  > utterance, prefill + graph takes 11.1–17.1 ms vs 15.0–20.9 ms stepping the
  > prompt. Gotcha: an execution context belongs to its engine, not to a decoder or
  > encoder, so each one rebinds its tensors per call; capturing a graph after another
  > decoder rebound the context gave all-zero tokens. Not wired in yet (T4), and
  > owners have no `close()` yet (T4, CodeRabbit on #1177).
- [x] **T4 — Torch-free `WhisperTRT.load/transcribe`**; startup info, arch tag and
  workspace pick via cuda-python/NVML. Check: the milestone command.
  > Done: the serving path (`inference.WhisperTRT`, `device`, `settings`, `runtime`)
  > imports no torch, torch2trt or whisper (`LOADED []`). Pod (RTX 3050, base.en):
  > steady RSS 1437.1 → 547.1 MiB (−62%), HWM 665.0 MiB, load 0.97 → 0.55 s, total
  > p50 160.0 → 159.0 ms (−0.6%), PARITY OK, pytest 367 passed. CPU mel computes only
  > frames that touch audio (3 s clip 10.3 → 0.59 ms). New GPU mel (`gpu_mel.py`,
  > NVRTC kernel writing the encoder input in place): 30 s window 0.75 ms vs 9.3 ms
  > CPU, within 1e-3 (f16) of the CPU mel, +3.5 MB device memory, cubin cached next
  > to the engine (cold compile ~96 ms, cached init ~3 ms), CPU fallback on any
  > failure. The torch runtime class in `model.py` stays for the builder and its
  > tests (see Deferred).
- [x] **T5 — Measure** whole-process RSS, VRAM, startup time vs Phase 1 on the pod.
  Also measure one engine build (base.en, fp16): wall time, peak RSS and peak VRAM,
  split between torch2trt's share (load, trace, ONNX export) and TensorRT's builder.
  If torch2trt's share is noticeable, rewriting it (Rust) is worth doing; if the
  builder dominates, tune builder settings instead (workspace, tactic sources, timing cache).
  > Done (2026-12-15, pod RTX 3050, base.en fp16, 3 runs each, start to first
  > transcription done; "torch runtime" is main at T3, the Phase 1 runtime on the T1
  > checkpoint). Torch runtime → torch-free: steady RSS 1,427 → 570 MiB (−857, −60%;
  > Phase 1's own measurement was 1,479), peak RSS 1,427 → 622 MiB (−56%; the load
  > peak is steady + 52 MiB, under T1's bound of steady RSS + one engine), device
  > memory +1,021 → +487 MiB (−534, −52%), warm ready time 2.41 → 1.80 s (−25%). One
  > engine build (base.en fp16, 4 engines, startup transcription included): 24.9 s
  > wall, peak RSS 3,457 MiB, peak device +774 MiB. Split: `whisper.load_model` 4.3
  > s (17%, called 5 times), ONNX export 4.2 s (17%), ONNX parse 0.5 s (2%),
  > TensorRT builder 5.3 s (21%, holds the RSS and device peaks), other 10.6 s (43%:
  > torch/TensorRT imports, the startup transcription, checkpoint write). Counting
  > load, export and parse, the torch side is 9.0 s (36%), but 3.4 s of that is the
  > 4 redundant `load_model` calls; export and parse alone are ~4.7 s (19%); the
  > peaks belong to the TensorRT builder. Script: the pod's `/tmp/t5/build.py`
  > (phase timers around `load_model`, `torch.onnx.export`, `OnnxParser.parse`,
  > `Builder.build_*`).

### Close recap

Closed 2026-12-15. The server now loads and transcribes without torch, torch2trt or
the `whisper` package: engines are stored in a plain zip with a JSON manifest instead
of a torch pickle, and the tokenizer, mel spectrogram and engine runner are small
in-repo pieces built on numpy and cuda-python. Transcripts match Phase 1 exactly, and
on base.en the server uses 60% less RAM and 52% less GPU memory, and is ready 25%
sooner. Beyond the plan, the mel spectrogram also runs on the GPU (0.75 ms vs 9.3 ms on
CPU for a 30 s window), with the CPU path as a fallback. Building engines still needs
torch; measuring a build showed TensorRT's builder, not torch2trt, holds the memory
peaks, so loading the model once per build and a timing cache come before any rewrite
(see Deferred).

---

## Phase 3: Rust/Go vs Python benchmark on the slimmed stack

**Milestone:** a written comparison (in `docs/benchmarks/`) of the torch-free Python
runtime against a minimal Rust and/or Go prototype driving the *same* engines on
the lab pod, giving raw numbers and % for: end-to-end transcribe p50/p99, host
time per decode step, CPU %, RSS, startup to ready, and install size (runtime
dependencies only; the slim images come in Phase 5). Check: the prototype passes
`script/parity` against the Python runtime (identical text) and the benchmark
script reproduces the table.

**Resumed for 2.0.0.** Use Rust for both servers, sharing Wyoming framing
with GLaDOS 3.0.0. Prioritize compressed image size and resident system RAM.
Keep the Python releases for comparison. The slim base.en lamp run on the
RTX 3050 took 16.61 ms p50 and 3.17 ms median process CPU in-process.
The [host study](https://github.com/Jonah-May-OSS/wyoming-glados/pull/691)
also measures the native GLaDOS inference floor.

### Tasks

- [x] **T1 — Profile the Python host path** on the Phase 2 torch-free runtime: per-step
  Python/ctypes overhead vs GPU time (py-spy + CUDA events), mel and tokenizer
  cost, Wyoming handler overhead, idle RSS/CPU. Gives the upper bound any port
  could save.
  - Measured 2026-12-15 on the lab pod (RTX 3050, base.en fp16, lamp clip, 30 runs
    after 5 warm-up): wall p50 38.8 ms, p99 39.2 ms. Time blocked on the GPU
    (stream/event syncs plus the synchronous device-to-host copies) is 36.2 ms;
    Python host time left exposed is **2.6 ms (6.6%)**, about 0.36 ms per decode
    step (7 steps). Detokenize 0.02 ms, encoder enqueue 0.6 ms.
  - RSS 531 MiB (peak 649 MiB); idle CPU 0.07%. CPU is ~100% of wall while
    transcribing because CUDA spin-waits in the syncs, not Python work.
  - So a Rust/Go port could save at most ~2.6 ms (~7%) of latency. The spin-wait
    CPU can be cut in Python by setting blocking sync (`cudaDeviceScheduleBlockingSync`).
  - Where the footprint is (what a port could remove): RSS 541 MiB after warm-up =
    TensorRT libs 289 + GPU device maps 65 + CUDA libs 17 (371 MiB any language pays)
    + heap/anon 136 (TensorRT host buffers and Python objects mixed) + Python
    interpreter and extension `.so` files 23. So a port saves at most ~170 MiB (31%),
    likely less. Image: the venv is 11 GB, of which tensorrt_libs 4.5 GB + nvidia
    3.0 GB; Python, numpy and cuda-python are ~100-150 MB of it. torch/triton
    (2.2 GB) are build-only and go in Phase 5. The NVIDIA libraries are the image
    floor for any language until Phase 4's lean runtime shrinks them.
- [x] **T2 — Prototype** Rust against the shipped engines and `manifest.json`.
  - [x] Read and write bounded Wyoming frames for both services. Match Python
    inline and detached JSON, binary payloads and partial reads.
  - [x] Read version 1 checkpoints. The [Rust inspector](../native/README.md)
    verified all four engines and the positional array on glados-02. The
    base.en FP16 manifest matched Python on the 291 MiB artifact.
  - [x] Port output token decoding. The Rust tables matched Python in 156,916
    cases. The standalone decoder used 2.32 MiB RSS for the lamp transcript.
    Loading the Python tokenizer added 28.65 MiB including prompt encoding.
  - [x] Prepare GPU mel kernels in the builder. On the RTX 3050 a 16,160-byte
    cubin kept NVRTC out of fresh inference processes. RSS fell from 323 to
    278 MiB in an ABBA trial with the same base.en FP16 engine. All 120 timed
    lamp transcripts matched, with block p50s of 16.03 to 16.05 ms.
  - [x] Share the Ubuntu base between builder and server. The amd64 builder
    fell from 11.62 GB to 4.70 GB compressed. Cold build, cache reuse and
    read-only inference passed on the RTX 4080. ARM64 remains unmeasured.
  - [x] Run mel, encoder, greedy decode and prompt encoding through a minimal
    Wyoming handler. Compare transcripts with `script/parity` before T3.
    The native server matched every fixture on base.en and multilingual base
    with the same FP16 engines on the RTX 3050. Prompt encoding matched 10,543
    Python cases. Streaming, two clients and silence passed over TCP.
- [x] **T3 — Benchmark** both under the same clips/runs, ABAB order, and write the
  comparison with a go/no-go recommendation.
  [RTX 3050 results](benchmarks/rust-2.0.md) support continuing the port.
  Across two 100-request blocks per server, median Wyoming latency fell
  from 17.76 to 16.36 ms and RSS from 284 to 228 MiB. The amd64 compressed
  image fell from 154 to 45.8 MB. Keep the Python builder for now.

### Close recap

Closed 2026-12-16 after all ten checks passed on #1198. Rust matched the
reference transcripts, reduced steady RSS by 20% and cut median Wyoming
latency by 7.9% on the RTX 3050. Proceed with Rust for both services.
The comparison covers two base models and a limited speech corpus.

---

## Phase 4: Lean runtime + version-compatible engines

**Milestone:** The runtime imports `tensorrt_lean` (falling back to `tensorrt` when
only the full wheel exists) and runs engines built with `VERSION_COMPATIBLE` +
`EXCLUDE_LEAN_RUNTIME`. Check: parity identical vs Phase 2 on the pod;
`pip list` in the runtime venv shows `tensorrt-lean-cu13` and no `tensorrt-cu13-libs`.

**Decide:** None expected. (The A/B already showed identical outputs and latency.)

### Tasks

- [x] **T1 — Builder sets VC flags** (`BuilderFlag.VERSION_COMPATIBLE`,
  `EXCLUDE_LEAN_RUNTIME`) through torch2trt's config (`torch2trt/torch2trt.py:729`
  creates the config; add a hook rather than monkeypatching); manifest records it.
  Done: torch2trt gained a `builder_flags` argument (fork PR #21); the builder passes
  both flags when the converter accepts them and `meta.builder_flags` records them.
  Parity vs a no-flag base.en engine on the pod: identical text on all 4 clips, p50
  158.8 → 158.4 ms, engine +17 KB. The full runtime still loads VC engines.
- [x] **T2 — Runtime module selection** and a clear error when a non-VC engine meets
  the lean runtime (`deserialize_cuda_engine` returns None today, silently).
  Done: `device.import_tensorrt` tries `tensorrt_lean` then `tensorrt` (runtime and
  the version tag share it); `EngineSet.load` raises `IncompatibleEngineError` (so the
  rebuild path runs) when lean meets a checkpoint whose `meta.builder_flags` lacks
  VERSION_COMPATIBLE. Pod, lean 11.5.0.63 beside full: full-vs-lean parity on the VC
  engine identical text, p50 158.8 = 158.8 ms, RSS 548 → 253 MiB (full TRT never
  loaded), load 0.59 → 0.50 s. Old non-VC engine gets the clear error.
- [x] **T3 — Requirements split**: `requirements-runtime.txt` (wyoming, numpy,
  tiktoken, cuda-python, tensorrt-lean) vs `requirements-build.txt` (today's list).
  Done (#1185): `requirements-runtime.txt` added; `requirements.txt` stays the build
  list (no rename, so setup, run.sh, Dockerfiles and CI are untouched) and now pins
  numpy and tiktoken. A test keeps shared pins and the TensorRT release in step. On
  the pod a runtime-only venv is 362 MB vs 11 GB, imports no torch/onnx/whisper, and
  transcribes the fixture through `tensorrt_lean`.
- [x] **T4 — Lean latency at scale**: re-check `tensorrt-lean` step latency at long
  context and on a larger model (only base.en was measured). Check: parity vs the full
  runtime within +3% p50.
  Done on glados-02 (small.en FP32, full → lean, 2 × 20 runs). All five texts matched.
  Summed p50 was 914.9 → 916.4 ms (+0.2%). For 25.8 s of synthesized speech it was
  420.6 → 421.2 ms, with 3.76 ms between tokens on both runtimes (86 steps, separate runs).
  Mean load was 4.09 → 1.13 s (full ran first, cache uncontrolled), RSS 632.8 → 277.5 MiB.
- [x] **T5 — Drop the torch runtime class** in `model.py`: port its tests to
  `inference.WhisperTRT` (test_decode_tokens, test_no_speech_position,
  test_pipelined_decode, test_wyoming_whisper_trt:171, test_decode_stream_sync), then
  delete the class; the builder keeps only what it needs. Check: full pytest passes and
  `grep -n "class WhisperTRT" whisper_trt/model.py` finds nothing.
  Done. Removed the torch loader, encoder and graph decoder. The builder keeps its
  public import, and the tests now exercise `inference.WhisperTRT` and `runtime.GraphDecoder`.
  On glados-02, 378 passed including the four Wyoming GPU cases. One optional
  faster-whisper test skipped. Ruff, ty and the class-name check passed.
- [x] **T6 — Faster engine builds**: load the Whisper checkpoint once per build
  instead of 5 times (~3.4 s of 24.9 s on base.en) and add a TensorRT timing cache
  stored next to the engine. Check: a base.en fp16 build on the pod is at least 3 s
  faster cold and faster again on a rebuild, with peak RSS no higher; parity unchanged.
  Decide on a torch-free (Rust) builder only after this.
  Done. All four exports share one Whisper load and the fork’s timing cache beside
  the checkpoint. Prefill alone uses optimization level 2. On glados-02 (base.en FP16),
  median cold build (3 each) fell 92.2 → 84.2 s, cached rebuild 34.1 s, maximum RSS
  4,597 → 4,594 MiB. All four texts matched, summed p50 −0.1% cold and flat cached.
- [x] **T7 — Blocking GPU waits**: set `cudaDeviceScheduleBlockingSync` before the
  CUDA context is created so syncs sleep instead of spinning (Phase 3 T1 found CPU at
  ~100% of wall while transcribing, all spin-wait). Check: on the pod, CPU ms per
  transcribe drops well below wall time, and p50 latency stays within 1 ms of before.
  Done. Server startup sets blocking device scheduling before the first CUDA query.
  Token readbacks also use blocking events. On glados-02 (lean base.en FP16, lamp,
  3 × 100 runs per side), mean CPU fell 16.09 → 3.16 ms per transcription (−80%).
  Median of the round p50s rose 16.05 → 16.58 ms (+0.53 ms). All texts matched.
  Phase 4 check vs Phase 2 (217daf5) on all four fixtures: identical text, summed
  p50 68.0 → 70.1 ms (+3.0%), RSS 631 → 279 MiB. The runtime venv had only lean
  TensorRT 11.5.0.63 and served the expected lamp transcript over Wyoming TCP.

### Close recap

Closed 2026-12-15. The server now runs version-compatible engines with lean
TensorRT. On glados-02, base.en FP16 matched Phase 2 on all four fixtures.
RSS fell from 631 to 279 MiB and summed p50 rose from 68.0 to 70.1 ms.
With blocking waits, the lamp clip used 3.16 ms of CPU per call instead of
16.09 ms, at a cost of 0.53 ms in median latency. The 362 MB runtime environment
served the expected transcript over Wyoming TCP without torch or full TensorRT.

The builder loads Whisper once and saves TensorRT tactic timings beside the
checkpoint. Median cold build time fell from 92.2 to 84.2 s and a cached rebuild
took 34.1 s. Phase 5 will package the builder and server separately. A Rust
builder remains deferred because TensorRT still drives peak memory use.

---

## Phase 5: Two images

**Milestone:** CI publishes `wyoming-whisper-trt` (runtime) and
`wyoming-whisper-trt-builder`; the lab k3s deployment runs the builder as an
initContainer into the engine PVC and the runtime as the server. Check:
`docker image ls` sizes recorded; a `docker compose up` on a clean volume builds
then serves, and a Wyoming transcribe of the fixture returns the expected text;
pod RSS/VRAM recorded vs today.

**Decide:**
- **What the runtime does when no engine exists.** Recommend: exit with a clear
  message naming the builder image, never try to build (it can't).
- **Builder trigger.** Recommend: the builder is idempotent — exits 0 at once when
  `manifest.json` matches model, compute type, GPU arch and TRT version, so it can
  run on every pod start.
- **Mixed GPUs** (lab: glados-01 RTX 4070 Ti sm89, glados-02 RTX 3050 sm86).
  Engines only load on the SM they were built for, so the builder runs beside the
  server (initContainer / same compose host and `NVIDIA_VISIBLE_DEVICES`), and the
  volume holds one engine per GPU. Recommend: key on GPU name as well as SM (same-SM
  cards load each other's engines but with untuned tactics and a TRT warning).
  TRT hardware-compat (`AMPERE_PLUS`) as an opt-in only: one engine for both, slower,
  no Turing/Jetson.

### Tasks

- [x] **T1 — Builder CLI** (`python -m whisper_trt.build --model ... --data-dir ...`),
  idempotent.
  Done. The CLI checks the manifest before importing torch. Cache filenames now
  include the GPU name as well as SM, so existing caches rebuild once. On glados-02
  the second base.en FP16 invocation took 0.32 s, left the checkpoint unchanged
  and imported no torch, torch2trt or Whisper. All six identity mismatch checks passed.
- [x] **T2 — Dockerfile targets**: `builder` (NGC TRT base, today's venv) and
  `runtime` (ubuntu:24.04 + runtime venv only, keeping the venv-python assertion).
  Done. Built both linux/amd64 targets. Docker reported 12.6 GB of compressed
  content for the NGC builder and 195 MB for the Ubuntu 24.04 server (742 MB disk).
  The isolated venv imported lean TRT without torch or full TRT. The server names
  the builder and exits when the engine is absent.
- [x] **T3 — Compose** one-shot `engine-builder` service with
  `depends_on: condition: service_completed_successfully`; example k8s manifest
  with the initContainer in `examples/`.
  Done. Both Compose files pin the same GPU and share a named volume. A clean
  RTX 4080 run built base.en FP16, started the server after builder success and
  returned the expected lamp text 30/30 times. A second builder run reused the
  checkpoint. The Kubernetes example passed a client dry run.
- [x] **T4 — CI** builds and pushes both images; README/DEPLOYMENT docs.
  Done. The release workflow builds and pushes both targets for linux/amd64 and
  linux/arm64 under matching release tags. README.md and DEPLOYMENT.md cover the
  volume, GPU selection, first build and upgrades. Both images shipped in 1.5.0.
- [x] **T5 — Roll out** to the lab k3s and measure image size, pull time, startup,
  RSS, VRAM, latency vs today.
  On glados-02 (RTX 3050, base.en FP16), 1.4.0 to 1.5.0 cut the compressed
  server from 6.79 GB to 154 MB, RSS from 2,559 to 351 MiB and VRAM from 596
  to 450 MiB. The lamp clip matched 30/30 after five warmups on each version.
  Wyoming AudioStop to transcript p50 fell from 23.56 to 20.66 ms.
  Server pulls took 130 s (retry) and 13 s. The separate 11.62 GB builder
  pulled in 299 s. Cold startup including build took 137 and 190 s respectively.
  Cluster interruptions affected the old pull and new startup, limiting comparison.
  The earlier local split build restarted in 3 s with a cached engine.

### Close recap

Phase 5 closed with the 1.5.0 dGPU images published and verified in the lab.
The server is 97.7% smaller compressed. The first deployment still needs the
builder and a shared volume. Jetson and language ports remain deferred.

---

## Phase 6: Jetson / iGPU

**Milestone:** `Dockerfile.igpu` runs the torch-free runtime on JetPack's TensorRT
(full runtime; lean only if JetPack ships it), with the builder as a separate
image or stage. Check: parity on the Jetson + RSS before/after.

**Deferred (2026-12-15).** Keep the existing JetPack deployment path in 1.5.0.
Revisit the split when a Jetson is available for on-device checks.

### Close recap

---

## Phase 7: Production Rust images for 2.0.0

Keep the 1.5.0 pair available for rollback. Use the same Wyoming wire crate
as GLaDOS. Keep model export separate from deployment.

- [x] **T1 — Server.** Resolve prepared checkpoints from deployment settings,
  validate the requested engine before binding and serve from a read-only
  cache. Check startup failures, real Wyoming speech, parity and image contents.
  On an RTX 4080 the read-only base.en FP16 server matched all 240 timed
  reference transcripts across four fixtures. Summed p50 fell 33.2 to 30.2 ms,
  RSS 308 to 264 MiB. Load rose 0.584 to 0.666 s and three fixture p99s rose.
  Missing cache failed before bind. The image scan and 30 TCP requests passed.
- [x] **T2 — Offline export.** Stage the four graphs, external weights,
  positional array and build metadata with checksums. Check the bundle against
  the reference export, including dynamic shapes and builder flags.
  CPU export produced a 335 MiB base.en FP16 bundle. All four binding lists,
  flatteners, positional metadata and flags matched the 1.5.0 checkpoint.
  Tiny and base.en passed ONNX checks. The native parser accepted the
  dynamic profiles. Python is still needed to export a new bundle offline.
- [x] **T3 — Native preparation.** Compile staged graphs and the mel kernel on
  the target GPU without Python. Check cold build, cache reuse, corruption
  handling and Python rollback. Require exact transcripts with matched
  TensorRT timing data. Report independent cold builds separately. Measure
  artifact bytes, peak memory, build time and latency before switching defaults.
  [RTX 4080 validation](benchmarks/rust-builder.md) passed for a 1.5.0
  timing-cache upgrade, Python rollback, reuse and damage checks. A clean
  build added a period on one of four clips. Matching timings in either
  direction restored exact text. Python alone reproduced the difference
  with different timings. All ten additional
  GLaDOS recordings and the four tiny.en comparisons matched.
  - [x] Upgrade a 1.5.0 checkpoint without re-export or compilation of plans.
    The native builder prepared the mel kernel in 420 ms, kept the archive
    byte-identical and rejected a corrupt plan before writing. All 240
    reference comparisons and 30 read-only Wyoming requests passed.
- [x] **T4 — Deployment.** Validate reproducible model delivery and both image
  architectures, CLI compatibility, CI and upgrade instructions. Compare
  against 1.5.0 before retiring the Python application or publishing 2.0.0.
  Both native images built on amd64 and arm64. CI also checks a bundled
  tiny.en export. Two amd64 base.en exports matched byte for byte across
  all ten files. The offline Compose builder reused its checkpoint on restart.
  The read-only server passed 30 speech requests, silence and concurrent
  clients on each launch. See [deployment and limits](../DEPLOYMENT.md#rust-preview).
  The preview remains opt-in alongside the 1.5.0 defaults.

### Close recap

Closed 2026-12-16 after all 11 checks passed on #1202. CI verified offline
model delivery on amd64 and arm64. GPU parity was measured on an amd64
RTX 4080. The Rust builder and server run without Python on the target.
Exporting a new model still requires Python on the build host.

With matched timings, transcripts were exact. RSS fell from 308 to 264 MiB
and summed fixture p50 fell from 33.9 to 31.3 ms. Load time rose from
0.513 to 0.653 s and one fixture's p99 increased. Track independent
cold-build punctuation differences separately. Keep 1.5.0 available for
INT8 export, simple decoding and graph-free inference.

## Rust cutover for 2.0.0

- [x] **Switch the default and remove Python.** Reconstruct the FP16 graphs
  from pinned OpenAI weights, verify each file against the reference export,
  and run a cold GPU build followed by offline cache reuse and a read-only
  Wyoming test. Replace Python tooling, CI, deployment examples and release
  packaging. Check both architectures before merging.
  All six Tiny, Base and Small FP16 variants reproduced the reference
  graph files and positional data byte for byte. Both images passed the
  Python scan. On the RTX 4080, base.en passed cold preparation, offline
  reuse, speech, silence and concurrent clients. The [cutover check](benchmarks/rust-builder.md#native-cutover-check)
  records a tiny.en recognition error also reproduced on 1.5.0.
  Other models require a compatible checkpoint or staged bundle.
  The default multilingual base Compose deployment passed the command,
  silence and two-client smoke test on the same GPU.
- [x] **Validate incoming Wyoming JSON.** Reject duplicate header or
  detached-data keys and trailing objects. All ten shared wire tests passed,
  including the existing inline and detached data merge behavior.

## Post-release fixes

- [x] **Ignore language hints for English-only models.** On an RTX 4070 Ti,
  small.en FP16 matched all 271 paired [SLURP](https://huggingface.co/datasets/qmeeus/slurp)
  transcripts with and without the English hint. The patched engine had 389
  word errors in 1,730 reference words and no blanks. The calendar repetition
  case returned the correct four words in 19 ms. Multilingual prefixes are unchanged.

## Deferred

- Phase 6 — Jetson/iGPU builder and runtime split, including on-device validation.
