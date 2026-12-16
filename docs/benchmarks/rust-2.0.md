# Rust server comparison, December 16, 2026

**Recommendation** — Continue with the Rust server for 2.0.0. Keep 1.5.0 as
the fallback while testing more models, hardware and initial prompts. The
results support the port on this GPU. They do not establish general accuracy
or justify replacing the engine builder yet.

## Wyoming on the RTX 3050

An isolated Linux pod ran the current Python checkout and the Rust binary in
ABAB order with the same base.en FP16 checkpoint, CUDA 13.5, TensorRT lean
11.5.0.63 and precompiled sm86 mel kernel. Each fresh server processed five
warmups and 100 timed lamp requests over loopback. All 400 timed transcripts
were “Turn on the living room lamp”. Both pairs of concurrent clients and
the silence gate passed after each block. Streaming was enabled. Times start
at AudioStop and end on the final Transcript. Ready includes process startup
and the first successful Describe, polled at 10 ms intervals.

| Metric | Python A1 / A2 | Rust B1 / B2 | Change in block mean |
| --- | ---: | ---: | ---: |
| p50 ms | 17.77 / 17.75 | 16.36 / 16.36 | −7.9% |
| p99 ms | 18.36 / 18.49 | 17.00 / 16.69 | −8.6% |
| Process CPU ms per request | 4.8 / 4.8 | 2.5 / 2.7 | −46% |
| Ready ms | 610 / 592 | 344 / 343 | −43% |
| RSS MiB | 284.1 / 284.1 | 228.3 / 228.4 | −20% |
| amd64 compressed image MB | 154 | 45.8 | −70% |

Image bytes are local Docker content sizes with zstd level 3. The Python
size comes from the [earlier build](../../native/README.md#builder-experiment).
The Rust image uses 244 MB of Docker disk space and includes the lean runtime
and CUDA runtime. Both need the separate builder and a model volume. A
separate prompted run used 452 / 450 MiB of VRAM, respectively. That prompt
yielded empty text on both paths, so it provides no evidence of recognition
quality. The native image targets Linux and was built locally for amd64.

## In-process parity

Two rounds of 30 measurements per clip per side, one warmup per clip.
The four fixtures are the lamp recording and the clean, noisy and slow
calibration files. They all exercise the same phrase. All 480 paired
measurements matched across the two models, including the Python model's
mistakes on the slow recording. The table sums the four clip medians.

| FP16 model | Python ms | Rust ms | Change | RSS MiB, Python / Rust |
| --- | ---: | ---: | ---: | ---: |
| base.en | 70.35 | 65.57 | −6.8% | 278.7 / 228.4 |
| base | 70.40 | 65.47 | −7.0% | 278.5 / 228.1 |

For base.en, steady process CPU ranged from 17.5–19.6% of one core in Python
and 9.9–10.8% in Rust. Peak RSS was 282.0 / 263.5 MiB. A separate lamp run
timed the host call that queues the next graph, KV update and token readback.
The two Python medians were 41.72 and 41.72 µs, versus 27.70 and 25.98 µs
in Rust (217 calls per block). This excludes waiting for the result.

For a long-context stress test we repeated the lamp PCM nine times, each
followed by 100 ms of silence. In two rounds of ten calls on the resulting
27.8 s clip, both decoders produced the same repetitive output. Median time
was 583.3 / 581.4 ms, p99 was 585.8 / 588.2 ms, and median CPU was
44.54 / 33.31 ms. This tests cache length rather than language diversity.

## Reproduce

Build the [prototype](../../native/whisper-server/README.md) and use a Linux
environment with both servers' native libraries on the loader path and the
Python runtime environment active. Set `CK` to a prepared base.en plan and
`BIN` to the Rust executable. Keep the matching cubin beside the plan.

```sh
ffmpeg -nostdin -i tests/turn_on_the_living_room_lamp.wav -ar 16000 -ac 1 -c:a pcm_s16le /tmp/lamp16.wav
python script/parity --ref "$CK" --new "$CK" --new-native "$BIN" \
  --model base.en --language en --runs 30 --rounds 2 --max-slowdown-pct 3 \
  --clips /tmp/lamp16.wav whisper_trt/calibration/*.wav --json /tmp/base-en.json
WHISPER_PROFILE_STEPS=1 python script/parity --ref "$CK" --new "$CK" \
  --new-native "$BIN" --runs 30 --rounds 2 --clips /tmp/lamp16.wav
WHISPER_TRT_RUNTIME_ONLY=true python native/whisper-server/compare.py \
  --native "$BIN" --checkpoint "$CK" --clip /tmp/lamp16.wav --runs 100
```

For multilingual parity use the corresponding checkpoint and `--model base`.
The Python application resolves the base.en plan by cache name in the
checkpoint directory, so use the builder's original filename. The comparison
client and reference environment are excluded from the native image.
