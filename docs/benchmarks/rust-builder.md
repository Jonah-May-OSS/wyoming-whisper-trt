# Native Whisper preparation on the RTX 4080

Tested 2026-12-16 with base.en FP16, SM89, TensorRT 11.5.0.63 and a
1,024 MiB workspace. The offline CPU export produced 351,141,899 bytes
including external weights and metadata. The local amd64 native builder
image measured 2.19 GB compressed. This excludes the model bundle.
The server measured 45.8 MB. Both images passed Python file scans.

## Preparation

| Starting state | Wall time | Sampled peak RSS |
| --- | ---: | ---: |
| Empty volume | 53.15 s | 3,359 MiB |
| 1.5.0 timing data supplied via --timing-cache | 10.54 s | 1,526 MiB |
| Reuse a native checkpoint | 1.24 s | 607 MiB |

These single observations include checksum checks and kernel preparation.
The timer covered the builder command inside the container. Sampling
/proc/PID/status every 100 ms can miss the final peak. Offline export,
image pulls and model transfer are separate. The Python and Rust mel
kernels were byte-identical. The tests also covered damaged plan CRCs,
missing sidecars and failed replacement without losing a good checkpoint.

## Accuracy and latency

Run `script/parity` with the original 1.5.0 Python runtime and its own
checkpoint on the reference side and `--new-native` on the other side.
Use the 16 kHz lamp clip and the three calibration WAVs, 30 runs per
fixture per round in the default alternating order. The fixtures are
variants of one utterance, so this cannot establish general accuracy.

| Native side | Summed p50, Python / Rust | RSS, Python / Rust | Exact text |
| --- | ---: | ---: | --- |
| Same 1.5.0 checkpoint | 33.2 / 30.2 ms | 308 / 264 MiB | 4/4 |
| Independent cold build | 34.7 / 30.8 ms | 308 / 246 MiB | 3/4 |
| Build seeded from 1.5.0 timings | 33.9 / 31.3 ms | 308 / 264 MiB | 4/4 |

The independent build added a final period on the clean calibration clip.
The 1.5.0 Python runtime loaded that same native checkpoint and matched
Rust on all four fixtures. This isolates the difference to the built engines.
Do not relax the exact-text gate. Validate cold builds on a broader corpus
before switching defaults. With timing reuse, load time rose from 0.513 to
0.653 s and clean calibration p99 rose from 10.93 to 13.26 ms. The other
three p99s fell. Repeat under controlled load before drawing conclusions
about tail latency. The native server also passed 30 TCP requests, silence
and two concurrent clients on the cold checkpoint with read-only storage.
