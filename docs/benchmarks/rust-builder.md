# Native Whisper preparation on the RTX 4080

Tested 2026-12-16 with base.en FP16, SM89, TensorRT 11.5.0.63 and a
1,024 MiB workspace. The offline CPU export produced 351,141,899 bytes
including external weights and metadata. The local amd64 native builder
image measured 2.19 GB compressed. This excludes the model bundle.
The server measured 45.8 MB. Both images passed Python file scans.

## Native cutover check

After switching to built-in graphs, the GPU smoke client tested the original
stereo lamp recording and a 16 kHz mono copy. With an English language hint
the new base.en checkpoint returned “Turn on the living room lamp” on both.
The 1.5.0 implementation gave the same text on the mono copy using that
checkpoint. Discovery, silence, two concurrent clients and offline cache
reuse passed. The server ran read-only.

The tiny.en checkpoint returned empty text with an English hint and “Turn
on the living room, Liam.” in automatic mode on the mono copy. The previous
implementation reproduced both results three times on the same checkpoint.
Consequently CI checks tiny.en graph reconstruction and uses base.en for
the command assertion. Text parity alone does not establish accuracy.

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
For release comparisons require exact text with matched timing data.
Report independent cold-build differences separately, including punctuation.
Keep the comparison tool strict in both runs so a difference remains visible. With timing reuse, load time rose from 0.513 to
0.653 s and clean calibration p99 rose from 10.93 to 13.26 ms. The other
three p99s fell. Repeat under controlled load before drawing conclusions
about tail latency. The native server also passed 30 TCP requests, silence
and two concurrent clients on the cold checkpoint with read-only storage.

## Follow-up controls

Reversing the experiment gave the same result. The 1.5.0 Python builder
used the native cold timing cache to rebuild base.en. Its transcripts then
matched the native cold build on all four fixtures, including the period.
Comparing the two Python-built checkpoints reproduced the punctuation
difference. Sharing timing data controlled this variation on the test GPU.

Ten additional recordings from GLaDOS (five prompts, plain and streamed)
matched the reference for both cold and seeded base.en builds. The prompts
cover numbers, multiple sentences and an 11.5-second reminder. This is
synthetic speech from one voice. Independent tiny.en FP16 builds also
matched on the four original fixtures. Summed p50 was 12.2 ms for Python
and 9.3 ms for Rust on that run. The synthetic clips and tiny.en check do
not remove the cold base.en discrepancy.

## Upgrade without an engine rebuild

On the RTX 4080, the released 1.5.0 builder made a fresh base.en FP16
checkpoint. The [native builder](../../native/whisper-builder/README.md#upgrade-an-existing-150-checkpoint)
used only that volume and the GPU, with no bundle mounted. The first run
took 420 ms and the repeat took 257 ms. The archive SHA-256 was identical
before and after. A wrong model and a separate copy with damaged cross-KV
bytes failed before creating a kernel.

The four fixtures matched across 240 timed comparisons. The sum of p50s
fell from 44.4 to 37.2 ms, process RSS from 300 to 256 MiB and load time
rose from 0.742 to 0.838 s. Compare only within the same run because host
load varied. The read-only server passed 30 Wyoming requests, silence
and two simultaneous clients. This route preserves the original tactics
and needs no separate ONNX download.
