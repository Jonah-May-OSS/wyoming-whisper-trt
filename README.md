# Wyoming Whisper TRT

Run [OpenAI Whisper](https://github.com/openai/whisper) on a discrete NVIDIA
GPU and connect it to Home Assistant over the
[Wyoming protocol](https://www.home-assistant.io/integrations/wyoming/).

Whisper 2 uses two Rust executables. The **builder** prepares TensorRT engines
and a CUDA audio kernel on your GPU, writes them to a volume and exits. The
**server** mounts that volume read-only, loads the engines with TensorRT Lean
and listens on port 10300. Neither container requires Python.

## Start from source

Use Linux containers, Docker Compose v2 with BuildKit, a GPU driver compatible
with CUDA 13 and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The images target Linux amd64 and arm64 with a discrete GPU. For Jetson, see
the [1.5.0 instructions](https://github.com/Jonah-May-OSS/wyoming-whisper-trt/tree/1.5.0).

```sh
git clone https://github.com/Jonah-May-OSS/wyoming-whisper-trt.git
cd wyoming-whisper-trt
docker compose -f docker-compose-github.yaml up --build -d
docker compose -f docker-compose-github.yaml logs -f engine-builder wyoming-whisper-trt
```

The first start downloads model weights and builds engines. Expect the
builder to exit successfully before the server starts. When the server logs
`Server initialized and listening`, add the **Wyoming Protocol** integration
in Home Assistant using the Docker host's address and port **10300**. Keep
the published port on a trusted network.

Upgrading an existing installation? Test with `WHISPER_PORT=10301` first.
See [deployment](DEPLOYMENT.md) for published image tags, Kubernetes, cache
migration, troubleshooting and rollback.

## Configuration

Set these values in a `.env` file next to the Compose file. Recreate the
services after editing it.

| Setting | Default | Use |
| --- | --- | --- |
| `MODEL` | `base` | Multilingual `tiny`, `base`, `small` or English-only `tiny.en`, `base.en`, `small.en`. |
| `COMPUTE_TYPE` | `float16` | Precision used by both containers. Use FP16 for fresh builds. |
| `GPU_ID` | `0` | GPU index or UUID exposed to both containers. |
| `LANGUAGE` | `auto` | Multilingual models accept a default language or a per-request override. English-only models ignore both hints and always use the automatic decoder prefix. |
| `INITIAL_PROMPT` | empty | Supply context such as unusual room names or spellings. |
| `SILENCE_THRESHOLD` | `0.005` | Skip audio with normalized RMS below this level. Set to `0` to disable. |
| `NO_SPEECH_THRESHOLD` | `0.6` | Return empty text when the model's no-speech probability reaches this value. Values above `1` disable this check. |
| `WHISPER_PORT` | `10300` | Published host port. Use `127.0.0.1:10300` for local clients only. |
| `DATA_DIR` | `/data` | In-container mount point for the shared named volume. |
| `TAG` | `2.0.0` | Matching image tag for release Compose only. Source builds ignore it. |

Choose an English-only model for English commands or a multilingual model
for other languages. The server keeps the first 30 seconds of each
utterance. Use external voice activity detection to segment longer audio.
The [server guide](native/whisper-server/README.md) describes transcript
events, transports and decoder settings.

Use the [1.5.0 release](https://github.com/Jonah-May-OSS/wyoming-whisper-trt/releases/tag/1.5.0)
if you need INT8 calibration, decoding without CUDA graphs or the legacy
Python API. Trusted compatible 1.5.0 checkpoints can be
[reused](native/whisper-builder/README.md#upgrade-an-existing-150-checkpoint)
without rebuilding their engines.

## Measurements

In the [Rust builder comparison](docs/benchmarks/rust-builder.md) on an
RTX 4080 with `base.en` FP16 and matched TensorRT timings, all four fixture
transcripts matched. Server RSS fell from 308 to 264 MiB. Summed median
latency across the four fixtures fell from 33.9 to 31.3 ms. Loading took
0.653 s versus 0.513 s, and one clip's p99 increased. Independent cold
builds sometimes differed by a final period. These are measurements for
that configuration. Other GPUs and models may give different results.

## Development and credits

See [contributing](CONTRIBUTING.md), the [native crates](native/README.md)
and the [project plan](docs/PLAN.md).

This project grew from [NVIDIA WhisperTRT](https://github.com/NVIDIA-AI-IOT/whisper_trt)
and [wyoming-faster-whisper](https://github.com/rhasspy/wyoming-faster-whisper).
It uses OpenAI's Whisper model and tokenizer assets, NVIDIA
[TensorRT](https://developer.nvidia.com/tensorrt) and CUDA. The Wyoming wire
crate is shared with [Wyoming GLaDOS](https://github.com/Jonah-May-OSS/wyoming-glados).
See the [MIT license](LICENSE.md).
