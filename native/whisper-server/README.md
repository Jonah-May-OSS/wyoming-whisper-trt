# Whisper server

The Rust server reads a trusted version 1 `.wtrt` checkpoint and GPU mel
kernel. The [builder](../whisper-builder/README.md) prepares both on the
same GPU. Rust handles device buffers, the KV cache, tokenization, silence
detection and the Wyoming protocol. A C++ adapter owns the TensorRT Lean
runtime, execution contexts, shared workspace and CUDA step graph.

## Start a prepared server

After following the [builder guide](../whisper-builder/README.md#build-and-run),
use its image and volume names. For example, enable transcript events with

```sh
docker run --rm --gpus device=0 --read-only -v whisper-native-cache:/data:ro \
    -p 127.0.0.1:10300:10300 whisper-serve \
    --model base.en --compute-type float16 --data-dir /data --streaming
```

The server checks the cache for the requested model, precision, GPU and
TensorRT version before binding its socket. Use `--debug` to log cache
lookup or `--checkpoint` to select a specific trusted archive. An absent
or incompatible checkpoint fails startup. Do not replace mapped files
while the server is running.

## Wyoming behavior

- `--uri` defaults to `tcp://0.0.0.0:10300`. The server also accepts
  `stdio://` or a Unix socket such as `unix:///run/whisper/server.sock`.
  Mount a writable socket directory when using a read-only root.
- Send `transcribe`, `audio-start`, one or more `audio-chunk` events and
  `audio-stop`. The server converts integer PCM to mono 16 kHz and uses
  the first 30 seconds. Keep the audio format consistent across chunks.
  Clients handle voice activity detection.
- The normal response is a final `transcript`. With `--streaming`, the
  server sends `transcript-start`, one `transcript-chunk` for nonempty
  text, the final `transcript` and `transcript-stop`. These events follow
  `audio-stop`. They do not provide live partial decoding.
- Add `"timestamps": true` to the `transcribe` event for subtitles. The final
  `transcript` then also has the spoken `language` and `segments`, a list of
  `start`, `end` and `text` with times in seconds from the start of the audio.
  This mode detects the language when it is `auto`, ignores `--initial-prompt`
  and decodes more slowly. `supports_timestamps` in the `info` event shows that
  the server has it. Other requests, including Home Assistant's, are unchanged.
- Set `--initial-prompt` to bias recognition toward names or vocabulary.
  An explicit language in the client request overrides `--language`.
  See [configuration](../../README.md#configuration) for silence settings.

The server uses `DECODER_MODE=kv`, four fused plans with FP32 tensor
boundaries, int64 tokens and CUDA graphs. Use 1.5.0 for CPU mel,
`--decoder-mode simple`, `--no-prefill-engine`, `--no-cuda-graphs` or
custom `--log-format`. See [contributing](../../CONTRIBUTING.md) for
build checks and inference measurements.
