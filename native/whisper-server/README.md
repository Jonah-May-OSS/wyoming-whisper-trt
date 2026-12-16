# Native Whisper server for 2.0.0

This Rust executable uses a trusted read-only version 1 checkpoint and
prepared GPU mel kernel. A C++ adapter owns the TensorRT lean runtime,
contexts, shared workspace and step graph. Rust owns device buffers, the KV
cache, tokenizer, silence gate and Wyoming handler. Python is used for the
reference comparison and offline model export on the build host.

Build from the repository root.

```sh
docker build -f native/whisper-builder/Dockerfile --target bundled \
    --build-arg MODEL=base.en -t whisper-builder .
docker build -f native/whisper-server/Dockerfile -t whisper-native .
docker volume create whisper-lab
docker run --rm --gpus all --network none -v whisper-lab:/data whisper-builder \
    --model base.en --compute-type float16 --data-dir /data
docker run --rm --gpus all -v whisper-lab:/data:ro -p 10300:10300 \
    whisper-native --data-dir /data --model base.en --compute-type float16 --streaming
```

See the [upgrade instructions](../whisper-builder/README.md#upgrade-an-existing-150-checkpoint).
An existing 1.5.0 plan can be reused
once the matching `whisper-mel-sm*.cubin` is present. Do not modify files
in place while they are mapped. Archive integrity checks do not authenticate
the source. Both plans and GPU code must come from a trusted builder.

This server uses four fused plans with FP32 tensor boundaries, int64
tokens, CUDA graphs and the prepared mel path. It handles a single 30 s
window. It does not implement CPU mel, no-prefill or graph-free fallbacks.
The Compose settings `MODEL`, `LANGUAGE`, `URI`, `DATA_DIR`, `COMPUTE_TYPE`
and `DECODER_MODE=kv` work without an entrypoint script. Defaults are
`base`, `auto`, `tcp://0.0.0.0:10300`, `/data`, `float16` and `kv`.
Use `--checkpoint` to test a specific trusted file. For deployment, use
`--data-dir` so the server checks the target GPU and TensorRT cache key.
Missing or incompatible artifacts fail startup. The server never rebuilds them.
The driver and GPU must match the engines. Port 10300 is the default.
Use `--help` for language, prompt, threshold and transport settings.

Run tests without a GPU with
`docker buildx build -f native/whisper-server/Dockerfile --target tests --output type=cacheonly .`.
