# Experimental native Whisper server

This Rust executable uses a trusted read-only version 1 checkpoint and
prepared GPU mel kernel. A C++ adapter owns the TensorRT lean runtime,
contexts, shared workspace and step graph. Rust owns device buffers, the KV
cache, tokenizer, silence gate and Wyoming handler. Python is used for the
reference comparison and by the existing engine builder.

Build from the repository root.

```sh
docker build --target builder -t whisper-builder .
docker build -f native/whisper-server/Dockerfile -t whisper-native .
docker volume create whisper-lab
docker run --rm --gpus all -v whisper-lab:/data whisper-builder \
    --model base.en --compute-type float16 --data-dir /data
docker run --rm --gpus all -v whisper-lab:/data:ro -p 10300:10300 \
    --entrypoint sh whisper-native -ec '
    set -- /data/base_en_*.wtrt
    test "$#" = 1 && test -f "$1"
    exec whisper-server --checkpoint "$1" --model base.en --streaming'
```

Use the builder from this checkout. An existing 1.5.0 plan can be reused
once the matching `whisper-mel-sm*.cubin` is present. Do not modify files
in place while they are mapped. Archive integrity checks do not authenticate
the source. Both plans and GPU code must come from a trusted builder.

This prototype uses four fused plans with FP32 tensor boundaries, int64
tokens, CUDA graphs and the prepared mel path. It handles a single 30 s
window. It does not implement CPU mel, no-prefill or graph-free fallbacks.
Pass an explicit checkpoint corresponding to the advertised model.
The driver and GPU must match the engines. Port 10300 is the default.
Use `--help` for language, prompt, threshold and transport settings.

Run tests without a GPU with
`docker buildx build -f native/whisper-server/Dockerfile --target tests --output type=cacheonly .`.
