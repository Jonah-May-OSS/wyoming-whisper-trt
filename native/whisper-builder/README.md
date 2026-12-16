# Native Whisper engine preparation

For a self-contained builder image, use the
[native deployment instructions](../../DEPLOYMENT.md#rust-preview). The
`bundled` target packages one model and precision. The default `builder`
target below accepts an external bundle or an existing checkpoint.

Run from the repository root. The **offline export** uses Python, PyTorch,
OpenAI Whisper and ModelOpt from the build environment. It runs on CPU by
default. Export once per model and precision. Use a new destination directory.

```sh
OMP_NUM_THREADS=4 .venv/bin/python -m whisper_trt.export_onnx \
    --model base.en --compute-type float16 ./base.en-onnx
```

Copy the whole directory to the target, including external weights. Keep
its manifest and files together. Distribute only trusted artifacts over
an authenticated channel. SHA-256 checks detect accidental corruption.
They do not authenticate the publisher. TensorRT parses executable model
artifacts and must only read trusted input.

## Target GPU

The builder and server run without a Python interpreter. Expose the same GPU
to both. Mount the bundle read-only. Use a dedicated cache volume while
evaluating 2.0.0 since both builders use the same version 1 filenames.

```sh
docker build -f native/whisper-builder/Dockerfile -t whisper-prepare .
docker build -f native/whisper-server/Dockerfile -t whisper-serve .
docker volume create whisper-native-cache
docker run --rm --gpus all -v "$PWD/base.en-onnx:/bundle:ro" \
    -v whisper-native-cache:/data whisper-prepare --bundle /bundle \
    --data-dir /data --model base.en --compute-type float16
docker run --rm --gpus all -v whisper-native-cache:/data:ro \
    -p 127.0.0.1:10300:10300 whisper-serve --model base.en --data-dir /data
```

## Upgrade an existing 1.5.0 checkpoint

To preserve the exact TensorRT plans, stop writers and use a writable copy
of the trusted 1.5.0 cache. Use the same GPU and TensorRT release. You can
skip ONNX export and bundle transfer entirely. Select the actual checkpoint
in the volume, supplying its model and precision explicitly.

```sh
docker run --rm --gpus all -v whisper-native-cache:/data \
    --entrypoint sh whisper-prepare -ec '
    set -- /data/base_en_trt_float16_kvgraph4_ws*.wtrt
    test "$#" = 1 && test -f "$1"
    exec whisper-builder --checkpoint "$1" --model base.en --compute-type float16'
```

The builder checks the GPU, runtime, model, precision, flags, engine set,
positional metadata and archive CRCs before creating or repairing the mel
kernel next to the checkpoint. It never rewrites the plans in this mode.
Start the Rust server with the same read-only mount as above. If the GPU
or TensorRT version changes, prepare fresh engines from the ONNX bundle.

## Rebuild with existing timing data

For a new build, mount the original cache read-only at `/old` and add
`--timing-cache /old/timing_sm89_trt11.5.0.63.cache` to preparation, using
the actual filename for the same GPU and TensorRT version. The builder
looks for the legacy file in the output directory by default. It writes
only its own per-checkpoint `.timing` file, which takes precedence on
subsequent builds. Adding a seed does not invalidate an existing checkpoint.

Repeat the preparation command to check the bundle hashes, GPU, TensorRT
version, workspace, checkpoint metadata and CRCs. A valid checkpoint skips
engine compilation. The builder also compiles the CUDA mel kernel and
repairs missing or changed bytes. The server needs neither the ONNX bundle
nor the timing cache. Keep the original volume and the 1.5.0 image pair
available for rollback.

The exporter accepts FP16 and FP32. INT8 calibration, automated bundle
delivery and Jetson support are outside this path. See the
[server constraints](../whisper-server/README.md) before testing.
