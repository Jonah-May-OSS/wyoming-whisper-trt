# Preparing Whisper engines

The Rust builder uses CUDA device zero inside the container. Expose one
GPU and use that device for both preparation and inference. For a fresh
FP16 build, choose `tiny`, `tiny.en`, `base`, `base.en`, `small` or
`small.en`. On a cache miss it downloads the selected OpenAI weights
over HTTPS and checks the pinned digest. It reads named raw tensors from
the archive without executing pickle data and combines them with built-in
ONNX graph templates. The builder verifies the assembled files before
compiling TensorRT plans. Temporary model data is removed after preparation.
The server needs only the prepared checkpoint and matching mel kernel.

## Build and run

From the repository root, build the two images and prepare a named volume.

```sh
docker build -f native/whisper-builder/Dockerfile --target builder -t whisper-prepare .
docker build -f native/whisper-server/Dockerfile --target runtime -t whisper-serve .
docker volume create whisper-native-cache
docker run --rm --gpus device=0 -v whisper-native-cache:/data whisper-prepare \
    --model base.en --compute-type float16 --data-dir /data
docker run --rm --gpus device=0 --read-only -v whisper-native-cache:/data:ro \
    -p 127.0.0.1:10300:10300 whisper-serve \
    --model base.en --compute-type float16 --data-dir /data
```

Stop the server before modifying its cache. Repeating the preparation
command reuses a valid checkpoint. Confirm the selected GPU, model and
precision in the server log. See [deployment](../../DEPLOYMENT.md) for
Compose, Kubernetes and rollback.

## Offline weights

Stage the original OpenAI `.pt` file on the host. Mount it read-only and
supply `--weights` to prepare the same model without internet access. The
first command reconstructs and verifies the graphs without a GPU. The
second prepares the engine cache on the GPU.

```sh
docker run --rm --network none -v "$PWD/base.en.pt:/weights/base.en.pt:ro" \
    whisper-prepare --weights /weights/base.en.pt --check-bundle \
    --model base.en --compute-type float16
docker run --rm --network none --gpus device=0 \
    -v "$PWD/base.en.pt:/weights/base.en.pt:ro" -v whisper-native-cache:/data \
    whisper-prepare --weights /weights/base.en.pt \
    --model base.en --compute-type float16 --data-dir /data
```

## Upgrade an existing 1.5.0 checkpoint

For a trusted, compatible 1.5.0 archive, copy the checkpoint to a dedicated
volume while writers are stopped. Keep the original filename and use the
same GPU and TensorRT release. In this example, replace `/path/to/cache`
with the host directory containing the original checkpoint. The command
requires exactly one matching `base.en` checkpoint.

```sh
docker volume create whisper-native-cache
docker run --rm --network none --gpus device=0 \
    -v /path/to/cache:/old:ro -v whisper-native-cache:/data \
    --entrypoint sh whisper-prepare -ec '
    set -- /old/base_en_trt_float16_kvgraph4_ws*.wtrt
    test "$#" = 1 && test -f "$1"
    dest=/data/$(basename "$1")
    test ! -e "$dest"
    cp "$1" "$dest"
    exec whisper-builder --checkpoint "$dest" --model base.en --compute-type float16'
```

The builder verifies the GPU, TensorRT release, model, precision, engine
set, flags, positional metadata and archive CRCs. It prepares the mel
kernel beside the checkpoint without rewriting the plans. Start the server
using the read-only mount shown above. Keep the original 1.5.0 volume and
images for rollback.

## Existing ONNX bundles

A compatible, trusted bundle can supply a graph set outside the automatic
FP16 build list. Keep the manifest, graphs, external weights and positional
data together. Verify the staged files without a GPU, then compile them
on the target GPU.

```sh
docker run --rm --network none --read-only -v "$PWD/base.en-onnx:/bundle:ro" \
    whisper-prepare --bundle /bundle --check-bundle --model base.en --compute-type float16
docker run --rm --network none --gpus device=0 -v "$PWD/base.en-onnx:/bundle:ro" \
    -v whisper-native-cache:/data whisper-prepare --bundle /bundle \
    --data-dir /data --model base.en --compute-type float16
```

Use a fresh cache for a different graph set. Checksums detect accidental
damage. Authenticate the source separately before allowing TensorRT to
parse model files or execute engine plans.

## Rebuild with existing timing data

To seed a new build, mount the original cache read-only at `/old` and add
`--timing-cache /old/timing_sm89_trt11.5.0.63.cache` using the actual
filename for your GPU and TensorRT release. The builder also checks for
the legacy timing file in the output directory. Its own per-checkpoint
`.timing` file takes precedence on subsequent builds. A seed never
invalidates an existing checkpoint. Keep independent cold-build comparisons
separate from runs that reuse the same timings.
