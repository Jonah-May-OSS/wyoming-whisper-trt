# Deploying Whisper TRT on discrete GPUs

The one-shot builder exports four TensorRT engines. The Wyoming server loads
the resulting checkpoint with lean TensorRT and serves PCM over TCP port 10300.
Use the same GPU, model, compute type, volume and release tag for both images.

## Rust preview

The opt-in [native Compose file](docker-compose-native.yaml) builds a
model-specific image and a shared [Rust server](native/whisper-server/README.md).
Use the same environment for each invocation. The separate project and
volume keep the 1.5.0 pair available on its original port.

```sh
export MODEL=base.en COMPUTE_TYPE=float16 GPU_ID=0 WHISPER_PORT=10301
docker compose -f docker-compose-native.yaml up --build -d
docker compose -f docker-compose-native.yaml logs engine-builder wyoming-whisper-trt
```

The build host needs network access to download weights and dependencies.
A CPU-only export stage uses Python and ModelOpt. Only the verified ONNX
bundle and native libraries and binaries go into the final builder. The
builder container has no network access. It compiles on the selected GPU
and exits after preparing a checkpoint and mel kernel. The server mounts
that volume read-only and loads the plans and kernel before listening.
Check the model, precision, GPU and TensorRT version in its startup log.
Run `up --build` again after changing the model or precision. The preview
supports FP16 and FP32 bundles. Use the released pair for INT8 export,
simple decoding or graph-free inference.

To upgrade without recompiling trusted 1.5.0 plans, follow the
[checkpoint-only instructions](native/whisper-builder/README.md#upgrade-an-existing-150-checkpoint).
To roll back a parallel trial, switch clients back to the previous endpoint
and run `docker compose -f docker-compose-native.yaml down`. Keep the old
volume until you have verified your own recordings.

### Kubernetes preview

Build the model-specific `bundled` target on a build host, then transfer it
and the server image to your private registry or import them on the GPU
node. Pin the resulting digests in a separate copy of the
[deployment example](examples/whisper-kubernetes.yaml). The example's
published tags refer to the released Python pair. Change the workload,
selector, Service and PVC names for a parallel trial.

```sh
docker build -f native/whisper-builder/Dockerfile --target bundled \
  --build-arg MODEL=base.en --build-arg COMPUTE_TYPE=float16 -t whisper-base-en:builder .
docker build -f native/whisper-server/Dockerfile --target runtime -t whisper-native:server .
docker run --rm --network none --read-only whisper-base-en:builder \
  --check-bundle --model base.en --compute-type float16
```

Set `MODEL=base.en` and `COMPUTE_TYPE=float16` in both containers for
these images. Retain the example's initContainer arguments and GPU
reservations. Mount the same PVC writable in the initContainer and
read-only in the server. Do not add a second `--bundle` option. The bundled
entrypoint already selects its embedded directory. Keep both containers
on the same physical GPU.

## Docker Compose

Build from a checkout that includes the torch2trt submodule:

```sh
git submodule update --init --recursive
docker compose -f docker-compose-github.yaml up -d --build
docker compose -f docker-compose-github.yaml logs -f engine-builder wyoming-whisper-trt
```

For a release that publishes both images, set these values in `.env`:

```dotenv
TAG=latest
GPU_ID=0
MODEL=base.en
COMPUTE_TYPE=float16
DATA_DIR=/data
```

```sh
docker compose pull
docker compose up -d
docker compose logs -f engine-builder wyoming-whisper-trt
```

Use a numbered release for reproducible upgrades. The builder should exit
with status 0 before the server starts. Configure Home Assistant's Wyoming
integration with the Docker host address and port 10300. Keep the named volume
when recreating containers. Each new GPU model, TensorRT version, compute type
or model needs its own checkpoint. Switching from the old cache format causes
a one-time rebuild.

## Kubernetes

Start from [the example](examples/whisper-kubernetes.yaml). Choose a namespace
and storage class, pin matching image tags, and adjust the PVC size for your
models. The example assumes the NVIDIA device plugin, an `nvidia` RuntimeClass,
a default storage class and a single GPU per node. Remove `runtimeClassName`
if NVIDIA is already the default runtime. On nodes with unlike GPUs, constrain
both allocations to the same GPU model or select single-GPU nodes.

```sh
kubectl apply -f examples/whisper-kubernetes.yaml
kubectl logs -f deployment/wyoming-whisper-trt -c engine-builder
kubectl rollout status deployment/wyoming-whisper-trt
```

The init container checks the manifest on each pod start. A matching checkpoint
skips model download and conversion. The server shares the PVC and can write
the compiled GPU mel kernel there. The example exposes a ClusterIP Service.
Use a reachable service address if Home Assistant runs outside the cluster.

## Troubleshooting

- **Missing checkpoint.** Check the builder logs, volume mounts and selected
  GPU. The server reports the exact filename it needs. Run the builder with
  `--model base.en --compute-type float16 --data-dir /data` for the example.
- **Damaged engine.** Stop the server, move the affected checkpoint aside
  and rerun the builder. The fast manifest check does not read every plan byte.
- **Build runs out of memory.** Allow more memory for the builder than the
  server. For a manual workspace limit, pass the same positive
  `--max-workspace-mb` value to both containers.
- **Offline installation.** The builder needs access to the Whisper weights
  on a cache miss. Prepopulate the shared volume on equivalent hardware with
  the same release. The server has no model download step.

JetPack 6 retains its [separate setup](docker-compose-igpu.yaml).
