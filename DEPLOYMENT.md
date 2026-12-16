# Deploying Whisper TRT on discrete GPUs

The one-shot builder exports four TensorRT engines. The Wyoming server loads
the resulting checkpoint with lean TensorRT and serves PCM over TCP port 10300.
Use the same GPU, model, compute type, volume and release tag for both images.

## Rust preview

The instructions below cover the released Python pair. For 2.0.0, follow
the [offline export and Rust builder guide](native/whisper-builder/README.md).
Mount the trusted ONNX bundle read-only in the builder, give it write access
to a separate engine cache, and mount only that cache read-only in the
[server](native/whisper-server/README.md). Both containers need the same
GPU. The Rust server requires a prepared mel kernel and never builds files
at startup. Keep the 1.5.0 pair and its original volume for rollback.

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
