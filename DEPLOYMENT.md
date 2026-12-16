# Deploying Whisper TRT on discrete GPUs

<a id="rust-preview"></a>

Use the same model, precision, GPU and TensorRT release for preparation
and inference. Give the builder write access to a persistent cache. Run
the server only after the builder succeeds and mount the cache read-only.
Keep the cache private. Engine plans and CUDA kernels are executable code.

## Docker Compose

The [source configuration](docker-compose-github.yaml) builds both images
from the checkout. Use it when testing a change before publication.
The [release configuration](docker-compose.yaml) pulls the server and
builder from Docker Hub. Use it only after your chosen tag exists for
**both** images. Both configurations use the `whisper-native` project.

For a parallel trial alongside 1.5.0, put these values in `.env`.

```dotenv
MODEL=base.en
COMPUTE_TYPE=float16
GPU_ID=0
WHISPER_PORT=10301
```

From source, run

```sh
docker compose -f docker-compose-github.yaml up --build -d
docker compose -f docker-compose-github.yaml ps -a
docker compose -f docker-compose-github.yaml logs engine-builder wyoming-whisper-trt
```

For a numbered release, add `TAG=2.0.0` to `.env`, substituting the
available 2.x version. Use the same tag for both images.

```sh
docker compose pull
docker compose up -d
docker compose logs engine-builder wyoming-whisper-trt
```

The builder needs outbound HTTPS to fetch weights for a fresh installation.
It prepares four TensorRT plans and the GPU mel kernel. A successful
one-shot builder shows `Exited (0)`. Check the server log for the model,
precision, GPU and TensorRT version before connecting Home Assistant to
the Docker host on the selected port. Verify a spoken command and silence.

Keep `URI=tcp://0.0.0.0:10300` inside the container when changing the
published port via `WHISPER_PORT`. See [configuration](README.md#configuration)
for language, prompts and silence thresholds. For direct Docker commands
or offline installation with local weights or a trusted bundle, see the
[builder guide](native/whisper-builder/README.md).

## Prepare offline

For example, place the original OpenAI `base.en.pt` file beside a new
`offline.yaml`. Keep `MODEL=base.en` and `COMPUTE_TYPE=float16` in
`.env`. The builder verifies the weight archive against its pinned SHA-256.
Stage the images separately if the host has no internet access.

```yaml
services:
  engine-builder:
    network_mode: none
    volumes:
      - ./base.en.pt:/weights/base.en.pt:ro
    command: ["--model", "base.en", "--compute-type", "float16", "--data-dir", "/data", "--weights", "/weights/base.en.pt"]
```

Use `docker compose -f docker-compose.yaml -f offline.yaml up -d` with the
release images and the default `DATA_DIR=/data`. Compose retains the named
volume and adds the weights mount. For checkpoint-only migration, use the
[direct Docker instructions](native/whisper-builder/README.md#upgrade-an-existing-150-checkpoint)
so no default builder runs against the copied archive.

## Upgrade and rollback

1. Keep the 1.5.0 server, builder, configuration and volume intact. The
   2.x Compose project uses a separate volume. If overriding the project
   name, use a different name from your existing installation.
2. Start the Compose pair with a fresh cache. Alternatively, use the
   [direct Docker upgrade](native/whisper-builder/README.md#upgrade-an-existing-150-checkpoint)
   with a copy of a trusted 1.5.0 checkpoint and map the new host port to
   port 10300. Reusing plans on the same GPU and TensorRT version avoids
   changes from independent TensorRT tactic selection.
3. Compare transcripts on your own
   recordings before switching clients. Keep the old endpoint available
   until satisfied. A second server requires extra GPU memory.
4. To roll back, return clients to the previous endpoint. Stop the new
   standalone container if using direct Docker. For Compose, run
   `docker compose -f docker-compose-github.yaml down` for the source build
   or `docker compose down` for the release pair. Omit `--volumes` to retain
   the cache. If you stopped the old pair, restart it with its original
   [1.5.0 configuration](https://github.com/Jonah-May-OSS/wyoming-whisper-trt/blob/1.5.0/DEPLOYMENT.md).

When changing the model, GPU or version, stop the old server before
replacing files it might have mapped. Rerun the builder on the target
GPU. Keep the volume across restarts to reuse matching checkpoints.

## Kubernetes

The [example](examples/whisper-kubernetes.yaml) creates a 10 GiB PVC,
a single-replica Deployment with a builder init container, and a ClusterIP
Service named `whisper-native`. The server mounts the volume read-only.
The TCP readiness probe succeeds once the server listens on port 10300.

Choose a namespace and storage class. Set both image references to
published, matching tags or to your own images built from the same
checkout. Pin digests when possible. The example assumes the NVIDIA device
plugin, an `nvidia` RuntimeClass and a single GPU per node. Omit
`runtimeClassName` if NVIDIA is the default runtime. On mixed nodes,
constrain both allocations to the same GPU model. Ensure enough GPU
capacity is available if the previous deployment is still running.

```sh
kubectl apply -f examples/whisper-kubernetes.yaml
kubectl logs -f deployment/whisper-native -c engine-builder
kubectl rollout status deployment/whisper-native
kubectl logs deployment/whisper-native -c server
```

Home Assistant inside the same namespace can connect to
`whisper-native:10300`. For external clients, provide a reachable address on
a trusted network. Keep the previous Service and PVC for rollback.

## Troubleshooting

- **Missing checkpoint.** Check that the builder exited successfully and
  both services see the same volume, model, precision and device. The
  server never downloads or builds engines.
- **Rejected checkpoint or mel kernel.** Stop readers, move damaged files
  aside and rerun preparation. Never replace an open memory-mapped file.
- **Build runs out of memory.** Allow more memory for preparation than
  serving. Consider a smaller model. For a manual workspace budget, pass
  the same positive `--max-workspace-mb` to both executables.
- **Unsupported zstd layer.** Use a Docker image store that supports
  zstd-compressed OCI layers, or build from the checkout.
- **Jetson or an unsupported decoder option.** Use the
  [1.5.0 deployment guide](https://github.com/Jonah-May-OSS/wyoming-whisper-trt/blob/1.5.0/DEPLOYMENT.md).
  The 2.x arm64 image targets discrete GPUs.
