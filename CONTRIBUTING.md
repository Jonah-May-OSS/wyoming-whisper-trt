# Contributing to Wyoming Whisper TRT

Read the [project plan](docs/PLAN.md) and the [crate overview](native/README.md)
before changing preparation or inference. Use a recent stable Rust toolchain
with rustfmt and Clippy. The repository has one lockfile per crate. Commit
lockfile updates with the dependency change that requires them. Use LF line
endings.

## Checks without a GPU

Run these commands from the repository root in a POSIX shell. The two crates
linked to NVIDIA libraries build in Docker so you do not need a local CUDA
toolkit. Docker BuildKit needs network access for base images and dependencies.

```sh
set -e
for manifest in native/*/Cargo.toml; do
    crate=${manifest%/Cargo.toml}
    case "$crate" in native/whisper-server|native/whisper-builder) continue ;; esac
    (
        cd "$crate"
        cargo fmt --check
        cargo clippy --locked --all-targets -- -D warnings
        cargo test --locked
    )
done
for crate in whisper-builder whisper-server; do
    docker buildx build -f "native/$crate/Dockerfile" --target tests --output type=cacheonly .
done
docker compose -f docker-compose-github.yaml config --quiet
docker compose -f docker-compose.yaml config --quiet
bash -n script/check-native-gpu.sh
git diff --check
```

Keep Rust unsafe blocks small and explain the ownership, lifetime or ABI
assumption at each call site. Cover failure paths for malformed archives,
invalid settings and disconnected clients. Avoid modifying engine files
while a reader has them mapped.

## GPU smoke test

Use a separate Compose project, a test volume and a loopback port. The
first run downloads weights. The server must wait for successful engine
preparation. Run the following from the repository root with an NVIDIA
GPU accessible to Docker.

```sh
(
set -e
export COMPOSE_PROJECT_NAME=whisper-test MODEL=base.en COMPUTE_TYPE=float16
export WHISPER_PORT=127.0.0.1:15377
export COMPOSE_FILE=docker-compose-github.yaml
docker compose up --build -d
docker compose logs engine-builder wyoming-whisper-trt
docker build -f native/whisper-server/Dockerfile --target smoke -t whisper-smoke:local .
docker run --rm --network "container:$(docker compose ps -q wyoming-whisper-trt)" \
    -v "$PWD/tests:/fixtures:ro" --entrypoint /usr/local/bin/whisper-smoke \
    whisper-smoke:local /fixtures/turn_on_the_living_room_lamp.wav \
    --address 127.0.0.1:10300 --model base.en
docker compose down
docker compose run --rm engine-builder
docker compose down --volumes
docker image rm whisper-smoke:local
)
```

The smoke client checks model discovery, a spoken command, silence and
concurrent requests. The second builder invocation should log `Reusing`.
Only remove volumes created for the test. CI runs the corresponding
[GPU script](script/check-native-gpu.sh) with binaries and libraries
extracted from the checked images.

## Measuring a change

For a controlled comparison, keep the GPU, model, precision and audio
identical. Reuse the same checkpoint for server changes or the same
TensorRT timings for builder changes. Require exact text in these runs.
Report cold-build differences separately.

The server accepts `--clips clip.wav --runs 30 --out results.json` for
local inference measurements. Use mono 16 kHz signed PCM16 WAV files
and a writable output directory. This mode bypasses Wyoming transport
and disables the no-speech gate. It records transcripts, wall and CPU
time per run, load time, RSS and high-water memory. Measure real client
latency separately. Document the hardware, sample counts, cache state,
median, tail latency and any changed transcripts in your pull request.

See the [builder comparison](docs/benchmarks/rust-builder.md) for the
previous methodology and [deployment](DEPLOYMENT.md) for rollback.
