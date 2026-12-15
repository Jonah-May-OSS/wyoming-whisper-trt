# syntax=docker/dockerfile:1

# ===========================================================================
# Builder stage: full NGC TensorRT image (Python + build toolchain + the CUDA
# devel toolkit). Creates the venv and installs requirements + torch2trt.
# The build CLI writes engine checkpoints to the shared data volume.
# ===========================================================================
FROM nvcr.io/nvidia/tensorrt:26.11-py3 AS builder

WORKDIR /usr/src/wyoming-whisper-trt

# Copy the checked-out source (including the torch2trt submodule) from the
# build context instead of cloning at build time. Cloning pulled the default
# branch at build time — unpinned and ignoring the exact ref being built; COPY
# makes the image reproducible and match the source under build.
COPY . /usr/src/wyoming-whisper-trt

# Build the venv (installs requirements + torch2trt). torch bundles its own
# CUDA/cuDNN wheels and tensorrt is a pip wheel, so the resulting venv is
# self-contained w.r.t. CUDA/TensorRT — nothing links back to the base's
# /usr/local/cuda toolkit at runtime.
# Make apt resilient to a stalled mirror connection: without a timeout apt can
# hang indefinitely on a half-open fetch (observed wedging a multi-hour build);
# retries + a 30s timeout make it fail fast and recover instead.
ARG UBUNTU_MIRROR=archive.ubuntu.com
RUN sed -i "s|http://archive.ubuntu.com/ubuntu|http://$UBUNTU_MIRROR/ubuntu|g" /etc/apt/sources.list.d/ubuntu.sources \
    && printf 'Acquire::Retries "3";\nAcquire::http::Timeout "30";\nAcquire::https::Timeout "30";\n' > /etc/apt/apt.conf.d/99network-resilience \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3-venv \
        git \
    && chmod +x ./script/setup \
    && ./script/setup \
    # torch and openai-whisper both pull in triton (~1 GB), but only
    # torch.compile/inductor and whisper's word-timestamp kernels
    # (whisper.timing) use it, and this server uses neither: inference runs
    # through TensorRT engines and WhisperTRT's own transcribe, which never
    # computes word timestamps. torch imports triton lazily and treats it as
    # optional. Anything that starts using whisper.timing on CUDA must restore
    # triton: that module catches RuntimeError, not ImportError.
    && .venv/bin/python3 -m pip uninstall -y triton \
    # The TensorRT wheel also ships builder resources for cross-building
    # Windows engines (~1.85 GB of libnvinfer_builder_resource_win_*). This
    # image only builds engines for the Linux runtime it runs on; the builder
    # probes those files but builds fine without them (checked on TRT 11.5).
    && rm -f .venv/lib/python3*/site-packages/tensorrt_libs/libnvinfer_builder_resource_win_* \
    # NVSHMEM device bitcode/static lib (~148 MB) is only read by
    # torch.distributed._symmetric_memory._nvshmem_triton, which needs triton
    # (removed above). torch import maps libnvshmem_host.so.3, which stays.
    && rm -f .venv/lib/python3*/site-packages/nvidia/nvshmem/lib/libnvshmem_device*.bc \
             .venv/lib/python3*/site-packages/nvidia/nvshmem/lib/libnvshmem_device.a \
    # Trim caches and build leftovers from the builder image.
    && find /usr/src/wyoming-whisper-trt/.venv -type d -name __pycache__ -prune -exec rm -rf {} + \
    && rm -rf /root/.cache/pip /usr/src/wyoming-whisper-trt/.git \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

ENTRYPOINT [".venv/bin/python", "-m", "whisper_trt.build"]
CMD []

# ===========================================================================
# Wyoming sends PCM directly. The file decoder (ffmpeg) is only needed
# by offline scripts, which are not part of the serving image.
# ===========================================================================
FROM ubuntu:24.04 AS runtime

ARG UBUNTU_MIRROR=archive.ubuntu.com
RUN sed -i "s|http://archive.ubuntu.com/ubuntu|http://$UBUNTU_MIRROR/ubuntu|g" /etc/apt/sources.list.d/ubuntu.sources \
    && printf 'Acquire::Retries "3";\nAcquire::http::Timeout "30";\nAcquire::https::Timeout "30";\n' > /etc/apt/apt.conf.d/99network-resilience \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3-venv \
        libgomp1 \
        ca-certificates \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# The NVIDIA container runtime injects the driver and GPU devices.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    WHISPER_TRT_RUNTIME_ONLY=true

WORKDIR /usr/src/wyoming-whisper-trt

COPY requirements-runtime.txt ./
RUN python3 -m venv .venv \
    && .venv/bin/python -m pip install --no-cache-dir -r requirements-runtime.txt

# The server uses the inference modules and tokenizer and mel assets.
COPY whisper_trt/__init__.py whisper_trt/__version__.py whisper_trt/_quant.py \
     whisper_trt/audio.py whisper_trt/cache.py whisper_trt/ckpt.py \
     whisper_trt/device.py whisper_trt/errors.py whisper_trt/gpu_mel.py \
     whisper_trt/inference.py whisper_trt/runtime.py whisper_trt/settings.py \
     whisper_trt/text.py ./whisper_trt/
COPY whisper_trt/assets/ ./whisper_trt/assets/
COPY wyoming_whisper_trt/ ./wyoming_whisper_trt/
COPY run.sh /run.sh

# Check isolation and native wheel imports without requiring a GPU at build time.
RUN .venv/bin/python -c 'import sys; assert sys.prefix != sys.base_prefix; print("venv Python:", sys.version)' \
    && .venv/bin/python -c 'import importlib.util; import tensorrt_lean; import wyoming_whisper_trt.__main__; from whisper_trt import runtime; assert all(importlib.util.find_spec(name) is None for name in ("torch", "tensorrt")); print("TensorRT lean:", tensorrt_lean.__version__)'

EXPOSE 10300

ENTRYPOINT ["bash", "/run.sh"]
