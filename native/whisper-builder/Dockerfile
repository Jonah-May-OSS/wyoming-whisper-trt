# syntax=docker/dockerfile:1
# Use the same vendor binaries as the 1.5.0 reference without its Python stack.
FROM captnspdr/wyoming-whisper-trt-builder:1.5.0@sha256:54f346602792b5180223862e0201475795fbb536932d7f8b2770e28d90d7385a AS vendor

FROM rust:1.100-slim-bookworm AS dev
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl g++ unzip
ARG TRT_REV=7fe18f085276e1e1dd1f872c5b6568143b31b57d
RUN set -eu; mkdir /headers; cd /headers; \
    for h in NvInfer NvInferImpl NvInferLegacyDims NvInferPluginBase NvInferPluginUtils NvInferRuntime NvInferRuntimeBase NvInferRuntimeCommon NvInferRuntimePlugin NvInferVersion NvOnnxParser; do \
      curl -fsSL --retry 4 "https://raw.githubusercontent.com/NVIDIA/TensorRT/$TRT_REV/include/$h.h" -o "$h.h"; \
    done
ARG TARGETARCH
RUN set -eu; case "$TARGETARCH" in \
    amd64) crt=d6/eb/db40d4c8f8c0fa60a142cbfaafee650ca2bdc714e7bce065d60dabfcea49/nvidia_cuda_crt-13.5.79-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl; csum=3f0bb34086652b99925eba59087b095fd10d5f9569c25bcb73e666ba4ebebb94;; \
    arm64) crt=d7/96/97dafd9bcd88a84c87a74864c680341df12bf754ea6e99ea55053fe93eb3/nvidia_cuda_crt-13.5.79-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl; csum=48b30da5298f3f937e6b889397d1f2d2755af2eefedfb8550eab02b35da97056;; \
    *) exit 1;; esac; \
    curl -fsSL --retry 4 "https://files.pythonhosted.org/packages/$crt" -o crt.zip; \
    echo "$csum  crt.zip" | sha256sum -c -; unzip -q crt.zip; cp -r nvidia/cu13/include/crt /headers/
ARG SP=/usr/src/wyoming-whisper-trt/.venv/lib/python3.12/site-packages
COPY --from=vendor ${SP}/nvidia/cu13/include/ /headers/
COPY --from=vendor ${SP}/tensorrt_libs/libnvinfer.so.11 ${SP}/tensorrt_libs/libnvonnxparser.so.11 ${SP}/nvidia/cu13/lib/libcudart.so.13 /opt/nvidia/
RUN cd /opt/nvidia && ln -s libnvinfer.so.11 libnvinfer.so && ln -s libnvonnxparser.so.11 libnvonnxparser.so && ln -s libcudart.so.13 libcudart.so
ENV LD_LIBRARY_PATH=/opt/nvidia
WORKDIR /src/native/whisper-builder

FROM dev AS build
COPY native/ /src/native/
COPY whisper_trt/assets/mel.cu /src/whisper_trt/assets/
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/src/native/whisper-builder/target \
    cargo build --locked --release --features tensorrt && cp target/release/whisper-builder /usr/local/bin/

FROM build AS tests
RUN rustup component add rustfmt clippy
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/src/native/whisper-builder/target \
    cargo fmt --check && cargo clippy --locked --all-targets --features tensorrt -- -D warnings && cargo test --locked --features tensorrt

FROM debian:bookworm-slim AS compiler
RUN rm -f /usr/share/gdb/auto-load/usr/lib/*/libstdc++*.py && rm -rf /usr/share/gcc/python
ARG SP=/usr/src/wyoming-whisper-trt/.venv/lib/python3.12/site-packages
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility LD_LIBRARY_PATH=/opt/nvidia
COPY --from=build /opt/nvidia/ /opt/nvidia/
COPY --from=vendor ${SP}/tensorrt_libs/libnvinfer_builder_resource* ${SP}/tensorrt_libs/libnvinfer_plugin.so.11 ${SP}/nvidia/cu13/lib/libnvrtc*.so* /opt/nvidia/
COPY --from=build /usr/local/bin/whisper-builder /usr/local/bin/
RUN whisper-builder --help && ! command -v python3
ENTRYPOINT ["/usr/local/bin/whisper-builder"]

# Export once on the build host. Neither final target contains the exporter.
FROM vendor AS export
WORKDIR /usr/src/wyoming-whisper-trt
COPY whisper_trt/ ./whisper_trt/
ARG MODEL=base
ARG COMPUTE_TYPE=float16
RUN --mount=type=cache,target=/root/.cache/whisper,sharing=locked \
    OMP_NUM_THREADS=4 PYTHONHASHSEED=0 .venv/bin/python -m whisper_trt.export_onnx \
    --model "$MODEL" --compute-type "$COMPUTE_TYPE" /bundle

# A model-specific image can initialize an offline GPU node without a second mount.
FROM compiler AS bundled
COPY --from=export /bundle/ /opt/whisper/bundle/
ARG MODEL=base
ARG COMPUTE_TYPE=float16
RUN --network=none whisper-builder --bundle /opt/whisper/bundle --check-bundle \
    --model "$MODEL" --compute-type "$COMPUTE_TYPE"
ENTRYPOINT ["/usr/local/bin/whisper-builder", "--bundle", "/opt/whisper/bundle"]

# Default target for separately staged bundles and existing checkpoints.
FROM compiler AS builder
