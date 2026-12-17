# syntax=docker/dockerfile:1
FROM captnspdr/wyoming-whisper-trt:2.0.0@sha256:a58e5c4adaff7a9f5b47b44ae577d10b3f90cf385bfa202e90f0ac59342e399f AS lean
FROM debian:bookworm-slim AS dev
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl g++ make unzip
ARG TRT_REV=7fe18f085276e1e1dd1f872c5b6568143b31b57d
RUN set -eu; mkdir /headers; cd /headers; \
    for h in NvInfer NvInferImpl NvInferLegacyDims NvInferPluginBase NvInferPluginUtils NvInferRuntime NvInferRuntimeBase NvInferRuntimeCommon NvInferRuntimePlugin NvInferVersion; do \
      curl -fsSL --retry 4 "https://raw.githubusercontent.com/NVIDIA/TensorRT/$TRT_REV/include/$h.h" -o "$h.h"; \
    done
ARG TARGETARCH
RUN set -eu; case "$TARGETARCH" in \
    amd64) rt=88/50/3e587a53bc63b696945a9d40b61c30d4bf96d811883fd84f0b745a3981ce/nvidia_cuda_runtime-13.5.76-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl; rsum=9b23c3a1cfd00e47ab730c5f74c5ae75521feb803bf4e65b7870e8b6bbff5f13; \
    crt=d6/eb/db40d4c8f8c0fa60a142cbfaafee650ca2bdc714e7bce065d60dabfcea49/nvidia_cuda_crt-13.5.79-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl; csum=3f0bb34086652b99925eba59087b095fd10d5f9569c25bcb73e666ba4ebebb94;; \
    arm64) rt=20/fb/d468cb5e54331cf302a16acedef42a6776aa9c2c1755d7d7b1f06baaf275/nvidia_cuda_runtime-13.5.76-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl; rsum=d991289d836cc657fa16b7362da7a494a1b56d354f50d422ed42a4d29940ad19; \
    crt=d7/96/97dafd9bcd88a84c87a74864c680341df12bf754ea6e99ea55053fe93eb3/nvidia_cuda_crt-13.5.79-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl; csum=48b30da5298f3f937e6b889397d1f2d2755af2eefedfb8550eab02b35da97056;; \
    *) exit 1;; esac; \
    curl -fsSL --retry 4 "https://files.pythonhosted.org/packages/$rt" -o rt.zip; \
    curl -fsSL --retry 4 "https://files.pythonhosted.org/packages/$crt" -o crt.zip; \
    echo "$rsum  rt.zip" | sha256sum -c -; echo "$csum  crt.zip" | sha256sum -c -; \
    unzip -q rt.zip; unzip -qo crt.zip; cp -r nvidia/cu13/include/* /headers/; \
    mkdir -p /opt/nvidia; cp nvidia/cu13/lib/libcudart.so.13 /opt/nvidia/; ln -s libcudart.so.13 /opt/nvidia/libcudart.so
FROM rust:1.100-slim-bookworm AS rust
FROM dev AS build
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH LD_LIBRARY_PATH=/opt/nvidia
WORKDIR /src/native/whisper-server
COPY native/ /src/native/
COPY VERSION /src/VERSION
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/src/native/whisper-server/target \
    cargo build --locked --release && cp target/release/whisper-server target/release/whisper-smoke /usr/local/bin/
FROM debian:bookworm-slim AS smoke
COPY --from=build /usr/local/bin/whisper-smoke /usr/local/bin/whisper-smoke
FROM build AS tests
RUN rustup component add rustfmt clippy
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/src/native/whisper-server/target \
    cargo fmt --check && cargo clippy --locked --all-targets -- -D warnings && cargo test --locked
FROM debian:bookworm-slim AS runtime
RUN rm -f /usr/share/gdb/auto-load/usr/lib/*/libstdc++*.py && rm -rf /usr/share/gcc/python
EXPOSE 10300
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility LD_LIBRARY_PATH=/opt/nvidia
COPY --from=lean /usr/src/wyoming-whisper-trt/.venv/lib/python3.12/site-packages/tensorrt_lean_libs/libnvinfer_lean.so.11 /opt/nvidia/
COPY --from=dev /opt/nvidia/libcudart.so.13 /opt/nvidia/
COPY --from=build /usr/local/bin/whisper-server /usr/local/bin/
COPY native/assets/LICENSE-Whisper /usr/share/doc/whisper/LICENSE
ENTRYPOINT ["/usr/local/bin/whisper-server"]
