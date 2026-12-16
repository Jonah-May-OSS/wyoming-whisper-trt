#!/bin/bash
set -euo pipefail

# Navigate to the application directory
cd /usr/src/wyoming-whisper-trt

# Only the all-in-one and JetPack images can bootstrap the build tools.
if [ "${WHISPER_TRT_RUNTIME_ONLY:-false}" != true ]; then
    if [ ! -d .venv ]; then
        setup_args=()
        if [ "${NVIDIA_EMBEDDED:-false}" = true ]; then
            # Use JetPack's system torch and TensorRT. ModelOpt requires a
            # newer torch, so embedded builds support FP16 and FP32 only.
            sed -i '/tensorrt/d;/torch/d;/nvidia-modelopt/d;/ml_dtypes/d;/polygraphy/d;/onnxslim/d;/lief/d' requirements.txt
            setup_args+=(--system_site_packages)
        fi
        chmod +x script/setup
        ./script/setup "${setup_args[@]}"
    elif ! .venv/bin/python3 -c "import torch2trt" 2>/dev/null; then
        chmod +x script/setup
        ./script/setup
    fi
fi

source .venv/bin/activate
ENGINE_DATA_DIR="${DATA_DIR:-/data}"
mkdir -p "$ENGINE_DATA_DIR"
echo "Using engine data dir: $ENGINE_DATA_DIR"

# Launch the main application
exec python3 -m wyoming_whisper_trt \
    --model "${MODEL:-base}" \
    --language "${LANGUAGE:-auto}" \
    --uri "${URI:-tcp://0.0.0.0:10300}" \
    --data-dir "$ENGINE_DATA_DIR" \
    --compute-type "${COMPUTE_TYPE:-float16}" \
    --decoder-mode "${DECODER_MODE:-kv}" \
    --no-speech-threshold "${NO_SPEECH_THRESHOLD:-0.6}" \
    --silence-threshold "${SILENCE_THRESHOLD:-0.005}" \
    "$@"
