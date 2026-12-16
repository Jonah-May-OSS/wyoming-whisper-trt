#!/usr/bin/env bash
# Run the extracted images using the GPU already exposed to the CI runner.
set -euo pipefail
root="$(realpath "${1:?expected extracted artifact directory}")"
clip="$(realpath "$(dirname "$0")/../tests/turn_on_the_living_room_lamp.wav")"
work="$(mktemp -d "$root/check.XXXXXXXX")"
pid=
cleanup() {
  if [[ -n "$pid" ]]; then
    kill "$pid" 2>/dev/null || true
    wait "$pid" || true
  fi
  if [[ -f "$work/server.log" ]]; then cat "$work/server.log"; fi
  rm -rf -- "$work"
}
trap cleanup EXIT

args=(--model base.en --compute-type float16 --data-dir "$work/cache")
prepare() {
  LD_LIBRARY_PATH="$root/builder/opt/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$root/builder/usr/local/bin/whisper-builder" "${args[@]}"
}
prepare
prepare 2>&1 | tee "$work/reuse.log"
grep -q '^Reusing ' "$work/reuse.log"

address=127.0.0.1:15377
export LD_LIBRARY_PATH="$root/runtime/opt/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$root/runtime/usr/local/bin/whisper-server" "${args[@]}" --uri "tcp://$address" \
  >"$work/server.log" 2>&1 &
pid=$!
for _ in {1..90}; do
  if grep -qF "Server initialized and listening on tcp://$address." "$work/server.log"; then
    "$root/whisper-smoke" "$clip" --address "$address" --model base.en
    exit 0
  fi
  kill -0 "$pid"
  sleep 1
done
echo "Whisper server did not start within 90 seconds" >&2
exit 1
