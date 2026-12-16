# Wyoming Whisper TRT

Read docs/PLAN.md and CONTRIBUTING.md first. The Rust server loads verified
checkpoints from a read-only volume. Only the builder downloads weights,
compiles TensorRT plans or writes cache files. Keep the Wyoming wire format
and the version 1 checkpoint contract compatible. Run the Rust tests,
Clippy and the relevant Docker test stages. Use isolated GPU resources
for speech checks. Do not modify a live deployment during tests.
