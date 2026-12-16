# Whisper TRT checkpoint reader

This Rust 2021 crate reads the version 1 `.wtrt` files produced by the [Rust engine builder](../whisper-builder/README.md) and compatible 1.5.0 builders. It checks the ZIP and manifest, including ZIP64 headers, member names, offsets, and engine sizes. Engine plans and `.npy` members borrow directly from the source buffer or file mapping.

From this directory, run the CLI to verify every listed payload's CRC32 and print the manifest as JSON.

```sh
cargo run --locked --release -- info /path/to/model.wtrt
```

Use `Checkpoint::from_bytes(&bytes)` for a buffer. Use `unsafe { Checkpoint::open(path) }` to memory-map a file whose contents will stay unchanged for the lifetime of the checkpoint. `manifest()` exposes the model metadata and inventory. `engine_bytes(name)` and `array_bytes(name)` verify the member's CRC32 before returning its bytes. `verify_all()` checks every engine and array payload.

The file map uses virtual address space for the entire archive. Accessing a member reads its pages to compute the CRC without allocating a copy of the payload. Array payloads are returned as complete `.npy` files, with decoding left to the caller. TensorRT plan deserialization and execution are outside the reader's scope.

The crate is [MIT licensed](../../LICENSE.md).
