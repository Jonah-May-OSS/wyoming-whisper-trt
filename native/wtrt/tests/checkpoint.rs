use std::io::{Cursor, Write};

use serde_json::{json, Value};
use wtrt::{Checkpoint, Error, FORMAT, FORMAT_VERSION};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipWriter};

const PLAN: &[u8] = b"example-engine-plan";
const ARRAY: &[u8] = b"\x93NUMPY\x01\x00example-array";

fn manifest() -> Value {
    json!({
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "meta": {"dims": {"n_mels": 80}},
        "engines": {
            "audio_encoder": {
                "file": "engines/audio_encoder.engine",
                "size": PLAN.len(),
                "input_names": ["mel", "pos"],
                "output_names": ["features"],
                "input_flattener": {"schema": {"tuple": [0, {"dict": {"p": 1}}]}, "size": 2},
                "output_flattener": null
            }
        },
        "arrays": {
            "audio_encoder.positional_embedding": {
                "file": "arrays/audio_encoder.positional_embedding.npy",
                "dtype": "<f2",
                "shape": [2, 3]
            }
        }
    })
}

fn zip(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Stored)
        .large_file(true);
    for (name, bytes) in members {
        writer.start_file(*name, options).unwrap();
        writer.write_all(bytes).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

fn checkpoint(manifest: &Value, plan: &[u8]) -> Vec<u8> {
    zip(&[
        ("manifest.json", &serde_json::to_vec(manifest).unwrap()),
        ("engines/audio_encoder.engine", plan),
        ("arrays/audio_encoder.positional_embedding.npy", ARRAY),
    ])
}

fn find(bytes: &[u8], needle: &[u8]) -> usize {
    bytes
        .windows(needle.len())
        .position(|x| x == needle)
        .unwrap()
}

fn plan_headers(bytes: &[u8]) -> (usize, usize) {
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
    let engine = zip.by_name_raw(b"engines/audio_encoder.engine").unwrap();
    (
        engine.header_start() as usize,
        engine.central_header_start() as usize,
    )
}

#[test]
fn borrows_verified_plans_and_arrays_and_preserves_metadata() {
    let bytes = checkpoint(&manifest(), PLAN);
    let reader = Checkpoint::from_bytes(&bytes).unwrap();
    let info = reader.manifest();
    assert_eq!(info.meta["dims"]["n_mels"], 80);
    assert_eq!(info.engines["audio_encoder"].input_names, ["mel", "pos"]);
    assert_eq!(
        info.engines["audio_encoder"]
            .input_flattener
            .as_ref()
            .unwrap()
            .size,
        2
    );
    assert_eq!(
        info.arrays["audio_encoder.positional_embedding"].shape,
        [2, 3]
    );

    let plan = reader.engine_bytes("audio_encoder").unwrap();
    let array = reader
        .array_bytes("audio_encoder.positional_embedding")
        .unwrap();
    assert_eq!(plan, PLAN);
    assert_eq!(array, ARRAY);
    assert_eq!(plan.as_ptr(), bytes[find(&bytes, PLAN)..].as_ptr());
    assert_eq!(array.as_ptr(), bytes[find(&bytes, ARRAY)..].as_ptr());
    reader.verify_all().unwrap();
    assert!(matches!(
        reader.engine_bytes("absent"),
        Err(Error::UnknownName { .. })
    ));
    assert!(matches!(
        reader.array_bytes("absent"),
        Err(Error::UnknownName { .. })
    ));
}

#[test]
fn accepts_zero_length_plans() {
    let mut info = manifest();
    info["engines"]["audio_encoder"]["size"] = json!(0);
    let bytes = checkpoint(&info, b"");
    let reader = Checkpoint::from_bytes(&bytes).unwrap();
    assert!(reader.engine_bytes("audio_encoder").unwrap().is_empty());
}

#[test]
fn rejects_corrupt_plan_and_array_when_requested() {
    for payload in [PLAN, ARRAY] {
        let mut bytes = checkpoint(&manifest(), PLAN);
        let offset = find(&bytes, payload);
        bytes[offset + 1] ^= 0x80;
        let reader = Checkpoint::from_bytes(&bytes).unwrap();
        assert!(matches!(reader.verify_all(), Err(Error::Checksum { .. })));
    }
}

#[test]
fn rejects_corrupt_manifest_before_deserialization() {
    let mut bytes = checkpoint(&manifest(), PLAN);
    let offset = find(&bytes, FORMAT.as_bytes());
    bytes[offset] ^= 1;
    assert!(matches!(
        Checkpoint::from_bytes(&bytes),
        Err(Error::Checksum { .. })
    ));
}

#[test]
fn rejects_invalid_zip_layouts() {
    let bytes = checkpoint(&manifest(), PLAN);
    assert!(matches!(
        Checkpoint::from_bytes(b"garbage"),
        Err(Error::Zip(_))
    ));
    assert!(matches!(
        Checkpoint::from_bytes(&bytes[..bytes.len() / 2]),
        Err(Error::Zip(_))
    ));

    // Change only the local filename, leaving the central directory correct.
    let mut wrong_name = bytes;
    let (local, _) = plan_headers(&wrong_name);
    wrong_name[local + 30] = b'E';
    assert!(matches!(
        Checkpoint::from_bytes(&wrong_name),
        Err(Error::Zip(_))
    ));
}

#[test]
fn rejects_nonstored_plan() {
    let mut bytes = checkpoint(&manifest(), PLAN);
    let (local, central) = plan_headers(&bytes);
    // Set both method fields to DEFLATE. The reader should reject this entry
    // before attempting to interpret or decompress its payload.
    bytes[local + 8] = 8;
    bytes[central + 10] = 8;
    assert!(matches!(
        Checkpoint::from_bytes(&bytes),
        Err(Error::InvalidMember { .. })
    ));
}

#[test]
fn rejects_bad_manifest_metadata() {
    let mut info = manifest();
    info["format_version"] = json!(2);
    let bytes = checkpoint(&info, PLAN);
    assert!(matches!(
        Checkpoint::from_bytes(&bytes),
        Err(Error::UnsupportedVersion(2))
    ));

    let mut info = manifest();
    info["engines"]["audio_encoder"]["size"] = json!(0);
    assert!(matches!(
        Checkpoint::from_bytes(&checkpoint(&info, PLAN)),
        Err(Error::EngineSize { .. })
    ));

    let mut info = manifest();
    info["engines"]["audio_encoder"]["file"] = json!("../audio_encoder.engine");
    assert!(matches!(
        Checkpoint::from_bytes(&checkpoint(&info, PLAN)),
        Err(Error::Manifest(_))
    ));

    let mut info = manifest();
    info["engines"]["audio_encoder"]["input_flattener"]["schema"] = json!({"tuple": [true]});
    assert!(matches!(
        Checkpoint::from_bytes(&checkpoint(&info, PLAN)),
        Err(Error::Manifest(_))
    ));

    let mut info = manifest();
    info["engines"]["audio_encoder"] = json!([
        "engines/audio_encoder.engine",
        PLAN.len(),
        [],
        [],
        null,
        null
    ]);
    assert!(matches!(
        Checkpoint::from_bytes(&checkpoint(&info, PLAN)),
        Err(Error::Json(_))
    ));
}

#[test]
fn rejects_missing_duplicate_and_oversized_manifest_entries() {
    let missing_engine = zip(&[("manifest.json", &serde_json::to_vec(&manifest()).unwrap())]);
    assert!(matches!(
        Checkpoint::from_bytes(&missing_engine),
        Err(Error::MissingMember(_))
    ));

    let duplicate = format!(
        r#"{{"format":"{FORMAT}","format_version":1,"meta":{{}},"engines":{{"a":{engine},"a":{engine}}},"arrays":{{}}}}"#,
        engine = manifest()["engines"]["audio_encoder"],
    );
    let bytes = zip(&[("manifest.json", duplicate.as_bytes())]);
    assert!(matches!(
        Checkpoint::from_bytes(&bytes),
        Err(Error::Json(_))
    ));

    let oversized = vec![b' '; (1 << 20) + 1];
    let bytes = zip(&[("manifest.json", &oversized)]);
    assert!(matches!(
        Checkpoint::from_bytes(&bytes),
        Err(Error::InvalidMember { .. })
    ));
}

#[test]
fn reports_legacy_checkpoints() {
    let bytes = zip(&[("archive/data.pkl", b"pickle")]);
    assert!(matches!(
        Checkpoint::from_bytes(&bytes),
        Err(Error::LegacyCheckpoint)
    ));
}
