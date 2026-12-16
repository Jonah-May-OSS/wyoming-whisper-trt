use anyhow::Result;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, io::Write, path::Path};
use whisper_builder::{Bundle, Engine, Target};

fn fixture(dir: &Path) -> Result<Value> {
    let mut manifest = json!({
        "format": "whisper-trt-onnx-bundle", "format_version": 1,
        "meta": {
            "model":"base.en", "compute_type":"float16", "decoder_mode":"kv_graph",
            "whisper_trt_version":"1.1.0",
            "builder_flags":["VERSION_COMPATIBLE","EXCLUDE_LEAN_RUNTIME"],
            "dims": {"n_mels":80,"n_audio_ctx":1500,"n_audio_state":512,"n_text_ctx":448,
                "n_text_state":512,"n_text_layer":6,"n_audio_layer":6,"n_audio_head":8,
                "n_text_head":8,"n_vocab":51864}
        },
        "engines":{}, "files":{},
        "arrays":{"audio_encoder.positional_embedding":{
            "file":"arrays/audio_encoder.positional_embedding.npy","dtype":"<f4","shape":[1500,512]}}
    });
    let fixed = |shape: &[usize]| json!([shape, shape, shape]);
    let kv = fixed(&[2, 6, 1, 1500, 512]);
    let mut files = vec!["arrays/audio_encoder.positional_embedding.npy".to_string()];
    for (name, inputs, outputs, profiles) in [
        (
            "cross_kv",
            vec!["xa"],
            vec!["cross_kv"],
            json!({"xa":fixed(&[1,1500,512])}),
        ),
        (
            "prefill",
            vec!["tokens", "cross_kv"],
            vec!["next_token", "self_kv", "logits", "sot_logits"],
            json!({"tokens":[[1,1],[1,8],[1,448]],"cross_kv":kv}),
        ),
        (
            "decoder_step_graph",
            vec!["token", "pos", "self_kv", "cross_kv"],
            vec!["next_token", "new_self_kv", "logits"],
            json!({"token":fixed(&[1,1]),"pos":fixed(&[1]),"self_kv":fixed(&[2,6,1,448,512]),"cross_kv":kv}),
        ),
        (
            "audio_encoder",
            vec!["x", "positional_embedding"],
            vec!["output"],
            json!({"x":[[1,80,1],[1,80,3000],[1,80,3000]],"positional_embedding":[[1,512],[1500,512],[1500,512]]}),
        ),
    ] {
        let graph = format!("engines/{name}/model.onnx");
        let weights = format!("{graph}.data");
        let output_schema = if outputs.len() == 1 {
            json!(0)
        } else {
            json!({"tuple":(0..outputs.len()).collect::<Vec<_>>()})
        };
        manifest["engines"][name] = json!({
            "onnx":graph, "external_files":[weights], "input_names":inputs, "output_names":outputs,
            "input_flattener":{"schema":(0..inputs.len()).collect::<Vec<_>>(),"size":inputs.len()},
            "output_flattener":{"schema":output_schema,"size":outputs.len()},
            "profiles":profiles, "workspace_bytes":1073741824, "optimization_level":(name=="prefill").then_some(2),
        });
        files.extend([graph, weights]);
    }
    for file in files {
        let path = dir.join(&file);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, file.as_bytes())?;
        manifest["files"][&file] = json!(hex::encode(Sha256::digest(file.as_bytes())));
    }
    fs::write(dir.join("manifest.json"), serde_json::to_vec(&manifest)?)?;
    Ok(manifest)
}

fn fake(name: &str, _: &Engine, output: &mut dyn Write) -> Result<u64> {
    let plan = format!("serialized-{name}");
    output.write_all(plan.as_bytes())?;
    Ok(plan.len() as u64)
}

#[test]
fn seeds_only_the_first_partition_and_keeps_the_reference_cache() -> Result<()> {
    let root = tempfile::tempdir()?;
    let gpu = Target {
        gpu: "RTX".into(),
        sm: 89,
        version: "11.5.0.63".into(),
    };
    let native = root.path().join("base.timing");
    let legacy = root.path().join("timing_sm89_trt11.5.0.63.cache");
    let explicit = root.path().join("seed");
    assert!(gpu.timings(&native, None)?.is_empty());
    assert!(gpu.timings(&native, Some(&explicit)).is_err());
    fs::write(&legacy, b"reference")?;
    assert_eq!(gpu.timings(&native, None)?, b"reference");
    fs::write(&explicit, b"mounted")?;
    assert_eq!(gpu.timings(&native, Some(&explicit))?, b"mounted");
    fs::write(&native, b"partition one")?;
    assert_eq!(gpu.timings(&native, None)?, b"partition one");
    assert_eq!(gpu.timings(&native, Some(&explicit))?, b"partition one");
    assert_eq!(fs::read(legacy)?, b"reference");
    assert_eq!(fs::read(explicit)?, b"mounted");
    Ok(())
}

#[test]
fn publishes_reuses_and_repairs_crc_damage() -> Result<()> {
    let root = tempfile::tempdir()?;
    let dir = root.path();
    fixture(dir)?;
    let bundle = Bundle::load(dir)?;
    let gpu = Target {
        gpu: "NVIDIA GeForce RTX 4080".into(),
        sm: 89,
        version: "11.5.0.63".into(),
    };
    let file = bundle.filename(&gpu, bundle.workspace_mb());
    assert_eq!(
        file,
        "base_en_trt_float16_kvgraph4_ws1024_sm89_nvidia-geforce-rtx-4080_trt11_5_0_63.wtrt"
    );
    let dest = dir.join(file);
    bundle.prepare(dir, &dest, &gpu, 1024, fake)?;
    bundle.prepare(dir, &dest, &gpu, 1024, |_, _, _| {
        panic!("recompiled valid cache")
    })?;
    let mut bytes = fs::read(&dest)?;
    gpu.verify_existing(&dest, "base.en", "float16")?;
    assert!(gpu.verify_existing(&dest, "tiny.en", "float16").is_err());
    assert!(gpu.verify_existing(&dest, "base.en", "float32").is_err());
    let other = Target {
        sm: 86,
        gpu: gpu.gpu.clone(),
        version: gpu.version.clone(),
    };
    assert!(other.verify_existing(&dest, "base.en", "float16").is_err());
    assert_eq!(fs::read(&dest)?, bytes);
    let ck = wtrt::Checkpoint::from_bytes(&bytes)?;
    assert_eq!(
        ck.engine_bytes("audio_encoder")?,
        b"serialized-audio_encoder"
    );
    assert_eq!(ck.manifest().meta["gpu_arch"], "sm89");
    assert_eq!(
        ck.manifest().engines["prefill"]
            .output_flattener
            .as_ref()
            .unwrap()
            .size,
        4
    );
    drop(ck);
    let offset = bytes.windows(11).position(|w| w == b"serialized-").unwrap();
    bytes[offset] ^= 1;
    fs::write(&dest, &bytes)?;
    assert!(gpu.verify_existing(&dest, "base.en", "float16").is_err());
    assert!(bundle
        .prepare(dir, &dest, &gpu, 1024, |name, e, w| {
            anyhow::ensure!(name != "prefill", "simulated failure");
            fake(name, e, w)
        })
        .is_err());
    assert_eq!(fs::read(&dest)?, bytes);
    bundle.prepare(dir, &dest, &gpu, 1024, fake)?;
    wtrt::Checkpoint::from_bytes(&fs::read(&dest)?)?.verify_all()?;
    Ok(())
}

#[test]
fn rejects_invalid_flags_shapes_and_missing_sidecars() -> Result<()> {
    let root = tempfile::tempdir()?;
    let dir = root.path();
    let manifest = fixture(dir)?;
    for (pointer, value) in [
        ("/meta/builder_flags", json!(["VERSION_COMPATIBLE"])),
        ("/engines/prefill/profiles/tokens/2/1", json!(449)),
        ("/engines/prefill/optimization_level", json!(5)),
        ("/engines/cross_kv/external_files", json!([])),
        ("/engines/audio_encoder/workspace_bytes", json!(0)),
    ] {
        let mut bad = manifest.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        fs::write(dir.join("manifest.json"), serde_json::to_vec(&bad)?)?;
        assert!(Bundle::load(dir).is_err(), "accepted {pointer}");
    }
    fs::write(dir.join("manifest.json"), serde_json::to_vec(&manifest)?)?;
    let sidecar = dir.join("engines/audio_encoder/model.onnx.data");
    fs::write(&sidecar, "wrong weights")?;
    assert!(Bundle::load(dir).is_err());
    fs::remove_file(sidecar)?;
    assert!(Bundle::load(dir).is_err());
    Ok(())
}
