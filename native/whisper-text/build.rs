//! Compile the existing rank files into read-only offsets and token bytes.
use base64::{engine::general_purpose::STANDARD, Engine};
use std::{env, fs, path::PathBuf};

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for (name, count) in [("gpt2", 50256), ("multilingual", 50257)] {
        let path = format!("../../whisper_trt/assets/{name}.tiktoken");
        println!("cargo:rerun-if-changed={path}");
        let ranks = fs::read_to_string(&path).unwrap();
        let mut bytes = Vec::new();
        let mut offsets = Vec::new();
        offsets.extend(0u32.to_le_bytes());
        for (index, line) in ranks.lines().enumerate() {
            let (token, rank) = line.split_once(' ').expect("token and rank");
            assert_eq!(rank.parse::<usize>().unwrap(), index, "{path}");
            // Whisper's final multilingual rank is the empty byte string.
            if name == "multilingual" && index == 50256 {
                assert_eq!(token, "=");
            } else {
                STANDARD.decode_vec(token, &mut bytes).unwrap();
            }
            offsets.extend(u32::try_from(bytes.len()).unwrap().to_le_bytes());
        }
        assert_eq!(offsets.len(), (count + 1) * 4, "{path}");
        fs::write(out.join(format!("{name}.offsets")), offsets).unwrap();
        fs::write(out.join(format!("{name}.bytes")), bytes).unwrap();
    }
}
