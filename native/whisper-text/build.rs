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
        let mut offsets = vec![0usize];
        for (index, line) in ranks.lines().enumerate() {
            let (token, rank) = line.split_once(' ').expect("token and rank");
            assert_eq!(rank.parse::<usize>().unwrap(), index, "{path}");
            // Whisper's final multilingual rank is the empty byte string.
            if name == "multilingual" && index == 50256 {
                assert_eq!(token, "=");
            } else {
                STANDARD.decode_vec(token, &mut bytes).unwrap();
            }
            offsets.push(bytes.len());
        }
        assert_eq!(offsets.len(), count + 1, "{path}");
        // A compact index for BPE. Sorting at build time keeps the table
        // file-backed and avoids allocating a rank map for every server.
        let mut sorted: Vec<u16> = (0..u16::try_from(count).unwrap()).collect();
        sorted.sort_unstable_by_key(|&id| {
            let i = usize::from(id);
            &bytes[offsets[i]..offsets[i + 1]]
        });
        let index: Vec<_> = sorted.into_iter().flat_map(u16::to_le_bytes).collect();
        let offsets: Vec<_> = offsets
            .into_iter()
            .flat_map(|i| u32::try_from(i).unwrap().to_le_bytes())
            .collect();
        fs::write(out.join(format!("{name}.index")), index).unwrap();
        fs::write(out.join(format!("{name}.offsets")), offsets).unwrap();
        fs::write(out.join(format!("{name}.bytes")), bytes).unwrap();
    }
}
