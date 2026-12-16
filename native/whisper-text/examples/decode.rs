//! Read one JSON array of token IDs per line and return one JSON string.
use std::io::{self, BufRead};
use whisper_text::{ENGLISH, MULTILINGUAL};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let vocab = match std::env::args().nth(1).as_deref() {
        Some("gpt2") => ENGLISH,
        Some("multilingual") => MULTILINGUAL,
        _ => return Err("expected gpt2 or multilingual".into()),
    };
    for line in io::stdin().lock().lines() {
        let ids: Vec<u32> = serde_json::from_str(&line?)?;
        println!("{}", serde_json::to_string(&vocab.decode(&ids))?);
    }
    Ok(())
}
