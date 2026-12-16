//! Read one JSON array of token IDs per line and return one JSON string.
use std::io::{self, BufRead};
use whisper_text::{Tokenizer, ENGLISH, MULTILINGUAL};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Also exercise the production prompt encoder in the CPU parity check.
    if std::env::args().nth(1).as_deref() == Some("--prompt") {
        let size = std::env::args()
            .nth(2)
            .ok_or("missing vocabulary size")?
            .parse()?;
        let tokenizer = Tokenizer::new(size)?;
        for line in io::stdin().lock().lines() {
            let (language, text, max_len): (String, Option<String>, usize) =
                serde_json::from_str(&line?)?;
            let prompt = tokenizer.prompt(&language, text.as_deref(), max_len).ok();
            println!("{}", serde_json::to_string(&prompt)?);
        }
        return Ok(());
    }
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
