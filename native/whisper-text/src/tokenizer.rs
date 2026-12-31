use crate::{languages, Vocabulary, ENGLISH, MULTILINGUAL};

/// The vocabulary size recorded in the checkpoint determines both the BPE
/// ranks and the location of the special tokens following the language IDs.
#[derive(Clone, Copy, Debug)]
pub struct Tokenizer {
    vocab: Vocabulary,
    num_languages: usize,
}

impl Tokenizer {
    pub fn new(n_vocab: usize) -> Result<Self, String> {
        let (vocab, num_languages) = match n_vocab {
            51864 => (ENGLISH, 99),
            51865 => (MULTILINGUAL, 99),
            51866 => (MULTILINGUAL, 100),
            _ => return Err(format!("unsupported Whisper vocabulary size {n_vocab}")),
        };
        Ok(Self {
            vocab,
            num_languages,
        })
    }

    pub fn is_english_only(&self) -> bool {
        self.eot() == ENGLISH.eot()
    }

    pub fn languages(&self) -> &'static [&'static str] {
        &languages::CODES[..self.num_languages]
    }
    pub fn eot(&self) -> u32 {
        self.vocab.eot()
    }
    fn translate(&self) -> u32 {
        self.eot() + 2 + self.num_languages as u32
    }
    pub fn no_speech(&self) -> u32 {
        self.translate() + 4
    }
    pub fn decode(&self, tokens: &[u32]) -> String {
        self.vocab.decode(tokens)
    }

    fn special(&self, name: &str) -> Option<u32> {
        Some(match name {
            "endoftext" => self.eot(),
            "startoftranscript" => self.eot() + 1,
            "translate" => self.translate(),
            "transcribe" => self.translate() + 1,
            "startoflm" => self.translate() + 2,
            "startofprev" => self.translate() + 3,
            "nospeech" => self.no_speech(),
            "notimestamps" => self.no_speech() + 1,
            _ if name.contains('.') => self.no_speech() + 2 + timestamp(name)?,
            _ => self.eot() + 2 + self.languages().iter().position(|&code| code == name)? as u32,
        })
    }

    /// Match tiktoken's default policy for user prompts. Only the trusted
    /// decoder prefix may contain a recognized marker.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        self.encode_into(text, false, &mut ids)?;
        Ok(ids)
    }

    fn encode_into(&self, mut text: &str, allowed: bool, ids: &mut Vec<u32>) -> Result<(), String> {
        let mut plain = 0;
        for (i, _) in text.match_indices("<|") {
            if i < plain {
                continue;
            }
            let tail = &text[i + 2..];
            // Bound the scan even when a prompt contains many unmatched openers.
            let Some(end) = tail
                .as_bytes()
                .windows(2)
                .take("startoftranscript".len() + 1)
                .position(|pair| pair == b"|>")
            else {
                continue;
            };
            let Some(token) = self.special(&tail[..end]) else {
                continue;
            };
            if !allowed {
                return Err(format!(
                    "disallowed special token <|{}|> in initial prompt",
                    &tail[..end]
                ));
            }
            self.vocab.encode_piecewise(&text[plain..i], ids);
            ids.push(token);
            plain = i + end + 4;
        }
        text = &text[plain..];
        self.vocab.encode_piecewise(text, ids);
        Ok(())
    }

    /// Build the decoder prefix. max_len includes the extra
    /// position reserved by the decoder (n_text_ctx + 1).
    pub fn prompt(
        &self,
        language: &str,
        initial_prompt: Option<&str>,
        max_len: usize,
    ) -> Result<Vec<u32>, String> {
        let mut ids = self.timed_prompt(language)?;
        if self.is_english_only() {
            // These checkpoints don't need the task token here, but released
            // transcripts depend on it.
            ids.push(self.translate() + 1);
        }
        ids.push(self.no_speech() + 1);
        if let Some(text) = initial_prompt {
            let prompt = self.encode(text)?;
            let limit = max_len.saturating_sub(ids.len()) / 2;
            ids.extend_from_slice(&prompt[prompt.len().saturating_sub(limit)..]);
        }
        Ok(ids)
    }

    /// Build the decoder prefix that lets the model predict timestamps.
    pub fn timed_prompt(&self, language: &str) -> Result<Vec<u32>, String> {
        let mut ids = Vec::with_capacity(4);
        ids.push(self.eot() + 1);
        // English-only checkpoints use the same prefix for all client hints.
        // They were trained without language and task tokens. Adding either
        // one here makes them end the transcript at once.
        if self.is_english_only() {
            return Ok(ids);
        }
        let lower = language.to_lowercase();
        if lower != "auto" {
            let code = languages::code(&lower);
            // For language tags outside the checkpoint's vocabulary, tiktoken
            // encodes the literal spelling using ordinary BPE.
            self.encode_into(&format!("<|{code}|>"), true, &mut ids)?;
        }
        ids.push(self.translate() + 1);
        Ok(ids)
    }
}

// Only canonical spellings 0.00, 0.02, ... 30.00 are special.
fn timestamp(name: &str) -> Option<u32> {
    let (whole, frac) = name.split_once('.')?;
    if !matches!(whole.len(), 1 | 2)
        || (whole.len() == 2 && whole.starts_with('0'))
        || frac.len() != 2
        || !whole
            .bytes()
            .chain(frac.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let cs = whole.parse::<u32>().ok()? * 100 + frac.parse::<u32>().ok()?;
    (cs <= 3000 && cs.is_multiple_of(2)).then_some(cs / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_hints_only_affect_multilingual_checkpoints() {
        let en = Tokenizer::new(51864).unwrap();
        for hint in ["en", "EN", "English", "en-US", "fr", ""] {
            assert_eq!(
                en.prompt(hint, Some("Hello world"), 5).unwrap(),
                en.prompt("auto", Some("Hello world"), 5).unwrap(),
                "{hint}"
            );
        }
        for (size, transcribe) in [(51865, 50359), (51866, 50360)] {
            let model = Tokenizer::new(size).unwrap();
            assert_eq!(
                model.prompt("en", None, 449).unwrap(),
                [50258, 50259, transcribe, transcribe + 4]
            );
            assert_eq!(
                model.prompt("auto", None, 449).unwrap(),
                [50258, transcribe, transcribe + 4]
            );
        }
    }

    #[test]
    fn prefixes_and_context_limit() {
        let en = Tokenizer::new(51864).unwrap();
        assert_eq!(
            en.prompt("English", None, 449).unwrap(),
            [50257, 50358, 50362]
        );
        assert_eq!(
            en.prompt("AUTO", Some("Hello world"), 5).unwrap(),
            [50257, 50358, 50362, 995]
        );
        assert_eq!(
            en.prompt("en", Some("abc"), 4).unwrap(),
            [50257, 50358, 50362]
        );
        let v3 = Tokenizer::new(51866).unwrap();
        assert_eq!(
            v3.prompt("cantonese", None, 449).unwrap(),
            [50258, 50358, 50360, 50364]
        );
        assert_eq!(
            v3.prompt("mandarin", None, 449).unwrap(),
            v3.prompt("zh", None, 449).unwrap()
        );
        assert!(Tokenizer::new(0).is_err());
    }

    #[test]
    fn recognized_markers_are_reserved() {
        let old = Tokenizer::new(51865).unwrap();
        let new = Tokenizer::new(51866).unwrap();
        for s in [
            "x<|en|>",
            "<|nospeech|>",
            "<|startoftranscript|>",
            "<|30.00|>",
            "<|0.02|>",
            "<|<|de|>",
        ] {
            assert!(old.encode(s).is_err(), "{s}");
        }
        for s in [
            "<|yue|>",
            "<|30.02|>",
            "<|0.01|>",
            "<|01.00|>",
            "<|x|>",
            "<|.00|>",
        ] {
            assert_eq!(old.decode(&old.encode(s).unwrap()), s);
        }
        assert!(new.encode("<|yue|>").is_err());
        assert_eq!(old.no_speech(), 50362);
        assert_eq!(new.no_speech(), 50363);
    }
}
