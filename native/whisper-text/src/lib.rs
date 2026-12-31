//! Whisper output decoding and initial-prompt encoding with static rank tables.
mod bpe;
mod languages;
mod timestamps;
mod tokenizer;
pub use timestamps::{language_code, Segment};
pub use tokenizer::Tokenizer;

#[derive(Clone, Copy, Debug)]
pub struct Vocabulary {
    offsets: &'static [u8],
    bytes: &'static [u8],
    index: &'static [u8],
}

pub const ENGLISH: Vocabulary = Vocabulary {
    offsets: include_bytes!(concat!(env!("OUT_DIR"), "/gpt2.offsets")),
    bytes: include_bytes!(concat!(env!("OUT_DIR"), "/gpt2.bytes")),
    index: include_bytes!(concat!(env!("OUT_DIR"), "/gpt2.index")),
};
pub const MULTILINGUAL: Vocabulary = Vocabulary {
    offsets: include_bytes!(concat!(env!("OUT_DIR"), "/multilingual.offsets")),
    bytes: include_bytes!(concat!(env!("OUT_DIR"), "/multilingual.bytes")),
    index: include_bytes!(concat!(env!("OUT_DIR"), "/multilingual.index")),
};

impl Vocabulary {
    /// The first special token. All later IDs are also excluded from transcripts.
    pub fn eot(self) -> u32 {
        (self.offsets.len() / 4 - 1) as u32
    }

    fn offset(self, id: u32) -> usize {
        let i = id as usize * 4;
        u32::from_le_bytes(self.offsets[i..i + 4].try_into().unwrap()) as usize
    }

    /// Match WhisperTRT._decode_tokens, including Python's extra strip characters.
    pub fn decode(self, tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in tokens {
            if id < self.eot() {
                bytes.extend_from_slice(&self.bytes[self.offset(id)..self.offset(id + 1)]);
            }
        }
        // A Unicode character can span tokens. Replace invalid sequences only
        // after joining, including an incomplete suffix during streaming.
        String::from_utf8_lossy(&bytes)
            .trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
            .to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_ids_and_empty_rank() {
        assert_eq!(ENGLISH.eot(), 50256);
        assert_eq!(MULTILINGUAL.eot(), 50257);
        for vocab in [ENGLISH, MULTILINGUAL] {
            assert_eq!(vocab.decode(&[]), "");
            assert_eq!(vocab.decode(&[50256, 50257, u32::MAX]), "");
            assert_eq!(vocab.decode(&[220, 32, vocab.eot(), 33, 220]), "AB");
        }
    }

    #[test]
    fn utf8_across_tokens() {
        for vocab in [ENGLISH, MULTILINGUAL] {
            assert_eq!(vocab.decode(&[127]), "\u{fffd}");
            assert_eq!(vocab.decode(&[127, 102]), "\u{e9}");
        }
    }
}
