//! Whisper's timestamp decoding rules and the segments they delimit.
use crate::{languages, Tokenizer};

/// Seconds represented by one timestamp token.
const STEP: f64 = 0.02;
/// The last timestamp token, 30.00 seconds.
const LAST: u32 = 1500;
/// The first segment starts within one second, as in OpenAI's decoder.
const MAX_INITIAL: u32 = 50;

#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// The code for a language hint. "auto" stays as it is.
pub fn language_code(hint: &str) -> String {
    languages::code(&hint.to_lowercase()).to_owned()
}

impl Tokenizer {
    /// The `<|0.00|>` token.
    fn timestamps(&self) -> u32 {
        self.no_speech() + 2
    }

    /// Choose the most likely token that keeps timestamps paired and in order.
    pub fn next_timed(&self, logits: &[f32], tokens: &[u32]) -> u32 {
        let (eot, zero) = (self.eot(), self.timestamps());
        let timed = |id: Option<&u32>| id.is_some_and(|&id| id >= zero);
        let last = timed(tokens.last());
        // A segment is open after a timestamp that does not directly follow another.
        let closing = last && tokens.len() > 1 && !timed(tokens.get(tokens.len() - 2));

        let text = if tokens.is_empty() {
            0..0
        } else if closing {
            eot..eot + 1
        } else {
            0..eot + 1
        };
        let stamps = if tokens.is_empty() {
            zero..zero + MAX_INITIAL + 1
        } else if last && !closing {
            zero..zero
        } else {
            let previous = tokens.iter().rev().find(|&&id| id >= zero);
            // The next segment may start where this one ended, but not end where it started.
            let from = previous.map_or(zero, |&id| id + u32::from(!closing));
            from..zero + LAST + 1
        };

        let best = |ids: std::ops::Range<u32>| {
            ids.filter_map(|id| Some((id, *logits.get(id as usize)?)))
                .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
        };
        match (best(text), best(stamps.clone())) {
            (Some((word, score)), Some((stamp, peak))) => {
                // Timestamps win when their combined probability exceeds the best word.
                let sum: f64 = stamps
                    .filter_map(|id| logits.get(id as usize))
                    .map(|&v| f64::from(v - peak).exp())
                    .sum();
                if f64::from(peak) + sum.ln() > f64::from(score) {
                    stamp
                } else {
                    word
                }
            }
            (Some((id, _)), None) | (None, Some((id, _))) => id,
            (None, None) => eot,
        }
    }

    /// The most likely language, from the logits that follow the start token.
    pub fn detect_language(&self, logits: &[f32]) -> Option<&'static str> {
        if self.is_english_only() {
            return Some("en");
        }
        let first = self.eot() as usize + 2;
        self.languages()
            .iter()
            .zip(logits.get(first..)?)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(&code, _)| code)
    }

    /// Split decoded tokens at their timestamps. An unfinished segment ends with the audio.
    /// Also returns the text of all segments, spaced as the model wrote it.
    pub fn segments(&self, tokens: &[u32], duration: f64) -> (String, Vec<Segment>) {
        let zero = self.timestamps();
        let mut spoken = vec![];
        let (mut result, mut words, mut start) = (vec![], vec![], 0.0);
        let mut close = |start: f64, end: f64, words: &mut Vec<u32>| {
            let text = self.decode(words);
            let end = end.min(duration);
            // Text that starts in the padding after the audio was not spoken.
            if !text.is_empty() && start < end {
                spoken.extend_from_slice(words);
                result.push(Segment { start, end, text });
            }
            words.clear();
        };
        for &id in tokens {
            if id < zero {
                words.push(id);
                continue;
            }
            let time = (f64::from(id - zero) * STEP * 100.0).round() / 100.0;
            if !words.is_empty() {
                close(start, time, &mut words);
            }
            start = time;
        }
        close(start, duration, &mut words);
        (self.decode(&spoken), result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EOT: u32 = 50257;
    const ZERO: u32 = 50364;

    fn model() -> Tokenizer {
        Tokenizer::new(51865).unwrap()
    }

    fn next(tokens: &[u32], scores: &[(u32, f32)]) -> u32 {
        let mut logits = vec![-50.0; 51865];
        for &(id, score) in scores {
            logits[id as usize] = score;
        }
        model().next_timed(&logits, tokens)
    }

    #[test]
    fn first_token_is_an_early_timestamp() {
        let scores = [(32, 9.0), (EOT, 9.0), (ZERO + 51, 8.0), (ZERO + 50, 1.0)];
        assert_eq!(next(&[], &scores), ZERO + 50);
    }

    #[test]
    fn timestamps_are_paired_and_increase() {
        // An opening timestamp needs text.
        assert_eq!(next(&[ZERO], &[(ZERO + 9, 9.0), (32, 1.0)]), 32);
        assert_eq!(
            next(
                &[ZERO, 32, ZERO + 9, ZERO + 9],
                &[(ZERO + 10, 9.0), (33, 1.0)]
            ),
            33
        );
        // A closing timestamp needs another timestamp or the end.
        let closed = [ZERO, 32, ZERO + 9];
        assert_eq!(next(&closed, &[(33, 9.0), (ZERO + 9, 1.0)]), ZERO + 9);
        assert_eq!(
            next(&closed, &[(33, 9.0), (ZERO + 8, 8.0), (EOT, 1.0)]),
            EOT
        );
        // A segment cannot end at or before its start.
        let open = [ZERO + 5, 32];
        assert_eq!(next(&open, &[(ZERO + 5, 9.0), (ZERO + 6, 1.0)]), ZERO + 6);
    }

    #[test]
    fn combined_timestamp_probability_beats_one_word() {
        let open = [ZERO, 32];
        assert_eq!(next(&open, &[(33, 1.5), (ZERO + 7, 1.0)]), 33);
        let split = [(33, 1.5), (ZERO + 7, 1.0), (ZERO + 8, 0.9)];
        assert_eq!(next(&open, &split), ZERO + 7);
    }

    #[test]
    fn control_tokens_are_never_chosen() {
        let control: Vec<_> = (EOT + 1..ZERO).map(|id| (id, 9.0)).collect();
        for tokens in [&[][..], &[ZERO], &[ZERO, 32], &[ZERO, 32, ZERO + 1]] {
            let id = next(tokens, &control);
            assert!(id <= EOT || id >= ZERO, "{tokens:?} {id}");
        }
    }

    #[test]
    fn segments_follow_timestamps_and_stay_inside_the_audio() {
        let segment = |start, end, text: &str| Segment {
            start,
            end,
            text: text.into(),
        };
        let tokens = [ZERO + 7, 32, ZERO + 57, ZERO + 60, 33, ZERO + 150];
        assert_eq!(
            model().segments(&tokens, 2.5),
            (
                // The model wrote no space, as in Chinese, so none is added.
                "AB".to_owned(),
                vec![segment(0.14, 1.14, "A"), segment(1.2, 2.5, "B")]
            )
        );
        assert_eq!(
            model().segments(&[ZERO, 32], 4.0),
            ("A".to_owned(), vec![segment(0.0, 4.0, "A")])
        );
        let nothing = (String::new(), vec![]);
        assert_eq!(
            model().segments(&[ZERO + 200, 32, ZERO + 250], 4.0),
            nothing
        );
        assert_eq!(model().segments(&[ZERO, ZERO + 9], 4.0), nothing);
    }

    #[test]
    fn language_comes_from_the_start_logits() {
        let mut logits = vec![0.0; 51865];
        logits[32] = 9.0;
        logits[50265] = 5.0;
        assert_eq!(model().detect_language(&logits), Some("fr"));
        let english = Tokenizer::new(51864).unwrap();
        assert_eq!(english.detect_language(&logits), Some("en"));
    }

    #[test]
    fn timed_prefix_omits_only_the_notimestamps_marker() {
        for size in [51865, 51866] {
            let model = Tokenizer::new(size).unwrap();
            for language in ["auto", "fr"] {
                let mut plain = model.prompt(language, None, 449).unwrap();
                assert_eq!(plain.pop(), Some(model.no_speech() + 1));
                assert_eq!(model.timed_prompt(language).unwrap(), plain);
            }
        }
    }

    #[test]
    fn english_only_timed_prefix_is_just_the_start_token() {
        let model = Tokenizer::new(51864).unwrap();
        for language in ["auto", "en", "fr"] {
            assert_eq!(model.timed_prompt(language).unwrap(), [model.eot() + 1]);
        }
    }
}
