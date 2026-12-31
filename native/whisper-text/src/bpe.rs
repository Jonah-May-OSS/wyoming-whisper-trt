//! Whisper uses the GPT-2 pre-tokenization expression followed by byte pair
//! encoding of each piece. A merge never crosses a piece boundary.
use crate::Vocabulary;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use unicode_general_category::{get_general_category, GeneralCategory::*};

#[derive(PartialEq, Eq)]
enum Class {
    Letter,
    Number,
    Space,
    Other,
}

fn class(c: char) -> Class {
    match get_general_category(c) {
        LowercaseLetter | ModifierLetter | OtherLetter | TitlecaseLetter | UppercaseLetter => {
            Class::Letter
        }
        DecimalNumber | LetterNumber | OtherNumber => Class::Number,
        _ if c.is_whitespace() => Class::Space,
        _ => Class::Other,
    }
}

// Equivalent to the ordered alternatives of get_encoding's pat_str. The
// negative lookahead in \s+(?!\S) leaves one whitespace character behind
// before a non-space. Only a literal space can prefix the next piece.
fn first_piece(text: &str) -> usize {
    if text.starts_with('\'') {
        for suffix in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
            if text.starts_with(suffix) {
                return suffix.len();
            }
        }
    }
    let mut chars = text.char_indices().peekable();
    let (_, mut first) = chars.next().unwrap();
    if first == ' ' && chars.peek().is_some_and(|(_, c)| !c.is_whitespace()) {
        first = chars.next().unwrap().1;
    }
    let group = class(first);
    let mut last = 0;
    for (i, c) in chars {
        if class(c) != group {
            return if group == Class::Space && last > 0 {
                last
            } else {
                i
            };
        }
        last = i;
    }
    text.len()
}

impl Vocabulary {
    fn rank(self, bytes: &[u8]) -> Option<u32> {
        let mut lo = 0;
        let mut hi = self.index.len() / 2;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let i = mid * 2;
            let id = u16::from_le_bytes([self.index[i], self.index[i + 1]]) as u32;
            match self.bytes[self.offset(id)..self.offset(id + 1)].cmp(bytes) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Some(id),
            }
        }
        None
    }

    pub(super) fn encode_piecewise(self, mut text: &str, ids: &mut Vec<u32>) {
        while !text.is_empty() {
            let (piece, tail) = text.split_at(first_piece(text));
            self.merge(piece.as_bytes(), ids);
            text = tail;
        }
    }

    fn merge(self, bytes: &[u8], ids: &mut Vec<u32>) {
        if let Some(id) = self.rank(bytes) {
            ids.push(id);
            return;
        }
        // Each byte starts as a token. Store the live boundaries in a linked
        // list, merging the lowest rank first and breaking ties left-to-right.
        // This avoids quadratic rescans for long unbroken input.
        let n = bytes.len();
        let mut next: Vec<_> = (1..=n).collect();
        let mut prev: Vec<_> = (0..=n).map(|i| i.saturating_sub(1)).collect();
        let mut queue = BinaryHeap::new();
        let offer = |queue: &mut BinaryHeap<_>, start: usize, middle: usize, end: usize| {
            if let Some(rank) = self.rank(&bytes[start..end]) {
                queue.push(Reverse((rank, start, middle, end)));
            }
        };
        for i in 1..n {
            offer(&mut queue, i - 1, i, i + 1);
        }
        while let Some(Reverse((_, start, middle, end))) = queue.pop() {
            // A neighboring merge may already have invalidated this pair.
            if next[start] != middle || next[middle] != end {
                continue;
            }
            next[middle] = 0;
            next[start] = end;
            prev[end] = start;
            if start > 0 {
                offer(&mut queue, prev[start], start, end);
            }
            if end < n {
                offer(&mut queue, start, end, next[end]);
            }
        }
        let mut i = 0;
        while i < n {
            ids.push(
                self.rank(&bytes[i..next[i]])
                    .expect("every byte and accepted merge has a rank"),
            );
            i = next[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ENGLISH, MULTILINGUAL};

    #[test]
    fn gpt2_boundaries() {
        let mut text = "I'm   happy!\n  水²٣👍\t\n";
        for piece in [
            "I", "'m", "  ", " happy", "!", "\n ", " 水", "²٣", "👍", "\t\n",
        ] {
            let (head, tail) = text.split_at(first_piece(text));
            assert_eq!(head, piece);
            text = tail;
        }
        assert!(text.is_empty());
    }

    #[test]
    fn index_covers_every_rank() {
        for vocab in [ENGLISH, MULTILINGUAL] {
            for id in 0..vocab.eot() {
                let bytes = &vocab.bytes[vocab.offset(id)..vocab.offset(id + 1)];
                assert_eq!(vocab.rank(bytes), Some(id));
            }
        }
    }
}
