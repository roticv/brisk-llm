//! UTF-8 decoding and the Unicode character classes the pre-tokenizers use
//! (ported from src/unicode.cpp).

#[rustfmt::skip]
#[path = "unicode_tables.rs"]
mod unicode_tables;

use unicode_tables::{LETTER_RANGES, MARK_RANGES, NUMBER_RANGES, PUNCTUATION_RANGES, SYMBOL_RANGES};

/// A decoded UTF-8 sequence. Invalid bytes decode one at a time with
/// `valid == false` (and `value` the byte), so the original bytes can always
/// be recovered from `offset` and `length`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Codepoint {
    pub value: u32,
    /// Byte offset into the source text.
    pub offset: u32,
    /// Bytes consumed, 1 to 4.
    pub length: u8,
    pub valid: bool,
}

impl Codepoint {
    /// The value, or U+FFFD for an invalid byte (classifies as a symbol).
    #[inline]
    pub fn or_replacement(&self) -> u32 {
        if self.valid { self.value } else { 0xFFFD }
    }
}

#[inline]
fn is_continuation(byte: u8) -> bool {
    byte & 0xC0 == 0x80
}

/// Decodes the sequence starting at `text[i]` (`i` in bounds). An invalid
/// sequence (overlong, a surrogate, beyond U+10FFFF, truncated or a stray
/// byte) decodes as its first byte alone, with `valid == false`.
#[inline]
pub fn decode_at(text: &[u8], i: usize) -> Codepoint {
    let b0 = text[i];
    if b0 < 0x80 {
        return Codepoint {
            value: b0.into(),
            offset: i as u32,
            length: 1,
            valid: true,
        };
    }
    let (length, mut value, min_value) = if b0 & 0xE0 == 0xC0 {
        (2usize, u32::from(b0 & 0x1F), 0x80)
    } else if b0 & 0xF0 == 0xE0 {
        (3, u32::from(b0 & 0x0F), 0x800)
    } else if b0 & 0xF8 == 0xF0 {
        (4, u32::from(b0 & 0x07), 0x10000)
    } else {
        (1, u32::from(b0), 0)
    };
    let mut valid = length > 1 && i + length <= text.len();
    let mut k = 1;
    while valid && k < length {
        let b = text[i + k];
        valid = is_continuation(b);
        value = (value << 6) | u32::from(b & 0x3F);
        k += 1;
    }
    valid = valid && value >= min_value && value <= 0x10FFFF && !(0xD800..=0xDFFF).contains(&value);
    if valid {
        Codepoint {
            value,
            offset: i as u32,
            length: length as u8,
            valid: true,
        }
    } else {
        Codepoint {
            value: b0.into(),
            offset: i as u32,
            length: 1,
            valid: false,
        }
    }
}

/// Decodes all of `text` (see `decode_at`). Offsets are u32, so `text` must
/// be shorter than 4 GiB.
pub fn decode_utf8(text: &[u8]) -> Vec<Codepoint> {
    let mut out = Vec::with_capacity(text.len());
    let mut i = 0usize;
    while i < text.len() {
        let cp = decode_at(text, i);
        i += usize::from(cp.length);
        out.push(cp);
    }
    out
}

/// Appends `cp` as UTF-8 (no validation, as the C++ original).
pub fn append_utf8(cp: u32, out: &mut Vec<u8>) {
    if cp < 0x80 {
        out.push(cp as u8);
    } else if cp < 0x800 {
        out.extend_from_slice(&[(0xC0 | (cp >> 6)) as u8, (0x80 | (cp & 0x3F)) as u8]);
    } else if cp < 0x10000 {
        out.extend_from_slice(&[
            (0xE0 | (cp >> 12)) as u8,
            (0x80 | ((cp >> 6) & 0x3F)) as u8,
            (0x80 | (cp & 0x3F)) as u8,
        ]);
    } else {
        out.extend_from_slice(&[
            (0xF0 | (cp >> 18)) as u8,
            (0x80 | ((cp >> 12) & 0x3F)) as u8,
            (0x80 | ((cp >> 6) & 0x3F)) as u8,
            (0x80 | (cp & 0x3F)) as u8,
        ]);
    }
}

fn in_ranges(table: &[(u32, u32)], cp: u32) -> bool {
    // The first range starting after cp; the one before it is the candidate.
    let after = table.partition_point(|&(first, _)| first <= cp);
    after > 0 && cp <= table[after - 1].1
}

/// General category L*.
#[inline]
pub fn is_letter(cp: u32) -> bool {
    if cp < 0x80 {
        return matches!(cp, 0x41..=0x5A | 0x61..=0x7A);
    }
    in_ranges(LETTER_RANGES, cp)
}

/// General category N*.
#[inline]
pub fn is_number(cp: u32) -> bool {
    if cp < 0x80 {
        return matches!(cp, 0x30..=0x39);
    }
    in_ranges(NUMBER_RANGES, cp)
}

/// The Unicode White_Space property.
#[inline]
pub fn is_whitespace(cp: u32) -> bool {
    (0x09..=0x0D).contains(&cp)
        || cp == 0x20
        || cp == 0x85
        || cp == 0xA0
        || cp == 0x1680
        || (0x2000..=0x200A).contains(&cp)
        || cp == 0x2028
        || cp == 0x2029
        || cp == 0x202F
        || cp == 0x205F
        || cp == 0x3000
}

/// General category P*.
pub fn is_punctuation(cp: u32) -> bool {
    in_ranges(PUNCTUATION_RANGES, cp)
}

/// General category S*.
pub fn is_symbol(cp: u32) -> bool {
    in_ranges(SYMBOL_RANGES, cp)
}

/// General category M*.
pub fn is_mark(cp: u32) -> bool {
    in_ranges(MARK_RANGES, cp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_valid_and_invalid_sequences() {
        let cps = decode_utf8("aé你😀".as_bytes());
        let values: Vec<u32> = cps.iter().map(|c| c.value).collect();
        assert_eq!(values, vec![0x61, 0xE9, 0x4F60, 0x1F600]);
        assert!(cps.iter().all(|c| c.valid));
        assert_eq!(cps.iter().map(|c| c.offset).collect::<Vec<_>>(), vec![0, 1, 3, 6]);

        // An overlong encoding, a surrogate, a truncated sequence, a stray continuation.
        for bad in [
            &b"\xC0\xAF"[..],
            b"\xED\xA0\x80",
            b"\xE4\xBD",
            b"\x80",
            b"\xF8\x88\x80\x80\x80",
        ] {
            let cps = decode_utf8(bad);
            assert_eq!(cps.len(), bad.len());
            assert!(cps.iter().all(|c| !c.valid && c.length == 1));
            assert_eq!(cps.iter().map(|c| c.value as u8).collect::<Vec<_>>(), bad);
        }
        // Beyond U+10FFFF.
        assert!(!decode_utf8(b"\xF4\x90\x80\x80")[0].valid);
        assert!(decode_utf8(b"\xF4\x8F\xBF\xBF")[0].valid);
    }

    #[test]
    fn append_round_trips() {
        for cp in [0x24, 0xA2, 0x20AC, 0x10348, 0x10FFFF] {
            let mut out = Vec::new();
            append_utf8(cp, &mut out);
            assert_eq!(out, char::from_u32(cp).unwrap().to_string().into_bytes());
        }
    }

    #[test]
    fn classifies() {
        assert!(is_letter('a' as u32) && is_letter('Z' as u32) && is_letter('é' as u32) && is_letter('你' as u32));
        assert!(!is_letter('1' as u32) && !is_letter(' ' as u32) && !is_letter(0x301));
        assert!(is_number('7' as u32) && is_number('½' as u32) && is_number('Ⅷ' as u32) && is_number(0x661));
        assert!(is_whitespace(0xA0) && is_whitespace(0x3000) && !is_whitespace(0x200B));
        assert!(is_mark(0x301) && is_punctuation(',' as u32) && is_symbol('+' as u32) && is_symbol(0xFFFD));
        assert!(!is_letter(0x10FFFF) && !is_number(0));
    }
}
