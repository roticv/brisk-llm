//! Tokenizers for GGUF files (ported from src/tokenizer.cpp): byte-level BPE
//! (tokenizer.ggml.model == "gpt2" with one of the pre-tokenizers below:
//! Qwen2/2.5/3/3.5/4, Llama 3, BitNet, SmolLM, LFM2, Phi-4, DeepSeek-R1
//! distills), SentencePiece (model == "llama": Gemma 3, Mistral), which merges
//! adjacent pieces by vocabulary score with byte fallback as llama.cpp does,
//! and Gemma 4's raw BPE (model == "gemma4").

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use crate::gguf::Gguf;
use crate::unicode::{Codepoint, decode_at, decode_utf8, is_letter, is_mark, is_number, is_whitespace};

pub type Token = i32;

/// Which pre-tokenizer regex a vocabulary was built with (numbered as the C++
/// `brisk::PreTokenizer`). Qwen2 and Llama3 are llama.cpp's hand-written
/// matchers for those models' regexes, which differ only in how digits are
/// grouped (one per word, or up to three); Gpt2 is the original GPT-2
/// pattern; SmolLM is Gpt2 after every digit has been cut into its own piece;
/// Gpt4o is o200k's pattern; Qwen35 is Llama 3's pattern with marks as letters
/// and single digits.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    Qwen2 = 0,
    Llama3 = 1,
    Gpt2 = 2,
    SmolLM = 3,
    Gpt4o = 4,
    Qwen35 = 5,
}

impl PreTokenizer {
    pub fn from_u32(v: u32) -> Option<PreTokenizer> {
        Some(match v {
            0 => PreTokenizer::Qwen2,
            1 => PreTokenizer::Llama3,
            2 => PreTokenizer::Gpt2,
            3 => PreTokenizer::SmolLM,
            4 => PreTokenizer::Gpt4o,
            5 => PreTokenizer::Qwen35,
            _ => return None,
        })
    }
}

// ---- a fast hasher for the vocabulary maps (FxHash with a finalizer) ----

#[derive(Default, Clone, Copy)]
struct FastHasher {
    hash: u64,
}

impl FastHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.add(u64::from_le_bytes(chunk.try_into().expect("8 bytes")));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut word = [0u8; 8];
            word[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(word));
        }
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.add(v);
    }

    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        // Mix the high bits down: the table index comes from the low ones.
        let mut h = self.hash;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^ (h >> 33)
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

// ---- pre-tokenization ----

const OUT_OF_RANGE: u32 = 0xFFFF_FFFF;
const LETTER: u8 = 1;
const NUMBER: u8 = 2;
const SPACE: u8 = 4;
const MARK: u8 = 8; // set only where marks count (Qwen3.5, GPT-4o)

/// The text's characters with their classes, computed once.
struct Chars<'a> {
    text: &'a [u8],
    cps: Vec<Codepoint>,
    flags: Vec<u8>,
}

impl<'a> Chars<'a> {
    fn new(text: &'a [u8], marks: bool) -> Chars<'a> {
        let cps = decode_utf8(text);
        let flags = cps
            .iter()
            .map(|c| {
                // Invalid bytes classify as U+FFFD (a symbol) but keep their original bytes.
                let cp = c.or_replacement();
                let mut f = 0;
                if is_letter(cp) {
                    f |= LETTER;
                }
                if is_number(cp) {
                    f |= NUMBER;
                }
                if is_whitespace(cp) {
                    f |= SPACE;
                }
                if marks && cp >= 0x300 && is_mark(cp) {
                    f |= MARK;
                }
                f
            })
            .collect();
        Chars { text, cps, flags }
    }

    #[inline]
    fn n(&self) -> usize {
        self.cps.len()
    }

    #[inline]
    fn cp(&self, pos: usize) -> u32 {
        match self.cps.get(pos) {
            Some(c) => c.or_replacement(),
            None => OUT_OF_RANGE,
        }
    }

    #[inline]
    fn flags(&self, pos: usize) -> u8 {
        self.flags.get(pos).copied().unwrap_or(0)
    }

    #[inline]
    fn has(&self, pos: usize, class: u8) -> bool {
        self.flags(pos) & class != 0
    }

    /// Present, and not a letter, number, whitespace (or a counted mark).
    #[inline]
    fn other(&self, pos: usize) -> bool {
        pos < self.n() && self.flags[pos] & (LETTER | NUMBER | SPACE | MARK) == 0
    }

    fn emit(&self, words: &mut Vec<&'a [u8]>, begin: usize, end: usize) {
        let from = self.cps[begin].offset as usize;
        let to = if end < self.n() {
            self.cps[end].offset as usize
        } else {
            self.text.len()
        };
        words.push(&self.text[from..to]);
    }
}

#[inline]
fn ascii_lower(cp: u32) -> u32 {
    if (u32::from(b'A')..=u32::from(b'Z')).contains(&cp) {
        cp + 32
    } else {
        cp
    }
}

#[inline]
fn is_newline(cp: u32) -> bool {
    cp == u32::from(b'\r') || cp == u32::from(b'\n')
}

const QUOTE: u32 = b'\'' as u32;
const SPACE_CP: u32 = b' ' as u32;

/// The length of a contraction ('s 't 're 've 'm 'll 'd) at `pos`, or 0; the
/// letters compared after `fold`.
fn contraction(c: &Chars, pos: usize, fold: impl Fn(u32) -> u32) -> usize {
    if pos >= c.n() || c.cp(pos) != QUOTE || pos + 1 >= c.n() {
        return 0;
    }
    let next = fold(c.cp(pos + 1));
    if b"stmd".iter().any(|&b| next == u32::from(b)) {
        return 2;
    }
    if pos + 2 < c.n() {
        let after = fold(c.cp(pos + 2));
        let pair = |a: u8, b: u8| next == u32::from(a) && after == u32::from(b);
        if pair(b'r', b'e') || pair(b'v', b'e') || pair(b'l', b'l') {
            return 3;
        }
    }
    0
}

/// GPT-2's pattern, as llama.cpp's unicode_regex_split_custom_gpt2 matches it:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn pretokenize_gpt2(text: &[u8]) -> Vec<&[u8]> {
    let c = Chars::new(text, false);
    let n = c.n();
    let mut words = Vec::new();
    let mut pos = 0;
    while pos < n {
        let begin = pos;
        let cp = c.cp(pos);
        let len = contraction(&c, pos, |x| x); // case-sensitive
        if len != 0 {
            pos += len;
            c.emit(&mut words, begin, pos);
            continue;
        }
        let run = if cp == SPACE_CP { pos + 1 } else { pos };
        let class = [LETTER, NUMBER].into_iter().find(|&class| c.has(run, class));
        if let Some(class) = class {
            //  ?\p{L}+ or  ?\p{N}+
            pos = run;
            while c.has(pos, class) {
                pos += 1;
            }
            c.emit(&mut words, begin, pos);
            continue;
        }
        if c.other(run) {
            //  ?[^\s\p{L}\p{N}]+
            pos = run;
            while c.other(pos) {
                pos += 1;
            }
            c.emit(&mut words, begin, pos);
            continue;
        }
        let mut whitespace = 0;
        while c.has(pos + whitespace, SPACE) {
            whitespace += 1;
        }
        if whitespace > 1 && pos + whitespace < n {
            // \s+(?!\S)
            pos += whitespace - 1;
        } else if whitespace > 0 {
            // \s+
            pos += whitespace;
        } else {
            pos += 1;
        }
        c.emit(&mut words, begin, pos);
    }
    words
}

/// SmolLM: llama.cpp applies \p{N} first, which makes each digit its own piece
/// and the text between digits further pieces, then GPT-2's pattern on each.
fn pretokenize_smollm(text: &[u8]) -> Vec<&[u8]> {
    let mut words = Vec::new();
    let cps = decode_utf8(text);
    let mut begin = 0; // byte offset of the current non-digit run
    for (i, cp) in cps.iter().enumerate() {
        if cp.valid && is_number(cp.value) {
            let at = cp.offset as usize;
            if at > begin {
                words.extend(pretokenize_gpt2(&text[begin..at]));
            }
            let next = cps.get(i + 1).map_or(text.len(), |c| c.offset as usize);
            words.push(&text[at..next]);
            begin = next;
        }
    }
    if text.len() > begin {
        words.extend(pretokenize_gpt2(&text[begin..]));
    }
    words
}

/// o200k (GPT-4o, Phi-4): llama.cpp runs its adapted regex with std::regex over
/// the collapsed text, so "upper" means a letter or combining mark that is not
/// ASCII a-z and "lower" one that is not ASCII A-Z (every non-ASCII letter and
/// every mark is both; the lookaheads are `(?=[\p{L}\p{M}])`, so a mark stays in
/// its word, while the prefix and the other-character run still take marks):
///   `[^\r\n\p{L}\p{N}]?U*L+C? | [^\r\n\p{L}\p{N}]?U+L*C? | \p{N}{1,3} |`
///   ` ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+`
/// with C a case-insensitive contraction ('s 't 're 've 'm 'll 'd), the
/// alternatives tried in order and the optional prefix greedily. \s is ASCII
/// whitespace or, through the collapse, any Unicode whitespace.
fn pretokenize_gpt4o(text: &[u8]) -> Vec<&[u8]> {
    let c = Chars::new(text, true);
    let n = c.n();
    let letter = |p: usize| c.has(p, LETTER);
    let number = |p: usize| c.has(p, NUMBER);
    let space = |p: usize| c.has(p, SPACE); // the White_Space property is \s on ASCII too
    let wordish = |p: usize| c.has(p, LETTER | MARK); // (?=[\p{L}\p{M}])
    let upper = |p: usize| wordish(p) && !(u32::from(b'a')..=u32::from(b'z')).contains(&c.cp(p));
    let lower = |p: usize| wordish(p) && !(u32::from(b'A')..=u32::from(b'Z')).contains(&c.cp(p));
    let newline = |p: usize| p < n && is_newline(c.cp(p));
    // The two letter alternatives from p (after the optional prefix): the
    // match end, or 0. `first_upper` is alternative 2 (U+ then L*).
    let letters = |p: usize, first_upper: bool| -> usize {
        let mut u = p;
        while upper(u) {
            u += 1;
        }
        if first_upper {
            if u == p {
                return 0;
            }
            let mut l = u;
            while lower(l) {
                l += 1;
            }
            return l + contraction(&c, l, ascii_lower);
        }
        let mut l = u;
        while lower(l) {
            l += 1;
        }
        if l == u {
            // L+ needs a letter: U* gives back its last one if it is also an L
            if u > p && lower(u - 1) {
                l = u;
            } else {
                return 0;
            }
        }
        l + contraction(&c, l, ascii_lower)
    };

    let mut words = Vec::new();
    let mut pos = 0;
    while pos < n {
        let begin = pos;
        let prefix = !newline(pos) && !letter(pos) && !number(pos); // [^\r\n\p{L}\p{N}]
        let mut end = 0;
        for first_upper in [false, true] {
            if prefix {
                end = letters(pos + 1, first_upper);
            }
            if end == 0 {
                end = letters(pos, first_upper);
            }
            if end != 0 {
                break;
            }
        }
        if end == 0 && number(pos) {
            // \p{N}{1,3}
            end = pos + 1;
            while end - pos < 3 && number(end) {
                end += 1;
            }
        }
        if end == 0 {
            //  ?[^\s\p{L}\p{N}]+[\r\n/]*
            let mut p = pos + usize::from(c.cp(pos) == SPACE_CP);
            let other = |q: usize| q < n && !space(q) && !letter(q) && !number(q);
            if other(p) {
                while other(p) {
                    p += 1;
                }
                while p < n && (newline(p) || c.cp(p) == u32::from(b'/')) {
                    p += 1;
                }
                end = p;
            }
        }
        if end == 0 {
            // \s*[\r\n]+ | \s+(?!\S) | \s+
            let mut p = pos;
            let mut last_newline = 0;
            while space(p) {
                if newline(p) {
                    last_newline = p + 1;
                }
                p += 1;
            }
            if last_newline != 0 {
                end = last_newline;
            } else if p > pos {
                end = if p - pos > 1 && p < n { p - 1 } else { p };
            }
        }
        if end == 0 {
            end = pos + 1; // no match: the character alone
        }
        pos = end;
        c.emit(&mut words, begin, pos);
    }
    words
}

/// Splits text into the words that byte-pair encoding is applied to. For
/// Qwen2 that is the regex
///   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// (for Llama 3 with \p{N}{1,3}), as llama.cpp's hand-written matcher handles
/// it, edge cases included, so both engines split text identically. The words
/// cover `text` completely, in order.
pub fn pretokenize(text: &[u8], pre: PreTokenizer) -> Vec<&[u8]> {
    match pre {
        PreTokenizer::Gpt2 => return pretokenize_gpt2(text),
        PreTokenizer::SmolLM => return pretokenize_smollm(text),
        PreTokenizer::Gpt4o => return pretokenize_gpt4o(text),
        PreTokenizer::Qwen2 | PreTokenizer::Llama3 | PreTokenizer::Qwen35 => {}
    }
    let c = Chars::new(text, pre == PreTokenizer::Qwen35);
    let n = c.n();
    let mut words = Vec::new();
    let mut pos = 0;
    while pos < n {
        let begin = pos;
        let cp = c.cp(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        let len = contraction(&c, pos, ascii_lower);
        if len != 0 {
            pos += len;
            c.emit(&mut words, begin, pos);
            continue;
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+ (Qwen3.5: [\p{L}\p{M}]+)
        let wordish = |p: usize| c.has(p, LETTER | MARK);
        if !is_newline(cp) && !c.has(pos, NUMBER) && (wordish(pos) || wordish(pos + 1)) {
            pos += 1;
            while wordish(pos) {
                pos += 1;
            }
            c.emit(&mut words, begin, pos);
            continue;
        }

        // \p{N} (Qwen2, Qwen3.5) or \p{N}{1,3} (Llama 3)
        if c.has(pos, NUMBER) {
            pos += 1;
            if pre == PreTokenizer::Llama3 {
                while c.has(pos, NUMBER) && pos - begin < 3 {
                    pos += 1;
                }
            }
            c.emit(&mut words, begin, pos);
            continue;
        }

        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        let run = if cp == SPACE_CP { pos + 1 } else { pos };
        if !c.has(run, LETTER | NUMBER | SPACE) {
            pos = run;
            while c.other(pos) {
                pos += 1;
            }
            while is_newline(c.cp(pos)) {
                pos += 1;
            }
            c.emit(&mut words, begin, pos);
            continue;
        }

        let mut whitespace = 0;
        let mut newline_end = 0;
        while c.has(pos + whitespace, SPACE) {
            if is_newline(c.cp(pos + whitespace)) {
                newline_end = pos + whitespace + 1;
            }
            whitespace += 1;
        }
        if newline_end > 0 {
            // \s*[\r\n]+
            pos = newline_end;
        } else if whitespace > 1 && pos + whitespace < n {
            // \s+(?!\S): leave the last whitespace character to join the next word
            pos += whitespace - 1;
        } else if whitespace > 0 {
            // \s+
            pos += whitespace;
        } else {
            pos += 1;
        }
        c.emit(&mut words, begin, pos);
    }
    words
}

// ---- the tokenizer ----

// Token types as stored in tokenizer.ggml.token_type.
const TYPE_NORMAL: i32 = 1;
const TYPE_UNKNOWN: i32 = 2;
const TYPE_CONTROL: i32 = 3;
const TYPE_USER_DEFINED: i32 = 4;
const TYPE_BYTE: i32 = 6;

fn is_special_type(t: i32) -> bool {
    t == TYPE_CONTROL || t == TYPE_USER_DEFINED || t == TYPE_UNKNOWN
}

fn fail<T>(what: impl AsRef<str>) -> Result<T, String> {
    Err(format!("tokenizer: {}", what.as_ref()))
}

const SPM_SPACE: &[u8] = "\u{2581}".as_bytes();

/// Tokens that end a turn, by text: llama.cpp treats these as control tokens
/// whatever type the file gives them (DeepSeek's vocabulary has </s> as a
/// plain token), so they parse as specials and stop generation.
const END_TEXTS: [&[u8]; 11] = [
    b"<|endoftext|>",
    b"<|im_end|>",
    b"<|eot_id|>",
    b"<|end_of_text|>",
    b"<end_of_turn>",
    b"<turn|>",
    b"<eos>",
    b"</s>",
    b"<|end|>",
    b"<|eom_id|>",
    "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>".as_bytes(),
];

/// GPT-2 style vocabularies store each raw byte as a printable character:
/// bytes that are printable in Latin-1 map to themselves, the rest to U+0100
/// onwards. This inverts that mapping.
struct ByteDecoder {
    table: [i16; 0x200], // -1: not a mapped byte
}

impl ByteDecoder {
    fn new() -> ByteDecoder {
        let mut table = [-1i16; 0x200];
        let mut next = 0x100;
        for b in 0..0x100usize {
            let printable = (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
            if printable {
                table[b] = b as i16;
            } else {
                table[next] = b as i16;
                next += 1;
            }
        }
        ByteDecoder { table }
    }

    fn decode(&self, mapped: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(mapped.len());
        let mut i = 0;
        while i < mapped.len() {
            let cp = decode_at(mapped, i);
            let len = usize::from(cp.length);
            match self.table.get(cp.value as usize) {
                Some(&b) if cp.valid && b >= 0 => out.push(b as u8),
                _ => out.extend_from_slice(&mapped[i..i + len]),
            }
            i += len;
        }
        out
    }
}

#[inline]
fn pair_key(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

/// The length of the UTF-8 character with this lead byte, as the C++ counted
/// it (a stray continuation byte counts as 2), not past `remaining`.
#[inline]
fn char_len(lead: u8, remaining: usize) -> usize {
    let len = if lead < 0x80 {
        1
    } else if lead < 0xE0 {
        2
    } else if lead < 0xF0 {
        3
    } else {
        4
    };
    len.min(remaining)
}

fn escape_spaces(text: &[u8], out: &mut Vec<u8>) {
    out.reserve(text.len());
    for &b in text {
        if b == b' ' {
            out.extend_from_slice(SPM_SPACE);
        } else {
            out.push(b);
        }
    }
}

/// `needle` (not empty) in `haystack`.
fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let first = needle[0];
    let mut from = 0;
    while from + needle.len() <= haystack.len() {
        let at = from
            + haystack[from..=haystack.len() - needle.len()]
                .iter()
                .position(|&b| b == first)?;
        if haystack[at..].starts_with(needle) {
            return Some(at);
        }
        from = at + 1;
    }
    None
}

#[derive(Clone, Copy)]
struct Special {
    id: Token,
    control: bool, // matched only when parse_special is set
}

#[derive(Clone, Copy)]
struct Merge {
    rank: u32,
    result: u32,
}

const NO_SYMBOL: u32 = u32::MAX;
const NO_MERGE: (u32, u32) = (u32::MAX, 0);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    ByteLevel,
    SentencePiece,
    // Gemma 4: BPE by merge rank over raw UTF-8 characters of the text with
    // spaces as U+2581, split only at newline runs; byte fallback as SentencePiece.
    RawBpe,
}

pub struct Tokenizer {
    kind: Kind,
    pre: PreTokenizer,
    // The raw bytes per token id: piece i is data[starts[i]..starts[i + 1]].
    piece_data: Vec<u8>,
    piece_starts: Vec<usize>,
    types: Vec<i32>,
    specials: Vec<Special>, // longest text first
    // To find which specials a text holds: their first bytes, their distinct
    // lengths, and the specials (indices into `specials`) by text.
    special_first: [bool; 256],
    special_lengths: Vec<usize>,
    special_by_text: FastMap<Box<[u8]>, Vec<u32>>,
    end_tokens: Vec<Token>,
    bos: Token,

    // SentencePiece: the vocabulary keyed by its raw pieces (spaces as
    // U+2581), their scores, the byte-fallback tokens, and whether a
    // word-initial space is implied.
    add_space_prefix: bool,
    spm_pieces: FastMap<Box<[u8]>, Token>,
    scores: Vec<f32>,
    byte_tokens: [Token; 256],

    // BPE works on symbol ids. Ids below vocab_size() are token ids; higher
    // ids are merge operands or results that are not themselves tokens.
    symbol_ids: FastMap<Box<[u8]>, u32>,
    ignore_merges: bool, // a pre-tokenized piece found whole in the vocabulary is emitted as is
    extra_symbols: Vec<Box<[u8]>>,
    byte_symbols: [u32; 256],
    merges: FastMap<u64, Merge>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.vocab_size())
            .finish()
    }
}

impl Tokenizer {
    /// Reads the tokenizer from a GGUF file's metadata. The errors are the C++
    /// constructor's messages.
    pub fn new(file: &Gguf) -> Result<Tokenizer, String> {
        let model = file.get_str("tokenizer.ggml.model");
        let pre = file.get_str("tokenizer.ggml.pre");
        let (kind, pre_tokenizer, ignore_merges) = match model {
            Some(b"llama") => (Kind::SentencePiece, PreTokenizer::Qwen2, false),
            Some(b"gemma4") => (Kind::RawBpe, PreTokenizer::Qwen2, false),
            Some(b"gpt2") => {
                let p = match pre {
                    Some(b"qwen2") => (PreTokenizer::Qwen2, false),
                    // LFM2 and SmolLM3 reuse Llama 3's pattern
                    Some(b"llama-bpe" | b"lfm2" | b"smaug-bpe") => (PreTokenizer::Llama3, false),
                    Some(b"smollm") => (PreTokenizer::SmolLM, false),
                    Some(b"qwen35") => (PreTokenizer::Qwen35, false),
                    // Qwen3.5's pattern; a piece that is itself a token is not merged (llama.cpp's ignore_merges)
                    Some(b"qwen4") => (PreTokenizer::Qwen35, true),
                    Some(b"gpt-2") => (PreTokenizer::Gpt2, false),
                    Some(b"gpt-4o") => (PreTokenizer::Gpt4o, false),
                    // GPT-4o's pattern with whole-piece lookup before BPE, as llama.cpp's inkling2
                    Some(b"inkling2") => (PreTokenizer::Gpt4o, true),
                    // the Qwen2 pattern, as in llama.cpp
                    Some(b"deepseek-r1-qwen") => (PreTokenizer::Qwen2, false),
                    _ => {
                        let name = String::from_utf8_lossy(pre.unwrap_or(b"(none)"));
                        return fail(format!("unsupported pre-tokenizer '{name}'"));
                    }
                };
                (Kind::ByteLevel, p.0, p.1)
            }
            _ => {
                let name = String::from_utf8_lossy(model.unwrap_or(b"(none)"));
                return fail(format!("unsupported tokenizer model '{name}'"));
            }
        };
        let add_space_prefix =
            kind == Kind::SentencePiece && file.get_bool("tokenizer.ggml.add_space_prefix").unwrap_or(true);

        let Some(tokens) = file.get_array("tokenizer.ggml.tokens") else {
            return fail("missing tokenizer.ggml.tokens");
        };
        let mapped = tokens.strings().map_err(|e| e.to_string())?;
        if mapped.is_empty() {
            return fail("empty vocabulary");
        }
        if mapped.len() > Token::MAX as usize {
            return fail("vocabulary too large");
        }
        let n = mapped.len();

        let mut types = match file.get_array("tokenizer.ggml.token_type") {
            Some(a) => {
                let t = a.values::<i32>().map_err(|e| e.to_string())?;
                if t.len() != n {
                    return fail("token_type length does not match the vocabulary");
                }
                t
            }
            None => vec![TYPE_NORMAL; n],
        };

        let mut tok = Tokenizer {
            kind,
            pre: pre_tokenizer,
            piece_data: Vec::with_capacity(tokens.data.len()),
            piece_starts: Vec::with_capacity(n + 1),
            types: Vec::new(),
            specials: Vec::new(),
            special_first: [false; 256],
            special_lengths: Vec::new(),
            special_by_text: FastMap::default(),
            end_tokens: Vec::new(),
            bos: -1,
            add_space_prefix,
            spm_pieces: FastMap::default(),
            scores: Vec::new(),
            byte_tokens: [-1; 256],
            symbol_ids: FastMap::default(),
            ignore_merges,
            extra_symbols: Vec::new(),
            byte_symbols: [0; 256],
            merges: FastMap::default(),
        };
        tok.piece_starts.push(0);

        let decode_bytes = ByteDecoder::new();
        if kind == Kind::ByteLevel {
            tok.symbol_ids.reserve(n);
            for (id, raw) in mapped.iter().enumerate() {
                // Special tokens are literal text; everything else is byte-mapped.
                if is_special_type(types[id]) {
                    tok.piece_data.extend_from_slice(raw);
                } else {
                    let piece = decode_bytes.decode(raw);
                    tok.piece_data.extend_from_slice(&piece);
                    tok.symbol_ids.insert(piece.into_boxed_slice(), id as u32);
                }
                tok.piece_starts.push(tok.piece_data.len());
            }
        } else {
            // Pieces are text with U+2581 for spaces; byte tokens are "<0xNN>".
            // The pieces hold what a token decodes to, spm_pieces the raw form
            // (for the raw BPE, symbol_ids holds it too, as merge operands).
            if kind == Kind::SentencePiece {
                let Some(scores) = file.get_array("tokenizer.ggml.scores") else {
                    return fail("missing tokenizer.ggml.scores");
                };
                tok.scores = scores.values::<f32>().map_err(|e| e.to_string())?;
                if tok.scores.len() != n {
                    return fail("scores length does not match the vocabulary");
                }
            }
            tok.spm_pieces.reserve(n);
            if kind == Kind::RawBpe {
                tok.symbol_ids.reserve(n);
            }
            for (id, &raw) in mapped.iter().enumerate() {
                if types[id] == TYPE_BYTE && raw.len() == 6 && raw.starts_with(b"<0x") && raw[5] == b'>' {
                    let Some(value) = std::str::from_utf8(&raw[3..5])
                        .ok()
                        .filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit()))
                        .and_then(|h| u8::from_str_radix(h, 16).ok())
                    else {
                        return fail("malformed byte token");
                    };
                    tok.piece_data.push(value);
                    tok.piece_starts.push(tok.piece_data.len());
                    tok.byte_tokens[usize::from(value)] = id as Token;
                    continue;
                }
                if is_special_type(types[id]) {
                    tok.piece_data.extend_from_slice(raw);
                } else {
                    let mut rest = raw;
                    while let Some(at) = find(rest, SPM_SPACE) {
                        tok.piece_data.extend_from_slice(&rest[..at]);
                        tok.piece_data.push(b' ');
                        rest = &rest[at + SPM_SPACE.len()..];
                    }
                    tok.piece_data.extend_from_slice(rest);
                    tok.spm_pieces.entry(raw.into()).or_insert(id as Token); // the first wins
                    if kind == Kind::RawBpe {
                        tok.symbol_ids.insert(raw.into(), id as u32);
                    }
                }
                tok.piece_starts.push(tok.piece_data.len());
            }
        }

        // ... except that Gemma 4 (and PLaMo) have a plain </s>, which llama.cpp
        // recognises by their own end markers being present.
        let plain_s = (0..n).any(|id| matches!(tok.piece_at(id), b"<|tool_response>" | b"<|plamo:eos|>"));
        for (id, t) in types.iter_mut().enumerate() {
            let piece = tok.piece_at(id);
            if plain_s && piece == b"</s>" {
                continue;
            }
            if END_TEXTS.contains(&piece) {
                *t = TYPE_CONTROL;
            }
        }
        for (id, &t) in types.iter().enumerate() {
            if is_special_type(t) && !tok.piece_at(id).is_empty() {
                tok.specials.push(Special {
                    id: id as Token,
                    control: t != TYPE_USER_DEFINED,
                });
            }
        }
        tok.types = types;
        let mut specials = std::mem::take(&mut tok.specials);
        specials.sort_by_key(|s| std::cmp::Reverse(tok.piece(s.id).map_or(0, <[u8]>::len))); // stable
        for (i, s) in specials.iter().enumerate() {
            let (start, end) = (tok.piece_starts[s.id as usize], tok.piece_starts[s.id as usize + 1]);
            let text = &tok.piece_data[start..end];
            tok.special_first[usize::from(text[0])] = true;
            if !tok.special_lengths.contains(&text.len()) {
                tok.special_lengths.push(text.len());
            }
            tok.special_by_text.entry(text.into()).or_default().push(i as u32);
        }
        tok.specials = specials;

        if kind != Kind::SentencePiece {
            for b in 0..=255u8 {
                tok.byte_symbols[usize::from(b)] = tok.intern(&[b]);
            }
            if let Some(merges) = file.get_array("tokenizer.ggml.merges") {
                let lines = merges.strings().map_err(|e| e.to_string())?;
                tok.merges.reserve(lines.len());
                let mut rank: u32 = 0;
                let mut joined = Vec::new();
                for line in lines {
                    let Some(space) = line.iter().skip(1).position(|&b| b == b' ').map(|p| p + 1) else {
                        return fail("malformed merge rule");
                    };
                    // The raw BPE's merge operands are pieces as written; the byte-level one's are byte-mapped.
                    let (left_id, right_id, result) = if kind == Kind::RawBpe {
                        let (left, right) = (&line[..space], &line[space + 1..]);
                        joined.clear();
                        joined.extend_from_slice(left);
                        joined.extend_from_slice(right);
                        (tok.intern(left), tok.intern(right), tok.intern(&joined))
                    } else {
                        let left = decode_bytes.decode(&line[..space]);
                        let right = decode_bytes.decode(&line[space + 1..]);
                        joined.clear();
                        joined.extend_from_slice(&left);
                        joined.extend_from_slice(&right);
                        (tok.intern(&left), tok.intern(&right), tok.intern(&joined))
                    };
                    // the first rule wins
                    tok.merges
                        .entry(pair_key(left_id, right_id))
                        .or_insert(Merge { rank, result });
                    rank = rank.wrapping_add(1);
                }
            }
        }

        let mut end_tokens = Vec::new();
        let mut add_end_token = |id: Token| {
            if id >= 0 && (id as usize) < n && !end_tokens.contains(&id) {
                end_tokens.push(id);
            }
        };
        if let Some(eos) = file.get_u32("tokenizer.ggml.eos_token_id") {
            add_end_token(eos as Token);
        }
        // The end-of-turn token, as llama.cpp's end-of-generation set has it
        // (Muse Glimmer's <|eot|>, which no name in END_TEXTS covers).
        if let Some(eot) = file.get_u32("tokenizer.ggml.eot_token_id") {
            add_end_token(eot as Token);
        }
        for s in &tok.specials {
            if END_TEXTS.contains(&tok.piece_at(s.id as usize)) {
                add_end_token(s.id);
            }
        }
        tok.end_tokens = end_tokens;
        // Gemma 4 files omit the key; it adds BOS
        if file
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(kind == Kind::RawBpe)
        {
            if let Some(bos) = file.get_u32("tokenizer.ggml.bos_token_id") {
                tok.bos = bos as Token;
            }
        }
        Ok(tok)
    }

    fn intern(&mut self, bytes: &[u8]) -> u32 {
        if let Some(&id) = self.symbol_ids.get(bytes) {
            return id;
        }
        let next = (self.vocab_size() + self.extra_symbols.len()) as u32;
        self.symbol_ids.insert(bytes.into(), next);
        self.extra_symbols.push(bytes.into());
        next
    }

    #[inline]
    fn piece_at(&self, id: usize) -> &[u8] {
        &self.piece_data[self.piece_starts[id]..self.piece_starts[id + 1]]
    }

    pub fn vocab_size(&self) -> usize {
        self.piece_starts.len() - 1
    }

    /// The beginning-of-text token to put before a prompt, or -1 if the model uses none.
    pub fn bos(&self) -> Token {
        self.bos
    }

    /// The raw bytes of one token (maybe an incomplete UTF-8 sequence); None for an invalid id.
    pub fn piece(&self, id: Token) -> Option<&[u8]> {
        if id < 0 || id as usize >= self.vocab_size() {
            return None;
        }
        Some(self.piece_at(id as usize))
    }

    /// The tokens' bytes concatenated; None if an id is invalid.
    pub fn decode(&self, ids: &[Token]) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(self.piece(id)?);
        }
        Some(out)
    }

    pub fn is_control(&self, id: Token) -> bool {
        id >= 0 && self.types.get(id as usize) == Some(&TYPE_CONTROL)
    }

    /// True for tokens that should stop generation (end of turn or text).
    pub fn is_end_of_generation(&self, id: Token) -> bool {
        self.end_tokens.contains(&id)
    }

    /// With `parse_special`, control tokens written out in the text (such as
    /// "<|im_start|>") become their single token; without it they are treated
    /// as plain text. No BOS or EOS token is added.
    pub fn encode(&self, text: &[u8], parse_special: bool) -> Vec<Token> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        self.encode_into(text, parse_special, &mut out);
        out
    }

    pub fn encode_into(&self, text: &[u8], parse_special: bool, out: &mut Vec<Token>) {
        // Cut out special tokens, longest first, leaving plain text between
        // them. A special the whole text does not hold cannot be in any part
        // of it, so only those it holds are tried.
        let mut fragments: Vec<(&[u8], Token)> = vec![(text, -1)]; // token >= 0: a special token
        let mut next = Vec::new();
        for i in self.specials_in(text) {
            let special = self.specials[i as usize];
            if special.control && !parse_special {
                continue;
            }
            let special_text = self.piece_at(special.id as usize);
            next.clear();
            let mut found = false;
            for &(fragment, token) in &fragments {
                if token >= 0 {
                    next.push((fragment, token));
                    continue;
                }
                let mut rest = fragment;
                while let Some(at) = find(rest, special_text) {
                    if at > 0 {
                        next.push((&rest[..at], -1));
                    }
                    next.push((special_text, special.id));
                    rest = &rest[at + special_text.len()..];
                    found = true;
                }
                if !rest.is_empty() {
                    next.push((rest, -1));
                }
            }
            if found {
                std::mem::swap(&mut fragments, &mut next);
            }
        }

        let mut prev_special = true; // a word-initial space is implied at the start and after a special token
        for &(fragment, token) in &fragments {
            if token >= 0 {
                out.push(token);
                prev_special = true;
                continue;
            }
            match self.kind {
                Kind::SentencePiece => {
                    if fragment.is_empty() {
                        continue; // nothing to prefix a space to
                    }
                    self.encode_sentencepiece(fragment, self.add_space_prefix && prev_special, out);
                    prev_special = false;
                }
                Kind::RawBpe => self.encode_raw_bpe(fragment, out),
                Kind::ByteLevel => {
                    let mut symbols = Vec::new();
                    let mut ranks = Vec::new();
                    for word in pretokenize(fragment, self.pre) {
                        self.encode_word(word, &mut symbols, &mut ranks, out);
                    }
                }
            }
        }
    }

    /// The specials (indices into `specials`, in order) whose text occurs in `text`.
    fn specials_in(&self, text: &[u8]) -> Vec<u32> {
        let mut found = Vec::new();
        if self.specials.is_empty() {
            return found;
        }
        for (i, &b) in text.iter().enumerate() {
            if !self.special_first[usize::from(b)] {
                continue;
            }
            for &len in &self.special_lengths {
                if let Some(indices) = text.get(i..i + len).and_then(|t| self.special_by_text.get(t)) {
                    found.extend_from_slice(indices);
                }
            }
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    /// Repeatedly applies the best-ranked merge, leftmost first on ties.
    /// `ranks[i]` caches the merge of symbols i and i + 1; NO_SYMBOL never merges.
    fn merge(&self, symbols: &mut Vec<u32>, ranks: &mut Vec<(u32, u32)>) {
        if symbols.len() < 2 {
            return;
        }
        let lookup = |left: u32, right: u32| -> (u32, u32) {
            if left == NO_SYMBOL || right == NO_SYMBOL {
                return NO_MERGE;
            }
            match self.merges.get(&pair_key(left, right)) {
                Some(m) => (m.rank, m.result),
                None => NO_MERGE,
            }
        };
        ranks.clear();
        ranks.extend(symbols.windows(2).map(|w| lookup(w[0], w[1])));
        loop {
            let mut best = NO_MERGE.0;
            let mut best_pos = 0;
            for (i, &(rank, _)) in ranks.iter().enumerate() {
                if rank < best {
                    best = rank;
                    best_pos = i;
                }
            }
            if best == NO_MERGE.0 {
                break;
            }
            symbols[best_pos] = ranks[best_pos].1;
            symbols.remove(best_pos + 1);
            ranks.remove(best_pos);
            if best_pos > 0 {
                ranks[best_pos - 1] = lookup(symbols[best_pos - 1], symbols[best_pos]);
            }
            if best_pos + 1 < symbols.len() {
                ranks[best_pos] = lookup(symbols[best_pos], symbols[best_pos + 1]);
            }
        }
    }

    fn encode_word(&self, word: &[u8], symbols: &mut Vec<u32>, ranks: &mut Vec<(u32, u32)>, out: &mut Vec<Token>) {
        let vocab = self.vocab_size() as u32;
        if self.ignore_merges {
            if let Some(&id) = self.symbol_ids.get(word).filter(|&&id| id < vocab) {
                out.push(id as Token);
                return;
            }
        }
        symbols.clear();
        symbols.extend(word.iter().map(|&b| self.byte_symbols[usize::from(b)]));
        self.merge(symbols, ranks);
        for &symbol in symbols.iter() {
            if symbol < vocab {
                out.push(symbol as Token);
                continue;
            }
            // Not a token on its own: fall back to its bytes, dropping any that have no token.
            for &b in self.extra_symbols[(symbol - vocab) as usize].iter() {
                let byte_symbol = self.byte_symbols[usize::from(b)];
                if byte_symbol < vocab {
                    out.push(byte_symbol as Token);
                }
            }
        }
    }

    /// Gemma 4's BPE: spaces become U+2581, the text is cut only at newline
    /// runs (a run that is itself a token is emitted whole), and each piece is
    /// merged from its UTF-8 characters by merge rank; a symbol that is not a
    /// token falls back to byte tokens.
    fn encode_raw_bpe(&self, input: &[u8], out: &mut Vec<Token>) {
        let mut text = Vec::new();
        escape_spaces(input, &mut text);
        let vocab = self.vocab_size() as u32;
        let byte_fallback = |bytes: &[u8], out: &mut Vec<Token>| {
            out.extend(
                bytes
                    .iter()
                    .map(|&b| self.byte_tokens[usize::from(b)])
                    .filter(|&t| t >= 0),
            );
        };
        let mut symbols = Vec::new();
        let mut ranks = Vec::new();
        let mut at = 0;
        while at < text.len() {
            let newline = text[at] == b'\n';
            let mut end = at;
            while end < text.len() && (text[end] == b'\n') == newline {
                end += 1;
            }
            let run = &text[at..end];
            at = end;
            if newline {
                if let Some(&id) = self.symbol_ids.get(run).filter(|&&id| id < vocab) {
                    out.push(id as Token);
                    continue;
                }
            }
            // Characters as the initial symbols; a character outside the vocabulary gets byte fallback at once.
            symbols.clear();
            let mut i = 0;
            while i < run.len() {
                let len = char_len(run[i], run.len() - i);
                let ch = &run[i..i + len];
                i += len;
                match self.symbol_ids.get(ch) {
                    Some(&id) => symbols.push(id),
                    None => symbols.extend(ch.iter().map(|&b| {
                        let byte = self.byte_tokens[usize::from(b)];
                        if byte >= 0 { byte as u32 } else { NO_SYMBOL }
                    })),
                }
            }
            self.merge(&mut symbols, &mut ranks);
            for &symbol in &symbols {
                if symbol == NO_SYMBOL {
                    continue;
                }
                if symbol < vocab {
                    out.push(symbol as Token);
                } else {
                    byte_fallback(&self.extra_symbols[(symbol - vocab) as usize], out);
                }
            }
        }
    }

    /// SentencePiece encoding as llama.cpp does it: the text (spaces as U+2581)
    /// is split into characters, then the adjacent pair whose concatenation is
    /// the highest-scoring vocabulary piece is merged, repeatedly; what remains
    /// outside the vocabulary falls back to byte tokens.
    fn encode_sentencepiece(&self, input: &[u8], prefix_space: bool, out: &mut Vec<Token>) {
        let mut escaped = Vec::new();
        if prefix_space {
            escaped.extend_from_slice(SPM_SPACE);
        }
        escape_spaces(input, &mut escaped);

        struct Symbol {
            start: usize,
            length: usize, // in `escaped`; 0 once merged away
            prev: isize,
            next: isize, // -1: none
        }
        let mut symbols: Vec<Symbol> = Vec::new();
        let mut at = 0;
        while at < escaped.len() {
            let len = char_len(escaped[at], escaped.len() - at);
            let index = symbols.len() as isize;
            symbols.push(Symbol {
                start: at,
                length: len,
                prev: index - 1,
                next: if at + len < escaped.len() { index + 1 } else { -1 },
            });
            at += len;
        }
        if symbols.is_empty() {
            return;
        }

        #[derive(Clone, Copy)]
        struct Bigram {
            left: isize,
            right: isize,
            score: f32,
            size: usize,
        }
        // The C++ comparator: higher score first, then the leftmost.
        fn less(a: &Bigram, b: &Bigram) -> bool {
            a.score < b.score || (a.score == b.score && a.left > b.left)
        }
        impl PartialEq for Bigram {
            fn eq(&self, other: &Bigram) -> bool {
                self.cmp(other) == Ordering::Equal
            }
        }
        impl Eq for Bigram {}
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, other: &Bigram) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Bigram {
            fn cmp(&self, other: &Bigram) -> Ordering {
                if less(self, other) {
                    Ordering::Less
                } else if less(other, self) {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            }
        }

        let mut queue = BinaryHeap::new();
        let try_pair = |symbols: &[Symbol], queue: &mut BinaryHeap<Bigram>, left: isize, right: isize| {
            if left < 0 || right < 0 {
                return;
            }
            let (l, r) = (&symbols[left as usize], &symbols[right as usize]);
            let Some(piece) = escaped.get(l.start..l.start + l.length + r.length) else {
                return;
            };
            if let Some(&id) = self.spm_pieces.get(piece) {
                queue.push(Bigram {
                    left,
                    right,
                    score: self.scores[id as usize],
                    size: piece.len(),
                });
            }
        };
        for i in 1..symbols.len() as isize {
            try_pair(&symbols, &mut queue, i - 1, i);
        }
        while let Some(bigram) = queue.pop() {
            let (li, ri) = (bigram.left as usize, bigram.right as usize);
            let (left_len, right_len) = (symbols[li].length, symbols[ri].length);
            if left_len == 0 || right_len == 0 || left_len + right_len != bigram.size {
                continue;
            }
            symbols[li].length += right_len;
            symbols[ri].length = 0;
            let right_next = symbols[ri].next;
            symbols[li].next = right_next;
            if right_next >= 0 {
                symbols[right_next as usize].prev = bigram.left;
            }
            let left_prev = symbols[li].prev;
            try_pair(&symbols, &mut queue, left_prev, bigram.left);
            try_pair(&symbols, &mut queue, bigram.left, right_next);
        }

        // Emit the surviving symbols, splitting any that is not itself a piece
        // into byte tokens. (Every merge result is a piece, so such a symbol is
        // a single character; the C++ original's re-split of merged symbols
        // could not be reached.)
        let mut i = 0isize;
        while i >= 0 {
            let s = &symbols[i as usize];
            let piece = &escaped[s.start..s.start + s.length];
            match self.spm_pieces.get(piece) {
                Some(&id) => out.push(id),
                None => out.extend(
                    piece
                        .iter()
                        .map(|&b| self.byte_tokens[usize::from(b)])
                        .filter(|&t| t >= 0),
                ),
            }
            i = s.next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str, pre: PreTokenizer) -> Vec<&str> {
        let words = pretokenize(text.as_bytes(), pre);
        let joined: Vec<u8> = words.concat();
        assert_eq!(joined, text.as_bytes(), "the words cover the text");
        words.into_iter().map(|w| std::str::from_utf8(w).unwrap()).collect()
    }

    // The expectations of tests/tokenizer_test.cpp (llama.cpp's behaviour).
    #[test]
    fn qwen2_and_llama3_splits() {
        use PreTokenizer::{Llama3, Qwen2};
        assert_eq!(split("Hello, world!", Qwen2), ["Hello", ",", " world", "!"]);
        assert_eq!(
            split("I'm sure they'll say it's fine", Qwen2),
            ["I", "'m", " sure", " they", "'ll", " say", " it", "'s", " fine"]
        );
        assert_eq!(split("DON'T", Qwen2), ["DON", "'T"]);
        assert_eq!(split("  two  spaces", Qwen2), [" ", " two", " ", " spaces"]);
        assert_eq!(
            split("line one\nline two", Qwen2),
            ["line", " one", "\n", "line", " two"]
        );
        assert_eq!(split("end  \n  next", Qwen2), ["end", "  \n", " ", " next"]);
        assert_eq!(split("trailing ", Qwen2), ["trailing", " "]);
        assert_eq!(
            split("x = 3.14 + 2000", Qwen2),
            ["x", " =", " ", "3", ".", "1", "4", " +", " ", "2", "0", "0", "0"]
        );
        assert_eq!(
            split("x = 3.14 + 2000", Llama3),
            ["x", " =", " ", "3", ".", "14", " +", " ", "200", "0"]
        );
        assert_eq!(split("naïve café", Qwen2), ["naïve", " café"]);
        assert_eq!(split("你好,世界", Qwen2), ["你好", ",世界"]); // punctuation may prefix a run of letters
        assert_eq!(split("a\u{a0}b", Qwen2), ["a", "\u{a0}b"]); // no-break space prefixes the letters
        assert!(split("", Qwen2).is_empty());
    }

    #[test]
    fn other_pretokenizers() {
        use PreTokenizer::{Gpt2, Gpt4o, Qwen2, Qwen35, SmolLM};
        // GPT-2's contractions are case-sensitive; numbers run together.
        assert_eq!(
            split("DON'T don't 12345", Gpt2),
            ["DON", "'", "T", " don", "'t", " 12345"]
        );
        assert_eq!(split("a  b", Gpt2), ["a", " ", " b"]);
        assert_eq!(split("ab12cd", SmolLM), ["ab", "1", "2", "cd"]);
        // o200k: case-aware words, digits by three, '/' after punctuation.
        assert_eq!(split("HelloWorld 12345", Gpt4o), ["Hello", "World", " ", "123", "45"]);
        assert_eq!(split("a.b/\n", Gpt4o), ["a", ".b", "/\n"]);
        assert_eq!(split("I'M ok", Gpt4o), ["I'M", " ok"]);
        // Combining marks stay in their word (llama.cpp's lookahead is [\p{L}\p{M}]).
        assert_eq!(split("हिन्दी में", Gpt4o), ["हिन्दी", " में"]);
        assert_eq!(split("e\u{301}x", Gpt4o), ["e\u{301}x"]);
        // Qwen3.5: combining marks join the letters.
        assert_eq!(split("e\u{301}x", Qwen35), ["e\u{301}x"]);
        assert_eq!(split("e\u{301}x", Qwen2), ["e", "\u{301}x"]);
    }

    #[test]
    fn invalid_utf8_keeps_its_bytes() {
        for pre in [
            PreTokenizer::Qwen2,
            PreTokenizer::Llama3,
            PreTokenizer::Gpt2,
            PreTokenizer::SmolLM,
            PreTokenizer::Gpt4o,
            PreTokenizer::Qwen35,
        ] {
            let text = b"ab\xff\xfe cd\xe4\xbd 1\xc0\xaf\n";
            let words = pretokenize(text, pre);
            assert_eq!(words.concat(), text);
            assert!(words.iter().all(|w| !w.is_empty()));
        }
    }

    // A tiny GGUF file with a tokenizer, built in memory.
    struct Builder {
        kvs: Vec<u8>,
        count: u64,
    }

    impl Builder {
        fn new() -> Builder {
            Builder {
                kvs: Vec::new(),
                count: 0,
            }
        }
        fn key(&mut self, key: &str, kind: u32) {
            self.kvs.extend_from_slice(&(key.len() as u64).to_le_bytes());
            self.kvs.extend_from_slice(key.as_bytes());
            self.kvs.extend_from_slice(&kind.to_le_bytes());
            self.count += 1;
        }
        fn string(mut self, key: &str, value: &str) -> Builder {
            self.key(key, 8);
            self.kvs.extend_from_slice(&(value.len() as u64).to_le_bytes());
            self.kvs.extend_from_slice(value.as_bytes());
            self
        }
        fn u32(mut self, key: &str, value: u32) -> Builder {
            self.key(key, 4);
            self.kvs.extend_from_slice(&value.to_le_bytes());
            self
        }
        fn strings(mut self, key: &str, values: &[&str]) -> Builder {
            self.key(key, 9);
            self.kvs.extend_from_slice(&8u32.to_le_bytes());
            self.kvs.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for v in values {
                self.kvs.extend_from_slice(&(v.len() as u64).to_le_bytes());
                self.kvs.extend_from_slice(v.as_bytes());
            }
            self
        }
        fn i32s(mut self, key: &str, values: &[i32]) -> Builder {
            self.key(key, 9);
            self.kvs.extend_from_slice(&5u32.to_le_bytes());
            self.kvs.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for v in values {
                self.kvs.extend_from_slice(&v.to_le_bytes());
            }
            self
        }
        fn f32s(mut self, key: &str, values: &[f32]) -> Builder {
            self.key(key, 9);
            self.kvs.extend_from_slice(&6u32.to_le_bytes());
            self.kvs.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for v in values {
                self.kvs.extend_from_slice(&v.to_le_bytes());
            }
            self
        }
        fn bytes(self) -> Vec<u8> {
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b.extend_from_slice(&self.count.to_le_bytes());
            b.extend_from_slice(&self.kvs);
            b.resize(b.len().next_multiple_of(32), 0); // the tensor data's alignment
            b
        }
    }

    fn tokenizer(bytes: &[u8]) -> Result<Tokenizer, String> {
        Tokenizer::new(&Gguf::parse(bytes).unwrap())
    }

    #[test]
    fn byte_level_bpe() {
        // "Ġ" is the byte-mapped space.
        let file = Builder::new()
            .string("tokenizer.ggml.model", "gpt2")
            .string("tokenizer.ggml.pre", "qwen2")
            .strings(
                "tokenizer.ggml.tokens",
                &["h", "e", "l", "o", "Ġ", "he", "ll", "hell", "hello", "<|im_end|>"],
            )
            .i32s("tokenizer.ggml.token_type", &[1, 1, 1, 1, 1, 1, 1, 1, 1, 3])
            .strings("tokenizer.ggml.merges", &["l l", "h e", "he ll", "hell o", "h e"])
            .u32("tokenizer.ggml.eos_token_id", 9)
            .bytes();
        let tok = tokenizer(&file).unwrap();
        assert_eq!(tok.vocab_size(), 10);
        assert_eq!(tok.encode(b"hello", true), [8]);
        assert_eq!(tok.encode(b"hell", true), [7]);
        assert_eq!(tok.encode(b"helo", true), [5, 2, 3]);
        assert_eq!(tok.encode(b"ho hello", true), [0, 3, 4, 8]);
        // "x" has no token: its byte is dropped.
        assert_eq!(tok.encode(b"hxo", true), [0, 3]);
        assert_eq!(tok.encode(b"hello<|im_end|>", true), [8, 9]);
        // As plain text: of its bytes only "e" has a token.
        assert_eq!(tok.encode(b"<|im_end|>", false), [1]);
        assert!(tok.is_control(9) && !tok.is_control(8) && !tok.is_control(-1) && !tok.is_control(10));
        assert!(tok.is_end_of_generation(9) && !tok.is_end_of_generation(8));
        assert_eq!(tok.piece(4), Some(&b" "[..]));
        assert_eq!(tok.piece(10), None);
        assert_eq!(tok.decode(&[0, 1, 4, 9]).unwrap(), b"he <|im_end|>");
        assert_eq!(tok.bos(), -1);
    }

    #[test]
    fn sentencepiece_with_byte_fallback() {
        let file = Builder::new()
            .string("tokenizer.ggml.model", "llama")
            .strings(
                "tokenizer.ggml.tokens",
                &[
                    "<unk>",
                    "<s>",
                    "</s>",
                    "<0x41>",
                    "<0xC3>",
                    "<0xA9>",
                    "\u{2581}",
                    "a",
                    "b",
                    "ab",
                    "\u{2581}ab",
                ],
            )
            .i32s("tokenizer.ggml.token_type", &[2, 3, 3, 6, 6, 6, 1, 1, 1, 1, 1])
            .f32s(
                "tokenizer.ggml.scores",
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -2.0, -2.0, -1.5, -0.5],
            )
            .u32("tokenizer.ggml.bos_token_id", 1)
            .u32("tokenizer.ggml.eos_token_id", 2)
            .bytes();
        let tok = tokenizer(&file).unwrap();
        assert_eq!(tok.bos(), -1); // add_bos_token defaults to on only for Gemma 4
        assert_eq!(tok.encode(b"ab", true), [10]);
        assert_eq!(tok.encode(b"ab ab", true), [10, 10]);
        assert_eq!(tok.encode(b"Ab", true), [6, 3, 8]);
        assert_eq!(tok.encode("é".as_bytes(), true), [6, 4, 5]);
        assert_eq!(tok.encode(b"</s>ab", true), [2, 10]);
        assert_eq!(tok.piece(10), Some(&b" ab"[..]));
        assert_eq!(tok.piece(3), Some(&b"A"[..]));
    }

    #[test]
    fn gemma4_raw_bpe() {
        let file = Builder::new()
            .string("tokenizer.ggml.model", "gemma4")
            .strings(
                "tokenizer.ggml.tokens",
                &[
                    "<bos>",
                    "<0x41>",
                    "<0xE4>",
                    "<0xBD>",
                    "<0xA0>",
                    "a",
                    "b",
                    "\u{2581}",
                    "ab",
                    "\u{2581}ab",
                    "\n",
                    "\n\n",
                ],
            )
            .i32s("tokenizer.ggml.token_type", &[3, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1])
            .strings("tokenizer.ggml.merges", &["a b", "\u{2581} ab"])
            .u32("tokenizer.ggml.bos_token_id", 0)
            .bytes();
        let tok = tokenizer(&file).unwrap();
        assert_eq!(tok.bos(), 0); // Gemma 4 files omit add_bos_token; it adds BOS
        assert_eq!(tok.encode(b"ab ab", true), [8, 9]);
        assert_eq!(tok.encode(b"A\n\n\nb", true), [1, 10, 10, 10, 6]); // a newline run is whole only as a token
        assert_eq!(tok.encode(b"\n\n", true), [11]);
        assert_eq!(tok.encode("你".as_bytes(), true), [2, 3, 4]); // byte fallback
        assert!(tok.encode(b"x", true).is_empty()); // no byte token: dropped
        assert_eq!(tok.encode(b"<bos>ab", true), [0, 8]);
        assert_eq!(tok.piece(9), Some(&b" ab"[..]));
    }

    #[test]
    fn errors() {
        let file = Builder::new().string("tokenizer.ggml.model", "bert").bytes();
        assert_eq!(
            tokenizer(&file).unwrap_err(),
            "tokenizer: unsupported tokenizer model 'bert'"
        );
        let file = Builder::new().bytes();
        assert_eq!(
            tokenizer(&file).unwrap_err(),
            "tokenizer: unsupported tokenizer model '(none)'"
        );
        let file = Builder::new().string("tokenizer.ggml.model", "gpt2").bytes();
        assert_eq!(
            tokenizer(&file).unwrap_err(),
            "tokenizer: unsupported pre-tokenizer '(none)'"
        );
        let file = Builder::new()
            .string("tokenizer.ggml.model", "gpt2")
            .string("tokenizer.ggml.pre", "qwen2")
            .bytes();
        assert_eq!(
            tokenizer(&file).unwrap_err(),
            "tokenizer: missing tokenizer.ggml.tokens"
        );
        let file = Builder::new()
            .string("tokenizer.ggml.model", "gpt2")
            .string("tokenizer.ggml.pre", "qwen2")
            .strings("tokenizer.ggml.tokens", &["a"])
            .strings("tokenizer.ggml.merges", &["a"])
            .bytes();
        assert_eq!(tokenizer(&file).unwrap_err(), "tokenizer: malformed merge rule");
    }
}
