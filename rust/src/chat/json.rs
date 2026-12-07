//! JSON exactly as nlohmann/json 3.12 (the C++ JSON library of brisk's
//! engine and of the chat code this replaces) parses and dumps it, since the
//! rendered prompts must stay byte-identical: the parse accepts and rejects
//! what nlohmann's does (a leading BOM skipped, integers kept apart from
//! floats, "-0" an integer, a float that overflows rejected), objects keep
//! insertion order with a repeated key's value replacing the first in place
//! (nlohmann's ordered_json; `sorted` gives the std::map order of its plain
//! json), and `dump` writes nlohmann's compact form: its string escaping and
//! its Grisu2 float printing ("1e-05", "100.0"), which differ from serde_json's.
//!
//! Strings are bytes: the chat code also wraps text that is not UTF-8 (which
//! `dump` refuses with nlohmann's error message).

/// A JSON value.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// A negative integer (nlohmann's number_integer).
    Int(i64),
    /// A non-negative integer (number_unsigned).
    UInt(u64),
    Float(f64),
    Str(Vec<u8>),
    Array(Vec<Json>),
    Object(Vec<(Vec<u8>, Json)>),
}

/// Nesting deeper than this is refused (as not JSON), so that untrusted input
/// cannot overflow the stack; nlohmann has no limit.
pub const MAX_DEPTH: usize = 500;

impl Json {
    /// nlohmann's type_name(), for its error messages.
    pub fn type_name(&self) -> &'static str {
        match self {
            Json::Null => "null",
            Json::Bool(_) => "boolean",
            Json::Int(_) | Json::UInt(_) | Json::Float(_) => "number",
            Json::Str(_) => "string",
            Json::Array(_) => "array",
            Json::Object(_) => "object",
        }
    }

    /// The member `key` of an object (None for other values, as nlohmann's contains()).
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(entries) => entries.iter().find(|(k, _)| k == key.as_bytes()).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&[u8]> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn is_object(&self) -> bool {
        matches!(self, Json::Object(_))
    }

    /// nlohmann's empty(): null and empty containers.
    pub fn is_empty(&self) -> bool {
        match self {
            Json::Null => true,
            Json::Array(a) => a.is_empty(),
            Json::Object(o) => o.is_empty(),
            _ => false,
        }
    }

    /// The value with every object's keys in byte order (nlohmann's plain
    /// json, a std::map; keys are already unique).
    pub fn sorted(&self) -> Json {
        match self {
            Json::Array(a) => Json::Array(a.iter().map(Json::sorted).collect()),
            Json::Object(o) => {
                let mut entries: Vec<(Vec<u8>, Json)> = o.iter().map(|(k, v)| (k.clone(), v.sorted())).collect();
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                Json::Object(entries)
            }
            other => other.clone(),
        }
    }
}

/// Sets `key` in an object's entries as ordered_json's operator[] does: a key
/// already there keeps its place and takes the new value.
pub fn object_set(entries: &mut Vec<(Vec<u8>, Json)>, key: Vec<u8>, value: Json) {
    match entries.iter_mut().find(|(k, _)| *k == key) {
        Some(entry) => entry.1 = value,
        None => entries.push((key, value)),
    }
}

// ---- parsing ----

/// nlohmann's parse(text, nullptr, false): None where it gives `discarded`.
pub fn parse(text: &[u8]) -> Option<Json> {
    parse_or_error(text).ok()
}

/// nlohmann's parse(text): the value, or the what() of the exception it
/// throws ("[json.exception.parse_error.101] parse error at line 1, column 2:
/// syntax error while parsing value - ..."). A port of its lexer and parser,
/// down to their quirks: a NUL byte ends the input, and "last read" quotes
/// everything read since the last string or number token.
pub fn parse_or_error(text: &[u8]) -> Result<Json, Vec<u8>> {
    Parser {
        lexer: Lexer::new(text),
        last: Token::Uninitialized,
    }
    .parse()
}

const EOF: i32 = -1;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Token {
    Uninitialized,
    LiteralTrue,
    LiteralFalse,
    LiteralNull,
    ValueString,
    ValueUnsigned,
    ValueInteger,
    ValueFloat,
    BeginArray,
    BeginObject,
    EndArray,
    EndObject,
    NameSeparator,
    ValueSeparator,
    ParseError,
    EndOfInput,
    LiteralOrValue,
}

impl Token {
    fn name(self) -> &'static str {
        match self {
            Token::Uninitialized => "<uninitialized>",
            Token::LiteralTrue => "true literal",
            Token::LiteralFalse => "false literal",
            Token::LiteralNull => "null literal",
            Token::ValueString => "string literal",
            Token::ValueUnsigned | Token::ValueInteger | Token::ValueFloat => "number literal",
            Token::BeginArray => "'['",
            Token::BeginObject => "'{'",
            Token::EndArray => "']'",
            Token::EndObject => "'}'",
            Token::NameSeparator => "':'",
            Token::ValueSeparator => "','",
            Token::ParseError => "<parse error>",
            Token::EndOfInput => "end of input",
            Token::LiteralOrValue => "'[', '{', or a literal",
        }
    }
}

/// The names nlohmann's lexer gives the control characters in its messages.
const CONTROL_NAMES: [&str; 32] = [
    "NUL", "SOH", "STX", "ETX", "EOT", "ENQ", "ACK", "BEL", "BS", "HT", "LF", "VT", "FF", "CR", "SO", "SI", "DLE",
    "DC1", "DC2", "DC3", "DC4", "NAK", "SYN", "ETB", "CAN", "EM", "SUB", "ESC", "FS", "GS", "RS", "US",
];

struct Lexer<'a> {
    s: &'a [u8],
    next: usize,
    current: i32,
    next_unget: bool,
    chars_read_total: usize,
    chars_read_current_line: usize,
    lines_read: usize,
    /// What was read since the last string or number token began, for "last read".
    token_string: Vec<u8>,
    /// A string's unescaped bytes, or a number's text.
    token_buffer: Vec<u8>,
    error_message: String,
    value_integer: i64,
    value_unsigned: u64,
    value_float: f64,
}

impl<'a> Lexer<'a> {
    fn new(s: &'a [u8]) -> Lexer<'a> {
        Lexer {
            s,
            next: 0,
            current: EOF,
            next_unget: false,
            chars_read_total: 0,
            chars_read_current_line: 0,
            lines_read: 0,
            token_string: Vec::new(),
            token_buffer: Vec::new(),
            error_message: String::new(),
            value_integer: 0,
            value_unsigned: 0,
            value_float: 0.0,
        }
    }

    fn get(&mut self) -> i32 {
        self.chars_read_total += 1;
        self.chars_read_current_line += 1;
        if self.next_unget {
            self.next_unget = false;
        } else if self.next < self.s.len() {
            self.current = i32::from(self.s[self.next]);
            self.next += 1;
        } else {
            self.current = EOF;
        }
        if self.current != EOF {
            self.token_string.push(self.current as u8);
        }
        if self.current == i32::from(b'\n') {
            self.lines_read += 1;
            self.chars_read_current_line = 0;
        }
        self.current
    }

    fn unget(&mut self) {
        self.next_unget = true;
        self.chars_read_total -= 1;
        if self.chars_read_current_line == 0 {
            if self.lines_read > 0 {
                self.lines_read -= 1;
            }
        } else {
            self.chars_read_current_line -= 1;
        }
        if self.current != EOF {
            self.token_string.pop();
        }
    }

    fn add(&mut self, c: i32) {
        self.token_buffer.push(c as u8);
    }

    fn reset(&mut self) {
        self.token_buffer.clear();
        self.token_string.clear();
        self.token_string.push(self.current as u8);
    }

    fn fail(&mut self, message: impl Into<String>) -> Token {
        self.error_message = message.into();
        Token::ParseError
    }

    /// The token text as nlohmann quotes it: control characters as <U+XXXX>,
    /// other bytes as they are (not necessarily UTF-8).
    fn token_text(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for &c in &self.token_string {
            if c <= 0x1F {
                out.extend_from_slice(format!("<U+{c:04X}>").as_bytes());
            } else {
                out.push(c);
            }
        }
        out
    }

    fn position(&self) -> String {
        format!("line {}, column {}", self.lines_read + 1, self.chars_read_current_line)
    }

    fn codepoint(&mut self) -> Option<u32> {
        let mut cp = 0;
        for factor in [12, 8, 4, 0] {
            let c = self.get();
            let digit = match u8::try_from(c) {
                Ok(d @ b'0'..=b'9') => d - b'0',
                Ok(d @ b'A'..=b'F') => d - b'A' + 10,
                Ok(d @ b'a'..=b'f') => d - b'a' + 10,
                _ => return None,
            };
            cp += u32::from(digit) << factor;
        }
        Some(cp)
    }

    /// Adds the current byte, then reads one byte per range and checks it.
    fn bytes_in_ranges(&mut self, ranges: &[(i32, i32)]) -> bool {
        self.add(self.current);
        for &(lo, hi) in ranges {
            let c = self.get();
            if lo <= c && c <= hi {
                self.add(c);
            } else {
                self.error_message = "invalid string: ill-formed UTF-8 byte".to_string();
                return false;
            }
        }
        true
    }

    fn scan_string(&mut self) -> Token {
        self.reset();
        loop {
            let c = self.get();
            match c {
                EOF => return self.fail("invalid string: missing closing quote"),
                0x22 => return Token::ValueString,
                0x5C => {
                    let e = self.get();
                    match u8::try_from(e) {
                        Ok(b'"') => self.add(0x22),
                        Ok(b'\\') => self.add(0x5C),
                        Ok(b'/') => self.add(0x2F),
                        Ok(b'b') => self.add(0x08),
                        Ok(b'f') => self.add(0x0C),
                        Ok(b'n') => self.add(0x0A),
                        Ok(b'r') => self.add(0x0D),
                        Ok(b't') => self.add(0x09),
                        Ok(b'u') => {
                            const HEX: &str = "invalid string: '\\u' must be followed by 4 hex digits";
                            const HIGH: &str =
                                "invalid string: surrogate U+D800..U+DBFF must be followed by U+DC00..U+DFFF";
                            let Some(cp1) = self.codepoint() else {
                                return self.fail(HEX);
                            };
                            let mut cp = cp1;
                            if (0xD800..=0xDBFF).contains(&cp1) {
                                if self.get() == i32::from(b'\\') && self.get() == i32::from(b'u') {
                                    let Some(cp2) = self.codepoint() else {
                                        return self.fail(HEX);
                                    };
                                    if (0xDC00..=0xDFFF).contains(&cp2) {
                                        cp = (cp1 << 10) + cp2 - 0x35F_DC00;
                                    } else {
                                        return self.fail(HIGH);
                                    }
                                } else {
                                    return self.fail(HIGH);
                                }
                            } else if (0xDC00..=0xDFFF).contains(&cp1) {
                                return self
                                    .fail("invalid string: surrogate U+DC00..U+DFFF must follow U+D800..U+DBFF");
                            }
                            let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                            let mut buf = [0; 4];
                            for &b in ch.encode_utf8(&mut buf).as_bytes() {
                                self.add(i32::from(b));
                            }
                        }
                        _ => return self.fail("invalid string: forbidden character after backslash"),
                    }
                }
                0x00..=0x1F => {
                    let name = CONTROL_NAMES[c as usize];
                    let alt = match c {
                        0x08 => " or \\b",
                        0x09 => " or \\t",
                        0x0A => " or \\n",
                        0x0C => " or \\f",
                        0x0D => " or \\r",
                        _ => "",
                    };
                    return self.fail(format!(
                        "invalid string: control character U+{c:04X} ({name}) must be escaped to \\u{c:04X}{alt}"
                    ));
                }
                0x20..=0x7F => self.add(c),
                0xC2..=0xDF => {
                    if !self.bytes_in_ranges(&[(0x80, 0xBF)]) {
                        return Token::ParseError;
                    }
                }
                0xE0 => {
                    if !self.bytes_in_ranges(&[(0xA0, 0xBF), (0x80, 0xBF)]) {
                        return Token::ParseError;
                    }
                }
                0xE1..=0xEC | 0xEE | 0xEF => {
                    if !self.bytes_in_ranges(&[(0x80, 0xBF), (0x80, 0xBF)]) {
                        return Token::ParseError;
                    }
                }
                0xED => {
                    if !self.bytes_in_ranges(&[(0x80, 0x9F), (0x80, 0xBF)]) {
                        return Token::ParseError;
                    }
                }
                0xF0 => {
                    if !self.bytes_in_ranges(&[(0x90, 0xBF), (0x80, 0xBF), (0x80, 0xBF)]) {
                        return Token::ParseError;
                    }
                }
                0xF1..=0xF3 => {
                    if !self.bytes_in_ranges(&[(0x80, 0xBF), (0x80, 0xBF), (0x80, 0xBF)]) {
                        return Token::ParseError;
                    }
                }
                0xF4 => {
                    if !self.bytes_in_ranges(&[(0x80, 0x8F), (0x80, 0xBF), (0x80, 0xBF)]) {
                        return Token::ParseError;
                    }
                }
                _ => return self.fail("invalid string: ill-formed UTF-8 byte"),
            }
        }
    }

    fn is_digit(c: i32) -> bool {
        (i32::from(b'0')..=i32::from(b'9')).contains(&c)
    }

    /// The number state machine of nlohmann's scan_number.
    fn scan_number(&mut self) -> Token {
        #[derive(Clone, Copy)]
        enum State {
            Minus,
            Zero,
            Any1,
            Decimal1,
            Decimal2,
            Exponent,
            Sign,
            Any2,
        }
        self.reset();
        let mut kind = Token::ValueUnsigned;
        self.add(self.current);
        let mut state = match u8::try_from(self.current) {
            Ok(b'-') => State::Minus,
            Ok(b'0') => State::Zero,
            _ => State::Any1,
        };
        loop {
            match state {
                State::Minus => {
                    kind = Token::ValueInteger;
                    let c = self.get();
                    if c == i32::from(b'0') {
                        self.add(c);
                        state = State::Zero;
                    } else if Self::is_digit(c) {
                        self.add(c);
                        state = State::Any1;
                    } else {
                        return self.fail("invalid number; expected digit after '-'");
                    }
                }
                State::Zero | State::Any1 => {
                    let c = self.get();
                    if c == i32::from(b'.') {
                        self.add(c);
                        state = State::Decimal1;
                    } else if c == i32::from(b'e') || c == i32::from(b'E') {
                        self.add(c);
                        state = State::Exponent;
                    } else if matches!(state, State::Any1) && Self::is_digit(c) {
                        self.add(c);
                    } else {
                        break;
                    }
                }
                State::Decimal1 => {
                    kind = Token::ValueFloat;
                    let c = self.get();
                    if Self::is_digit(c) {
                        self.add(c);
                        state = State::Decimal2;
                    } else {
                        return self.fail("invalid number; expected digit after '.'");
                    }
                }
                State::Decimal2 => {
                    let c = self.get();
                    if Self::is_digit(c) {
                        self.add(c);
                    } else if c == i32::from(b'e') || c == i32::from(b'E') {
                        self.add(c);
                        state = State::Exponent;
                    } else {
                        break;
                    }
                }
                State::Exponent => {
                    kind = Token::ValueFloat;
                    let c = self.get();
                    if c == i32::from(b'+') || c == i32::from(b'-') {
                        self.add(c);
                        state = State::Sign;
                    } else if Self::is_digit(c) {
                        self.add(c);
                        state = State::Any2;
                    } else {
                        return self.fail("invalid number; expected '+', '-', or digit after exponent");
                    }
                }
                State::Sign => {
                    let c = self.get();
                    if Self::is_digit(c) {
                        self.add(c);
                        state = State::Any2;
                    } else {
                        return self.fail("invalid number; expected digit after exponent sign");
                    }
                }
                State::Any2 => {
                    let c = self.get();
                    if Self::is_digit(c) {
                        self.add(c);
                    } else {
                        break;
                    }
                }
            }
        }
        self.unget();
        // The buffer holds only ASCII digits, signs, '.', 'e' and 'E'.
        let text = std::str::from_utf8(&self.token_buffer).unwrap_or("");
        // strtoull / strtoll; out of range falls back to strtod.
        if kind == Token::ValueUnsigned {
            if let Ok(v) = text.parse::<u64>() {
                self.value_unsigned = v;
                return Token::ValueUnsigned;
            }
        } else if kind == Token::ValueInteger {
            if let Ok(v) = text.parse::<i64>() {
                self.value_integer = v;
                return Token::ValueInteger;
            }
        }
        self.value_float = text.parse().unwrap_or(f64::NAN);
        Token::ValueFloat
    }

    fn scan_literal(&mut self, literal: &[u8], token: Token) -> Token {
        for &expected in &literal[1..] {
            if self.get() != i32::from(expected) {
                return self.fail("invalid literal");
            }
        }
        token
    }

    fn scan(&mut self) -> Token {
        if self.chars_read_total == 0 {
            // A UTF-8 byte order mark is skipped.
            if self.get() == 0xEF {
                if !(self.get() == 0xBB && self.get() == 0xBF) {
                    return self.fail("invalid BOM; must be 0xEF 0xBB 0xBF if given");
                }
            } else {
                self.unget();
            }
        }
        while matches!(u8::try_from(self.get()), Ok(b' ' | b'\t' | b'\n' | b'\r')) {}
        match self.current {
            EOF | 0 => Token::EndOfInput,
            c => match c as u8 {
                b'[' => Token::BeginArray,
                b']' => Token::EndArray,
                b'{' => Token::BeginObject,
                b'}' => Token::EndObject,
                b':' => Token::NameSeparator,
                b',' => Token::ValueSeparator,
                b't' => self.scan_literal(b"true", Token::LiteralTrue),
                b'f' => self.scan_literal(b"false", Token::LiteralFalse),
                b'n' => self.scan_literal(b"null", Token::LiteralNull),
                b'"' => self.scan_string(),
                b'-' | b'0'..=b'9' => self.scan_number(),
                _ => self.fail("invalid literal"),
            },
        }
    }
}

/// An array or object being parsed.
enum Frame {
    Array(Vec<Json>),
    Object(Vec<(Vec<u8>, Json)>, Vec<u8>),
}

struct Parser<'a> {
    lexer: Lexer<'a>,
    last: Token,
}

impl Parser<'_> {
    fn next_token(&mut self) -> Token {
        self.last = self.lexer.scan();
        self.last
    }

    /// parse_error 101 at the lexer's position.
    fn error(&self, message: &[u8]) -> Vec<u8> {
        let mut e = format!(
            "[json.exception.parse_error.101] parse error at {}: ",
            self.lexer.position()
        )
        .into_bytes();
        e.extend_from_slice(message);
        e
    }

    fn syntax_error(&self, expected: Token, context: &str) -> Vec<u8> {
        let mut m = format!("syntax error while parsing {context} - ").into_bytes();
        if self.last == Token::ParseError {
            m.extend_from_slice(self.lexer.error_message.as_bytes());
            m.extend_from_slice(b"; last read: '");
            m.extend_from_slice(&self.lexer.token_text());
            m.push(b'\'');
        } else {
            m.extend_from_slice(format!("unexpected {}", self.last.name()).as_bytes());
        }
        if expected != Token::Uninitialized {
            m.extend_from_slice(format!("; expected {}", expected.name()).as_bytes());
        }
        self.error(&m)
    }

    /// After a key's string token: the key, the separator, and the token after it.
    fn object_key(&mut self) -> Result<Vec<u8>, Vec<u8>> {
        if self.last != Token::ValueString {
            return Err(self.syntax_error(Token::ValueString, "object key"));
        }
        let key = std::mem::take(&mut self.lexer.token_buffer);
        if self.next_token() != Token::NameSeparator {
            return Err(self.syntax_error(Token::NameSeparator, "object separator"));
        }
        self.next_token();
        Ok(key)
    }

    fn parse(mut self) -> Result<Json, Vec<u8>> {
        self.next_token();
        let mut stack: Vec<Frame> = Vec::new();
        loop {
            // A value starts at the current token; `done` is set once one is complete.
            if stack.len() > MAX_DEPTH {
                let m = format!("syntax error while parsing value - nesting deeper than {MAX_DEPTH} levels");
                return Err(self.error(m.as_bytes()));
            }
            let mut done = match self.last {
                Token::BeginObject => {
                    if self.next_token() == Token::EndObject {
                        Some(Json::Object(Vec::new()))
                    } else {
                        let key = self.object_key()?;
                        stack.push(Frame::Object(Vec::new(), key));
                        continue;
                    }
                }
                Token::BeginArray => {
                    if self.next_token() == Token::EndArray {
                        Some(Json::Array(Vec::new()))
                    } else {
                        stack.push(Frame::Array(Vec::new()));
                        continue;
                    }
                }
                Token::ValueFloat => {
                    let v = self.lexer.value_float;
                    if !v.is_finite() {
                        let mut e = b"[json.exception.out_of_range.406] number overflow parsing '".to_vec();
                        e.extend_from_slice(&self.lexer.token_text());
                        e.push(b'\'');
                        return Err(e);
                    }
                    Some(Json::Float(v))
                }
                Token::LiteralFalse => Some(Json::Bool(false)),
                Token::LiteralTrue => Some(Json::Bool(true)),
                Token::LiteralNull => Some(Json::Null),
                Token::ValueInteger => Some(Json::Int(self.lexer.value_integer)),
                Token::ValueUnsigned => Some(Json::UInt(self.lexer.value_unsigned)),
                Token::ValueString => Some(Json::Str(std::mem::take(&mut self.lexer.token_buffer))),
                Token::ParseError => return Err(self.syntax_error(Token::Uninitialized, "value")),
                Token::EndOfInput if self.lexer.chars_read_total == 1 => {
                    return Err(self.error(
                        b"attempting to parse an empty input; check that your input string or stream contains the \
                          expected JSON",
                    ));
                }
                _ => return Err(self.syntax_error(Token::LiteralOrValue, "value")),
            };
            // Place each completed value; a container closing completes another.
            while let Some(value) = done.take() {
                match stack.last_mut() {
                    None => {
                        if self.next_token() != Token::EndOfInput {
                            return Err(self.syntax_error(Token::EndOfInput, "value"));
                        }
                        return Ok(value);
                    }
                    Some(Frame::Array(items)) => {
                        items.push(value);
                        if self.next_token() == Token::ValueSeparator {
                            self.next_token();
                        } else if self.last == Token::EndArray {
                            let Some(Frame::Array(items)) = stack.pop() else {
                                unreachable!()
                            };
                            done = Some(Json::Array(items));
                        } else {
                            return Err(self.syntax_error(Token::EndArray, "array"));
                        }
                    }
                    Some(Frame::Object(entries, key)) => {
                        object_set(entries, std::mem::take(key), value);
                        if self.next_token() == Token::ValueSeparator {
                            self.next_token();
                            let k = self.object_key()?;
                            if let Some(Frame::Object(_, key)) = stack.last_mut() {
                                *key = k;
                            }
                        } else if self.last == Token::EndObject {
                            let Some(Frame::Object(entries, _)) = stack.pop() else {
                                unreachable!()
                            };
                            done = Some(Json::Object(entries));
                        } else {
                            return Err(self.syntax_error(Token::EndObject, "object"));
                        }
                    }
                }
            }
        }
    }
}

// ---- dumping ----

/// nlohmann's dump(): compact, keys in the value's order.
pub fn dump(v: &Json) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    dump_into(v, &mut out)?;
    Ok(out)
}

pub fn dump_into(v: &Json, out: &mut Vec<u8>) -> Result<(), String> {
    match v {
        Json::Null => out.extend_from_slice(b"null"),
        Json::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        Json::Int(i) => out.extend_from_slice(i.to_string().as_bytes()),
        Json::UInt(u) => out.extend_from_slice(u.to_string().as_bytes()),
        Json::Float(f) => format_float(*f, out),
        Json::Str(s) => dump_string(s, out)?,
        Json::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                dump_into(item, out)?;
            }
            out.push(b']');
        }
        Json::Object(entries) => {
            out.push(b'{');
            for (i, (k, item)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                dump_string(k, out)?;
                out.push(b':');
                dump_into(item, out)?;
            }
            out.push(b'}');
        }
    }
    Ok(())
}

/// Bjoern Hoehrmann's UTF-8 decoder table, as nlohmann's serializer has it
/// (byte classes, then the state transitions).
#[rustfmt::skip]
const UTF8D: [u8; 400] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    8, 8, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    0xA, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x4, 0x3, 0x3,
    0xB, 0x6, 0x6, 0x6, 0x5, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8,
    0x0, 0x1, 0x2, 0x3, 0x5, 0x8, 0x7, 0x1, 0x1, 0x1, 0x4, 0x6, 0x1, 0x1, 0x1, 0x1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1,
    1, 2, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 1,
    1, 3, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];
const UTF8_ACCEPT: u8 = 0;
const UTF8_REJECT: u8 = 1;

/// A string between quotes, escaped as nlohmann's serializer (ensure_ascii off):
/// \" \\ \b \t \n \f \r, other control characters as \u00xx, the rest as is.
/// Bytes that are not UTF-8 are refused with nlohmann's type_error 316.
pub fn dump_string(s: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
    out.push(b'"');
    let mut state = UTF8_ACCEPT;
    let mut codepoint: u32 = 0;
    for (i, &byte) in s.iter().enumerate() {
        let class = UTF8D[byte as usize];
        codepoint = if state != UTF8_ACCEPT {
            (u32::from(byte) & 0x3F) | (codepoint << 6)
        } else {
            (0xFFu32 >> class) & u32::from(byte)
        };
        state = UTF8D[256 + usize::from(state) * 16 + usize::from(class)];
        match state {
            UTF8_ACCEPT => match codepoint {
                0x08 => out.extend_from_slice(b"\\b"),
                0x09 => out.extend_from_slice(b"\\t"),
                0x0A => out.extend_from_slice(b"\\n"),
                0x0C => out.extend_from_slice(b"\\f"),
                0x0D => out.extend_from_slice(b"\\r"),
                0x22 => out.extend_from_slice(b"\\\""),
                0x5C => out.extend_from_slice(b"\\\\"),
                0x00..=0x1F => out.extend_from_slice(format!("\\u{codepoint:04x}").as_bytes()),
                _ => out.push(byte),
            },
            UTF8_REJECT => {
                return Err(format!(
                    "[json.exception.type_error.316] invalid UTF-8 byte at index {i}: 0x{byte:02X}"
                ));
            }
            _ => out.push(byte), // inside a multi-byte sequence
        }
    }
    if state != UTF8_ACCEPT {
        let last = s[s.len() - 1];
        return Err(format!(
            "[json.exception.type_error.316] incomplete UTF-8 string; last byte: 0x{last:02X}"
        ));
    }
    out.push(b'"');
    Ok(())
}

// ---- nlohmann's float printing: Grisu2 (Loitsch), then %g-like formatting ----

#[derive(Clone, Copy)]
struct DiyFp {
    f: u64,
    e: i32,
}

impl DiyFp {
    fn sub(x: DiyFp, y: DiyFp) -> DiyFp {
        DiyFp { f: x.f - y.f, e: x.e }
    }

    /// round(x.f * y.f / 2^64), exponents added (+64).
    fn mul(x: DiyFp, y: DiyFp) -> DiyFp {
        let (u_lo, u_hi) = (x.f & 0xFFFF_FFFF, x.f >> 32);
        let (v_lo, v_hi) = (y.f & 0xFFFF_FFFF, y.f >> 32);
        let p0 = u_lo * v_lo;
        let p1 = u_lo * v_hi;
        let p2 = u_hi * v_lo;
        let p3 = u_hi * v_hi;
        let mut q = (p0 >> 32) + (p1 & 0xFFFF_FFFF) + (p2 & 0xFFFF_FFFF);
        q += 1 << 31; // round, ties up
        let h = p3 + (p2 >> 32) + (p1 >> 32) + (q >> 32);
        DiyFp {
            f: h,
            e: x.e + y.e + 64,
        }
    }

    fn normalize(mut x: DiyFp) -> DiyFp {
        while x.f >> 63 == 0 {
            x.f <<= 1;
            x.e -= 1;
        }
        x
    }

    fn normalize_to(x: DiyFp, e: i32) -> DiyFp {
        DiyFp { f: x.f << (x.e - e), e }
    }
}

/// (w, m-, m+) for a finite positive value.
fn compute_boundaries(value: f64) -> (DiyFp, DiyFp, DiyFp) {
    const PRECISION: i32 = 53;
    const BIAS: i32 = 1024 - 1 + (PRECISION - 1);
    const MIN_EXP: i32 = 1 - BIAS;
    const HIDDEN: u64 = 1 << (PRECISION - 1);
    let bits = value.to_bits();
    let e = bits >> (PRECISION - 1);
    let f = bits & (HIDDEN - 1);
    let v = if e == 0 {
        DiyFp { f, e: MIN_EXP }
    } else {
        DiyFp {
            f: f + HIDDEN,
            e: e as i32 - BIAS,
        }
    };
    let lower_boundary_is_closer = f == 0 && e > 1;
    let m_plus = DiyFp {
        f: 2 * v.f + 1,
        e: v.e - 1,
    };
    let m_minus = if lower_boundary_is_closer {
        DiyFp {
            f: 4 * v.f - 1,
            e: v.e - 2,
        }
    } else {
        DiyFp {
            f: 2 * v.f - 1,
            e: v.e - 1,
        }
    };
    let w_plus = DiyFp::normalize(m_plus);
    let w_minus = DiyFp::normalize_to(m_minus, w_plus.e);
    (DiyFp::normalize(v), w_minus, w_plus)
}

const ALPHA: i32 = -60;

#[rustfmt::skip]
const CACHED_POWERS: [(u64, i32, i32); 79] = [
    (0xAB70FE17C79AC6CA, -1060, -300), (0xFF77B1FCBEBCDC4F, -1034, -292), (0xBE5691EF416BD60C, -1007, -284),
    (0x8DD01FAD907FFC3C, -980, -276), (0xD3515C2831559A83, -954, -268), (0x9D71AC8FADA6C9B5, -927, -260),
    (0xEA9C227723EE8BCB, -901, -252), (0xAECC49914078536D, -874, -244), (0x823C12795DB6CE57, -847, -236),
    (0xC21094364DFB5637, -821, -228), (0x9096EA6F3848984F, -794, -220), (0xD77485CB25823AC7, -768, -212),
    (0xA086CFCD97BF97F4, -741, -204), (0xEF340A98172AACE5, -715, -196), (0xB23867FB2A35B28E, -688, -188),
    (0x84C8D4DFD2C63F3B, -661, -180), (0xC5DD44271AD3CDBA, -635, -172), (0x936B9FCEBB25C996, -608, -164),
    (0xDBAC6C247D62A584, -582, -156), (0xA3AB66580D5FDAF6, -555, -148), (0xF3E2F893DEC3F126, -529, -140),
    (0xB5B5ADA8AAFF80B8, -502, -132), (0x87625F056C7C4A8B, -475, -124), (0xC9BCFF6034C13053, -449, -116),
    (0x964E858C91BA2655, -422, -108), (0xDFF9772470297EBD, -396, -100), (0xA6DFBD9FB8E5B88F, -369, -92),
    (0xF8A95FCF88747D94, -343, -84), (0xB94470938FA89BCF, -316, -76), (0x8A08F0F8BF0F156B, -289, -68),
    (0xCDB02555653131B6, -263, -60), (0x993FE2C6D07B7FAC, -236, -52), (0xE45C10C42A2B3B06, -210, -44),
    (0xAA242499697392D3, -183, -36), (0xFD87B5F28300CA0E, -157, -28), (0xBCE5086492111AEB, -130, -20),
    (0x8CBCCC096F5088CC, -103, -12), (0xD1B71758E219652C, -77, -4), (0x9C40000000000000, -50, 4),
    (0xE8D4A51000000000, -24, 12), (0xAD78EBC5AC620000, 3, 20), (0x813F3978F8940984, 30, 28),
    (0xC097CE7BC90715B3, 56, 36), (0x8F7E32CE7BEA5C70, 83, 44), (0xD5D238A4ABE98068, 109, 52),
    (0x9F4F2726179A2245, 136, 60), (0xED63A231D4C4FB27, 162, 68), (0xB0DE65388CC8ADA8, 189, 76),
    (0x83C7088E1AAB65DB, 216, 84), (0xC45D1DF942711D9A, 242, 92), (0x924D692CA61BE758, 269, 100),
    (0xDA01EE641A708DEA, 295, 108), (0xA26DA3999AEF774A, 322, 116), (0xF209787BB47D6B85, 348, 124),
    (0xB454E4A179DD1877, 375, 132), (0x865B86925B9BC5C2, 402, 140), (0xC83553C5C8965D3D, 428, 148),
    (0x952AB45CFA97A0B3, 455, 156), (0xDE469FBD99A05FE3, 481, 164), (0xA59BC234DB398C25, 508, 172),
    (0xF6C69A72A3989F5C, 534, 180), (0xB7DCBF5354E9BECE, 561, 188), (0x88FCF317F22241E2, 588, 196),
    (0xCC20CE9BD35C78A5, 614, 204), (0x98165AF37B2153DF, 641, 212), (0xE2A0B5DC971F303A, 667, 220),
    (0xA8D9D1535CE3B396, 694, 228), (0xFB9B7CD9A4A7443C, 720, 236), (0xBB764C4CA7A44410, 747, 244),
    (0x8BAB8EEFB6409C1A, 774, 252), (0xD01FEF10A657842C, 800, 260), (0x9B10A4E5E9913129, 827, 268),
    (0xE7109BFBA19C0C9D, 853, 276), (0xAC2820D9623BF429, 880, 284), (0x80444B5E7AA7CF85, 907, 292),
    (0xBF21E44003ACDD2D, 933, 300), (0x8E679C2F5E44FF8F, 960, 308), (0xD433179D9C8CB841, 986, 316),
    (0x9E19DB92B4E31BA9, 1013, 324),
];

/// A cached power c = f * 2^e ~= 10^k such that alpha <= e_c + e + 64 <= gamma.
fn cached_power(e: i32) -> (u64, i32, i32) {
    let f = ALPHA - e - 1;
    let k = (f * 78913) / (1 << 18) + i32::from(f > 0);
    let index = (300 + k + 7) / 8;
    CACHED_POWERS[index as usize]
}

/// k such that 10^(k-1) <= n < 10^k, and 10^(k-1).
fn find_largest_pow10(n: u32) -> (i32, u32) {
    let mut pow10 = 1_000_000_000u32;
    let mut k = 10;
    while k > 1 && n < pow10 {
        pow10 /= 10;
        k -= 1;
    }
    (k, pow10)
}

fn grisu2_round(buf: &mut [u8], dist: u64, delta: u64, mut rest: u64, ten_k: u64) {
    let last = buf.len() - 1;
    while rest < dist && delta - rest >= ten_k && (rest + ten_k < dist || dist - rest > rest + ten_k - dist) {
        buf[last] -= 1;
        rest += ten_k;
    }
}

/// The digits and decimal exponent of a finite positive value.
fn grisu2(value: f64) -> (Vec<u8>, i32) {
    let (v, m_minus, m_plus) = compute_boundaries(value);
    let (cf, ce, ck) = cached_power(m_plus.e);
    let c = DiyFp { f: cf, e: ce };
    let w = DiyFp::mul(v, c);
    let w_minus = DiyFp::mul(m_minus, c);
    let w_plus = DiyFp::mul(m_plus, c);
    let m_minus = DiyFp {
        f: w_minus.f + 1,
        e: w_minus.e,
    };
    let m_plus = DiyFp {
        f: w_plus.f - 1,
        e: w_plus.e,
    };
    let mut decimal_exponent = -ck;
    let mut buf = Vec::with_capacity(17);

    // grisu2_digit_gen
    let mut delta = DiyFp::sub(m_plus, m_minus).f;
    let mut dist = DiyFp::sub(m_plus, w).f;
    let one_e = m_plus.e; // one = 2^-e * 2^e
    let one_f = 1u64 << -one_e;
    let mut p1 = (m_plus.f >> -one_e) as u32;
    let mut p2 = m_plus.f & (one_f - 1);
    let (k, mut pow10) = find_largest_pow10(p1);
    let mut n = k;
    while n > 0 {
        let d = p1 / pow10;
        let r = p1 % pow10;
        buf.push(b'0' + d as u8);
        p1 = r;
        n -= 1;
        let rest = (u64::from(p1) << -one_e) + p2;
        if rest <= delta {
            decimal_exponent += n;
            let ten_n = u64::from(pow10) << -one_e;
            grisu2_round(&mut buf, dist, delta, rest, ten_n);
            return (buf, decimal_exponent);
        }
        pow10 /= 10;
    }
    let mut m = 0;
    loop {
        p2 *= 10;
        let d = p2 >> -one_e;
        let r = p2 & (one_f - 1);
        buf.push(b'0' + d as u8);
        p2 = r;
        m += 1;
        delta *= 10;
        dist *= 10;
        if p2 <= delta {
            break;
        }
    }
    decimal_exponent -= m;
    grisu2_round(&mut buf, dist, delta, p2, one_f);
    (buf, decimal_exponent)
}

/// A finite double as nlohmann prints it.
pub fn format_float(value: f64, out: &mut Vec<u8>) {
    if !value.is_finite() {
        out.extend_from_slice(b"null");
        return;
    }
    let mut value = value;
    if value.is_sign_negative() {
        value = -value;
        out.push(b'-');
    }
    if value == 0.0 {
        out.extend_from_slice(b"0.0");
        return;
    }
    let (digits, decimal_exponent) = grisu2(value);
    const MIN_EXP: i32 = -4;
    const MAX_EXP: i32 = 15; // digits10 of double
    let k = digits.len() as i32;
    let n = k + decimal_exponent;
    if k <= n && n <= MAX_EXP {
        // digits[000].0
        out.extend_from_slice(&digits);
        out.extend(std::iter::repeat_n(b'0', (n - k) as usize));
        out.extend_from_slice(b".0");
    } else if 0 < n && n <= MAX_EXP {
        // dig.its
        out.extend_from_slice(&digits[..n as usize]);
        out.push(b'.');
        out.extend_from_slice(&digits[n as usize..]);
    } else if MIN_EXP < n && n <= 0 {
        // 0.[000]digits
        out.extend_from_slice(b"0.");
        out.extend(std::iter::repeat_n(b'0', (-n) as usize));
        out.extend_from_slice(&digits);
    } else {
        // d[.igits]e+NN
        out.push(digits[0]);
        if k > 1 {
            out.push(b'.');
            out.extend_from_slice(&digits[1..]);
        }
        out.push(b'e');
        let e = n - 1;
        out.push(if e < 0 { b'-' } else { b'+' });
        out.extend_from_slice(format!("{:02}", e.unsigned_abs()).as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(text: &str) -> Option<String> {
        parse(text.as_bytes()).map(|v| String::from_utf8(dump(&v).unwrap()).unwrap())
    }

    fn float(v: f64) -> String {
        let mut out = Vec::new();
        format_float(v, &mut out);
        String::from_utf8(out).unwrap()
    }

    // Expected values are nlohmann 3.12's output (checked with a C++ probe, which also
    // agreed on 2.2 million random doubles).
    #[test]
    fn floats_print_as_nlohmann() {
        assert_eq!(float(1e-5), "1e-05");
        assert_eq!(float(1.5e-7), "1.5e-07");
        assert_eq!(float(100.0), "100.0");
        assert_eq!(float(0.1), "0.1");
        assert_eq!(float(0.0001), "0.0001");
        assert_eq!(float(1e15), "1e+15");
        assert_eq!(float(123456789012345.0), "123456789012345.0");
        assert_eq!(float(1e16), "1e+16");
        assert_eq!(float(1.5e300), "1.5e+300");
        assert_eq!(float(-2.5), "-2.5");
        assert_eq!(float(-0.0), "-0.0");
        assert_eq!(float(0.0), "0.0");
        assert_eq!(float(1.0 / 3.0), "0.3333333333333333");
        assert_eq!(float(5e-324), "5e-324");
        assert_eq!(float(f64::MAX), "1.7976931348623157e+308");
        assert_eq!(float(123456.789), "123456.789");
        assert_eq!(float(1.7976931348623157e-300), "1.7976931348623157e-300");
    }

    #[test]
    fn numbers_keep_their_kind() {
        assert_eq!(roundtrip("1").as_deref(), Some("1"));
        assert_eq!(roundtrip("-0").as_deref(), Some("0"));
        assert_eq!(roundtrip("-0.0").as_deref(), Some("-0.0"));
        assert_eq!(roundtrip("1.0").as_deref(), Some("1.0"));
        assert_eq!(roundtrip("1e2").as_deref(), Some("100.0"));
        assert_eq!(roundtrip("1E-5").as_deref(), Some("1e-05"));
        assert_eq!(
            roundtrip("18446744073709551615").as_deref(),
            Some("18446744073709551615")
        );
        assert_eq!(
            roundtrip("18446744073709551616").as_deref(),
            Some("1.8446744073709552e+19")
        );
        assert_eq!(
            roundtrip("-9223372036854775809").as_deref(),
            Some("-9.223372036854776e+18")
        );
        assert_eq!(roundtrip("1e400"), None);
        assert_eq!(roundtrip("01"), None);
        assert_eq!(roundtrip("1."), None);
        assert_eq!(roundtrip(".5"), None);
        assert_eq!(roundtrip("+1"), None);
    }

    #[test]
    fn strings_escape_as_nlohmann() {
        assert_eq!(
            roundtrip(concat!(
                r#""a\"b\\c\/d\b\f\n\r\t\u0001\u001f\u007f é \"#,
                r#"u00e9 \ud83d\ude00""#
            ))
            .as_deref(),
            Some("\"a\\\"b\\\\c/d\\b\\f\\n\\r\\t\\u0001\\u001f\u{7f} é é 😀\"")
        );
        assert_eq!(roundtrip(r#""\ud800""#), None);
        assert_eq!(roundtrip(r#""\udc00""#), None);
        assert_eq!(roundtrip("\"tab\there\""), None);
        assert_eq!(roundtrip("\"\u{0}\""), None);
        let mut out = Vec::new();
        assert_eq!(
            dump_string(b"ab\xFFc", &mut out),
            Err("[json.exception.type_error.316] invalid UTF-8 byte at index 2: 0xFF".to_string())
        );
        assert_eq!(
            dump_string(b"ab\xE2\x82", &mut out),
            Err("[json.exception.type_error.316] incomplete UTF-8 string; last byte: 0x82".to_string())
        );
        assert_eq!(
            dump_string(b"\xE2\x41", &mut out),
            Err("[json.exception.type_error.316] invalid UTF-8 byte at index 1: 0x41".to_string())
        );
    }

    #[test]
    fn objects_keep_order_and_the_first_place_of_a_repeated_key() {
        assert_eq!(
            roundtrip(r#" {"b": 1, "a": [true, null, {}], "b": 2} "#).as_deref(),
            Some(r#"{"b":2,"a":[true,null,{}]}"#)
        );
        let v = parse(br#"{"b": {"d": 1, "c": 2}, "a": 3}"#).unwrap().sorted();
        assert_eq!(dump(&v).unwrap(), br#"{"a":3,"b":{"c":2,"d":1}}"#);
        assert_eq!(roundtrip("\u{feff}[1]").as_deref(), Some("[1]"));
        assert_eq!(roundtrip(" \u{feff}[1]"), None);
        assert_eq!(roundtrip(""), None);
        assert_eq!(roundtrip("[1,]"), None);
        assert_eq!(roundtrip("{\"a\" 1}"), None);
        assert_eq!(roundtrip("[1] x"), None);
        assert_eq!(roundtrip(&"[".repeat(MAX_DEPTH + 2)), None);
    }
}
