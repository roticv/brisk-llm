//! A small regular-expression matcher for the agent's `grep` tool: the
//! common syntax (literals, `.`, classes `[a-z_]` and `[^...]`, `\d \w \s`
//! and their negations, `\b`, `^ $`, groups, `|`, `* + ? {m,n}`), compiled to
//! a Thompson NFA and run as a Pike VM, so the time is linear in the line
//! (no backtracking blow-up on a model's pattern). Bytes, ASCII semantics;
//! other UTF-8 bytes match themselves.

/// A set of bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Set([u64; 4]);

impl Set {
    fn empty() -> Set {
        Set([0; 4])
    }
    fn add(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1 << (b & 63);
    }
    fn has(&self, b: u8) -> bool {
        self.0[(b >> 6) as usize] & (1 << (b & 63)) != 0
    }
    fn range(&mut self, lo: u8, hi: u8) {
        for b in lo..=hi {
            self.add(b);
        }
    }
    fn negate(&mut self) {
        for w in &mut self.0 {
            *w = !*w;
        }
    }
    fn union(&mut self, o: &Set) {
        for (w, x) in self.0.iter_mut().zip(o.0) {
            *w |= x;
        }
    }
    /// Adds the other case of every ASCII letter.
    fn fold_case(&mut self) {
        for b in b'a'..=b'z' {
            let u = b.to_ascii_uppercase();
            if self.has(b) || self.has(u) {
                self.add(b);
                self.add(u);
            }
        }
    }
}

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// An atom repeated min..=max times (INF: no bound).
type Piece = (Node, u32, u32);
/// Alternatives, each a sequence.
type Alternation = Vec<Vec<Piece>>;

#[derive(Clone)]
enum Node {
    Bytes(Set),
    Bol,
    Eol,
    WordBoundary(bool),
    Group(Alternation),
}

/// Repetition counts above this are refused (the program is expanded).
const MAX_REPEAT: u32 = 100;
const INF: u32 = u32::MAX;

struct Parser<'a> {
    p: &'a [u8],
    i: usize,
    icase: bool,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.p.get(self.i).copied()
    }

    fn alternation(&mut self, depth: usize) -> Result<Alternation, String> {
        if depth > 32 {
            return Err("groups nested too deeply".into());
        }
        let mut alts = vec![self.sequence(depth)?];
        while self.peek() == Some(b'|') {
            self.i += 1;
            alts.push(self.sequence(depth)?);
        }
        Ok(alts)
    }

    fn sequence(&mut self, depth: usize) -> Result<Vec<Piece>, String> {
        let mut seq = Vec::new();
        while let Some(c) = self.peek() {
            if c == b'|' || c == b')' {
                break;
            }
            let atom = self.atom(depth)?;
            let (min, max) = self.quantifier()?;
            if (min, max) != (1, 1) && matches!(atom, Node::Bol | Node::Eol | Node::WordBoundary(_)) {
                return Err("a quantifier after an anchor".into());
            }
            seq.push((atom, min, max));
        }
        Ok(seq)
    }

    fn number(&mut self) -> Option<u32> {
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        std::str::from_utf8(&self.p[start..self.i]).ok()?.parse().ok()
    }

    fn quantifier(&mut self) -> Result<(u32, u32), String> {
        let q = match self.peek() {
            Some(b'*') => (0, INF),
            Some(b'+') => (1, INF),
            Some(b'?') => (0, 1),
            Some(b'{') => {
                let save = self.i;
                self.i += 1;
                let Some(min) = self.number() else {
                    self.i = save; // a literal brace
                    return Ok((1, 1));
                };
                let max = if self.peek() == Some(b',') {
                    self.i += 1;
                    if self.peek() == Some(b'}') {
                        INF
                    } else {
                        self.number().unwrap_or(INF)
                    }
                } else {
                    min
                };
                if self.peek() != Some(b'}') {
                    self.i = save;
                    return Ok((1, 1));
                }
                if min > MAX_REPEAT || (max != INF && (max > MAX_REPEAT || max < min)) {
                    return Err("a repetition count above 100, or {m,n} with n < m".into());
                }
                (min, max)
            }
            _ => return Ok((1, 1)),
        };
        self.i += 1;
        if self.peek() == Some(b'?') {
            self.i += 1; // lazy: the same lines match
        }
        if matches!(self.peek(), Some(b'*' | b'+' | b'?')) {
            return Err("a quantifier follows a quantifier".into());
        }
        Ok(q)
    }

    fn escape_set(c: u8) -> Option<Set> {
        let mut s = Set::empty();
        match c.to_ascii_lowercase() {
            b'd' => s.range(b'0', b'9'),
            b'w' => {
                s.range(b'a', b'z');
                s.range(b'A', b'Z');
                s.range(b'0', b'9');
                s.add(b'_');
            }
            b's' => {
                for b in [b' ', b'\t', b'\n', b'\r', 0x0B, 0x0C] {
                    s.add(b);
                }
            }
            _ => return None,
        }
        if c.is_ascii_uppercase() {
            s.negate();
        }
        Some(s)
    }

    fn escaped_byte(c: u8) -> u8 {
        match c {
            b'n' => b'\n',
            b't' => b'\t',
            b'r' => b'\r',
            other => other,
        }
    }

    fn atom(&mut self, depth: usize) -> Result<Node, String> {
        let c = self.peek().expect("called with input left");
        self.i += 1;
        let mut set = Set::empty();
        match c {
            b'.' => {
                set.negate();
                return Ok(Node::Bytes(set));
            }
            b'^' => return Ok(Node::Bol),
            b'$' => return Ok(Node::Eol),
            b'(' => {
                if self.p[self.i..].starts_with(b"?:") {
                    self.i += 2;
                }
                let inner = self.alternation(depth + 1)?;
                if self.peek() != Some(b')') {
                    return Err("an unclosed group '('".into());
                }
                self.i += 1;
                return Ok(Node::Group(inner));
            }
            b'*' | b'+' | b'?' => return Err(format!("nothing to repeat before '{}'", c as char)),
            b'[' => return self.class(),
            b'\\' => {
                let Some(e) = self.peek() else {
                    return Err("a trailing backslash".into());
                };
                self.i += 1;
                if e == b'b' || e == b'B' {
                    return Ok(Node::WordBoundary(e == b'b'));
                }
                match Self::escape_set(e) {
                    Some(s) => set = s,
                    None => set.add(Self::escaped_byte(e)),
                }
            }
            other => set.add(other),
        }
        if self.icase {
            set.fold_case();
        }
        Ok(Node::Bytes(set))
    }

    fn class(&mut self) -> Result<Node, String> {
        let mut set = Set::empty();
        let negated = self.peek() == Some(b'^');
        if negated {
            self.i += 1;
        }
        let mut first = true;
        loop {
            let Some(c) = self.peek() else {
                return Err("an unclosed class '['".into());
            };
            self.i += 1;
            if c == b']' && !first {
                break;
            }
            first = false;
            let lo = if c == b'\\' {
                let Some(e) = self.peek() else {
                    return Err("an unclosed class '['".into());
                };
                self.i += 1;
                if let Some(s) = Self::escape_set(e) {
                    set.union(&s);
                    continue;
                }
                Self::escaped_byte(e)
            } else {
                c
            };
            if self.peek() == Some(b'-') && self.p.get(self.i + 1).is_some_and(|&n| n != b']') {
                self.i += 1;
                let mut hi = self.peek().expect("checked above");
                self.i += 1;
                if hi == b'\\' {
                    let Some(e) = self.peek() else {
                        return Err("an unclosed class '['".into());
                    };
                    self.i += 1;
                    hi = Self::escaped_byte(e);
                }
                if hi < lo {
                    return Err("a class range out of order".into());
                }
                set.range(lo, hi);
            } else {
                set.add(lo);
            }
        }
        if self.icase {
            set.fold_case();
        }
        if negated {
            set.negate();
        }
        Ok(Node::Bytes(set))
    }
}

#[derive(Clone, Copy)]
enum Inst {
    Bytes(Set),
    Split(usize, usize),
    Jmp(usize),
    Bol,
    Eol,
    WordBoundary(bool),
    Match,
}

/// The most instructions a pattern may compile to.
const MAX_PROGRAM: usize = 20_000;

/// A compiled pattern.
pub struct Regex {
    prog: Vec<Inst>,
}

struct Compiler {
    prog: Vec<Inst>,
}

impl Compiler {
    fn emit(&mut self, i: Inst) -> Result<usize, String> {
        if self.prog.len() >= MAX_PROGRAM {
            return Err("the pattern is too large".into());
        }
        self.prog.push(i);
        Ok(self.prog.len() - 1)
    }

    fn alternation(&mut self, alts: &[Vec<Piece>]) -> Result<(), String> {
        if alts.len() == 1 {
            return self.sequence(&alts[0]);
        }
        let mut jumps = Vec::new();
        for (k, seq) in alts.iter().enumerate() {
            if k + 1 < alts.len() {
                let split = self.emit(Inst::Split(0, 0))?;
                self.sequence(seq)?;
                jumps.push(self.emit(Inst::Jmp(0))?);
                let next = self.prog.len();
                self.prog[split] = Inst::Split(split + 1, next);
            } else {
                self.sequence(seq)?;
            }
        }
        let end = self.prog.len();
        for j in jumps {
            self.prog[j] = Inst::Jmp(end);
        }
        Ok(())
    }

    fn sequence(&mut self, seq: &[Piece]) -> Result<(), String> {
        for (node, min, max) in seq {
            for _ in 0..*min {
                self.node(node)?;
            }
            if *max == INF {
                // e*: L: split(body, out); body; jmp L
                let l = self.emit(Inst::Split(0, 0))?;
                self.node(node)?;
                self.emit(Inst::Jmp(l))?;
                let out = self.prog.len();
                self.prog[l] = Inst::Split(l + 1, out);
            } else {
                let mut splits = Vec::new();
                for _ in *min..*max {
                    splits.push(self.emit(Inst::Split(0, 0))?);
                    self.node(node)?;
                }
                let out = self.prog.len();
                for s in splits {
                    self.prog[s] = Inst::Split(s + 1, out);
                }
            }
        }
        Ok(())
    }

    fn node(&mut self, node: &Node) -> Result<(), String> {
        match node {
            Node::Bytes(s) => self.emit(Inst::Bytes(*s)).map(|_| ()),
            Node::Bol => self.emit(Inst::Bol).map(|_| ()),
            Node::Eol => self.emit(Inst::Eol).map(|_| ()),
            Node::WordBoundary(b) => self.emit(Inst::WordBoundary(*b)).map(|_| ()),
            Node::Group(alts) => self.alternation(alts),
        }
    }
}

impl Regex {
    pub fn new(pattern: &[u8], ignore_case: bool) -> Result<Regex, String> {
        let mut p = Parser {
            p: pattern,
            i: 0,
            icase: ignore_case,
        };
        let alts = p.alternation(0)?;
        if p.i < pattern.len() {
            return Err("an unmatched ')'".into());
        }
        let mut c = Compiler { prog: Vec::new() };
        c.alternation(&alts)?;
        c.emit(Inst::Match)?;
        Ok(Regex { prog: c.prog })
    }

    /// Adds the thread at `pc` (and what its jumps and assertions lead to) at `pos`.
    fn add(&self, list: &mut Vec<usize>, seen: &mut [u32], epoch: u32, pc: usize, text: &[u8], pos: usize) -> bool {
        let mut stack = vec![pc];
        while let Some(pc) = stack.pop() {
            if seen[pc] == epoch {
                continue;
            }
            seen[pc] = epoch;
            match self.prog[pc] {
                Inst::Jmp(t) => stack.push(t),
                Inst::Split(a, b) => {
                    stack.push(b);
                    stack.push(a);
                }
                Inst::Bol => {
                    if pos == 0 {
                        stack.push(pc + 1);
                    }
                }
                Inst::Eol => {
                    if pos == text.len() {
                        stack.push(pc + 1);
                    }
                }
                Inst::WordBoundary(want) => {
                    let before = pos > 0 && is_word(text[pos - 1]);
                    let after = pos < text.len() && is_word(text[pos]);
                    if (before != after) == want {
                        stack.push(pc + 1);
                    }
                }
                Inst::Match => return true,
                Inst::Bytes(_) => list.push(pc),
            }
        }
        false
    }

    /// Whether the pattern matches anywhere in `text` (one line).
    pub fn is_match(&self, text: &[u8]) -> bool {
        let mut seen = vec![0u32; self.prog.len()];
        let mut epoch = 0u32;
        // Threads that consumed the byte before `pos`: the instruction each continues at.
        let mut carried: Vec<usize> = Vec::new();
        let mut waiting: Vec<usize> = Vec::new();
        for pos in 0..=text.len() {
            epoch += 1;
            waiting.clear();
            for &pc in &carried {
                if self.add(&mut waiting, &mut seen, epoch, pc, text, pos) {
                    return true;
                }
            }
            // A new thread starts at every position (an unanchored search).
            if self.add(&mut waiting, &mut seen, epoch, 0, text, pos) {
                return true;
            }
            if pos == text.len() {
                break;
            }
            let b = text[pos];
            carried.clear();
            for &pc in &waiting {
                if let Inst::Bytes(s) = self.prog[pc] {
                    if s.has(b) {
                        carried.push(pc + 1);
                    }
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(p: &str, t: &str) -> bool {
        Regex::new(p.as_bytes(), false).unwrap().is_match(t.as_bytes())
    }

    #[test]
    fn matches_the_common_syntax() {
        assert!(m("def add", "    def add(a, b):"));
        assert!(m(r"def add\(", "def add(a)"));
        assert!(!m(r"def add\(", "def adder(a)"));
        assert!(m("^def", "def x"));
        assert!(!m("^def", " def x"));
        assert!(m(r"x\)$", "f(x)"));
        assert!(m("foo|bar", "a bar"));
        assert!(m("(foo|bar)baz", "barbaz"));
        assert!(!m("(foo|bar)baz", "barbax"));
        assert!(m(r"\d+\.\d*", "v 1.5"));
        assert!(m(r"[A-Z_][A-Z0-9_]*\s*=", "MAX_N = 3"));
        assert!(!m("[^a-z]", "abc"));
        assert!(m(r"\bint\b", "x: int"));
        assert!(!m(r"\bint\b", "print"));
        assert!(m("a{2,3}", "caab"));
        assert!(!m("ba{2,3}c", "baaaac"));
        assert!(m("a.*b", "a  b"));
        assert!(m("x*", ""));
        assert!(m("a{2}", "aa"));
        assert!(m("a{,2}", "a{,2}")); // not a count: literal
        assert!(m("(a*)*b", "aaab"));
        assert!(Regex::new(b"todo", true).unwrap().is_match(b"# TODO: x"));
        assert!(Regex::new(b"[a-c]x", true).unwrap().is_match(b"Bx"));
    }

    #[test]
    fn refuses_what_it_cannot_parse() {
        for p in ["(a", "a)", "*a", "[abc", r"a\", "a{200}", "a**", "[z-a]"] {
            assert!(Regex::new(p.as_bytes(), false).is_err(), "{p}");
        }
    }

    #[test]
    fn no_blow_up_on_nested_repeats() {
        let r = Regex::new(b"(a+)+$", false).unwrap();
        let t = format!("{}b", "a".repeat(5000));
        assert!(!r.is_match(t.as_bytes()));
    }
}
