//! The agent's tools: read_file, list_dir, grep, edit_file, write_file and
//! run, confined to the project directory. Every failure is returned to the
//! model as a plain "error: ..." text saying what to do instead, since that
//! is how it recovers.

use std::collections::VecDeque;
use std::io::Read;
use std::os::fd::{FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::regex::Regex;
use crate::chat::json::{self, Json};

/// The most bytes of a command's output, and of any tool's result, given to the model.
pub const MAX_OUTPUT: usize = 16 * 1024;
/// read_file: the most lines and bytes one call returns.
const READ_LINES: usize = 400;
const READ_BYTES: usize = 20 * 1024;
/// A line longer than this is cut (minified files).
const LINE_BYTES: usize = 2000;
/// Files larger than this are not read or searched.
const MAX_FILE: u64 = 4 << 20;
/// grep: the most matching lines shown.
const GREP_MATCHES: usize = 200;
/// list_dir: the most entries shown.
const LIST_ENTRIES: usize = 400;
/// run: the default and the longest timeout, in seconds.
pub const RUN_TIMEOUT: u64 = 120;
const RUN_TIMEOUT_MAX: u64 = 900;

/// Directories grep and recursive listings do not enter.
const SKIP_DIRS: [&str; 8] = [
    ".git",
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
];

/// A file tool's path: `file_path`, the name its definition gives (which sorts before
/// the tools' other arguments: Gemma 4 writes them in that order, and forgot a path
/// written after a long text), or `file` or `path`, names models also use.
fn file_arg(args: &Args) -> Result<String, String> {
    for name in ["file_path", "file", "path"] {
        if let Some(f) = args.string(name)? {
            return Ok(f);
        }
    }
    Err("missing argument 'file_path' (the file's path)".to_string())
}

/// Whether every non-blank line of `text` starts with a line number as read_file shows
/// it (digits then a tab, '|' or ':'): text copied from its output, numbers included.
fn numbered(text: &str) -> bool {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty()).peekable();
    lines.peek().is_some()
        && lines.all(|l| {
            let t = l.trim_start();
            let digits = t.chars().take_while(char::is_ascii_digit).count();
            digits > 0 && t[digits..].starts_with(['\t', '|', ':'])
        })
}

const NUMBERED: &str = "{arg} starts every line with read_file's line numbers, which are not part of the \
     file: give the text without them; nothing was written";

/// The tools' JSON-schema definitions (OpenAI's form, as the chat templates take them).
pub fn definitions() -> Vec<Vec<u8>> {
    let defs: [&str; 6] = [
        r#"{"type": "function", "function": {"name": "read_file", "description": "Read a text file of the project. Returns its lines numbered as `cat -n` does (the numbers are not part of the file). At most 400 lines per call: use start_line and end_line for long files.", "parameters": {"type": "object", "properties": {"file_path": {"type": "string", "description": "Path relative to the project root."}, "start_line": {"type": "integer", "description": "First line to show (1-based). Optional."}, "end_line": {"type": "integer", "description": "Last line to show (inclusive). Optional."}}, "required": ["file_path"]}}}"#,
        r#"{"type": "function", "function": {"name": "list_dir", "description": "List a directory of the project: subdirectories end with '/', files show their size.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Directory relative to the project root (default: the root)."}, "recursive": {"type": "boolean", "description": "List the whole tree below it (skips .git, target, node_modules, caches)."}}, "required": []}}}"#,
        r#"{"type": "function", "function": {"name": "grep", "description": "Search the project's text files for a regular expression (Python-like syntax: . [] \\d \\w \\s \\b ^ $ | () * + ? {m,n}), or for literal text with literal=true. Returns matching lines as path:line: text. Skips .git, target, node_modules, caches and binary files.", "parameters": {"type": "object", "properties": {"pattern": {"type": "string", "description": "The regular expression (or text, with literal=true)."}, "path": {"type": "string", "description": "A directory or file to search (default: the whole project)."}, "glob": {"type": "string", "description": "Only files whose name matches this pattern, e.g. *.py."}, "literal": {"type": "boolean", "description": "Search for the pattern as plain text."}, "ignore_case": {"type": "boolean", "description": "Match regardless of case."}}, "required": ["pattern"]}}}"#,
        r#"{"type": "function", "function": {"name": "edit_file", "description": "Edit a file by replacing text: old_text must occur exactly once in the file, written exactly as it is in the file (whitespace included, without read_file's line numbers); include enough surrounding lines to make it unique. To create a file or replace all of it, use write_file.", "parameters": {"type": "object", "properties": {"file_path": {"type": "string", "description": "Path relative to the project root."}, "old_text": {"type": "string", "description": "The exact text to replace."}, "new_text": {"type": "string", "description": "The text to put in its place."}}, "required": ["file_path", "old_text", "new_text"]}}}"#,
        r#"{"type": "function", "function": {"name": "write_file", "description": "Write a whole file (created, with its directories, or overwritten).", "parameters": {"type": "object", "properties": {"file_path": {"type": "string", "description": "Path relative to the project root."}, "text": {"type": "string", "description": "The file's complete new text."}}, "required": ["file_path", "text"]}}}"#,
        r#"{"type": "function", "function": {"name": "run", "description": "Run a shell command (/bin/sh -c) in the project root, e.g. to run tests or build. Returns its combined stdout and stderr (long output is cut in the middle) and exit code. No input; interactive commands will not work.", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command line."}, "timeout": {"type": "integer", "description": "Seconds before it is killed (default 120, at most 900)."}}, "required": ["command"]}}}"#,
    ];
    defs.iter().map(|d| d.as_bytes().to_vec()).collect()
}

/// A tool's result: the text for the model and a one-line summary for the terminal.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub ok: bool,
    pub text: String,
    pub summary: String,
}

fn error(message: impl Into<String>) -> Outcome {
    let m = message.into();
    Outcome {
        ok: false,
        summary: m.clone(),
        text: format!("error: {m}"),
    }
}

fn ok(text: String, summary: String) -> Outcome {
    Outcome {
        ok: true,
        text,
        summary,
    }
}

/// What the user said to a command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Approval {
    Yes,
    No,
    /// Yes, and for every later command that starts with the same prefix.
    Always,
}

/// The tools over one project directory.
pub struct Tools {
    /// The project directory, canonical.
    root: PathBuf,
    /// Run every command without asking.
    yes: bool,
    /// Commands starting with one of these run without asking (and those the user allowed "always").
    allow: Vec<String>,
    /// There is a terminal to ask on.
    can_ask: bool,
    /// Commands run confined (`sandbox`); None: unconfined (--sandbox off).
    sandbox: Option<super::sandbox::Sandbox>,
}

/// Text that is not UTF-8 is shown with replacement characters.
fn lossy(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// `max` bytes at most: the head and the tail, cut at line ends where there are any,
/// with what was left out stated in the middle.
pub fn trim_output(text: &[u8], max: usize) -> String {
    if text.len() <= max {
        return lossy(text);
    }
    let half = max / 2;
    // the head ends after a newline in its second half, if there is one
    let mut head = half;
    if let Some(nl) = text[half / 2..half].iter().rposition(|&c| c == b'\n') {
        head = half / 2 + nl + 1;
    }
    let mut tail = text.len() - half;
    if let Some(nl) = text[tail..tail + half / 2].iter().position(|&c| c == b'\n') {
        tail += nl + 1;
    }
    // never inside a UTF-8 character
    while head > 0 && text[head] & 0xC0 == 0x80 {
        head -= 1;
    }
    while tail < text.len() && text[tail] & 0xC0 == 0x80 {
        tail += 1;
    }
    let omitted = &text[head..tail];
    let lines = omitted.iter().filter(|&&c| c == b'\n').count();
    format!(
        "{}\n[... {} bytes ({} lines) omitted ...]\n{}",
        lossy(&text[..head]).trim_end_matches('\n'),
        omitted.len(),
        lines,
        lossy(&text[tail..])
    )
}

/// A shell command that chains or redirects (an --allow prefix does not cover it).
fn is_compound(command: &str) -> bool {
    command.contains([';', '&', '|', '<', '>', '`', '$', '\n', '(', ')'])
}

/// Whether `command` starts with `prefix` as whole words.
fn has_prefix(command: &str, prefix: &str) -> bool {
    let c = command.trim_start();
    let p = prefix.trim();
    !p.is_empty() && c.starts_with(p) && c[p.len()..].chars().next().is_none_or(char::is_whitespace)
}

/// The prefix an "always" answer allows: the command's first two words.
pub fn prefix_of(command: &str) -> String {
    command.split_whitespace().take(2).collect::<Vec<_>>().join(" ")
}

/// A shell-style file-name pattern (* and ?).
fn glob_match(pattern: &[u8], name: &[u8]) -> bool {
    let (mut p, mut n) = (0, 0);
    let (mut star, mut mark) = (usize::MAX, 0);
    while n < name.len() {
        if p < pattern.len() && (pattern[p] == b'?' || pattern[p] == name[n]) {
            p += 1;
            n += 1;
        } else if p < pattern.len() && pattern[p] == b'*' {
            star = p;
            mark = n;
            p += 1;
        } else if star != usize::MAX {
            p = star + 1;
            mark += 1;
            n = mark;
        } else {
            return false;
        }
    }
    while p < pattern.len() && pattern[p] == b'*' {
        p += 1;
    }
    p == pattern.len()
}

fn is_binary(bytes: &[u8]) -> bool {
    bytes[..bytes.len().min(8000)].contains(&0)
}

/// Arguments: a JSON object.
struct Args(Vec<(Vec<u8>, Json)>);

impl Args {
    fn parse(text: &[u8]) -> Result<Args, String> {
        let t = std::str::from_utf8(text).unwrap_or("").trim();
        if t.is_empty() {
            return Ok(Args(Vec::new()));
        }
        match json::parse(text) {
            Some(Json::Object(entries)) => Ok(Args(entries)),
            Some(Json::Null) => Ok(Args(Vec::new())),
            _ => Err("the arguments are not a JSON object".to_string()),
        }
    }

    fn get(&self, key: &str) -> Option<&Json> {
        self.0.iter().find(|(k, _)| k == key.as_bytes()).map(|(_, v)| v)
    }

    /// A string argument (other JSON values as their JSON text).
    fn string(&self, key: &str) -> Result<Option<String>, String> {
        Ok(match self.get(key) {
            None | Some(Json::Null) => None,
            Some(Json::Str(s)) => Some(lossy(s)),
            Some(v) => Some(lossy(&json::dump(v).map_err(|e| format!("argument {key}: {e}"))?)),
        })
    }

    fn required(&self, key: &str) -> Result<String, String> {
        self.string(key)?.ok_or_else(|| format!("missing argument '{key}'"))
    }

    fn integer(&self, key: &str) -> Result<Option<u64>, String> {
        let bad = || format!("argument '{key}' must be a non-negative integer");
        Ok(match self.get(key) {
            None | Some(Json::Null) => None,
            Some(Json::UInt(u)) => Some(*u),
            Some(Json::Int(i)) if *i >= 0 => Some(*i as u64),
            Some(Json::Float(f)) if *f >= 0.0 && f.fract() == 0.0 => Some(*f as u64),
            Some(Json::Str(s)) => {
                let t = lossy(s);
                if t.trim().is_empty() {
                    None
                } else {
                    Some(t.trim().parse().map_err(|_| bad())?)
                }
            }
            _ => return Err(bad()),
        })
    }

    fn boolean(&self, key: &str) -> Result<bool, String> {
        Ok(match self.get(key) {
            None | Some(Json::Null) => false,
            Some(Json::Bool(b)) => *b,
            Some(Json::Str(s)) => match lossy(s).trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" => true,
                "false" | "0" | "no" | "" => false,
                _ => return Err(format!("argument '{key}' must be true or false")),
            },
            Some(Json::Int(i)) => *i != 0,
            Some(Json::UInt(u)) => *u != 0,
            _ => return Err(format!("argument '{key}' must be true or false")),
        })
    }
}

impl Tools {
    pub fn new(root: &Path, yes: bool, allow: Vec<String>, can_ask: bool) -> Result<Tools, String> {
        let root = std::fs::canonicalize(root).map_err(|e| format!("--dir {}: {e}", root.display()))?;
        if !root.is_dir() {
            return Err(format!("--dir {}: not a directory", root.display()));
        }
        Ok(Tools {
            root,
            yes,
            allow,
            can_ask,
            sandbox: None,
        })
    }

    /// Commands run in `sandbox` (None: unconfined).
    pub fn set_sandbox(&mut self, sandbox: Option<super::sandbox::Sandbox>) {
        self.sandbox = sandbox;
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The path as the model should see it: relative to the root.
    fn show(&self, p: &Path) -> String {
        match p.strip_prefix(&self.root) {
            Ok(r) if r.as_os_str().is_empty() => ".".to_string(),
            Ok(r) => r.display().to_string(),
            Err(_) => p.display().to_string(),
        }
    }

    /// The real path of `path` (relative to the root, or absolute), which must lie inside
    /// the root once symbolic links and `..` are resolved; it need not exist (its
    /// existing part is resolved, and the rest may hold only plain names).
    pub fn resolve(&self, path: &str) -> Result<PathBuf, String> {
        let path = path.trim();
        if path.is_empty() {
            return Err("the path is empty".to_string());
        }
        if path.contains('\0') {
            return Err("the path contains a NUL byte".to_string());
        }
        let candidate = if Path::new(path).is_absolute() {
            PathBuf::from(path)
        } else {
            self.root.join(path)
        };
        // The longest part that exists (a dangling link counts: it must resolve, or fail).
        let mut base = candidate.clone();
        let mut rest: Vec<std::ffi::OsString> = Vec::new();
        while std::fs::symlink_metadata(&base).is_err() {
            match base.components().next_back() {
                Some(Component::Normal(name)) => {
                    rest.push(name.to_os_string());
                    base.pop();
                }
                Some(Component::CurDir) => {
                    base.pop();
                }
                _ => {
                    return Err(format!(
                        "'{path}' does not exist (a path through a missing directory cannot use '..')"
                    ));
                }
            }
        }
        let mut real = std::fs::canonicalize(&base).map_err(|e| format!("cannot resolve '{path}': {e}"))?;
        for name in rest.iter().rev() {
            real.push(name);
        }
        if !real.starts_with(&self.root) {
            return Err(format!(
                "'{path}' is outside the project directory; only paths inside it can be used"
            ));
        }
        Ok(real)
    }

    /// Runs a call; `approve` asks the user about a command; `interrupted` is polled
    /// while a command runs (true: the user pressed Ctrl-C, and the command is killed).
    pub fn call(
        &mut self,
        name: &str,
        arguments: &[u8],
        approve: &mut dyn FnMut(&str) -> Approval,
        interrupted: &dyn Fn() -> bool,
    ) -> Outcome {
        let args = match Args::parse(arguments) {
            Ok(a) => a,
            Err(e) => return error(format!("{name}: {e}")),
        };
        let r = match name {
            "read_file" => self.read_file(&args),
            "list_dir" => self.list_dir(&args),
            "grep" => self.grep(&args),
            "edit_file" => self.edit_file(&args),
            "write_file" => self.write_file(&args),
            "run" => self.run(&args, approve, interrupted),
            _ => Err(format!(
                "there is no tool '{name}'; the tools are read_file, list_dir, grep, edit_file, write_file and run"
            )),
        };
        r.unwrap_or_else(error)
    }

    fn read_text(&self, p: &Path, shown: &str) -> Result<Vec<u8>, String> {
        let meta = std::fs::metadata(p).map_err(|e| format!("cannot read '{shown}': {e}"))?;
        if meta.is_dir() {
            return Err(format!("'{shown}' is a directory; use list_dir"));
        }
        if meta.len() > MAX_FILE {
            return Err(format!(
                "'{shown}' is {} bytes, too large to read (the limit is {MAX_FILE}); use grep",
                meta.len()
            ));
        }
        let bytes = std::fs::read(p).map_err(|e| format!("cannot read '{shown}': {e}"))?;
        if is_binary(&bytes) {
            return Err(format!("'{shown}' is a binary file ({} bytes)", bytes.len()));
        }
        Ok(bytes)
    }

    fn read_file(&self, args: &Args) -> Result<Outcome, String> {
        let path = file_arg(args)?;
        let p = self.resolve(&path)?;
        let shown = self.show(&p);
        if !p.exists() {
            return Err(format!("'{shown}' does not exist"));
        }
        let bytes = self.read_text(&p, &shown)?;
        if bytes.is_empty() {
            return Ok(ok("(empty file)".to_string(), format!("{shown}: empty")));
        }
        let lines: Vec<&[u8]> = bytes
            .strip_suffix(b"\n")
            .unwrap_or(&bytes)
            .split(|&c| c == b'\n')
            .collect();
        let total = lines.len();
        let start = args.integer("start_line")?.unwrap_or(1).max(1) as usize;
        let end = (args.integer("end_line")?.map_or(total, |e| e as usize)).min(total);
        if start > total {
            return Err(format!(
                "start_line {start} is past the end of '{shown}', which has {total} lines"
            ));
        }
        if end < start {
            return Err(format!("end_line {end} is before start_line {start}"));
        }
        let mut out = String::new();
        let mut last = start - 1;
        for (i, line) in lines.iter().enumerate().take(end).skip(start - 1) {
            if i + 1 - start >= READ_LINES || out.len() >= READ_BYTES {
                break;
            }
            let mut text = lossy(&line[..line.len().min(LINE_BYTES)]);
            if line.len() > LINE_BYTES {
                text.push_str(" [... line cut]");
            }
            out.push_str(&format!("{:6}\t{}\n", i + 1, text.trim_end_matches('\r')));
            last = i + 1;
        }
        if last < end {
            out.push_str(&format!(
                "[... showing lines {start}-{last} of {total}; read on with start_line={}]\n",
                last + 1
            ));
        } else if start > 1 || end < total {
            out.push_str(&format!("[lines {start}-{end} of {total}]\n"));
        }
        Ok(ok(out, format!("{shown}: lines {start}-{last} of {total}")))
    }

    fn list_dir(&self, args: &Args) -> Result<Outcome, String> {
        let path = args.string("path")?.unwrap_or_else(|| ".".to_string());
        let p = self.resolve(if path.trim().is_empty() { "." } else { &path })?;
        let shown = self.show(&p);
        if !p.is_dir() {
            return Err(format!("'{shown}' is not a directory"));
        }
        let recursive = args.boolean("recursive")?;
        let out = self.tree(&p, recursive)?;
        let more = out.len() >= LIST_ENTRIES;
        let n = out.len();
        let mut text = if out.is_empty() {
            "(empty directory)".to_string()
        } else {
            out.join("\n")
        };
        if more {
            text.push_str(&format!("\n[... stopped at {LIST_ENTRIES} entries]"));
        }
        Ok(ok(text, format!("{shown}: {n} entries")))
    }

    /// A directory's entries, sorted; recursive: each subdirectory's nested under it.
    fn tree(&self, dir: &Path, recursive: bool) -> Result<Vec<String>, String> {
        fn walk(dir: &Path, depth: usize, recursive: bool, out: &mut Vec<String>) -> Result<(), String> {
            let mut entries: Vec<_> = std::fs::read_dir(dir)
                .map_err(|e| e.to_string())?
                .filter_map(Result::ok)
                .collect();
            entries.sort_by_key(|e| e.file_name());
            for e in entries {
                if out.len() >= LIST_ENTRIES {
                    return Ok(());
                }
                let name = e.file_name().to_string_lossy().into_owned();
                let indent = "  ".repeat(depth);
                let ft = e.file_type().map_err(|e| e.to_string())?;
                if ft.is_symlink() {
                    let target = std::fs::read_link(e.path())
                        .map(|t| t.display().to_string())
                        .unwrap_or_default();
                    out.push(format!("{indent}{name} -> {target}"));
                } else if ft.is_dir() {
                    let skipped = recursive && SKIP_DIRS.contains(&name.as_str());
                    out.push(format!("{indent}{name}/{}", if skipped { " (not listed)" } else { "" }));
                    if recursive && !skipped {
                        walk(&e.path(), depth + 1, recursive, out)?;
                    }
                } else {
                    let size = e.metadata().map(|m| m.len()).unwrap_or(0);
                    out.push(format!("{indent}{name}  ({size} bytes)"));
                }
            }
            Ok(())
        }
        let mut out = Vec::new();
        walk(dir, 0, recursive, &mut out).map_err(|e| format!("cannot list '{}': {e}", self.show(dir)))?;
        Ok(out)
    }

    fn grep(&self, args: &Args) -> Result<Outcome, String> {
        let pattern = args.required("pattern")?;
        if pattern.is_empty() {
            return Err("the pattern is empty".to_string());
        }
        let path = args.string("path")?.unwrap_or_else(|| ".".to_string());
        let p = self.resolve(if path.trim().is_empty() { "." } else { &path })?;
        if !p.exists() {
            return Err(format!("'{}' does not exist", self.show(&p)));
        }
        let glob = args.string("glob")?.filter(|g| !g.trim().is_empty());
        let literal = args.boolean("literal")?;
        let ignore_case = args.boolean("ignore_case")?;
        let mut note = String::new();
        let regex = if literal {
            None
        } else {
            match Regex::new(pattern.as_bytes(), ignore_case) {
                Ok(r) => Some(r),
                Err(e) => {
                    note = format!(
                        "[the pattern is not a valid regular expression ({e}); searched for it as literal text]\n"
                    );
                    None
                }
            }
        };
        let needle = if ignore_case {
            pattern.to_ascii_lowercase().into_bytes()
        } else {
            pattern.clone().into_bytes()
        };
        let matches_line = |line: &[u8]| -> bool {
            match &regex {
                Some(r) => r.is_match(line),
                None if ignore_case => crate::chat::find(&line.to_ascii_lowercase(), &needle).is_some(),
                None => crate::chat::find(line, &needle).is_some(),
            }
        };
        let mut files = Vec::new();
        if p.is_dir() {
            let mut stack = vec![p.clone()];
            while let Some(dir) = stack.pop() {
                let Ok(rd) = std::fs::read_dir(&dir) else {
                    continue;
                };
                let mut entries: Vec<_> = rd.filter_map(Result::ok).collect();
                entries.sort_by_key(|e| std::cmp::Reverse(e.file_name()));
                for e in entries {
                    let Ok(ft) = e.file_type() else {
                        continue;
                    };
                    let name = e.file_name();
                    if ft.is_dir() {
                        if !SKIP_DIRS.contains(&name.to_string_lossy().as_ref()) {
                            stack.push(e.path());
                        }
                    } else if ft.is_file() {
                        files.push(e.path());
                    } // symbolic links are not followed
                }
            }
            files.sort();
        } else {
            files.push(p.clone());
        }
        let mut out = String::new();
        let mut count = 0usize;
        let mut searched = 0usize;
        let mut more = false;
        'files: for f in &files {
            if let Some(g) = &glob {
                let name = f
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if !glob_match(g.as_bytes(), name.as_bytes()) {
                    continue;
                }
            }
            if std::fs::metadata(f).map(|m| m.len() > MAX_FILE).unwrap_or(true) {
                continue;
            }
            let Ok(bytes) = std::fs::read(f) else {
                continue;
            };
            if is_binary(&bytes) {
                continue;
            }
            searched += 1;
            let shown = self.show(f);
            for (i, line) in bytes.split(|&c| c == b'\n').enumerate() {
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                if matches_line(line) {
                    if count == GREP_MATCHES {
                        more = true;
                        break 'files;
                    }
                    count += 1;
                    let mut text = lossy(&line[..line.len().min(300)]);
                    if line.len() > 300 {
                        text.push_str(" [...]");
                    }
                    out.push_str(&format!("{shown}:{}: {text}\n", i + 1));
                }
            }
        }
        if count == 0 {
            out = format!("no matches ({searched} files searched)\n");
        } else if more {
            out.push_str(&format!(
                "[... more than {GREP_MATCHES} matches; narrow the pattern or the path]\n"
            ));
        }
        Ok(ok(
            format!("{note}{out}"),
            format!("{count} matches{}", if more { "+" } else { "" }),
        ))
    }

    fn edit_file(&self, args: &Args) -> Result<Outcome, String> {
        let path = file_arg(args)?;
        let old = args.required("old_text")?;
        let new = args.string("new_text")?.unwrap_or_default();
        if numbered(&new) {
            return Err(NUMBERED.replace("{arg}", "new_text"));
        }
        let p = self.resolve(&path)?;
        let shown = self.show(&p);
        if !p.exists() {
            return Err(format!("'{shown}' does not exist; use write_file to create it"));
        }
        if old.is_empty() {
            return Err("old_text is empty; to create or replace a whole file use write_file".to_string());
        }
        if old == new {
            return Err("old_text and new_text are the same: nothing to change".to_string());
        }
        let bytes = self.read_text(&p, &shown)?;
        let Ok(text) = String::from_utf8(bytes) else {
            return Err(format!("'{shown}' is not UTF-8 text; use write_file to replace it"));
        };
        let positions = |hay: &str, needle: &str| -> Vec<usize> {
            let mut at = Vec::new();
            let mut from = 0;
            while let Some(i) = hay[from..].find(needle) {
                at.push(from + i);
                from += i + needle.len().max(1);
                if from > hay.len() {
                    break;
                }
            }
            at
        };
        let (mut old, mut new) = (old, new);
        let mut found = positions(&text, &old);
        if found.is_empty() && text.contains("\r\n") && !old.contains("\r\n") {
            // a file with CRLF line ends
            let crlf = old.replace('\n', "\r\n");
            let f = positions(&text, &crlf);
            if !f.is_empty() {
                old = crlf;
                new = new.replace('\n', "\r\n");
                found = f;
            }
        }
        let line_of = |at: usize| text[..at].matches('\n').count() + 1;
        if found.is_empty() {
            let mut hint = String::new();
            if numbered(&old) {
                hint = " It seems to include read_file's line numbers, which are not part of the file.".to_string();
            } else if positions(&text, old.trim()).len() == 1 {
                hint = " The text without its leading and trailing whitespace occurs once: check the whitespace and blank lines at its ends.".to_string();
            } else if let Some(first) = old.lines().map(str::trim).find(|l| !l.is_empty()) {
                let near: Vec<String> = text
                    .lines()
                    .enumerate()
                    .filter(|(_, l)| l.trim() == first)
                    .map(|(i, _)| (i + 1).to_string())
                    .take(5)
                    .collect();
                if !near.is_empty() {
                    hint = format!(
                        " Its first line occurs at line {} but the lines after it differ (whitespace or indentation included); read the file there again.",
                        near.join(", ")
                    );
                }
            }
            return Err(format!("old_text was not found in '{shown}'.{hint}"));
        }
        if found.len() > 1 {
            let lines: Vec<String> = found.iter().take(8).map(|&a| line_of(a).to_string()).collect();
            return Err(format!(
                "old_text occurs {} times in '{shown}' (at lines {}); include more surrounding lines so it occurs once",
                found.len(),
                lines.join(", ")
            ));
        }
        let at = found[0];
        let mut result = String::with_capacity(text.len() + new.len());
        result.push_str(&text[..at]);
        result.push_str(&new);
        result.push_str(&text[at + old.len()..]);
        std::fs::write(&p, result.as_bytes()).map_err(|e| format!("cannot write '{shown}': {e}"))?;
        // The edited lines with a little context, numbered as read_file numbers them.
        let first = line_of(at);
        let new_lines = new.matches('\n').count() + 1;
        let lines: Vec<&str> = result.split('\n').collect();
        let from = first.saturating_sub(3).max(1);
        let to = (first + new_lines + 1).min(lines.len());
        let mut snippet = String::new();
        if to + 1 - from <= 40 {
            for (i, l) in lines.iter().enumerate().take(to).skip(from - 1) {
                snippet.push_str(&format!("{:6}\t{}\n", i + 1, l.trim_end_matches('\r')));
            }
        }
        let old_lines = old.matches('\n').count() + 1;
        let text = format!(
            "edited '{shown}': replaced {old_lines} line(s) at line {first} with {new_lines} line(s).\n{snippet}"
        );
        Ok(ok(
            text,
            format!("{shown}: line {first}, {old_lines} -> {new_lines} lines"),
        ))
    }

    fn write_file(&self, args: &Args) -> Result<Outcome, String> {
        let path = file_arg(args)?;
        let content = match args.string("text")? {
            Some(t) => t,
            None => args.string("content")?.unwrap_or_default(),
        };
        if numbered(&content) {
            return Err(NUMBERED.replace("{arg}", "text"));
        }
        let p = self.resolve(&path)?;
        let shown = self.show(&p);
        if p.is_dir() {
            return Err(format!("'{shown}' is a directory"));
        }
        let existed = p.exists();
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("cannot create the directory of '{shown}': {e}"))?;
        }
        std::fs::write(&p, content.as_bytes()).map_err(|e| format!("cannot write '{shown}': {e}"))?;
        let lines = content.lines().count();
        let what = if existed { "overwrote" } else { "created" };
        Ok(ok(
            format!("{what} '{shown}' ({lines} lines, {} bytes)", content.len()),
            format!("{what} {shown}: {lines} lines"),
        ))
    }

    /// Whether a command may run without asking.
    fn allowed(&self, command: &str) -> bool {
        !is_compound(command) && self.allow.iter().any(|p| has_prefix(command, p))
    }

    fn run(
        &mut self,
        args: &Args,
        approve: &mut dyn FnMut(&str) -> Approval,
        interrupted: &dyn Fn() -> bool,
    ) -> Result<Outcome, String> {
        let command = args.required("command")?;
        if command.trim().is_empty() {
            return Err("the command is empty".to_string());
        }
        let timeout = args
            .integer("timeout")?
            .unwrap_or(RUN_TIMEOUT)
            .clamp(1, RUN_TIMEOUT_MAX);
        if !self.yes && !self.allowed(&command) {
            if !self.can_ask {
                return Err(
                    "commands need the user's approval and there is no terminal to ask on, so this one was not run \
                     (the user can start brisk agent with --yes or --allow <prefix>); continue without running commands"
                        .to_string(),
                );
            }
            match approve(&command) {
                Approval::Yes => {}
                Approval::Always => self.allow.push(prefix_of(&command)),
                Approval::No => {
                    return Err("the user declined to run this command".to_string());
                }
            }
        }
        let r = run_command(
            &self.root,
            &command,
            Duration::from_secs(timeout),
            interrupted,
            self.sandbox.as_ref(),
        )?;
        let mut text = trim_output(&r.output, MAX_OUTPUT);
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        let status = if r.interrupted {
            format!("[interrupted by the user after {:.0} s: killed]", r.seconds)
        } else if r.timed_out {
            format!("[killed after {timeout} s: timed out]")
        } else {
            match r.code {
                Some(c) => format!("[exit code {c}]"),
                None => "[killed by a signal]".to_string(),
            }
        };
        text.push_str(&status);
        let lines = r.output.iter().filter(|&&c| c == b'\n').count();
        Ok(Outcome {
            ok: r.code == Some(0) && !r.timed_out && !r.interrupted,
            text,
            summary: format!("{status} {lines} lines of output, {:.1} s", r.seconds),
        })
    }
}

/// A finished command.
pub struct RunResult {
    pub output: Vec<u8>,
    pub code: Option<i32>,
    pub timed_out: bool,
    /// Killed because `interrupted` said so.
    pub interrupted: bool,
    pub seconds: f64,
}

/// The head and tail of a stream, its middle counted but not kept.
struct Capture {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    dropped: usize,
    keep: usize,
}

impl Capture {
    fn push(&mut self, data: &[u8]) {
        let room = self.keep.saturating_sub(self.head.len());
        let (h, rest) = data.split_at(room.min(data.len()));
        self.head.extend_from_slice(h);
        for &b in rest {
            if self.tail.len() == self.keep {
                self.tail.pop_front();
                self.dropped += 1;
            }
            self.tail.push_back(b);
        }
    }

    /// The bytes kept, with a marker where the middle was dropped (trim_output cuts it
    /// further to MAX_OUTPUT).
    fn into_bytes(self) -> Vec<u8> {
        let mut out = self.head;
        if self.dropped > 0 {
            out.extend_from_slice(format!("\n[... {} bytes omitted ...]\n", self.dropped).as_bytes());
        }
        out.extend(self.tail);
        out
    }
}

/// A pipe whose ends close on exec (the child gets its own copies of the write end).
fn pipe() -> Result<(OwnedFd, OwnedFd), String> {
    let mut fds = [0 as libc::c_int; 2];
    // SAFETY: pipe fills two descriptors, which are then owned here.
    let r = unsafe { libc::pipe(fds.as_mut_ptr()) };
    if r != 0 {
        return Err(format!("cannot make a pipe: {}", std::io::Error::last_os_error()));
    }
    for fd in fds {
        // SAFETY: fcntl on a descriptor just made.
        unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    }
    // SAFETY: the descriptors are open and owned by nothing else.
    Ok(unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) })
}

/// Runs `/bin/sh -c command` in `dir` in a process group of its own, its stdout and
/// stderr into one pipe, no stdin; the group is killed after the timeout, and once the
/// shell exits (so a background process cannot hold the output open), or when
/// `interrupted` returns true (polled every 10 ms).
pub fn run_command(
    dir: &Path,
    command: &str,
    timeout: Duration,
    interrupted: &dyn Fn() -> bool,
    sandbox: Option<&super::sandbox::Sandbox>,
) -> Result<RunResult, String> {
    let start = Instant::now();
    let (read_end, write_end) = pipe()?;
    let write2 = write_end.try_clone().map_err(|e| e.to_string())?;
    let mut cmd = match sandbox {
        Some(s) => s.command(command),
        None => {
            let mut c = Command::new("/bin/sh");
            c.arg("-c").arg(command);
            c
        }
    };
    cmd.current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(write_end))
        .stderr(Stdio::from(write2))
        .env("PAGER", "cat")
        .env("GIT_PAGER", "cat")
        .env("TERM", "dumb")
        .env("NO_COLOR", "1")
        .process_group(0);
    let spawned = cmd.spawn();
    drop(cmd); // closes this process's copies of the write end
    let mut child = spawned.map_err(|e| format!("cannot start /bin/sh: {e}"))?;
    let pid = child.id() as libc::pid_t;
    let reader = std::thread::spawn(move || {
        let mut f = std::fs::File::from(read_end);
        let mut cap = Capture {
            head: Vec::new(),
            tail: VecDeque::new(),
            dropped: 0,
            keep: MAX_OUTPUT,
        };
        let mut buf = [0u8; 16384];
        loop {
            match f.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => cap.push(&buf[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        cap.into_bytes()
    });
    let mut timed_out = false;
    let mut stopped = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) => {}
            Err(_) => break None,
        }
        stopped = interrupted();
        if stopped || start.elapsed() >= timeout {
            timed_out = !stopped;
            // SAFETY: signalling the child's process group.
            unsafe { libc::kill(-pid, libc::SIGKILL) };
            break child.wait().ok();
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    // Whatever the shell left running in its group goes too.
    // SAFETY: as above.
    unsafe { libc::kill(-pid, libc::SIGKILL) };
    let output = reader.join().unwrap_or_default();
    Ok(RunResult {
        output,
        code: status.and_then(|s| s.code()),
        timed_out,
        interrupted: stopped,
        seconds: start.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("brisk-agent-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn tools(root: &Path) -> Tools {
        Tools::new(root, false, Vec::new(), false).unwrap()
    }

    fn call(t: &mut Tools, name: &str, args: &str) -> Outcome {
        t.call(name, args.as_bytes(), &mut |_| Approval::No, &|| false)
    }

    #[test]
    fn paths_stay_inside_the_project() {
        let base = scratch("paths");
        let root = base.join("proj");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/a.py"), "x = 1\n").unwrap();
        std::fs::write(base.join("secret.txt"), "secret\n").unwrap();
        std::os::unix::fs::symlink(base.join("secret.txt"), root.join("link")).unwrap();
        std::os::unix::fs::symlink(&base, root.join("up")).unwrap();
        std::os::unix::fs::symlink(base.join("missing.txt"), root.join("dangling")).unwrap();
        std::os::unix::fs::symlink(root.join("src"), root.join("inner")).unwrap();
        let t = tools(&root);
        let real_root = std::fs::canonicalize(&root).unwrap();
        assert_eq!(t.resolve("src/a.py").unwrap(), real_root.join("src/a.py"));
        assert_eq!(t.resolve("./src/../src/a.py").unwrap(), real_root.join("src/a.py"));
        assert_eq!(t.resolve("new/dir/b.py").unwrap(), real_root.join("new/dir/b.py"));
        assert_eq!(t.resolve("inner/a.py").unwrap(), real_root.join("src/a.py"));
        assert_eq!(t.resolve(".").unwrap(), real_root);
        let abs = real_root.join("src/a.py");
        assert_eq!(t.resolve(abs.to_str().unwrap()).unwrap(), abs);
        for bad in [
            "../secret.txt",
            "src/../../secret.txt",
            "link",
            "up/secret.txt",
            "up/new.txt",
            "dangling",
            "/etc/passwd",
            "/tmp",
            "missing/../../x",
            "",
        ] {
            assert!(t.resolve(bad).is_err(), "{bad} resolved");
        }
        // through the tools: reading and writing are refused alike
        let mut t = t;
        assert!(!call(&mut t, "read_file", r#"{"path": "link"}"#).ok);
        let w = call(&mut t, "write_file", r#"{"path": "up/pwned.txt", "content": "x"}"#);
        assert!(!w.ok && w.text.contains("outside the project"), "{}", w.text);
        assert!(!base.join("pwned.txt").exists());
        let w = call(&mut t, "write_file", r#"{"path": "dangling", "content": "x"}"#);
        assert!(!w.ok);
        assert!(!base.join("missing.txt").exists());
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn edit_needs_exactly_one_occurrence() {
        let root = scratch("edit");
        std::fs::write(root.join("f.py"), "a = 1\nb = 2\na = 1\n").unwrap();
        let mut t = tools(&root);
        let r = call(
            &mut t,
            "edit_file",
            r#"{"path": "f.py", "old_text": "a = 1", "new_text": "a = 3"}"#,
        );
        assert!(
            !r.ok && r.text.contains("occurs 2 times") && r.text.contains("lines 1, 3"),
            "{}",
            r.text
        );
        let r = call(
            &mut t,
            "edit_file",
            r#"{"path": "f.py", "old_text": "c = 1", "new_text": "x"}"#,
        );
        assert!(!r.ok && r.text.contains("not found"), "{}", r.text);
        let r = call(
            &mut t,
            "edit_file",
            r#"{"path": "f.py", "old_text": "     2\tb = 2", "new_text": "b = 5"}"#,
        );
        assert!(!r.ok && r.text.contains("line numbers"), "{}", r.text);
        // new text copied from read_file's output, numbers and all, is refused
        let r = call(
            &mut t,
            "edit_file",
            r#"{"file": "f.py", "old_text": "b = 2", "new_text": "     2\tb = 5\n     3\tc = 6"}"#,
        );
        assert!(
            !r.ok && r.text.contains("line numbers") && r.text.contains("new_text"),
            "{}",
            r.text
        );
        let w = call(
            &mut t,
            "write_file",
            r#"{"file": "g.py", "text": "1\tx = 1\n2\ty = 2\n"}"#,
        );
        assert!(!w.ok && w.text.contains("line numbers"), "{}", w.text);
        assert!(!root.join("g.py").exists());
        // `file` and `text` as the definitions give them; `path` and `content` still taken
        let w = call(&mut t, "write_file", r#"{"file": "g.py", "text": "x = 1\n"}"#);
        assert!(w.ok, "{}", w.text);
        let w = call(&mut t, "write_file", r#"{"path": "h.py", "content": "y = 2\n"}"#);
        assert!(
            w.ok && std::fs::read_to_string(root.join("h.py")).unwrap() == "y = 2\n",
            "{}",
            w.text
        );
        assert!(call(&mut t, "read_file", r#"{"file": "g.py"}"#).ok);
        let r = call(&mut t, "write_file", r#"{"text": "z"}"#);
        assert!(!r.ok && r.text.contains("missing argument 'file_path'"), "{}", r.text);
        let r = call(
            &mut t,
            "edit_file",
            r#"{"path": "f.py", "old_text": "a = 1\nb = 2", "new_text": "a = 0\nb = 2"}"#,
        );
        assert!(r.ok, "{}", r.text);
        assert_eq!(
            std::fs::read_to_string(root.join("f.py")).unwrap(),
            "a = 0\nb = 2\na = 1\n"
        );
        let r = call(
            &mut t,
            "edit_file",
            r#"{"path": "f.py", "old_text": "", "new_text": "x"}"#,
        );
        assert!(!r.ok);
        // CRLF files take LF old_text
        std::fs::write(root.join("w.txt"), "one\r\ntwo\r\n").unwrap();
        let r = call(
            &mut t,
            "edit_file",
            r#"{"path": "w.txt", "old_text": "one\ntwo", "new_text": "1\n2"}"#,
        );
        assert!(r.ok, "{}", r.text);
        assert_eq!(std::fs::read_to_string(root.join("w.txt")).unwrap(), "1\r\n2\r\n");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn output_is_trimmed_head_and_tail() {
        let text: String = (0..5000).map(|i| format!("line {i}\n")).collect();
        let t = trim_output(text.as_bytes(), 1000);
        assert!(t.len() < 1100, "{}", t.len());
        assert!(t.starts_with("line 0\n"));
        assert!(t.ends_with("line 4999\n"));
        assert!(t.contains("omitted"));
        // every kept line is whole
        for l in t.lines().filter(|l| !l.contains("omitted")) {
            assert!(l.starts_with("line "), "{l}");
        }
        assert_eq!(trim_output(b"short", 1000), "short");
        // a multi-byte character is never split
        let wide = "é".repeat(3000);
        assert!(!trim_output(wide.as_bytes(), 1001).contains('\u{FFFD}'));
        // a command's output: kept within bounds while streaming
        let r = run_command(
            Path::new("/"),
            "yes x | head -c 1000000; echo done",
            Duration::from_secs(20),
            &|| false,
            None,
        )
        .unwrap();
        assert_eq!(r.code, Some(0));
        let shown = trim_output(&r.output, MAX_OUTPUT);
        assert!(shown.len() <= MAX_OUTPUT + 200 && shown.ends_with("done\n"));
    }

    #[test]
    fn run_combines_output_times_out_and_asks() {
        let root = scratch("run");
        let r = run_command(
            &root,
            "echo out; echo err 1>&2; exit 3",
            Duration::from_secs(20),
            &|| false,
            None,
        )
        .unwrap();
        assert_eq!(r.code, Some(3));
        assert_eq!(String::from_utf8_lossy(&r.output), "out\nerr\n");
        let start = Instant::now();
        let r = run_command(
            &root,
            "sleep 30 & sleep 30",
            Duration::from_millis(300),
            &|| false,
            None,
        )
        .unwrap();
        assert!(r.timed_out && !r.interrupted && start.elapsed() < Duration::from_secs(5));
        // Ctrl-C: the group is killed, and the result says so
        let start = Instant::now();
        let mut t = Tools::new(&root, true, Vec::new(), false).unwrap();
        let o = t.call(
            "run",
            br#"{"command": "echo started; sleep 30"}"#,
            &mut |_| Approval::No,
            &|| start.elapsed() > Duration::from_millis(300),
        );
        assert!(
            !o.ok && o.text.contains("started\n[interrupted by the user"),
            "{}",
            o.text
        );
        assert!(start.elapsed() < Duration::from_secs(5));
        // no terminal: refused
        let mut t = tools(&root);
        let o = call(&mut t, "run", r#"{"command": "echo hi"}"#);
        assert!(!o.ok && o.text.contains("approval"), "{}", o.text);
        // allowed prefixes, but not compound commands
        let mut t = Tools::new(&root, false, vec!["echo".into()], false).unwrap();
        assert!(
            call(&mut t, "run", r#"{"command": "echo hi"}"#)
                .text
                .contains("hi\n[exit code 0]")
        );
        assert!(!call(&mut t, "run", r#"{"command": "echo hi; touch x"}"#).ok);
        assert!(!call(&mut t, "run", r#"{"command": "echoes"}"#).ok);
        // asked: always adds the prefix
        let mut t = Tools::new(&root, false, Vec::new(), true).unwrap();
        let mut asked = 0;
        let mut ask = |_: &str| {
            asked += 1;
            Approval::Always
        };
        assert!(t.call("run", br#"{"command": "ls -a"}"#, &mut ask, &|| false).ok);
        assert!(t.call("run", br#"{"command": "ls -a ."}"#, &mut ask, &|| false).ok);
        assert_eq!(asked, 1);
        assert_eq!(prefix_of("  cargo test --release"), "cargo test");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn read_grep_list_write() {
        let root = scratch("rglw");
        let mut t = tools(&root);
        assert!(
            call(
                &mut t,
                "write_file",
                r#"{"path": "pkg/m.py", "content": "def add(a, b):\n    return a - b\n"}"#
            )
            .ok
        );
        let r = call(&mut t, "read_file", r#"{"path": "pkg/m.py"}"#);
        assert_eq!(r.text, "     1\tdef add(a, b):\n     2\t    return a - b\n");
        let r = call(&mut t, "read_file", r#"{"path": "pkg/m.py", "start_line": "2"}"#);
        assert!(
            r.text.starts_with("     2\t") && r.text.contains("[lines 2-2 of 2]"),
            "{}",
            r.text
        );
        assert!(!call(&mut t, "read_file", r#"{"path": "pkg/m.py", "start_line": 9}"#).ok);
        assert!(!call(&mut t, "read_file", r#"{"path": "pkg"}"#).ok);
        let r = call(&mut t, "grep", r#"{"pattern": "def \\w+\\("}"#);
        assert_eq!(r.text, "pkg/m.py:1: def add(a, b):\n");
        let r = call(
            &mut t,
            "grep",
            r#"{"pattern": "a - b", "literal": true, "glob": "*.py"}"#,
        );
        assert_eq!(r.text, "pkg/m.py:2:     return a - b\n");
        assert!(
            call(&mut t, "grep", r#"{"pattern": "(", "path": "pkg"}"#)
                .text
                .contains("literal text")
        );
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::write(root.join(".git/x.py"), "def add(): pass\n").unwrap();
        std::fs::write(root.join("bin.dat"), b"def add\0").unwrap();
        assert_eq!(
            call(&mut t, "grep", r#"{"pattern": "def add"}"#).text.lines().count(),
            1
        );
        let r = call(&mut t, "list_dir", r#"{"recursive": true}"#);
        assert!(r.text.contains("pkg/\n  m.py"), "{}", r.text);
        assert!(r.text.contains(".git/ (not listed)"), "{}", r.text);
        assert!(!call(&mut t, "nope", "{}").ok);
        assert!(!call(&mut t, "read_file", "not json").ok);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn globs() {
        assert!(glob_match(b"*.py", b"a.py"));
        assert!(!glob_match(b"*.py", b"a.pyc"));
        assert!(glob_match(b"test_*.py", b"test_x.py"));
        assert!(glob_match(b"?.rs", b"a.rs"));
        assert!(glob_match(b"*", b""));
    }
}
