//! The agent at a terminal: Ctrl-C, and reading the user's messages.
//!
//! Ctrl-C (SIGINT) only sets a flag (`on_sigint`); the agent looks at it
//! between tokens, prompt batches and while a command runs, stops what it is
//! doing and comes back to the prompt. A second Ctrl-C within a second asks
//! to exit; a third while the program is still busy leaves at once.
//!
//! Messages are read in the terminal's cooked mode (its own line editing),
//! from the descriptor directly, polling the flag (std's `read_line` would
//! retry through the interrupt). A line ending in a backslash continues the
//! message; text pasted with newlines arrives as one message through
//! bracketed paste (`ESC[200~` ... `ESC[201~`); `/help` and `/exit`.

use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Ctrl-C was pressed and is not yet handled.
static PENDING: AtomicBool = AtomicBool::new(false);
/// Two within a second: exit.
static EXIT: AtomicBool = AtomicBool::new(false);
/// When the last one came (monotonic milliseconds; 0: never).
static LAST: AtomicU64 = AtomicU64::new(0);
/// The terminal's settings before ours, restored on exit (and by a third Ctrl-C).
static ORIGINAL: OnceLock<libc::termios> = OnceLock::new();
/// Bracketed paste was turned on.
static PASTE_ON: AtomicBool = AtomicBool::new(false);

const PASTE_START: &[u8] = b"\x1b[200~";
const PASTE_END: &[u8] = b"\x1b[201~";
const PASTE_ENABLE: &[u8] = b"\x1b[?2004h";
const PASTE_DISABLE: &[u8] = b"\x1b[?2004l";

/// Two presses within this many milliseconds exit.
const DOUBLE_MS: u64 = 1000;

fn monotonic_ms() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: clock_gettime fills the struct (async-signal-safe).
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1000 + ts.tv_nsec as u64 / 1_000_000 + 1
}

/// Puts the terminal back: bracketed paste off, the original settings
/// (async-signal-safe: write and tcsetattr only).
fn restore_terminal() {
    if PASTE_ON.swap(false, Ordering::SeqCst) {
        // SAFETY: writing a constant buffer to stderr.
        unsafe { libc::write(2, PASTE_DISABLE.as_ptr().cast(), PASTE_DISABLE.len()) };
    }
    if let Some(t) = ORIGINAL.get() {
        // SAFETY: restoring settings read from the same descriptor.
        unsafe { libc::tcsetattr(0, libc::TCSANOW, t) };
    }
}

extern "C" fn on_sigint(_: libc::c_int) {
    let now = monotonic_ms();
    let last = LAST.swap(now, Ordering::SeqCst);
    if last != 0 && now.saturating_sub(last) < DOUBLE_MS && EXIT.swap(true, Ordering::SeqCst) {
        // Asked to exit already and still busy: leave now.
        restore_terminal();
        // SAFETY: _exit is async-signal-safe.
        unsafe { libc::_exit(130) };
    }
    PENDING.store(true, Ordering::SeqCst);
}

/// What an interrupt asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    None,
    /// Stop the current turn and return to the prompt.
    Stop,
    /// Exit.
    Exit,
}

/// The Ctrl-C state.
pub fn signal() -> Signal {
    if EXIT.load(Ordering::SeqCst) {
        Signal::Exit
    } else if PENDING.load(Ordering::SeqCst) {
        Signal::Stop
    } else {
        Signal::None
    }
}

/// The interrupt was handled.
pub fn clear() {
    PENDING.store(false, Ordering::SeqCst);
}

/// The terminal set up for the conversation; dropping it (on exit, on an
/// error, in a panic's unwinding) puts everything back.
pub struct Terminal {
    _private: (),
}

impl Terminal {
    /// Catches SIGINT, turns on bracketed paste, and stops the terminal echoing
    /// control characters as ^X (the paste markers would show as ^[[200~).
    pub fn setup() -> Terminal {
        // SAFETY: plain libc calls on the process's own descriptors and handlers.
        unsafe {
            let mut t: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(0, &mut t) == 0 {
                let _ = ORIGINAL.set(t);
                let mut ours = t;
                ours.c_lflag &= !libc::ECHOCTL;
                libc::tcsetattr(0, libc::TCSANOW, &ours);
            }
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_sigint as extern "C" fn(libc::c_int) as *const () as usize;
            action.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut action.sa_mask);
            libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut());
        }
        if std::io::IsTerminal::is_terminal(&std::io::stderr()) {
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(PASTE_ENABLE);
            let _ = err.flush();
            PASTE_ON.store(true, Ordering::SeqCst);
        }
        Terminal { _private: () }
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        restore_terminal();
        // SAFETY: the default disposition back.
        unsafe { libc::signal(libc::SIGINT, libc::SIG_DFL) };
    }
}

/// One read from the user.
#[derive(Debug, PartialEq, Eq)]
pub enum Read {
    Data(Vec<u8>),
    Eof,
    /// Ctrl-C (Signal::Stop or Signal::Exit).
    Interrupted(Signal),
}

/// Where input comes from (the terminal, or a script in the tests).
pub trait Input {
    fn read(&mut self) -> Read;
    /// Ctrl-C was handled here.
    fn clear(&mut self) {}
}

/// Standard input, read in cooked mode with the Ctrl-C flag polled.
pub struct Stdin;

impl Input for Stdin {
    fn read(&mut self) -> Read {
        loop {
            match signal() {
                Signal::None => {}
                s => return Read::Interrupted(s),
            }
            let mut fds = libc::pollfd {
                fd: 0,
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: polling one descriptor.
            let r = unsafe { libc::poll(&mut fds, 1, 100) };
            if r <= 0 {
                continue; // a timeout or EINTR: the flag is checked again
            }
            let mut buf = [0u8; 4096];
            // SAFETY: reading into a local buffer.
            let n = unsafe { libc::read(0, buf.as_mut_ptr().cast(), buf.len()) };
            if n > 0 {
                return Read::Data(buf[..n as usize].to_vec());
            }
            if n == 0 {
                return Read::Eof;
            }
            if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                return Read::Eof;
            }
        }
    }

    fn clear(&mut self) {
        clear();
    }
}

/// What the prompt gave.
#[derive(Debug, PartialEq, Eq)]
pub enum Prompted {
    Message(Vec<u8>),
    /// /exit, an empty message, Ctrl-D, Ctrl-C on an empty prompt: the conversation ends.
    End,
    /// A second Ctrl-C: exit at once.
    Exit,
}

pub const HELP: &str = "Type a message and press Enter. A line ending in \\ continues the message on the next line; \
text pasted with several lines is one message (press Enter after pasting).
  /help    this text
  /exit    end the conversation (as does an empty message, or Ctrl-D at an empty prompt)
  Ctrl-C   while the model writes, evaluates or runs a command: stop it and come back here (what it wrote is
           kept and it is told it was interrupted); at this prompt: end the conversation (the terminal discards
           the line being typed; a message being continued is dropped first); twice within a second: exit now
  Ctrl-D   at an empty prompt: end the conversation
";

/// Reads from an input, keeping what arrives past the end of a message (lines
/// typed ahead) for the next read.
pub struct Reader<'a> {
    input: &'a mut dyn Input,
    pending: Vec<u8>,
}

impl<'a> Reader<'a> {
    pub fn new(input: &'a mut dyn Input) -> Reader<'a> {
        Reader {
            input,
            pending: Vec::new(),
        }
    }

    fn next(&mut self) -> Read {
        if !self.pending.is_empty() {
            return Read::Data(std::mem::take(&mut self.pending));
        }
        self.input.read()
    }

    /// Reads the user's next message: lines until one that does not end in a
    /// backslash, pasted text kept whole; `/help` is answered here.
    pub fn message(&mut self, out: &mut dyn Write) -> Prompted {
        let mut message: Vec<u8> = Vec::new();
        let mut line: Vec<u8> = Vec::new();
        let mut pasting = false;
        let mut continued = false;
        let _ = out.write_all(b"\n> ");
        let _ = out.flush();
        loop {
            let data = match self.next() {
                Read::Data(d) => d,
                Read::Eof => {
                    message.extend_from_slice(&line);
                    if message.iter().all(u8::is_ascii_whitespace) {
                        return Prompted::End;
                    }
                    return Prompted::Message(message);
                }
                Read::Interrupted(Signal::Exit) => return Prompted::Exit,
                Read::Interrupted(_) => {
                    self.input.clear();
                    if message.is_empty() && line.is_empty() {
                        let _ = out.write_all(b"\n");
                        return Prompted::End;
                    }
                    // A message being continued (or pasted) is dropped; the prompt starts over.
                    message.clear();
                    line.clear();
                    pasting = false;
                    continued = false;
                    let _ = out.write_all(b"\n(message dropped)\n> ");
                    let _ = out.flush();
                    continue;
                }
            };
            let mut at = 0;
            while at < data.len() {
                let rest = &data[at..];
                if rest.starts_with(PASTE_START) {
                    pasting = true;
                    at += PASTE_START.len();
                    continue;
                }
                if rest.starts_with(PASTE_END) {
                    pasting = false;
                    at += PASTE_END.len();
                    continue;
                }
                let c = rest[0];
                at += 1;
                if c != b'\n' {
                    line.push(c);
                    continue;
                }
                if pasting {
                    line.push(b'\n');
                    continue;
                }
                // The end of a line typed (or of the pasted text, at Enter).
                let mut l = std::mem::take(&mut line);
                if l.last() == Some(&b'\r') {
                    l.pop();
                }
                if l.last() == Some(&b'\\') {
                    l.pop();
                    message.extend_from_slice(&l);
                    message.push(b'\n');
                    continued = true;
                    let _ = out.write_all(b"... ");
                    let _ = out.flush();
                    continue;
                }
                message.extend_from_slice(&l);
                let text = String::from_utf8_lossy(&message).trim().to_string();
                if !continued && text == "/help" {
                    let _ = out.write_all(HELP.as_bytes());
                    let _ = out.write_all(b"\n> ");
                    let _ = out.flush();
                    message.clear();
                    continue;
                }
                self.pending = data[at..].to_vec();
                if !continued && text == "/exit" {
                    return Prompted::End;
                }
                if text.is_empty() {
                    return Prompted::End;
                }
                return Prompted::Message(message);
            }
        }
    }

    /// The answer to a question (a line), or None after Ctrl-C or at the end of input.
    pub fn answer(&mut self) -> Option<String> {
        let mut line = Vec::new();
        loop {
            match self.next() {
                Read::Data(d) => {
                    if let Some(nl) = d.iter().position(|&c| c == b'\n') {
                        line.extend_from_slice(&d[..nl]);
                        self.pending = d[nl + 1..].to_vec();
                        return Some(String::from_utf8_lossy(&line).trim().to_string());
                    }
                    line.extend_from_slice(&d);
                }
                Read::Eof | Read::Interrupted(_) => return None,
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Input from a script.
    pub(crate) struct Scripted(pub std::collections::VecDeque<Read>);

    impl Scripted {
        pub(crate) fn new(reads: Vec<Read>) -> Scripted {
            Scripted(reads.into())
        }
    }

    impl Input for Scripted {
        fn read(&mut self) -> Read {
            self.0.pop_front().unwrap_or(Read::Eof)
        }
    }

    fn data(s: &str) -> Read {
        Read::Data(s.as_bytes().to_vec())
    }

    fn read(reads: Vec<Read>) -> (Prompted, String, usize) {
        let mut input = Scripted::new(reads);
        let mut out = Vec::new();
        let p = Reader::new(&mut input).message(&mut out);
        (p, String::from_utf8(out).unwrap(), input.0.len())
    }

    fn message(s: &str) -> Prompted {
        Prompted::Message(s.as_bytes().to_vec())
    }

    #[test]
    fn lines_continue_after_a_backslash() {
        assert_eq!(read(vec![data("hello\n")]).0, message("hello"));
        let (p, out, _) = read(vec![data("first \\\n"), data("second\\\n"), data("third\n")]);
        assert_eq!(p, message("first \nsecond\nthird"));
        assert_eq!(out, "\n> ... ... ");
        // a line arriving in pieces, and a CRLF
        assert_eq!(read(vec![data("a"), data("b\r\n")]).0, message("ab"));
        // the rest of a read after the message is not taken, and lines typed ahead wait
        assert_eq!(read(vec![data("x\n"), data("y\n")]).2, 1);
        let mut input = Scripted::new(vec![data("one\ntwo\n")]);
        let mut r = Reader::new(&mut input);
        let mut out = Vec::new();
        assert_eq!(r.message(&mut out), message("one"));
        assert_eq!(r.answer().as_deref(), Some("two"));
    }

    #[test]
    fn pasted_text_is_one_message() {
        let (p, _, _) = read(vec![
            data("look at this:\x1b[200~line 1\n"),
            data("line 2\n"),
            data("line 3\x1b[201~"),
            data(" thanks\n"),
        ]);
        assert_eq!(p, message("look at this:line 1\nline 2\nline 3 thanks"));
        // markers inside one read, and a backslash inside a paste stays
        let (p, _, _) = read(vec![data("\x1b[200~a \\\nb\x1b[201~\n")]);
        assert_eq!(p, message("a \\\nb"));
    }

    #[test]
    fn commands_and_endings() {
        let (p, out, _) = read(vec![data("/help\n"), data("hi\n")]);
        assert_eq!(p, message("hi"));
        assert!(out.contains("Ctrl-C") && out.contains("Ctrl-D"));
        assert_eq!(read(vec![data("/exit\n")]).0, Prompted::End);
        assert_eq!(read(vec![data("  \n")]).0, Prompted::End);
        assert_eq!(read(vec![Read::Eof]).0, Prompted::End);
        assert_eq!(read(vec![data("partial"), Read::Eof]).0, message("partial"));
        // /exit continued is text
        assert_eq!(read(vec![data("x\\\n"), data("/exit\n")]).0, message("x\n/exit"));
    }

    #[test]
    fn ctrl_c_at_the_prompt() {
        // on an empty prompt: the end
        assert_eq!(read(vec![Read::Interrupted(Signal::Stop)]).0, Prompted::End);
        // during a continued message: it is dropped and the prompt starts over
        let (p, out, _) = read(vec![data("abc\\\n"), Read::Interrupted(Signal::Stop), data("new\n")]);
        assert_eq!(p, message("new"));
        assert!(out.contains("dropped"));
        // the second Ctrl-C: exit
        assert_eq!(
            read(vec![data("abc\\\n"), Read::Interrupted(Signal::Exit)]).0,
            Prompted::Exit
        );
        // a question: Ctrl-C is no answer
        let mut input = Scripted::new(vec![Read::Interrupted(Signal::Stop)]);
        assert_eq!(Reader::new(&mut input).answer(), None);
        let mut input = Scripted::new(vec![data(" Y \n")]);
        assert_eq!(Reader::new(&mut input).answer().as_deref(), Some("Y"));
    }

    #[test]
    fn the_handler_sets_flags_and_a_quick_second_press_asks_to_exit() {
        // The handler's logic, called directly (the process's real SIGINT is not touched).
        LAST.store(0, Ordering::SeqCst);
        on_sigint(libc::SIGINT);
        assert_eq!(signal(), Signal::Stop);
        clear();
        assert_eq!(signal(), Signal::None);
        LAST.store(monotonic_ms() - 5000, Ordering::SeqCst); // long ago
        on_sigint(libc::SIGINT);
        assert_eq!(signal(), Signal::Stop);
        on_sigint(libc::SIGINT); // within a second
        assert_eq!(signal(), Signal::Exit);
        EXIT.store(false, Ordering::SeqCst);
        clear();
        LAST.store(0, Ordering::SeqCst);
    }
}
