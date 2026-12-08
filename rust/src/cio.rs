//! The C library's standard streams, which the CLI writes through so its
//! output is byte-for-byte what the C++ CLI printed: printf's formatting
//! (`%g`, `%-44.*s`, ...), and the same buffering (stdout buffered and
//! flushed at exit by the C runtime, stderr unbuffered).

#[cfg(target_vendor = "apple")]
unsafe extern "C" {
    static mut __stdoutp: *mut libc::FILE;
    static mut __stderrp: *mut libc::FILE;
}

#[cfg(not(target_vendor = "apple"))]
unsafe extern "C" {
    #[link_name = "stdout"]
    static mut c_stdout: *mut libc::FILE;
    #[link_name = "stderr"]
    static mut c_stderr: *mut libc::FILE;
}

/// The C `stdout`.
pub fn stdout() -> *mut libc::FILE {
    // SAFETY: the C runtime's stream pointer, initialised before main.
    unsafe {
        #[cfg(target_vendor = "apple")]
        {
            __stdoutp
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            c_stdout
        }
    }
}

/// The C `stderr`.
pub fn stderr() -> *mut libc::FILE {
    // SAFETY: as `stdout`.
    unsafe {
        #[cfg(target_vendor = "apple")]
        {
            __stderrp
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            c_stderr
        }
    }
}

/// fwrite to stdout.
pub fn write_out(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    // SAFETY: `bytes` is readable; stdout is a valid stream.
    unsafe { libc::fwrite(bytes.as_ptr().cast(), 1, bytes.len(), stdout()) };
}

pub fn flush_out() {
    // SAFETY: stdout is a valid stream.
    unsafe { libc::fflush(stdout()) };
}

/// fwrite to stderr (unbuffered).
pub fn write_err(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    // SAFETY: as `write_out`.
    unsafe { libc::fwrite(bytes.as_ptr().cast(), 1, bytes.len(), stderr()) };
}

/// snprintf of one double.
pub fn format_double(format: &str, value: f64) -> String {
    let format = std::ffi::CString::new(format).expect("a format without NUL");
    format_with(|buf, len| {
        // SAFETY: a valid format taking one double; the buffer holds `len` bytes.
        unsafe { libc::snprintf(buf, len, format.as_ptr(), value) }
    })
}

/// The text an snprintf-like call writes (retried with a larger buffer as needed).
pub fn format_with(mut f: impl FnMut(*mut libc::c_char, usize) -> libc::c_int) -> String {
    let mut buf = vec![0u8; 128];
    loop {
        let n = f(buf.as_mut_ptr().cast(), buf.len());
        if n < 0 {
            return String::new();
        }
        let n = n as usize;
        if n < buf.len() {
            buf.truncate(n);
            return String::from_utf8_lossy(&buf).into_owned();
        }
        buf.resize(n + 1, 0);
    }
}

/// A NUL-terminated copy of `text` (for printf's `%s`; `text` has no NUL).
pub fn c_string(text: &str) -> std::ffi::CString {
    std::ffi::CString::new(text).unwrap_or_else(|_| std::ffi::CString::new(text.replace('\0', "")).unwrap())
}
