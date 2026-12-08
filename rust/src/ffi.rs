//! The shared types and conventions of the C ABI between the Rust program and
//! the C++ (declared in `src/rust_ffi.h`; the kernels, quantised formats and
//! model view have their own modules).
//!
//! Conventions: strings cross as (pointer, length) pairs, never NUL-terminated;
//! a fallible function returns `true` on success and otherwise fills `err`
//! with a message the caller frees with `brisk_rs_buf_free`; owned results
//! come back as `RsBuf` too. No panic crosses the boundary: each entry point
//! catches it and reports it as an error. (The Metal backend goes the other
//! way, C++ called from Rust: `metal`.)

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

/// Borrowed bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RsStr {
    pub ptr: *const u8,
    pub len: usize,
}

impl RsStr {
    pub fn of(bytes: &[u8]) -> RsStr {
        RsStr {
            ptr: bytes.as_ptr(),
            len: bytes.len(),
        }
    }

    pub const EMPTY: RsStr = RsStr {
        ptr: ptr::null(),
        len: 0,
    };

    /// # Safety
    /// `ptr` must point to `len` readable bytes that outlive the result.
    pub unsafe fn bytes<'a>(self) -> &'a [u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// # Safety
    /// As `bytes`.
    pub unsafe fn text<'a>(self) -> Result<&'a str, String> {
        std::str::from_utf8(unsafe { self.bytes() }).map_err(|_| "text is not UTF-8".to_string())
    }
}

/// Bytes owned by Rust, handed to C++, freed with `brisk_rs_buf_free`.
#[repr(C)]
pub struct RsBuf {
    pub ptr: *mut u8,
    pub len: usize,
}

impl RsBuf {
    pub fn from_vec(v: Vec<u8>) -> RsBuf {
        let boxed = v.into_boxed_slice();
        let len = boxed.len();
        RsBuf {
            ptr: Box::into_raw(boxed) as *mut u8,
            len,
        }
    }

    pub fn from_string(s: String) -> RsBuf {
        RsBuf::from_vec(s.into_bytes())
    }

    /// The bytes back, the buffer consumed.
    ///
    /// # Safety
    /// The buffer must have come from this library (`from_vec`, or `brisk_rs_buf_new`
    /// on the C++ side) and not been freed, or have a null pointer (then it is empty).
    pub unsafe fn into_vec(self) -> Vec<u8> {
        if self.ptr.is_null() {
            Vec::new()
        } else {
            unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(self.ptr, self.len)) }.into_vec()
        }
    }
}

/// A copy of C++ bytes (an error message, say) owned by this library.
///
/// # Safety
/// `data` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_buf_new(data: *const u8, len: usize) -> RsBuf {
    RsBuf::from_vec(unsafe { RsStr { ptr: data, len }.bytes() }.to_vec())
}

/// # Safety
/// `buf` must have come from this library and not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_buf_free(buf: RsBuf) {
    if !buf.ptr.is_null() {
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(buf.ptr, buf.len)) });
    }
}

/// Runs `f`, turning a panic into an error.
pub fn guard(f: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(panic) => {
            let what = panic
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown".to_string());
            Err(format!("internal error (Rust panic: {what})"))
        }
    }
}

/// `true` on success; otherwise the message goes to `*err` (when not null).
///
/// # Safety
/// `err` must be null or writable.
pub unsafe fn finish(err: *mut RsBuf, result: Result<(), String>) -> bool {
    match result {
        Ok(()) => true,
        Err(message) => {
            if !err.is_null() {
                unsafe { err.write(RsBuf::from_string(message)) };
            }
            false
        }
    }
}
