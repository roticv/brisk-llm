//! The shared types and conventions of the C ABI through which the C++ tests
//! and benchmarks reach the Rust library (declared in `src/rust_ffi.h`; the
//! kernels and quantised formats have their own modules).
//!
//! Conventions: strings cross as (pointer, length) pairs, never NUL-terminated.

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
}
