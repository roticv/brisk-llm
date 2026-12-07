//! The C ABI the C++ side calls (declared in `src/rust_ffi.h`).
//!
//! Conventions: strings cross as (pointer, length) pairs, never NUL-terminated;
//! a fallible function returns `true` on success and otherwise fills `err`
//! with a message the caller frees with `brisk_rs_buf_free`; owned results
//! come back as `RsBuf` too. No panic crosses the boundary: each entry point
//! catches it and reports it as an error. (The server's engine goes the other
//! way, C++ called from Rust: `server::engine`.)

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;

use crate::{catalog, gguf};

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

// ---- GGUF ----

/// A parsed file: the C++ GgufFile copies what it needs out of it, then frees it.
pub struct GgufHandle {
    file: gguf::Gguf<'static>,
}

/// One metadata entry. `scalar` holds a numeric or bool value's bits (signed
/// values sign-extended, floats as their IEEE bits widened to f64), `text` a
/// string's bytes, and `array_*` an array's element type, count and encoded bytes.
#[repr(C)]
pub struct RsGgufKv {
    pub key: RsStr,
    pub kind: u32,
    pub scalar_u: u64,
    pub scalar_f: f64,
    pub text: RsStr,
    pub array_elem_type: u32,
    pub array_count: u64,
    pub array_data: RsStr,
}

#[repr(C)]
pub struct RsGgufTensor {
    pub name: RsStr,
    pub n_dims: u32,
    pub dims: [u64; 4],
    pub kind: u32,
    pub offset: u64,
    pub data: RsStr,
}

/// # Safety
/// `data` must point to `len` bytes that outlive the handle; `out` and `err` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_gguf_parse(
    data: *const u8,
    len: usize,
    out: *mut *mut GgufHandle,
    err: *mut RsBuf,
) -> bool {
    let result = guard(|| {
        let bytes: &'static [u8] = unsafe { RsStr { ptr: data, len }.bytes() };
        let file = gguf::Gguf::parse(bytes).map_err(|e| e.to_string())?;
        unsafe { out.write(Box::into_raw(Box::new(GgufHandle { file }))) };
        Ok(())
    });
    unsafe { finish(err, result) }
}

/// # Safety
/// `h` must come from `brisk_rs_gguf_parse` and not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_gguf_free(h: *mut GgufHandle) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_gguf_version(h: *const GgufHandle) -> u32 {
    unsafe { (*h).file.version }
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_gguf_metadata_count(h: *const GgufHandle) -> usize {
    unsafe { (*h).file.metadata.len() }
}

/// # Safety
/// `h` must be a live handle, `i` below the metadata count, `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_gguf_metadata(h: *const GgufHandle, i: usize, out: *mut RsGgufKv) {
    use gguf::Value;
    let file = unsafe { &(*h).file };
    let (key, value) = &file.metadata[i];
    let mut kv = RsGgufKv {
        key: RsStr::of(key),
        kind: value.kind() as u32,
        scalar_u: 0,
        scalar_f: 0.0,
        text: RsStr::EMPTY,
        array_elem_type: 0,
        array_count: 0,
        array_data: RsStr::EMPTY,
    };
    match *value {
        Value::U8(v) => kv.scalar_u = v.into(),
        Value::I8(v) => kv.scalar_u = i64::from(v) as u64,
        Value::U16(v) => kv.scalar_u = v.into(),
        Value::I16(v) => kv.scalar_u = i64::from(v) as u64,
        Value::U32(v) => kv.scalar_u = v.into(),
        Value::I32(v) => kv.scalar_u = i64::from(v) as u64,
        Value::U64(v) => kv.scalar_u = v,
        Value::I64(v) => kv.scalar_u = v as u64,
        Value::Bool(v) => kv.scalar_u = v.into(),
        Value::F32(v) => kv.scalar_f = v.into(),
        Value::F64(v) => kv.scalar_f = v,
        Value::String(s) => kv.text = RsStr::of(s),
        Value::Array(a) => {
            kv.array_elem_type = a.elem_type as u32;
            kv.array_count = a.count;
            kv.array_data = RsStr::of(a.data);
        }
    }
    unsafe { out.write(kv) };
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_gguf_tensor_count(h: *const GgufHandle) -> usize {
    unsafe { (*h).file.tensors.len() }
}

/// # Safety
/// `h` must be a live handle, `i` below the tensor count, `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_gguf_tensor(h: *const GgufHandle, i: usize, out: *mut RsGgufTensor) {
    let file = unsafe { &(*h).file };
    let t = &file.tensors[i];
    let mut dims = [0u64; 4];
    dims[..t.dims.len()].copy_from_slice(&t.dims);
    unsafe {
        out.write(RsGgufTensor {
            name: RsStr::of(t.name),
            n_dims: t.dims.len() as u32,
            dims,
            kind: t.kind,
            offset: t.offset,
            data: RsStr::of(t.data),
        })
    };
}

/// The strings of an encoded string array (as GgufFile's array data), written
/// to `out` (`count` entries), each pointing into `data`.
///
/// # Safety
/// `data` must point to `len` readable bytes; `out` to `count` writable entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_gguf_strings(
    data: *const u8,
    len: usize,
    count: u64,
    out: *mut RsStr,
    err: *mut RsBuf,
) -> bool {
    let result = guard(|| {
        let array = gguf::Array {
            elem_type: gguf::Type::String,
            count,
            data: unsafe { RsStr { ptr: data, len }.bytes() },
        };
        let strings = array.strings().map_err(|e| e.to_string())?;
        for (i, s) in strings.into_iter().enumerate() {
            unsafe { out.add(i).write(RsStr::of(s)) };
        }
        Ok(())
    });
    unsafe { finish(err, result) }
}

// ---- the catalog ----

#[repr(C)]
pub struct RsCatalogEntry {
    pub name: RsStr,
    pub file: RsStr,
    pub url: RsStr,
    pub bytes: u64,
    pub note: RsStr,
    pub shard_bytes: *const u64,
    pub shard_count: usize,
}

#[unsafe(no_mangle)]
pub extern "C" fn brisk_rs_catalog_len() -> usize {
    catalog::CATALOG.len()
}

/// # Safety
/// `i` must be below `brisk_rs_catalog_len()`, `out` writable. The strings are static.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_catalog_entry(i: usize, out: *mut RsCatalogEntry) {
    let e = &catalog::CATALOG[i];
    unsafe {
        out.write(RsCatalogEntry {
            name: RsStr::of(e.name.as_bytes()),
            file: RsStr::of(e.file.as_bytes()),
            url: RsStr::of(e.url.as_bytes()),
            bytes: e.bytes,
            note: RsStr::of(e.note.as_bytes()),
            shard_bytes: e.shard_bytes.as_ptr(),
            shard_count: e.shard_bytes.len(),
        })
    };
}

/// # Safety
/// `first` must be readable; `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_shard_name(first: RsStr, index: usize, out: *mut RsBuf, err: *mut RsBuf) -> bool {
    let result = guard(|| {
        let name = catalog::shard_name(unsafe { first.text()? }, index)?;
        unsafe { out.write(RsBuf::from_string(name)) };
        Ok(())
    });
    unsafe { finish(err, result) }
}

/// Downloads catalog entry `i` into `dir`; `out` gets the path to give the other commands.
///
/// # Safety
/// `dir` must be readable; `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_pull(i: usize, dir: RsStr, quiet: bool, out: *mut RsBuf, err: *mut RsBuf) -> bool {
    let result = guard(|| {
        let entry = catalog::CATALOG.get(i).ok_or("no such catalog entry")?;
        let path = catalog::pull(entry, Path::new(unsafe { dir.text()? }), quiet)?;
        unsafe { out.write(RsBuf::from_string(path.to_string_lossy().into_owned())) };
        Ok(())
    });
    unsafe { finish(err, result) }
}
