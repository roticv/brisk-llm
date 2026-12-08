//! A model's GGUF file, or every shard of a split one (name-00001-of-00003.gguf,
//! as llama.cpp's gguf-split writes them: the first shard holds the metadata,
//! each shard a part of the tensors). Each shard is mapped read-only; their
//! tensors are merged into one index. Weights are used straight from the
//! mapping, so the OS can page them in on demand and drop them under pressure.

use std::ffi::CString;

use crate::gguf::{Gguf, Value};

/// The C library's message for `errno` (what the C++ printed with `strerror`).
pub fn errno_text() -> String {
    // SAFETY: strerror returns a NUL-terminated message for any value.
    unsafe {
        let e = *errno_location();
        std::ffi::CStr::from_ptr(libc::strerror(e))
            .to_string_lossy()
            .into_owned()
    }
}

#[cfg(target_vendor = "apple")]
unsafe fn errno_location() -> *mut libc::c_int {
    // SAFETY: the calling thread's errno.
    unsafe { libc::__error() }
}

#[cfg(not(target_vendor = "apple"))]
unsafe fn errno_location() -> *mut libc::c_int {
    // SAFETY: the calling thread's errno.
    unsafe { libc::__errno_location() }
}

fn set_errno(value: libc::c_int) {
    // SAFETY: the calling thread's errno.
    unsafe { *errno_location() = value };
}

/// Read-only memory mapping of a whole file.
pub struct MappedFile {
    data: *const u8,
    size: usize,
    /// Kept open for prefetch's reads.
    fd: libc::c_int,
}

// SAFETY: the mapping is read-only and lives as long as the value; the file
// descriptor is only used for positioned reads.
unsafe impl Send for MappedFile {}
// SAFETY: as above.
unsafe impl Sync for MappedFile {}

impl MappedFile {
    pub fn open(path: &str) -> Result<MappedFile, String> {
        let fail = |what: &str| format!("{what} '{path}': {}", errno_text());
        let c_path = CString::new(path).map_err(|_| format!("cannot open '{path}': Invalid argument"))?;
        // SAFETY: a NUL-terminated path.
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(fail("cannot open"));
        }
        // SAFETY: an all-zero stat is a valid value to be overwritten.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: an open descriptor and a writable stat.
        if unsafe { libc::fstat(fd, &mut st) } != 0 {
            let saved = errno_text();
            // SAFETY: our descriptor.
            unsafe { libc::close(fd) };
            return Err(format!("cannot stat '{path}': {saved}"));
        }
        if st.st_size <= 0 {
            // SAFETY: our descriptor.
            unsafe { libc::close(fd) };
            return Err(format!("file is empty: '{path}'"));
        }
        let size = st.st_size as usize;
        // SAFETY: a read-only private mapping of the whole open file.
        let addr = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ, libc::MAP_PRIVATE, fd, 0) };
        if addr == libc::MAP_FAILED {
            let saved = errno_text();
            // SAFETY: our descriptor.
            unsafe { libc::close(fd) };
            return Err(format!("cannot mmap '{path}': {saved}"));
        }
        Ok(MappedFile {
            data: addr as *const u8,
            size,
            fd,
        })
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping holds `size` readable bytes while self lives.
        unsafe { std::slice::from_raw_parts(self.data, self.size) }
    }

    /// Pages bytes [begin, end) in now (large sequential reads of the file
    /// into the page cache the mapping shares: faulting the mapping a page at a
    /// time runs at a few tens of MB/s on macOS), so the first use does not pay
    /// for it; `lock` also pins the pages (mlock), which fails quietly where
    /// the limit forbids it. Returns the bytes touched.
    pub fn prefetch(&self, begin: usize, end: usize, lock: bool) -> usize {
        let end = end.min(self.size);
        if self.data.is_null() || begin >= end {
            return 0;
        }
        // SAFETY: a plain query.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let step = if page > 0 { page as usize } else { 4096 };
        let begin = begin - begin % step; // madvise and mlock want a page-aligned start
        let length = end - begin;
        // Sequential reads of 8 MB: the page cache the mapping shares fills at the disk's speed.
        const CHUNK: usize = 8 << 20;
        let mut buffer = vec![0u8; CHUNK.min(length)];
        let mut at = begin;
        while at < end {
            // SAFETY: the buffer holds at least the bytes asked for.
            let got = unsafe {
                libc::pread(
                    self.fd,
                    buffer.as_mut_ptr().cast(),
                    CHUNK.min(end - at),
                    at as libc::off_t,
                )
            };
            if got <= 0 {
                break;
            }
            at += got as usize;
        }
        if lock {
            // SAFETY: a range of our mapping; best effort.
            unsafe { libc::mlock(self.data.add(begin).cast(), length) };
        }
        length
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        // SAFETY: our mapping and descriptor, released once.
        unsafe {
            if !self.data.is_null() {
                libc::munmap(self.data as *mut libc::c_void, self.size);
            }
            if self.fd >= 0 {
                libc::close(self.fd);
            }
        }
    }
}

/// The shards' merged index, then the mappings it points into (fields drop
/// in order: the index first).
pub struct ModelFiles {
    /// Borrows `maps` (the 'static is this struct's own lifetime, see `gguf`).
    file: Gguf<'static>,
    maps: Vec<MappedFile>,
}

fn fail<T>(what: String) -> Result<T, String> {
    Err(format!("model files: {what}"))
}

/// "dir/name-00001-of-00003.gguf" -> "dir/name-0000<n>-of-00003.gguf" (shards count from 1).
fn shard_path(first: &str, n: usize, count: usize) -> Result<String, String> {
    let suffix = format!("-{:05}-of-{:05}.gguf", 1, count);
    if !first.as_bytes().ends_with(suffix.as_bytes()) {
        return fail(format!(
            "'{first}' is a split model's shard, but not named <name>{suffix}"
        ));
    }
    let stem = &first[..first.len() - suffix.len()];
    Ok(format!("{stem}-{n:05}-of-{count:05}.gguf"))
}

fn u16_of(file: &Gguf, key: &str) -> Option<u16> {
    match file.get(key) {
        Some(Value::U16(v)) => Some(v),
        _ => None,
    }
}

/// The tensor that `ModelFiles::prefetch` and the memory estimate leave to
/// the page cache, if the file has one: Qwen4's n-gram table, read a few rows
/// per token and larger than the rest of the model.
pub fn lazy_tensor_name(file: &Gguf) -> Option<&'static str> {
    if file.get_str("general.architecture") == Some(b"qwen4exp".as_slice())
        && file.tensor("per_layer_token_embd.weight").is_some()
    {
        return Some("per_layer_token_embd.weight");
    }
    None
}

impl ModelFiles {
    /// Give the path of the first shard.
    pub fn open(path: &str) -> Result<ModelFiles, String> {
        let first = MappedFile::open(path)?;
        // SAFETY: the mapping lives in `maps` as long as the index (see the struct).
        let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(first.data, first.size) };
        let mut maps = vec![first];
        let mut file = Gguf::parse(bytes).map_err(|e| e.to_string())?;
        let count = u16_of(&file, "split.count").unwrap_or(1);
        if count <= 1 {
            return Ok(ModelFiles { file, maps });
        }
        if u16_of(&file, "split.no").unwrap_or(0) != 0 {
            return fail(format!("'{path}' is not the first shard of its model"));
        }
        let count = count as usize;
        maps.reserve(count);
        for n in 2..=count {
            let shard = shard_path(path, n, count)?;
            let map = MappedFile::open(&shard)?;
            // SAFETY: as for the first shard.
            let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(map.data, map.size) };
            maps.push(map);
            let part = Gguf::parse(bytes).map_err(|e| e.to_string())?;
            if u16_of(&part, "split.no").unwrap_or(0) as usize != n - 1
                || u16_of(&part, "split.count").unwrap_or(0) as usize != count
            {
                return fail(format!("'{shard}' is not shard {n} of {count}"));
            }
            file.add_split(part).map_err(|e| e.to_string())?;
        }
        if let Some(Value::I32(total)) = file.get("split.tensors.count") {
            if total as isize as usize != file.tensors.len() {
                return fail(format!(
                    "the shards hold {} tensors, the first shard lists {total}",
                    file.tensors.len()
                ));
            }
        }
        Ok(ModelFiles { file, maps })
    }

    pub fn gguf(&self) -> &Gguf<'_> {
        &self.file
    }

    pub fn shard_count(&self) -> usize {
        self.maps.len()
    }

    /// Each shard's bytes, in order, for the GPU backend, which wraps them in buffers.
    pub fn shards(&self) -> Vec<&[u8]> {
        self.maps.iter().map(MappedFile::bytes).collect()
    }

    /// Pages the weights in now (`MappedFile::prefetch`), each shard in turn,
    /// except the lazy tensor (`lazy_tensor_name`). Returns the bytes touched.
    pub fn prefetch(&self, lock: bool) -> usize {
        let skip: &[u8] = lazy_tensor_name(&self.file)
            .and_then(|name| self.file.tensor(name))
            .map_or(&[], |t| t.data);
        let mut touched = 0;
        for map in &self.maps {
            let all = map.bytes();
            let (s, a) = (skip.as_ptr() as usize, all.as_ptr() as usize);
            let inside = !skip.is_empty() && s >= a && s + skip.len() <= a + all.len();
            if !inside {
                touched += map.prefetch(0, all.len(), lock);
                continue;
            }
            let begin = s - a;
            touched += map.prefetch(0, begin, lock);
            touched += map.prefetch(begin + skip.len(), all.len(), lock);
        }
        touched
    }
}

/// Resets errno (for callers that read it after a libc call that may not set it).
pub fn clear_errno() {
    set_errno(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_paths() {
        assert_eq!(
            shard_path("dir/m-00001-of-00003.gguf", 2, 3).unwrap(),
            "dir/m-00002-of-00003.gguf"
        );
        assert_eq!(
            shard_path("m.gguf", 2, 3).unwrap_err(),
            "model files: 'm.gguf' is a split model's shard, but not named <name>-00001-of-00003.gguf"
        );
    }

    #[test]
    fn open_errors() {
        assert!(
            MappedFile::open("/nonexistent/x.gguf")
                .err()
                .unwrap()
                .starts_with("cannot open '/nonexistent/x.gguf': ")
        );
        assert_eq!(
            ModelFiles::open("Cargo.toml").err().unwrap(),
            "gguf: bad magic, not a GGUF file"
        );
    }
}
