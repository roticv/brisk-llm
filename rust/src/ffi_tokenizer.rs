//! The C ABI of `tokenizer` (declared in src/rust_ffi_tokenizer.h). The C++
//! `brisk::Tokenizer` owns a handle and forwards to these.

use crate::ffi::{RsBuf, RsStr, finish, guard};
use crate::gguf::Gguf;
use crate::tokenizer::{PreTokenizer, Token, Tokenizer};

/// Builds the tokenizer from a GGUF file's bytes (its first shard).
///
/// # Safety
/// `file` must be readable; `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_tokenizer_new(file: RsStr, out: *mut *mut Tokenizer, err: *mut RsBuf) -> bool {
    let result = guard(|| {
        let gguf = Gguf::parse(unsafe { file.bytes() }).map_err(|e| e.to_string())?;
        let tokenizer = Tokenizer::new(&gguf)?;
        unsafe { out.write(Box::into_raw(Box::new(tokenizer))) };
        Ok(())
    });
    unsafe { finish(err, result) }
}

/// # Safety
/// `h` must be null or come from `brisk_rs_tokenizer_new` and not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_tokenizer_free(h: *mut Tokenizer) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_tokenizer_vocab_size(h: *const Tokenizer) -> usize {
    unsafe { (*h).vocab_size() }
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_tokenizer_bos(h: *const Tokenizer) -> Token {
    unsafe { (*h).bos() }
}

/// A token's bytes, valid while the handle lives; false for an invalid id.
///
/// # Safety
/// `h` must be a live handle, `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_tokenizer_piece(h: *const Tokenizer, id: Token, out: *mut RsStr) -> bool {
    match unsafe { (*h).piece(id) } {
        Some(piece) => {
            unsafe { out.write(RsStr::of(piece)) };
            true
        }
        None => false,
    }
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_tokenizer_is_control(h: *const Tokenizer, id: Token) -> bool {
    unsafe { (*h).is_control(id) }
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_tokenizer_is_end_of_generation(h: *const Tokenizer, id: Token) -> bool {
    unsafe { (*h).is_end_of_generation(id) }
}

/// Encodes `text`; `out` gets the tokens as native-endian i32s.
///
/// # Safety
/// `h` must be a live handle, `text` readable, `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_tokenizer_encode(
    h: *const Tokenizer,
    text: RsStr,
    parse_special: bool,
    out: *mut RsBuf,
    err: *mut RsBuf,
) -> bool {
    let result = guard(|| {
        let tokens = unsafe { (*h).encode(text.bytes(), parse_special) };
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_ne_bytes()).collect();
        unsafe { out.write(RsBuf::from_vec(bytes)) };
        Ok(())
    });
    unsafe { finish(err, result) }
}

/// Splits `text` into pre-tokenizer words (`pre` numbered as `PreTokenizer`);
/// `out` gets each word's end offset as a native-endian u64, in order.
///
/// # Safety
/// `text` must be readable, `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_pretokenize(text: RsStr, pre: u32, out: *mut RsBuf, err: *mut RsBuf) -> bool {
    let result = guard(|| {
        let pre = PreTokenizer::from_u32(pre).ok_or("unknown pre-tokenizer")?;
        let text = unsafe { text.bytes() };
        let mut bytes = Vec::new();
        let mut end = 0u64;
        for word in crate::tokenizer::pretokenize(text, pre) {
            end += word.len() as u64;
            bytes.extend_from_slice(&end.to_ne_bytes());
        }
        unsafe { out.write(RsBuf::from_vec(bytes)) };
        Ok(())
    });
    unsafe { finish(err, result) }
}
