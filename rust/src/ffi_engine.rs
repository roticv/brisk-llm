//! The program's entry point (declared in src/rust_ffi_engine.h): the C++
//! `main` passes its arguments and, in a build with the Metal backend, the
//! table of functions that drive it (`metal::MetalApi`).

use std::ffi::{CStr, c_char, c_int};

use crate::cli;
use crate::metal::MetalApi;

/// Runs the `brisk` command line; returns the process's exit status.
///
/// # Safety
/// `argv` must hold `argc` NUL-terminated strings; `metal` must be null or
/// point to the table src/metal/metal_engine.cpp defines.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_main(argc: c_int, argv: *const *const c_char, metal: *const MetalApi) -> c_int {
    let args: Vec<String> = (1..argc.max(0) as usize)
        // SAFETY: the caller's contract.
        .map(|i| unsafe { CStr::from_ptr(*argv.add(i)) }.to_string_lossy().into_owned())
        .collect();
    // SAFETY: the caller's contract.
    let metal = unsafe { metal.as_ref() }.copied();
    cli::main(args, metal)
}
