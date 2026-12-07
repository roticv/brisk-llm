//! The C ABI of the server (declared in src/rust_ffi_server.h): `brisk serve`
//! hands over its options and the table of C++ engine functions.

use crate::ffi::{RsBuf, RsStr};
use crate::ffi_chat::run;
use crate::server::{self, engine::EngineApi};

/// As src/serve.h's ServeOptions.
#[repr(C)]
pub struct RsServeOptions {
    pub model_path: RsStr,
    pub host: RsStr,
    pub port: i32,
    pub threads: usize,
    pub gpu: bool,
    pub max_context: usize,
    pub name: RsStr,
    pub verbose: bool,
    pub prefetch: bool,
    pub lock: bool,
    pub max_queue: usize,
}

/// Loads the model and serves until SIGINT or SIGTERM.
///
/// # Safety
/// `options` and `engine` must be readable (the table's functions as
/// src/engine_ffi.cpp defines them); `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_serve(
    options: *const RsServeOptions,
    engine: *const EngineApi,
    err: *mut RsBuf,
) -> bool {
    unsafe {
        run(err, || {
            let o = &*options;
            let options = server::Options {
                model_path: o.model_path.bytes().to_vec(),
                host: o.host.bytes().to_vec(),
                port: o.port,
                threads: o.threads,
                gpu: o.gpu,
                max_context: o.max_context,
                name: o.name.bytes().to_vec(),
                verbose: o.verbose,
                prefetch: o.prefetch,
                lock: o.lock,
                max_queue: o.max_queue,
            };
            server::serve(options, *engine)
        })
    }
}
