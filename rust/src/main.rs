//! The `brisk` program: the command line (`brisk_rs::cli`), with the Metal
//! backend (`brisk_metal`) where the build has one.

use brisk_rs::metal::MetalBackend;

fn main() {
    // A write to a closed pipe ends the process, as for a C program (Rust's
    // runtime ignores SIGPIPE, which would turn `brisk ... | head` into a
    // process that keeps generating into the void).
    // SAFETY: setting a signal's disposition to its default.
    unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) };
    let args: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    std::process::exit(brisk_rs::cli::main(args, metal()));
}

/// The Metal backend: a `brisk_metal::Session` over the model.
#[cfg(all(feature = "metal", target_os = "macos"))]
fn metal() -> Option<MetalBackend> {
    use std::sync::Arc;

    Some(MetalBackend {
        session: |model, files, max_context, kv| {
            let shards = files.shards();
            let keep_alive = Arc::clone(files) as Arc<dyn std::any::Any + Send + Sync>;
            // SAFETY: the shards are `files`' mappings, which `keep_alive` keeps mapped
            // (and unchanged) for as long as the session holds it.
            let session =
                unsafe { brisk_metal::Session::new(Arc::clone(model), &shards, keep_alive, max_context, kv) }?;
            Ok(Box::new(session))
        },
        encoder: Some(|model| Ok(Box::new(brisk_metal::VisionEncoder::new(Arc::clone(model))?))),
        audio_encoder: Some(|model| Ok(Box::new(brisk_metal::AudioEncoder::new(Arc::clone(model))?))),
        dflash: Some(|model, files, target_files, max_context| {
            let mut shards = files.shards();
            shards.extend(target_files.shards());
            let keep_alive =
                Arc::new((Arc::clone(files), Arc::clone(target_files))) as Arc<dyn std::any::Any + Send + Sync>;
            // SAFETY: the shards are the two files' mappings, which `keep_alive` keeps
            // mapped (and unchanged) for as long as the session holds it.
            let session = unsafe {
                brisk_metal::Session::new(
                    Arc::clone(model),
                    &shards,
                    keep_alive,
                    max_context,
                    brisk_engine::config::KvType::F16,
                )
            }?;
            Ok(Box::new(session))
        }),
    })
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn metal() -> Option<MetalBackend> {
    None
}
