#pragma once
// A MetalSession as the Rust program drives it (rust/src/metal.rs): the table
// of C functions declared in rust_ffi_engine.h.
#include "rust_ffi_engine.h"

namespace brisk {

extern const BriskMetalApi kMetalApi;

}  // namespace brisk
