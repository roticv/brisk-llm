// The program is in Rust (rust/src/cli.rs); this hands it the arguments and,
// with the Metal backend, the table of functions that drive the GPU.
#include "rust_ffi_engine.h"

#if BRISK_METAL
#include "metal/metal_engine.h"
#endif

int main(int argc, char** argv) {
#if BRISK_METAL
    const BriskMetalApi* metal = &brisk::kMetalApi;
#else
    const BriskMetalApi* metal = nullptr;
#endif
    return brisk_rs_main(argc, argv, metal);
}
