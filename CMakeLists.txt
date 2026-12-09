cmake_minimum_required(VERSION 3.20)
project(brisk-llm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(BRISK_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(BRISK_STATIC "Link the brisk binary statically (Linux release builds: one file that runs on any aarch64 glibc or musl box)" OFF)

add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion)
if(BRISK_SANITIZE)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
    add_link_options(-fsanitize=address,undefined)
endif()

find_package(Threads REQUIRED)

# The program is Rust (rust/: the command line, the GGUF parser, model
# loading, downloads, tokenizer, chat templates and HTTP server; rust/engine:
# the CPU forward passes, threads, sampler and speculative decoding;
# rust/kernels: the quantised formats and the CPU kernels, each
# instruction-set variant picked at runtime; rust/metal: the Metal backend,
# whose shaders, src/metal/kernels.metal, it embeds). Cargo builds the brisk
# binary, copied here as build/brisk, and a static library of rust/ that the
# C++ tests and benchmarks below link: src/rust_ffi*.h declare its C ABI.
# Cargo decides what to rebuild, so the target always runs (a no-op build
# takes a fraction of a second).
find_program(CARGO cargo HINTS $ENV{HOME}/.cargo/bin /opt/homebrew/opt/rustup/bin REQUIRED)
get_filename_component(CARGO_DIR ${CARGO} DIRECTORY)  # rustc sits beside cargo; it may not be on the PATH
set(BRISK_RS_DIR ${CMAKE_BINARY_DIR}/rust)
set(BRISK_RS_OUT ${BRISK_RS_DIR}/release)
set(BRISK_CARGO_ENV "PATH=${CARGO_DIR}:$ENV{PATH}")
set(BRISK_CARGO_ARGS build --release --quiet --manifest-path ${CMAKE_SOURCE_DIR}/rust/Cargo.toml
    --target-dir ${BRISK_RS_DIR})
if(APPLE)
    option(BRISK_METAL "Build the Metal GPU backend" ON)
    if(NOT BRISK_METAL)
        list(APPEND BRISK_CARGO_ARGS --no-default-features)
    endif()
endif()
if(BRISK_STATIC AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The C runtime linked in statically. With an explicit target, the flag
    # reaches only what is built for it, not the build scripts run on the host.
    execute_process(COMMAND ${CARGO_DIR}/rustc -vV OUTPUT_VARIABLE RUSTC_VERSION COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCH "host: ([^\n]+)" _ ${RUSTC_VERSION})
    set(RUST_HOST ${CMAKE_MATCH_1})
    list(APPEND BRISK_CARGO_ARGS --target ${RUST_HOST})
    set(BRISK_RS_OUT ${BRISK_RS_DIR}/${RUST_HOST}/release)
    list(APPEND BRISK_CARGO_ENV "RUSTFLAGS=-C target-feature=+crt-static")
endif()
set(BRISK_RS_LIB ${BRISK_RS_OUT}/${CMAKE_STATIC_LIBRARY_PREFIX}brisk_rs${CMAKE_STATIC_LIBRARY_SUFFIX})
add_custom_target(brisk_rs_build
    COMMAND ${CMAKE_COMMAND} -E env ${BRISK_CARGO_ENV} ${CARGO} ${BRISK_CARGO_ARGS}
    BYPRODUCTS ${BRISK_RS_LIB} ${BRISK_RS_OUT}/brisk
    USES_TERMINAL
    COMMENT "Building the Rust program and library")

# The program (the target keeps its old name, which the release workflow builds).
add_custom_target(brisk-cli ALL
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${BRISK_RS_OUT}/brisk ${CMAKE_BINARY_DIR}/brisk
    BYPRODUCTS ${CMAKE_BINARY_DIR}/brisk
    DEPENDS brisk_rs_build)

# What the C++ tests and benchmarks link: the Rust library and its headers.
add_library(brisk_rs STATIC IMPORTED)
set_target_properties(brisk_rs PROPERTIES IMPORTED_LOCATION ${BRISK_RS_LIB})
add_dependencies(brisk_rs brisk_rs_build)
add_library(brisk INTERFACE)
target_include_directories(brisk INTERFACE src)
target_link_libraries(brisk INTERFACE brisk_rs Threads::Threads ${CMAKE_DL_LIBS})

add_executable(kernel_bench bench/kernel_bench.cpp)
target_link_libraries(kernel_bench PRIVATE brisk)

add_executable(kquant_bench bench/kquant_bench.cpp)
target_link_libraries(kquant_bench PRIVATE brisk)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    add_executable(ternary_lut_bench bench/ternary_lut_bench.cpp)
    target_link_libraries(ternary_lut_bench PRIVATE brisk)
endif()

add_executable(attention_bench bench/attention_bench.cpp)
target_link_libraries(attention_bench PRIVATE brisk)

add_executable(membw bench/membw.cpp)
target_link_libraries(membw PRIVATE Threads::Threads)

enable_testing()
add_executable(kernels_test tests/kernels_test.cpp)
target_link_libraries(kernels_test PRIVATE brisk)
add_test(NAME kernels_test COMMAND kernels_test)
