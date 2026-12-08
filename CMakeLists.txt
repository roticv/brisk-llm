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

# The C++ half: the Metal backend (below) and the C++ view of the Rust model
# it reads. The tests and benchmarks reach the Rust kernels through
# src/rust_ffi_kernels.h and src/rust_ffi_quant.h.
add_library(brisk
    src/model_view.cpp
)
target_include_directories(brisk PUBLIC src)
target_link_libraries(brisk PUBLIC Threads::Threads)

# The Rust half (rust/: the command line, the GGUF parser, model loading,
# downloads, tokenizer, chat templates and HTTP server; rust/engine: the CPU
# forward passes, threads, sampler and speculative decoding; rust/kernels: the
# quantised formats and the CPU kernels, each instruction-set variant picked at
# runtime), built by cargo into the build tree as a static library;
# src/rust_ffi*.h declare its C ABI. Cargo
# decides what to rebuild, so the target always runs (a no-op build takes a
# fraction of a second).
find_program(CARGO cargo HINTS $ENV{HOME}/.cargo/bin /opt/homebrew/opt/rustup/bin REQUIRED)
set(BRISK_RS_DIR ${CMAKE_BINARY_DIR}/rust)
set(BRISK_RS_LIB ${BRISK_RS_DIR}/release/${CMAKE_STATIC_LIBRARY_PREFIX}brisk_rs${CMAKE_STATIC_LIBRARY_SUFFIX})
get_filename_component(CARGO_DIR ${CARGO} DIRECTORY)  # rustc sits beside cargo; it may not be on the PATH
add_custom_target(brisk_rs_build
    COMMAND ${CMAKE_COMMAND} -E env "PATH=${CARGO_DIR}:$ENV{PATH}"
            ${CARGO} build --release --quiet --manifest-path ${CMAKE_SOURCE_DIR}/rust/Cargo.toml
            --target-dir ${BRISK_RS_DIR}
    BYPRODUCTS ${BRISK_RS_LIB}
    USES_TERMINAL
    COMMENT "Building the Rust library")
add_library(brisk_rs STATIC IMPORTED)
set_target_properties(brisk_rs PROPERTIES IMPORTED_LOCATION ${BRISK_RS_LIB})
add_dependencies(brisk_rs brisk_rs_build)
target_link_libraries(brisk PUBLIC brisk_rs ${CMAKE_DL_LIBS})

if(APPLE)
    option(BRISK_METAL "Build the Metal GPU backend" ON)
endif()
if(BRISK_METAL)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    # The shader source is embedded as a string and compiled by Metal at runtime.
    add_custom_command(
        OUTPUT ${CMAKE_BINARY_DIR}/generated/metal_shaders.inc
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/generated
        COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_SOURCE_DIR}/src/metal/kernels.metal
                -DOUT=${CMAKE_BINARY_DIR}/generated/metal_shaders.inc -P ${CMAKE_SOURCE_DIR}/cmake/embed_text.cmake
        DEPENDS src/metal/kernels.metal cmake/embed_text.cmake
        COMMENT "Embedding Metal shaders")
    target_sources(brisk PRIVATE src/metal/metal_session.mm src/metal/metal_engine.cpp
                   ${CMAKE_BINARY_DIR}/generated/metal_shaders.inc)
    set_source_files_properties(src/metal/metal_session.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_include_directories(brisk PRIVATE ${CMAKE_BINARY_DIR}/generated)
    target_link_libraries(brisk PUBLIC "-framework Metal" "-framework Foundation")
    target_compile_definitions(brisk PUBLIC BRISK_METAL=1)
endif()

# The program is in the Rust library (rust/src/cli.rs); main hands it the
# arguments and the Metal backend's table (src/metal/metal_engine.cpp).
add_executable(brisk-cli src/main.cpp)
set_target_properties(brisk-cli PROPERTIES OUTPUT_NAME brisk)
target_link_libraries(brisk-cli PRIVATE brisk)
if(BRISK_STATIC AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(brisk-cli PRIVATE -static)
endif()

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
if(BRISK_METAL)
    add_executable(metal_test tests/metal_test.cpp)
    target_link_libraries(metal_test PRIVATE brisk)
    add_test(NAME metal_test COMMAND metal_test)
    add_executable(metal_bench bench/metal_bench.cpp)
    target_link_libraries(metal_bench PRIVATE brisk)
    add_executable(gemv_bench bench/gemv_bench.cpp)
    target_link_libraries(gemv_bench PRIVATE brisk)
endif()
