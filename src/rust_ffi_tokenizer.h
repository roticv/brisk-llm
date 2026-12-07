#pragma once
// The C ABI of the tokenizer (rust/src/ffi_tokenizer.rs). Conventions as in rust_ffi.h.
#include "rust_ffi.h"

extern "C" {

struct RsTokenizer;
bool brisk_rs_tokenizer_new(RsStr file, RsTokenizer** out, RsBuf* err);
void brisk_rs_tokenizer_free(RsTokenizer* h);
std::size_t brisk_rs_tokenizer_vocab_size(const RsTokenizer* h);
std::int32_t brisk_rs_tokenizer_bos(const RsTokenizer* h);
// The token's bytes, valid while the handle lives; false for an invalid id.
bool brisk_rs_tokenizer_piece(const RsTokenizer* h, std::int32_t id, RsStr* out);
bool brisk_rs_tokenizer_is_control(const RsTokenizer* h, std::int32_t id);
bool brisk_rs_tokenizer_is_end_of_generation(const RsTokenizer* h, std::int32_t id);
// `out` gets the tokens as native-endian int32s.
bool brisk_rs_tokenizer_encode(const RsTokenizer* h, RsStr text, bool parse_special, RsBuf* out, RsBuf* err);
// `out` gets each word's end offset in `text` as a native-endian uint64.
bool brisk_rs_pretokenize(RsStr text, std::uint32_t pre, RsBuf* out, RsBuf* err);

}  // extern "C"
