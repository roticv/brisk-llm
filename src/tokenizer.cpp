#include "tokenizer.h"

#include <cstring>
#include <stdexcept>

#include "rust_ffi_tokenizer.h"

// The tokenizer and the pre-tokenizers are in Rust (rust/src/tokenizer.rs).

namespace brisk {

std::vector<std::string_view> pretokenize(std::string_view text, PreTokenizer pre) {
    RsBuf out{}, err{};
    rust_check(brisk_rs_pretokenize(rs_str(text), static_cast<std::uint32_t>(pre), &out, &err), err);
    std::vector<std::string_view> words(out.len / sizeof(std::uint64_t));
    std::size_t begin = 0;
    for (std::size_t i = 0; i < words.size(); ++i) {
        std::uint64_t end = 0;
        std::memcpy(&end, out.ptr + i * sizeof end, sizeof end);
        words[i] = text.substr(begin, static_cast<std::size_t>(end) - begin);
        begin = static_cast<std::size_t>(end);
    }
    brisk_rs_buf_free(out);
    return words;
}

void Tokenizer::Free::operator()(RsTokenizer* h) const { brisk_rs_tokenizer_free(h); }

Tokenizer::Tokenizer(const GgufFile& file) {
    const auto bytes = file.bytes();
    RsTokenizer* h = nullptr;
    RsBuf err{};
    rust_check(brisk_rs_tokenizer_new({reinterpret_cast<const char*>(bytes.data()), bytes.size()}, &h, &err), err);
    handle_.reset(h);
    vocab_size_ = brisk_rs_tokenizer_vocab_size(h);
    bos_ = brisk_rs_tokenizer_bos(h);
}

std::vector<Token> Tokenizer::encode(std::string_view text, bool parse_special) const {
    RsBuf out{}, err{};
    rust_check(brisk_rs_tokenizer_encode(handle_.get(), rs_str(text), parse_special, &out, &err), err);
    std::vector<Token> tokens(out.len / sizeof(Token));
    if (!tokens.empty()) {
        std::memcpy(tokens.data(), out.ptr, tokens.size() * sizeof(Token));
    }
    brisk_rs_buf_free(out);
    return tokens;
}

std::string_view Tokenizer::piece(Token id) const {
    RsStr out{};
    if (!brisk_rs_tokenizer_piece(handle_.get(), id, &out)) {
        throw std::out_of_range("tokenizer: invalid token id");
    }
    return rs_view(out);
}

std::string Tokenizer::decode(std::span<const Token> ids) const {
    std::string out;
    for (const Token id : ids) {
        out.append(piece(id));
    }
    return out;
}

bool Tokenizer::is_control(Token id) const { return brisk_rs_tokenizer_is_control(handle_.get(), id); }

bool Tokenizer::is_end_of_generation(Token id) const {
    return brisk_rs_tokenizer_is_end_of_generation(handle_.get(), id);
}

}  // namespace brisk
