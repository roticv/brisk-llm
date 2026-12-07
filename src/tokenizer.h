#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gguf.h"

struct RsTokenizer;  // the Rust tokenizer (rust/src/tokenizer.rs)

namespace brisk {

using Token = std::int32_t;

// Which pre-tokenizer regex a vocabulary was built with. They differ only in
// how digits are grouped: Qwen2 takes one digit per word, Llama 3 up to three.
// Qwen2 and Llama3 are llama.cpp's hand-written matchers for those models'
// regexes; Gpt2 is the original GPT-2 pattern; SmolLM is Gpt2 after every
// digit has been cut into its own piece.
enum class PreTokenizer {
    Qwen2,
    Llama3,
    Gpt2,
    SmolLM,
    Gpt4o,
    Qwen35
};  // Qwen35: Llama 3's pattern with marks as letters and single digits

// Splits text into the words that byte-pair encoding is applied to, following
// the Qwen2 pre-tokenizer regex:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// or, for Llama 3, the same with \p{N}{1,3}.
// The returned views point into `text` and cover it completely, in order.
std::vector<std::string_view> pretokenize(std::string_view text, PreTokenizer pre);
inline std::vector<std::string_view> pretokenize_qwen2(std::string_view text) {
    return pretokenize(text, PreTokenizer::Qwen2);
}

// Tokenizer for GGUF files: byte-level BPE (tokenizer.ggml.model == "gpt2"
// with the "qwen2" or "llama-bpe" pre-tokenizer: Qwen2/2.5/3, Llama 3,
// BitNet) or SentencePiece (model == "llama": Gemma), the latter merging
// adjacent pieces by vocabulary score with byte fallback, as llama.cpp does.
// The tokenizer itself is in Rust (rust/src/tokenizer.rs); this wraps it.
class Tokenizer {
public:
    // Throws std::runtime_error if the file has no supported tokenizer.
    explicit Tokenizer(const GgufFile& file);

    // It owns the Rust tokenizer, which piece() points into, so it cannot be copied.
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // With parse_special, control tokens written out in the text (such as
    // "<|im_start|>") become their single token; without it they are treated
    // as plain text. No BOS or EOS token is added.
    std::vector<Token> encode(std::string_view text, bool parse_special = true) const;

    // The raw bytes of one token. A single token may be an incomplete UTF-8
    // sequence. Throws std::out_of_range for an invalid id.
    std::string_view piece(Token id) const;
    std::string decode(std::span<const Token> ids) const;

    std::size_t vocab_size() const { return vocab_size_; }
    // The beginning-of-text token to put before a prompt, or -1 if the model uses none.
    Token bos() const { return bos_; }
    bool is_control(Token id) const;
    // True for tokens that should stop generation (end of turn or text).
    bool is_end_of_generation(Token id) const;

private:
    struct Free {
        void operator()(RsTokenizer* h) const;
    };
    std::unique_ptr<RsTokenizer, Free> handle_;
    std::size_t vocab_size_ = 0;
    Token bos_ = -1;
};

}  // namespace brisk
