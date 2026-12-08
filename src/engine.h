#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>

namespace brisk {

using Token = std::int32_t;

// One sequence being generated, as the Metal backend implements it
// (MetalSession). The rest of the program is in Rust, where this is the
// `Engine` trait (rust/engine/src/engine.rs) that the CPU session implements
// too; src/metal/metal_engine.cpp exposes a MetalSession to it as a table of
// C functions.
class Engine {
public:
    virtual ~Engine() = default;

    // Appends tokens to the sequence and returns the logits for the token
    // after the last one. The span is valid until the next call. Throws
    // std::runtime_error past the session's context length.
    virtual std::span<const float> eval(std::span<const Token> tokens) = 0;
    std::span<const float> eval(Token token) { return eval(std::span<const Token>(&token, 1)); }

    // Like eval(), but returns logits for every token: row i (vocab_size floats)
    // predicts the token after tokens[i]. At most kMaxScoredTokens tokens.
    virtual std::span<const float> eval_all(std::span<const Token> tokens) = 0;

    // Forgets everything from `position` on, so the next eval() continues there.
    virtual void rollback(std::size_t position) = 0;

    virtual std::size_t position() const = 0;

    static constexpr std::size_t kMaxScoredTokens = 64;

    // Qwen4's multi-token prediction reads the trunk's residual: after each
    // batch it evaluates, a session calls the sink with the batch's tokens, the
    // position of the first and their hidden rows (row i: the residual after the
    // last layer, before the output mixer, for tokens[i]; valid during the call).
    using HiddenSink =
            std::function<void(std::span<const Token> tokens, std::size_t position, std::span<const float> rows)>;
    void set_hidden_sink(HiddenSink sink) { hidden_sink_ = std::move(sink); }

    // A prediction head's session (ModelConfig::mtp): appends tokens, each with
    // the trunk's (or the head's own) residual row from the position before it,
    // and returns the last token's logits, or nothing without `logits`. The
    // hidden sink gets the head's own rows.
    virtual std::span<const float> eval_head(std::span<const Token>, std::span<const float>, bool) {
        throw std::runtime_error("this session is not a prediction head's");
    }

protected:
    HiddenSink hidden_sink_;
};

}  // namespace brisk
