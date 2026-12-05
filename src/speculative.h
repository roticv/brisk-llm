#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "model.h"
#include "tokenizer.h"

// Speculative decoding: a cheap drafter guesses the next few tokens, and the
// target model checks them all in one batched pass. The output is exactly
// what greedy decoding with the target alone would produce; the gain is
// that one pass over the target's weights yields several tokens when the
// guesses are right.

namespace brisk {

class Drafter {
public:
    virtual ~Drafter() = default;

    // Called once with the prompt, then after every round with the tokens
    // that were accepted plus the token the target chose next.
    virtual void observe(std::span<const Token> tokens) = 0;
    // Up to `count` guesses for the tokens following everything observed so far.
    virtual std::vector<Token> draft(std::size_t count) = 0;
};

// Guesses with a smaller model of the same tokenizer, decoding greedily.
class ModelDrafter : public Drafter {
public:
    ModelDrafter(const Model& model, std::size_t threads, std::size_t max_context);
    void observe(std::span<const Token> tokens) override;
    std::vector<Token> draft(std::size_t count) override;

private:
    Session session_;
    std::vector<Token> pending_;  // observed but not yet fed to the model
};

// Guesses with the target's multi-token prediction head (Qwen4's mtp-*.gguf,
// a session of its own over the head's model). The head's attention needs
// every position, so it evaluates each batch the target does (through the
// target's hidden sink: token p with the target's residual from p - 1); it
// drafts by chaining its own steps, each fed the residual its last step left.
// Create it before the target evaluates anything.
class HeadDrafter : public Drafter {
public:
    HeadDrafter(Engine& target, Engine& head, std::size_t residual_dim);
    ~HeadDrafter() override;
    void observe(std::span<const Token> tokens) override;
    std::vector<Token> draft(std::size_t count) override;

private:
    void follow(std::span<const Token> tokens, std::size_t position, std::span<const float> rows);
    void sync();  // after the target rolled back: the head and the pending row follow

    Engine& target_;
    Engine& head_;
    std::size_t residual_;
    std::vector<float> pending_;  // the target's residual at pending_at_ - 1 (zeros before the start)
    std::size_t pending_at_ = 0;
    // The target's latest batch: its first position, its rows, and the row before it.
    std::size_t batch_first_ = 0;
    std::vector<float> batch_rows_, before_batch_;
    std::vector<float> step_row_;  // the head's residual from its latest step
    Token last_ = 0;               // the last observed token: the one the target evaluates next
};

// Guesses by finding the most recent earlier occurrence of the last few
// tokens and copying what followed it. Free, and effective on text that
// repeats itself (code, summaries, edits).
class LookupDrafter : public Drafter {
public:
    void observe(std::span<const Token> tokens) override;
    std::vector<Token> draft(std::size_t count) override;

private:
    std::vector<Token> history_;
};

struct SpeculativeStats {
    std::size_t rounds = 0;  // rounds that drafted
    std::size_t plain = 0;   // rounds that decoded one token without drafting (backed off)
    std::size_t drafted = 0;
    std::size_t accepted = 0;
};

class Speculator {
public:
    // `target` must already have evaluated the prompt except its last token,
    // which is `carry`; the drafter must have observed the whole prompt.
    // Without `back_off`, every round drafts (for a drafter whose misses are
    // rare and cheap, as a prediction head's single guess).
    Speculator(Engine& target, Drafter& drafter, Token carry, std::size_t draft_tokens, bool back_off = true);

    // Runs one round and returns the tokens it settled: the accepted guesses
    // followed by the target's own next token. Never empty. A round whose
    // guesses were all rejected is followed by plain single-token rounds,
    // their number doubling each time it happens again (up to kMaxBackoff),
    // so a drafter that is not helping costs little; accepted guesses bring
    // full drafting back, halving the back-off each time.
    std::vector<Token> step();

    static constexpr std::size_t kMaxBackoff = 32;

    const SpeculativeStats& stats() const { return stats_; }

private:
    Engine& target_;
    Drafter& drafter_;
    Token carry_;
    std::size_t draft_tokens_;
    bool back_off_;
    std::size_t backoff_ = 0;  // plain rounds to run before drafting again
    std::size_t last_backoff_ = 0;
    SpeculativeStats stats_;
    std::vector<Token> batch_;
};

}  // namespace brisk
