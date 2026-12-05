#include "speculative.h"

#include <algorithm>
#include <stdexcept>

namespace brisk {

namespace {

Token argmax(std::span<const float> logits) {
    return static_cast<Token>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

}  // namespace

// ---- ModelDrafter -----------------------------------------------------------

ModelDrafter::ModelDrafter(const Model& model, std::size_t threads, std::size_t max_context)
    : session_(model, threads, max_context) {
    // Its guesses are evaluated one at a time and then rolled back together; a
    // recurrent model keeps snapshots of the latest batch only.
    if (model.config().has_recurrent()) {
        throw std::runtime_error("a recurrent model (Qwen3.5, Qwen4) cannot be the draft model; --draft lookup works");
    }
}

void ModelDrafter::observe(std::span<const Token> tokens) {
    // The draft model is kept exactly one token behind what was observed, so
    // its next eval yields the logits for the first guess.
    pending_.insert(pending_.end(), tokens.begin(), tokens.end());
}

std::vector<Token> ModelDrafter::draft(std::size_t count) {
    // Feed everything observed since last time; the guesses made then were
    // rolled back, so the model is in step with the target.
    std::span<const float> logits = session_.eval(pending_);
    pending_.clear();
    const std::size_t base = session_.position();

    std::vector<Token> guesses;
    for (std::size_t i = 0; i < count; ++i) {
        const Token next = argmax(logits);
        guesses.push_back(next);
        if (i + 1 < count) {
            logits = session_.eval(next);
        }
    }
    session_.rollback(base);  // the guesses are not part of the sequence until accepted
    if (session_.position() != base) {
        throw std::runtime_error("the draft model could not roll back its guesses");
    }
    return guesses;
}

// ---- HeadDrafter ------------------------------------------------------------

HeadDrafter::HeadDrafter(Engine& target, Engine& head, std::size_t residual_dim)
    : target_(target), head_(head), residual_(residual_dim), pending_(residual_dim, 0.0f) {
    target_.set_hidden_sink([this](std::span<const Token> tokens, std::size_t position, std::span<const float> rows) {
        follow(tokens, position, rows);
    });
    head_.set_hidden_sink([this](std::span<const Token> tokens, std::size_t, std::span<const float> rows) {
        step_row_.assign(rows.end() - static_cast<std::ptrdiff_t>(residual_), rows.end());
        (void)tokens;
    });
}

HeadDrafter::~HeadDrafter() {
    target_.set_hidden_sink(nullptr);
    head_.set_hidden_sink(nullptr);
}

void HeadDrafter::follow(std::span<const Token> tokens, std::size_t position, std::span<const float> rows) {
    const std::size_t n = tokens.size();
    if (position < pending_at_) {
        sync();  // the target stepped back before this batch
    }
    if (position != pending_at_ || head_.position() < position) {
        throw std::runtime_error("the prediction head lost step with the target");
    }
    head_.rollback(position);
    // Token i reads the target's residual from the position before it.
    std::vector<float> input(n * residual_);
    std::copy(pending_.begin(), pending_.end(), input.begin());
    std::copy(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>((n - 1) * residual_),
              input.begin() + static_cast<std::ptrdiff_t>(residual_));
    head_.eval_head(tokens, input, false);
    before_batch_ = pending_;
    batch_first_ = position;
    batch_rows_.assign(rows.begin(), rows.end());
    pending_.assign(rows.end() - static_cast<std::ptrdiff_t>(residual_), rows.end());
    pending_at_ = position + n;
}

void HeadDrafter::sync() {
    const std::size_t at = target_.position();
    if (at < pending_at_) {
        // The residual at at - 1: from the latest batch, or the row before it.
        if (at < batch_first_) {
            if (at != 0) {
                throw std::runtime_error("the target stepped back past the prediction head's latest batch");
            }
            std::fill(pending_.begin(), pending_.end(), 0.0f);
        } else if (at == batch_first_) {
            pending_ = before_batch_;
        } else {
            const std::size_t row = at - 1 - batch_first_;
            pending_.assign(batch_rows_.begin() + static_cast<std::ptrdiff_t>(row * residual_),
                            batch_rows_.begin() + static_cast<std::ptrdiff_t>((row + 1) * residual_));
        }
        pending_at_ = at;
    }
    if (head_.position() > at) {
        head_.rollback(at);
    }
}

void HeadDrafter::observe(std::span<const Token> tokens) {
    if (!tokens.empty()) {
        last_ = tokens.back();
    }
    sync();
}

std::vector<Token> HeadDrafter::draft(std::size_t count) {
    sync();
    const std::size_t base = target_.position();  // where the target evaluates last_
    if (head_.position() != base || pending_at_ != base) {
        throw std::runtime_error("the prediction head lost step with the target");
    }
    std::vector<Token> guesses;
    std::vector<float> h = pending_;
    Token token = last_;
    for (std::size_t i = 0; i < count; ++i) {
        const std::span<const float> logits = head_.eval_head(std::span<const Token>(&token, 1), h, true);
        token = argmax(logits);
        guesses.push_back(token);
        h = step_row_;
    }
    head_.rollback(base);  // the head re-evaluates these positions with the target's rows
    return guesses;
}

// ---- LookupDrafter ----------------------------------------------------------

void LookupDrafter::observe(std::span<const Token> tokens) {
    history_.insert(history_.end(), tokens.begin(), tokens.end());
}

std::vector<Token> LookupDrafter::draft(std::size_t count) {
    constexpr std::size_t kMaxNgram = 3;
    const std::size_t n = history_.size();
    for (std::size_t ngram = std::min(kMaxNgram, n); ngram >= 1; --ngram) {
        const Token* suffix = history_.data() + n - ngram;
        // Most recent earlier occurrence of the suffix, with something after it.
        for (std::size_t start = n - ngram; start-- > 0;) {
            if (std::equal(suffix, suffix + ngram, history_.data() + start)) {
                const std::size_t from = start + ngram;
                const std::size_t available = std::min(count, n - from);  // may run into the suffix itself
                return {history_.begin() + static_cast<std::ptrdiff_t>(from),
                        history_.begin() + static_cast<std::ptrdiff_t>(from + available)};
            }
        }
    }
    return {};
}

// ---- Speculator -------------------------------------------------------------

Speculator::Speculator(Engine& target, Drafter& drafter, Token carry, std::size_t draft_tokens, bool back_off)
    : target_(target),
      drafter_(drafter),
      carry_(carry),
      draft_tokens_(std::min(draft_tokens, Session::kMaxScoredTokens - 1)),
      back_off_(back_off) {}

std::vector<Token> Speculator::step() {
    if (backoff_ > 0) {
        --backoff_;
        const std::span<const float> logits = target_.eval(carry_);
        const Token next = argmax(logits);
        std::vector<Token> settled{next};
        drafter_.observe(settled);
        carry_ = next;
        stats_.plain += 1;
        return settled;
    }
    const std::vector<Token> guesses = drafter_.draft(draft_tokens_);
    const std::size_t base = target_.position();  // the carry token goes here

    batch_.clear();
    batch_.push_back(carry_);
    batch_.insert(batch_.end(), guesses.begin(), guesses.end());
    const std::span<const float> logits = target_.eval_all(batch_);
    const std::size_t vocab = logits.size() / batch_.size();

    // Row i predicts the token after batch_[i]; guess i+1 is right if row i picks it.
    std::vector<Token> settled;
    std::size_t accepted = 0;
    Token next = argmax(logits.subspan(0, vocab));
    while (accepted < guesses.size() && guesses[accepted] == next) {
        settled.push_back(next);
        ++accepted;
        next = argmax(logits.subspan(accepted * vocab, vocab));
    }
    settled.push_back(next);  // the target's own choice after the accepted run

    // Keep only carry + accepted guesses in the cache; `next` becomes the new carry.
    target_.rollback(base + 1 + accepted);
    if (target_.position() != base + 1 + accepted) {  // a recurrent model that could not step back
        throw std::runtime_error("the model could not roll back the rejected guesses");
    }
    drafter_.observe(settled);
    carry_ = next;

    stats_.rounds += 1;
    stats_.drafted += guesses.size();
    stats_.accepted += accepted;
    if (accepted == 0 && !guesses.empty()) {
        last_backoff_ = std::min(kMaxBackoff, last_backoff_ == 0 ? 1 : last_backoff_ * 2);
        backoff_ = back_off_ ? last_backoff_ : 0;
    } else {
        last_backoff_ /= 2;  // recover gradually: one lucky guess does not mean the drafter is back on track
    }
    return settled;
}

}  // namespace brisk
