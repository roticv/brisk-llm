// The table of functions through which the Rust program drives the Metal
// backend (rust_ffi_engine.h): a session over a view of the Rust model, and
// its Engine calls. Each function catches what the backend throws and hands
// the message to Rust.
#include "metal_engine.h"

#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal_session.h"
#include "model.h"

struct BriskMetal {
    explicit BriskMetal(const RsModelView& view) : model(view) {}

    brisk::Model model;
    std::unique_ptr<brisk::MetalSession> session;
};

namespace brisk {

namespace {

// Runs `f`; what it throws goes to `err` as a message.
template <typename F>
bool guard(RsBuf* err, F&& f) {
    std::string what;
    try {
        f();
        return true;
    } catch (const std::exception& e) {
        what = e.what();
    } catch (...) {
        what = "unknown error";
    }
    if (err != nullptr) {
        *err = brisk_rs_buf_new(what.data(), what.size());
    }
    return false;
}

RsFloatSpan span_of(std::span<const float> s) { return {s.data(), s.size()}; }

bool metal_create(const RsModelView* view, const RsStr* shards, std::size_t n_shards, std::size_t max_context,
                  BriskMetal** out, RsBuf* err) {
    return guard(err, [&] {
        auto m = std::make_unique<BriskMetal>(*view);
        std::vector<std::span<const std::byte>> files;
        for (std::size_t i = 0; i < n_shards; ++i) {
            files.push_back(std::as_bytes(std::span(shards[i].ptr, shards[i].len)));
        }
        m->session = std::make_unique<MetalSession>(m->model, std::move(files), max_context);
        *out = m.release();
    });
}

bool metal_eval(BriskMetal* m, const std::int32_t* tokens, std::size_t n, bool all, RsFloatSpan* logits, RsBuf* err) {
    return guard(err, [&] {
        const std::span<const Token> t(tokens, n);
        *logits = span_of(all ? m->session->eval_all(t) : m->session->eval(t));
    });
}

bool metal_eval_head(BriskMetal* m, const std::int32_t* tokens, std::size_t n, const float* hidden,
                     std::size_t hidden_len, bool logits, RsFloatSpan* out, RsBuf* err) {
    return guard(err, [&] {
        *out = span_of(m->session->eval_head(std::span<const Token>(tokens, n),
                                             std::span<const float>(hidden, hidden_len), logits));
    });
}

bool metal_rollback(BriskMetal* m, std::size_t position, RsBuf* err) {
    return guard(err, [&] { m->session->rollback(position); });
}

std::size_t metal_position(const BriskMetal* m) { return m->session->position(); }

void metal_set_hidden_sink(BriskMetal* m, BriskHiddenSink sink, void* ctx) {
    if (sink == nullptr) {
        m->session->set_hidden_sink(nullptr);
        return;
    }
    MetalSession* session = m->session.get();
    m->session->set_hidden_sink([session, sink, ctx](std::span<const Token> tokens, std::size_t position,
                                                     std::span<const float> rows) {
        RsBuf err{};
        if (!sink(ctx, tokens.data(), tokens.size(), position, rows.data(), rows.size(), session->position(), &err)) {
            throw std::runtime_error(rs_take(err));
        }
    });
}

void metal_free(BriskMetal* m) { delete m; }

}  // namespace

const BriskMetalApi kMetalApi = {metal_create,          metal_eval, metal_eval_head, metal_rollback, metal_position,
                                 metal_set_hidden_sink, metal_free};

}  // namespace brisk
