// The C++ engine as the Rust server drives it (the table in rust_ffi_server.h):
// a model's files, the model, its session and the sampler. Each function
// catches what the engine throws and hands the message to Rust.
#include <algorithm>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

#include "engine.h"
#include "memory.h"
#include "model.h"
#include "model_files.h"
#include "rust_ffi_server.h"
#include "sampler.h"
#include "serve.h"
#if BRISK_METAL
#include "metal/metal_session.h"
#endif

struct BriskEngine {
    explicit BriskEngine(const std::string& path) : files(path) {}

    brisk::ModelFiles files;
    std::optional<brisk::Model> model;
    std::unique_ptr<brisk::Engine> session;
    std::span<const float> logits;  // after the last eval
};

struct BriskSampler {
    brisk::Sampler sampler;
};

namespace {

using brisk::rs_str;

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

bool engine_open(RsStr path, BriskEngine** out, RsBuf* err) {
    return guard(err, [&] { *out = new BriskEngine(std::string(brisk::rs_view(path))); });
}

RsStr engine_gguf_bytes(const BriskEngine* e) {
    const auto bytes = e->files.gguf().bytes();
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

bool engine_load(BriskEngine* e, std::size_t threads, bool gpu, std::size_t max_context, std::size_t* context,
                 RsBuf* err) {
    return guard(err, [&] {
        // The context a session holds: the request's, or the model's capped at 8192.
        const auto context_for = [&](const brisk::ModelConfig& c) {
            return max_context != 0 ? std::min<std::size_t>(max_context, c.context_length)
                                    : std::min<std::size_t>(c.context_length, 8192);
        };
        const brisk::GgufFile& file = e->files.gguf();
        {
            // Refuses before the weights load when the model would not fit.
            const brisk::ModelConfig c = brisk::Model::parse_config(file);
            const std::size_t n = context_for(c);
            brisk::check_memory(brisk::estimate_memory(file, c, /*repack=*/!gpu, n), n, "serve");
        }
        e->model.emplace(file, /*repack=*/!gpu);
        const std::size_t n = context_for(e->model->config());
        if (gpu) {
#if BRISK_METAL
            e->session = std::make_unique<brisk::MetalSession>(*e->model, e->files.shards(), n);
#else
            throw std::runtime_error("this build has no GPU backend");
#endif
        } else {
            e->session = std::make_unique<brisk::Session>(*e->model, threads, n);
        }
        *context = n;
    });
}

bool engine_prefetch(const BriskEngine* e, bool lock, std::size_t* bytes, RsBuf* err) {
    return guard(err, [&] { *bytes = e->files.prefetch(lock); });
}

bool engine_eval(BriskEngine* e, const std::int32_t* tokens, std::size_t n, RsBuf* err) {
    return guard(err, [&] { e->logits = e->session->eval(std::span<const brisk::Token>(tokens, n)); });
}

bool engine_rollback(BriskEngine* e, std::size_t position, RsBuf* err) {
    return guard(err, [&] {
        e->logits = {};
        e->session->rollback(position);
    });
}

std::size_t engine_position(const BriskEngine* e) { return e->session->position(); }

void engine_free(BriskEngine* e) { delete e; }

bool sampler_new(float temperature, std::uint32_t top_k, float top_p, std::uint64_t seed, BriskSampler** out,
                 RsBuf* err) {
    return guard(err, [&] {
        brisk::SamplerConfig config;
        config.temperature = temperature;
        config.top_k = top_k;
        config.top_p = top_p;
        config.seed = seed;
        *out = new BriskSampler{brisk::Sampler(config)};
    });
}

bool sampler_sample(BriskSampler* s, const BriskEngine* e, std::int32_t* out, RsBuf* err) {
    return guard(err, [&] {
        if (e->logits.empty()) {
            throw std::logic_error("sample: no logits");
        }
        *out = s->sampler.sample(e->logits);
    });
}

void sampler_free(BriskSampler* s) { delete s; }

constexpr BriskEngineApi kEngineApi = {engine_open, engine_gguf_bytes, engine_load,     engine_prefetch,
                                       engine_eval, engine_rollback,   engine_position, engine_free,
                                       sampler_new, sampler_sample,    sampler_free};

}  // namespace

namespace brisk {

int serve(const ServeOptions& o) {
    const RsServeOptions options{rs_str(o.model_path), rs_str(o.host), o.port,     o.threads, o.gpu,      o.max_context,
                                 rs_str(o.name),       o.verbose,      o.prefetch, o.lock,    o.max_queue};
    RsBuf err{};
    rust_check(brisk_rs_serve(&options, &kEngineApi, &err), err);
    return 0;
}

}  // namespace brisk
