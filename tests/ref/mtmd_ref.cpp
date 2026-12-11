// Reference outputs from llama.cpp's multimodal library (libmtmd) for an
// image or audio prompt, used to check brisk-llm's image and audio input.
// Built by tests/ref/build.sh next to llama_ref.
//
//   mtmd_ref <model.gguf> <mmproj.gguf> <image|audio> <prompt.txt> <n_generate> <out_prefix>
//
// An audio file (WAV, MP3, FLAC: what libmtmd's helper decodes) writes instead of
// .rgb and .pixels:
//   <out_prefix>.pcm   the decoded samples: u32 n, then n floats (mono, the encoder's rate)
//   <out_prefix>.feat  per audio chunk: u32 frames, u32 width, then the features the encoder
//                      read, frame by frame (log-mel bins, or gemma4ua's raw frames)
// and .embd holds the rows of every audio chunk in order; chunks print as "[audio: n tokens]".
//
// prompt.txt is the whole prompt text (a chat template already applied), with
// "<__media__>" where the image goes, as llama-mtmd-cli builds it. Prints the
// prompt's chunks (text token ids; an image as "[image nx x ny: n tokens]"),
// the encode time, then n_generate greedily chosen ids. Writes:
//   <out_prefix>.rgb     the decoded image: u32 nx, u32 ny, then nx*ny*3 bytes (stb_image's RGB)
//   <out_prefix>.pixels  the preprocessed image the encoder read: u32 nx, u32 ny, then 3 planes
//                        of ny*nx floats (recovered from the patch convolution's im2col)
//   <out_prefix>.embd    the image embeddings: u32 n_tokens, u32 n_embd, then the floats
//   <out_prefix>.logits  the float32 logits that follow the prompt
// LLAMA_REF_GPU=1 runs the encoder and the model on Metal; LLAMA_REF_THREADS sets
// the threads (default 4); LLAMA_REF_CTX the context (default 4096);
// LLAMA_REF_UBATCH the micro-batch (default 512, llama.cpp's; an image of more
// tokens is split, which changes Qwen4's n-gram hashes at the split; a projector
// that needs non-causal attention has its images capped to it, as llama.cpp's
// front ends do).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

namespace {

int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return v != nullptr ? std::atoi(v) : fallback;
}

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path);
        std::exit(1);
    }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_file(const std::string& path, const std::vector<char>& data) {
    std::ofstream out(path, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

template <typename T>
void append(std::vector<char>& out, const T* values, std::size_t count) {
    const char* p = reinterpret_cast<const char*>(values);
    out.insert(out.end(), p, p + count * sizeof(T));
}

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

// The first im2col of the encode pass is the patch convolution's: rows of
// 3*p*p values (channel, ky, kx) per patch (row-major over the patch grid);
// the patch size is read from its width.
struct Capture {
    int nx = 0, ny = 0;
    std::vector<float> pixels;  // [3][ny][nx]
    bool done = false;
    bool audio = false;
    std::vector<char> features;  // per chunk: u32 frames, u32 width, floats
};

// An audio graph's first node: the contiguous copy of the transposed (or permuted) input,
// [width, frames] with the width contiguous.
bool on_eval_audio(ggml_tensor* t, bool ask, Capture* cap) {
    if (cap->done || t->op != GGML_OP_CONT || t->src[0] == nullptr || t->src[0]->src[0] == nullptr ||
        std::strcmp(t->src[0]->src[0]->name, "inp_raw") != 0) {
        return false;
    }
    if (ask) {
        return true;
    }
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    const uint32_t dims[2] = {static_cast<uint32_t>(t->ne[1]), static_cast<uint32_t>(t->ne[0])};
    append(cap->features, dims, 2);
    append(cap->features, v.data(), v.size());
    return true;
}

bool on_eval(ggml_tensor* t, bool ask, void* user) {
    auto* cap = static_cast<Capture*>(user);
    if (cap->audio) {
        return on_eval_audio(t, ask, cap);
    }
    if (cap->done || t->op != GGML_OP_IM2COL) {
        return false;
    }
    if (ask) {
        return true;
    }
    const int64_t k = t->ne[0], ow = t->ne[1], oh = t->ne[2];
    int p = 1;
    while (3 * (p + 1) * (p + 1) <= k) {
        ++p;
    }
    if (k != 3 * p * p) {
        return true;
    }
    std::vector<char> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    cap->nx = static_cast<int>(ow * p);
    cap->ny = static_cast<int>(oh * p);
    cap->pixels.assign(static_cast<std::size_t>(3) * cap->nx * cap->ny, 0.0f);
    for (int64_t iy = 0; iy < oh; ++iy) {
        for (int64_t ix = 0; ix < ow; ++ix) {
            for (int64_t e = 0; e < k; ++e) {
                const int64_t c = e / (p * p), ky = (e / p) % p, kx = e % p;
                const std::size_t at = static_cast<std::size_t>(e * t->nb[0] + ix * t->nb[1] + iy * t->nb[2]);
                float v;
                if (t->type == GGML_TYPE_F16) {
                    ggml_fp16_t h;
                    std::memcpy(&h, raw.data() + at, sizeof(h));
                    v = ggml_fp16_to_fp32(h);
                } else {
                    std::memcpy(&v, raw.data() + at, sizeof(v));
                }
                const std::size_t y = static_cast<std::size_t>(iy * p + ky), x = static_cast<std::size_t>(ix * p + kx);
                cap->pixels[(static_cast<std::size_t>(c) * cap->ny + y) * cap->nx + x] = v;
            }
        }
    }
    cap->done = true;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "usage: mtmd_ref <model.gguf> <mmproj.gguf> <image> <prompt.txt> <n_generate> <out_prefix>\n");
        return 2;
    }
    const bool gpu = std::getenv("LLAMA_REF_GPU") != nullptr;
    const int threads = env_int("LLAMA_REF_THREADS", 4);
    const int n_ctx = env_int("LLAMA_REF_CTX", 4096);
    const int n_ubatch = env_int("LLAMA_REF_UBATCH", 512);
    const int n_generate = std::atoi(argv[5]);
    const std::string out = argv[6];

    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);
    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = gpu ? 99 : 0;
    llama_model* model = llama_model_load_from_file(argv[1], model_params);
    if (model == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab* vocab = llama_model_get_vocab(model);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(n_ctx);
    ctx_params.n_batch = static_cast<uint32_t>(n_ctx);
    ctx_params.n_ubatch = static_cast<uint32_t>(n_ubatch);
    ctx_params.n_threads = threads;
    ctx_params.n_threads_batch = threads;
    ctx_params.type_k = GGML_TYPE_F32;
    ctx_params.type_v = GGML_TYPE_F32;
    ctx_params.offload_kqv = gpu;
    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) {
        std::fprintf(stderr, "cannot create context\n");
        return 1;
    }

    Capture cap;
    mtmd_context_params mparams = mtmd_context_params_default();
    mparams.use_gpu = gpu;
    mparams.n_threads = threads;
    mparams.print_timings = false;
    mparams.warmup = false;
    mparams.cb_eval = on_eval;
    mparams.cb_eval_user_data = &cap;
    {
        // As llama-mtmd-cli and llama-server: a projector that needs non-causal attention over an
        // image (Gemma 4's gemma4uv) has its images capped to one micro-batch.
        const mtmd_memory_usage mem = mtmd_get_memory_usage(argv[2], mparams);
        if (mem.use_non_causal && mem.image_max_tokens > n_ubatch) {
            std::fprintf(stderr, "image tokens capped at %d (n_ubatch)\n", n_ubatch);
            mparams.image_max_tokens = n_ubatch;
            mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_ubatch);
        }
    }
    mtmd_context* mctx = mtmd_init_from_file(argv[2], model, mparams);
    if (mctx == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", argv[2]);
        return 1;
    }

    mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(mctx, argv[3], false, mtmd_helper_init_opt_default());
    if (bw.bitmap == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", argv[3]);
        return 1;
    }
    cap.audio = mtmd_bitmap_is_audio(bw.bitmap);
    if (cap.audio) {
        std::vector<char> pcm;
        const uint32_t n = static_cast<uint32_t>(mtmd_bitmap_get_n_bytes(bw.bitmap) / sizeof(float));
        append(pcm, &n, 1);
        append(pcm, mtmd_bitmap_get_data(bw.bitmap), mtmd_bitmap_get_n_bytes(bw.bitmap));
        write_file(out + ".pcm", pcm);
    } else {
        std::vector<char> rgb;
        const uint32_t dims[2] = {mtmd_bitmap_get_nx(bw.bitmap), mtmd_bitmap_get_ny(bw.bitmap)};
        append(rgb, dims, 2);
        append(rgb, mtmd_bitmap_get_data(bw.bitmap), mtmd_bitmap_get_n_bytes(bw.bitmap));
        write_file(out + ".rgb", rgb);
    }

    const std::string prompt = read_file(argv[4]);
    // add_special as llama-mtmd-cli sets it for a first message: the vocabulary's BOS, if it has one.
    mtmd_input_text text = {prompt.data(), prompt.size(), /*add_special=*/true, /*parse_special=*/true};
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    const mtmd_bitmap* bitmaps[1] = {bw.bitmap};
    if (mtmd_tokenize(mctx, chunks, &text, bitmaps, 1) != 0) {
        std::fprintf(stderr, "mtmd_tokenize failed\n");
        return 1;
    }
    std::size_t n_prompt = 0;
    std::vector<float> audio_rows;
    double encode_seconds = 0.0;
    std::size_t audio_tokens = 0;
    const uint32_t n_embd_inp = static_cast<uint32_t>(llama_model_n_embd_inp(model));
    for (std::size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            std::size_t n = 0;
            const llama_token* ids = mtmd_input_chunk_get_tokens_text(chunk, &n);
            for (std::size_t j = 0; j < n; ++j) {
                std::printf(n_prompt + j ? " %d" : "%d", ids[j]);
            }
            n_prompt += n;
        } else if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            const std::size_t n = mtmd_input_chunk_get_n_tokens(chunk);
            std::printf(n_prompt ? " [audio: %zu tokens]" : "[audio: %zu tokens]", n);
            n_prompt += n;
            const auto t0 = std::chrono::steady_clock::now();
            if (mtmd_encode_chunk(mctx, chunk) != 0) {
                std::fprintf(stderr, "encode failed\n");
                return 1;
            }
            encode_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            audio_tokens += n;
            const float* e = mtmd_get_output_embd(mctx);
            audio_rows.insert(audio_rows.end(), e, e + n * n_embd_inp);
        } else {
            const mtmd_image_tokens* img = mtmd_input_chunk_get_tokens_image(chunk);
            const std::size_t n = mtmd_input_chunk_get_n_tokens(chunk);
            const auto pos = mtmd_image_tokens_get_decoder_pos(img, 0, n - 1);
            std::printf(n_prompt ? " [image %d x %d: %zu tokens]" : "[image %d x %d: %zu tokens]", pos.x + 1,
                        pos.y + 1, n);
            n_prompt += n;

            const auto t0 = std::chrono::steady_clock::now();
            if (mtmd_encode_chunk(mctx, chunk) != 0) {
                std::fprintf(stderr, "encode failed\n");
                return 1;
            }
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "encode %.3f s (%zu tokens)\n", secs, n);
            const uint32_t n_embd = static_cast<uint32_t>(llama_model_n_embd_inp(model));
            std::vector<char> embd;
            const uint32_t dims[2] = {static_cast<uint32_t>(n), n_embd};
            append(embd, dims, 2);
            append(embd, mtmd_get_output_embd(mctx), n * n_embd);
            write_file(out + ".embd", embd);
            if (cap.done) {
                std::vector<char> px;
                const uint32_t pd[2] = {static_cast<uint32_t>(cap.nx), static_cast<uint32_t>(cap.ny)};
                append(px, pd, 2);
                append(px, cap.pixels.data(), cap.pixels.size());
                write_file(out + ".pixels", px);
            }
        }
    }
    std::printf("\n");
    std::fflush(stdout);
    if (cap.audio) {
        std::fprintf(stderr, "encode %.3f s (%zu tokens)\n", encode_seconds, audio_tokens);
        std::vector<char> embd;
        const uint32_t dims[2] = {static_cast<uint32_t>(audio_tokens), n_embd_inp};
        append(embd, dims, 2);
        append(embd, audio_rows.data(), audio_rows.size());
        write_file(out + ".embd", embd);
        write_file(out + ".feat", cap.features);
    }
    cap.done = true;  // the second encode (in eval_chunks) is not captured

    llama_pos n_past = 0;
    if (const char* given = std::getenv("MTMD_REF_EMBD")) {
        // The image's rows from a file (brisk's dump: u32 rows, u32 width, floats) instead of the
        // encoder, so the language model's side is compared alone.
        const std::string data = read_file(given);
        std::vector<float> rows((data.size() - 8) / sizeof(float));
        std::memcpy(rows.data(), data.data() + 8, rows.size() * sizeof(float));
        std::size_t used = 0;  // rows of the media chunks before this one
        for (std::size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, i);
            const bool last = i + 1 == mtmd_input_chunks_size(chunks);
            int32_t ret;
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                ret = mtmd_helper_eval_chunk_single(mctx, ctx, chunk, n_past, 0, n_ctx, last, &n_past);
            } else {
                const std::size_t count = mtmd_input_chunk_get_n_tokens(chunk) * static_cast<std::size_t>(n_embd_inp);
                if (used + count > rows.size()) {
                    std::fprintf(stderr, "MTMD_REF_EMBD has the wrong size\n");
                    return 1;
                }
                ret = mtmd_helper_decode_image_chunk(mctx, ctx, chunk, rows.data() + used, n_past, 0, n_ctx, &n_past, nullptr, nullptr);
                used += count;
            }
            if (ret != 0) {
                std::fprintf(stderr, "eval failed\n");
                return 1;
            }
        }
    } else if (mtmd_helper_eval_chunks(mctx, ctx, chunks, 0, 0, n_ctx, true, &n_past) != 0) {
        std::fprintf(stderr, "eval failed\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(vocab);
    {
        const float* logits = llama_get_logits_ith(ctx, -1);
        std::vector<char> data;
        append(data, logits, static_cast<std::size_t>(n_vocab));
        write_file(out + ".logits", data);
    }
    std::vector<llama_token> generated;
    for (int i = 0; i < n_generate; ++i) {
        const float* logits = llama_get_logits_ith(ctx, -1);
        llama_token best = 0;
        for (int v = 1; v < n_vocab; ++v) {
            if (logits[v] > logits[best]) {
                best = v;
            }
        }
        generated.push_back(best);
        if (i + 1 == n_generate) {
            break;
        }
        // At n_past (an image advances the positions by max(nx, ny), not by its tokens); llama.cpp
        // repeats a single position over the M-RoPE planes.
        llama_batch b = llama_batch_init(1, 0, 1);
        b.n_tokens = 1;
        b.token[0] = best;
        b.pos[0] = n_past;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = true;
        if (llama_decode(ctx, b) != 0) {
            std::fprintf(stderr, "decode failed\n");
            return 1;
        }
        llama_batch_free(b);
        ++n_past;
    }
    for (std::size_t i = 0; i < generated.size(); ++i) {
        std::printf(i ? " %d" : "%d", generated[i]);
    }
    std::printf("\n");

    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bw.bitmap);
    mtmd_free(mctx);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
