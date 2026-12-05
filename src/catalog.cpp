#include "catalog.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace brisk {

namespace {

constexpr std::string_view kHf = "https://huggingface.co/";

// The shards of ggml-org's Qwen4-35B-A3B Q4_K_M (2026-12-04): metadata, then most of the
// tensors (the 11.5 GB n-gram table among them), then the rest.
constexpr std::uint64_t kQwen4Shards[] = {10948032, 27989660224, 4897230240};

// Verified files: each tokenizes identically to llama.cpp on the test corpus,
// matches its perplexity, renders the chat template it does, and is pinned in
// tests/perplexity_pins.json. Sizes are the published files' (2026-10-24).
constexpr CatalogEntry kCatalog[] = {
        {"qwen3-0.6b", "Qwen3-0.6B-Q4_0.gguf", "unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf", 382156480,
         "Qwen3 0.6B, Q4_0 (Q6_K embedding): the smallest; the CI's file"},
        {"qwen3-1.7b", "Qwen3-1.7B-Q4_0.gguf", "unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_0.gguf", 1056782912,
         "Qwen3 1.7B, Q4_0"},
        {"qwen3-1.7b-k", "Qwen3-1.7B-Q4_K_M.gguf", "unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
         1107409472, "Qwen3 1.7B, Q4_K_M"},
        {"qwen2.5-1.5b", "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
         "bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", 986048768,
         "Qwen2.5 1.5B Instruct, Q4_K_M"},
        {"deepseek-r1-1.5b", "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
         "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
         1117320800, "DeepSeek-R1 distilled into Qwen2.5 1.5B, Q4_K_M (a reasoning model: it thinks before answering)"},
        {"llama-3.2-1b", "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
         "bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf", 807694464,
         "Llama 3.2 1B Instruct, Q4_K_M"},
        {"llama-3.2-3b", "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
         "bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf", 2019377696,
         "Llama 3.2 3B Instruct, Q4_K_M"},
        {"mistral-7b", "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
         "bartowski/Mistral-7B-Instruct-v0.3-GGUF/resolve/main/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf", 4372812000,
         "Mistral 7B Instruct v0.3, Q4_K_M (4.4 GB: not for a 4 GB Pi)"},
        {"smollm2-1.7b", "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
         "bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q4_K_M.gguf", 1055609824,
         "SmolLM2 1.7B Instruct, Q4_K_M"},
        {"gemma-3-1b", "gemma-3-1b-it-Q4_K_M.gguf",
         "ggml-org/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf", 806058240,
         "Gemma 3 1B instruction-tuned, Q4_K_M"},
        {"gemma-4-e2b", "gemma-4-E2B-it-Q4_0.gguf",
         "ggml-org/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf", 2841481184,
         "Gemma 4 E2B instruction-tuned, Q4_0 (2.8 GB: fits a 4 GB Pi with --ctx 1024)"},
        {"gemma-4-e4b", "gemma-4-E4B-it-Q4_0.gguf",
         "ggml-org/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_0.gguf", 4590807392,
         "Gemma 4 E4B instruction-tuned, Q4_0 (4.6 GB)"},
        {"gemma-4-12b", "gemma-4-12B-it-Q4_0.gguf",
         "ggml-org/gemma-4-12B-it-GGUF/resolve/main/gemma-4-12B-it-Q4_0.gguf", 7219673216,
         "Gemma 4 12B instruction-tuned, Q4_0 (7.2 GB; the Mac's GPU)"},
        {"phi-4-mini", "Phi-4-mini-instruct-Q4_K_M.gguf",
         "bartowski/microsoft_Phi-4-mini-instruct-GGUF/resolve/main/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
         2491874688, "Phi-4-mini 3.8B instruct, Q4_K_M (2.5 GB)"},
        {"lfm2-1.2b", "LFM2-1.2B-Q4_0.gguf", "LiquidAI/LFM2-1.2B-GGUF/resolve/main/LFM2-1.2B-Q4_0.gguf", 695749568,
         "LFM2 1.2B, Q4_0: Liquid's edge model, the pick for the Pi"},
        {"qwen3.5-0.8b", "Qwen3.5-0.8B-Q4_0.gguf", "unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_0.gguf",
         507154688, "Qwen3.5 0.8B, Q4_0: Gated DeltaNet hybrid"},
        {"smollm3-3b", "SmolLM3-3B-Q4_K_M.gguf", "ggml-org/SmolLM3-3B-GGUF/resolve/main/SmolLM3-Q4_K_M.gguf",
         1915305312, "SmolLM3 3B, Q4_K_M: Hugging Face's reasoning model (every fourth layer without RoPE)"},
        {"qwen4-35b-a3b", "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
         "ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
         10948032 + 27989660224 + 4897230240,
         "Qwen4 35B-A3B MoE, Q4_K_M in 3 shards (32.9 GB; about 21 GB in memory: a 32 GB Mac)", kQwen4Shards},
        {"qwen4-35b-a3b-mtp", "mtp-Qwen4-35B-A3B-Q8_0.gguf",
         "ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q8_0.gguf", 2006806176,
         "Qwen4 35B-A3B's multi-token prediction head, Q8_0 (2.0 GB): --draft it for faster generation"},
};

}  // namespace

std::span<const CatalogEntry> catalog() { return kCatalog; }

const CatalogEntry* catalog_find(std::string_view name) {
    for (const CatalogEntry& e : kCatalog) {
        if (e.name == name || e.file == name) {
            return &e;
        }
    }
    return nullptr;
}

std::string shard_name(std::string_view first, std::size_t index) {
    // "-00001-of-" becomes "-0000<index>-of-" (gguf-split's five-digit numbering).
    const std::size_t at = first.rfind("-00001-of-");
    if (at == std::string_view::npos) {
        throw std::runtime_error("'" + std::string(first) + "' is not the first shard of a split model");
    }
    char number[8];
    std::snprintf(number, sizeof number, "%05zu", index);
    return std::string(first.substr(0, at + 1)) + number + std::string(first.substr(at + 6));
}

namespace {

// Downloads one file to dir/file (resuming its .part) and checks its size.
void download(const std::string& url, const std::filesystem::path& target, std::uint64_t bytes, bool quiet) {
    namespace fs = std::filesystem;
    if (fs::exists(target) && fs::file_size(target) == bytes) {
        return;
    }
    const fs::path part = target.string() + ".part";
    // The system's curl: follows the redirect to the CDN and resumes a partial file.
    const std::string command = std::string("curl -fL ") + (quiet ? "-sS " : "--progress-bar ") + "-C - -o '" +
                                part.string() + "' '" + std::string(kHf) + url + "'";
    const int status = std::system(command.c_str());
    if (status != 0) {
        throw std::runtime_error("download of " + target.filename().string() + " failed (curl exit " +
                                 std::to_string(status) + "); the partial file is kept for a retry");
    }
    if (!fs::exists(part) || fs::file_size(part) != bytes) {
        throw std::runtime_error("downloaded " + std::to_string(fs::exists(part) ? fs::file_size(part) : 0) +
                                 " bytes of " + target.filename().string() + ", expected " + std::to_string(bytes) +
                                 "; the published file may have changed");
    }
    fs::rename(part, target);
}

}  // namespace

std::string pull(const CatalogEntry& entry, const std::string& dir, bool quiet) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    const fs::path target = fs::path(dir) / std::string(entry.file);
    if (entry.shard_bytes.empty()) {
        download(std::string(entry.url), target, entry.bytes, quiet);
        return target.string();
    }
    // Each shard: the URL's file name and the local name both carry the shard number.
    if (!entry.url.ends_with(entry.file)) {
        throw std::runtime_error("catalog entry '" + std::string(entry.name) + "': its URL does not end in its file");
    }
    const std::string_view folder = entry.url.substr(0, entry.url.size() - entry.file.size());
    for (std::size_t i = 0; i < entry.shard_bytes.size(); ++i) {
        const std::string name = shard_name(entry.file, i + 1);
        if (!quiet) {
            std::fprintf(stderr, "shard %zu of %zu: %s\n", i + 1, entry.shard_bytes.size(), name.c_str());
        }
        download(std::string(folder) + name, fs::path(dir) / name, entry.shard_bytes[i], quiet);
    }
    return target.string();
}

}  // namespace brisk
