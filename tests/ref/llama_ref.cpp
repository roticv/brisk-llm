// Reference outputs from llama.cpp, used to check brisk-llm for correctness.
// Built by tests/ref/build.sh against the checkout in baselines/llama.cpp.
//
//   llama_ref tokenize <model.gguf> <strings.bin>
//       strings.bin holds records of [u32 length][bytes]. Prints one line of
//       space-separated token ids per record.
//   llama_ref eval <model.gguf> <prompt.txt> <n_generate> <logits.bin>
//       Prints the prompt's token ids, then n_generate greedily chosen ids.
//       Writes the float32 logits that follow the prompt to logits.bin.
//   llama_ref perplexity <model.gguf> <text.txt>
//       Prints the mean negative log-likelihood and perplexity of the text,
//       scored in one batch the way brisk's perplexity command does.
//       With LLAMA_REF_ONE_BY_ONE=1 in the environment the prompt is fed one
//       token at a time instead of as a batch, which exercises llama.cpp's
//       other kernel path and shows how much its own results vary.
//       With LLAMA_REF_GPU=1 every mode runs on llama.cpp's Metal backend
//       (float activations, like brisk's GPU; the CPU backends quantise them).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "llama.h"
#include "chat.h"
#include "json.h"

namespace {

// LLAMA_REF_THREADS overrides (fewer when the cores are busy with something else).
const int kThreads = std::getenv("LLAMA_REF_THREADS") != nullptr ? std::atoi(std::getenv("LLAMA_REF_THREADS")) : 4;
// LLAMA_REF_CTX overrides (Qwen4's sparse attention needs more than 2048 positions to engage).
const std::uint32_t kContext = std::getenv("LLAMA_REF_CTX") != nullptr
                                       ? static_cast<std::uint32_t>(std::atoi(std::getenv("LLAMA_REF_CTX")))
                                       : 2048;

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path);
        std::exit(1);
    }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text) {
    std::vector<llama_token> tokens(text.size() + 16);
    const int n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), tokens.data(),
                                 static_cast<int32_t>(tokens.size()), /*add_special=*/false, /*parse_special=*/true);
    if (n < 0) {
        std::fprintf(stderr, "tokenize failed\n");
        std::exit(1);
    }
    tokens.resize(static_cast<std::size_t>(n));
    return tokens;
}

void print_ids(const std::vector<llama_token>& ids) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
        std::printf(i ? " %d" : "%d", ids[i]);
    }
    std::printf("\n");
}

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (!((mode == "tokenize" && argc == 4) || (mode == "eval" && argc == 6) || (mode == "perplexity" && argc == 4) ||
          (mode == "template" && argc >= 5 && argc % 2 == 1) || (mode == "jinja" && argc == 4))) {
        std::fprintf(
                stderr,
                "usage: llama_ref tokenize <model> <strings.bin>\n"
                "       llama_ref eval <model> <prompt.txt> <n_generate> <logits.bin>\n"
                "       llama_ref perplexity <model> <text.txt>\n"
                "       llama_ref template <model> (<role> <content>)...   (prints the rendered prompt)\n"
                "       llama_ref jinja <model> <request.json>   (an OpenAI chat request through the Jinja engine)\n");
        return 2;
    }

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers =
            std::getenv("LLAMA_REF_GPU") != nullptr ? 99 : 0;  // LLAMA_REF_GPU: llama.cpp's Metal backend
    model_params.vocab_only = mode == "tokenize" || mode == "template" || mode == "jinja";
    llama_model* model = llama_model_load_from_file(argv[2], model_params);
    if (model == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", argv[2]);
        return 1;
    }
    const llama_vocab* vocab = llama_model_get_vocab(model);

    if (mode == "jinja") {
        // The model's template through llama.cpp's Jinja engine (what llama-server
        // does with --jinja), from an OpenAI chat request: messages, tools,
        // enable_thinking / chat_template_kwargs.
        const std::string text = read_file(argv[3]);
        const common_json body = common_json::parse(text);
        common_chat_templates_ptr tmpls = common_chat_templates_init(model, "");
        common_chat_templates_inputs inputs;
        inputs.messages = common_chat_msgs_parse_oaicompat(body.at("messages"));
        if (body.contains("tools")) {
            inputs.tools = common_chat_tools_parse_oaicompat(body.at("tools"));
        }
        if (body.contains("enable_thinking")) {
            inputs.enable_thinking = body.at("enable_thinking").get<bool>();
        }
        if (body.contains("chat_template_kwargs")) {
            for (const auto& kv : body.at("chat_template_kwargs").items()) {
                inputs.chat_template_kwargs[kv.key()] = kv.value().dump();
            }
        }
        inputs.add_bos = false;
        const common_chat_params params = common_chat_templates_apply(tmpls.get(), inputs);
        const std::string prompt_text = params.prompt.str();
        std::fwrite(prompt_text.data(), 1, prompt_text.size(), stdout);
        llama_model_free(model);
        return 0;
    }

    if (mode == "template") {
        // The model's own template through llama.cpp's built-in renderer, with the
        // assistant prefix appended, as llama-server does without --jinja.
        std::vector<llama_chat_message> chat;
        for (int i = 3; i + 1 < argc; i += 2) {
            chat.push_back({argv[i], argv[i + 1]});
        }
        const char* tmpl = llama_model_chat_template(model, nullptr);
        std::vector<char> buf(1 << 16);
        const int32_t n = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, buf.data(), buf.size());
        if (n < 0) {
            std::fprintf(stderr, "template not supported by llama_chat_apply_template\n");
            return 1;
        }
        std::fwrite(buf.data(), 1, static_cast<std::size_t>(n), stdout);
        llama_model_free(model);
        return 0;
    }

    if (mode == "tokenize") {
        const std::string data = read_file(argv[3]);
        std::size_t pos = 0;
        while (pos + 4 <= data.size()) {
            std::uint32_t len = 0;
            std::copy_n(data.data() + pos, 4, reinterpret_cast<char*>(&len));
            pos += 4;
            if (len > data.size() - pos) {
                std::fprintf(stderr, "truncated strings file\n");
                return 1;
            }
            print_ids(tokenize(vocab, data.substr(pos, len)));
            pos += len;
        }
        llama_model_free(model);
        return 0;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = kContext;
    ctx_params.n_batch = kContext;
    ctx_params.n_threads = kThreads;
    ctx_params.n_threads_batch = kThreads;
    ctx_params.type_k = GGML_TYPE_F32;  // keep the KV cache in full precision for a tight comparison
    ctx_params.type_v = GGML_TYPE_F32;
    ctx_params.offload_kqv = false;
    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) {
        std::fprintf(stderr, "cannot create context\n");
        return 1;
    }

    std::vector<llama_token> prompt = tokenize(vocab, read_file(argv[3]));
    // brisk's generate command prepends the BOS token when the model uses one; match it in eval mode.
    if (mode == "eval" && llama_vocab_get_add_bos(vocab)) {
        prompt.insert(prompt.begin(), llama_vocab_bos(vocab));
    }
    const int n_vocab = llama_vocab_n_tokens(vocab);

    if (mode == "perplexity") {
        if (prompt.size() < 2 || prompt.size() > kContext) {
            std::fprintf(stderr, "text is too short or does not fit the context\n");
            return 1;
        }
        llama_batch batch = llama_batch_init(static_cast<int32_t>(prompt.size()), 0, 1);
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            batch.token[i] = prompt[i];
            batch.pos[i] = static_cast<llama_pos>(i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        batch.n_tokens = static_cast<int32_t>(prompt.size());
        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "decode failed\n");
            return 1;
        }
        double total = 0.0;
        for (std::size_t i = 0; i + 1 < prompt.size(); ++i) {
            const float* row = llama_get_logits_ith(ctx, static_cast<int32_t>(i));
            const float max = *std::max_element(row, row + n_vocab);
            double sum = 0.0;
            for (int v = 0; v < n_vocab; ++v) {
                sum += std::exp(static_cast<double>(row[v] - max));
            }
            total += static_cast<double>(row[prompt[i + 1]] - max) - std::log(sum);
        }
        const double scored = static_cast<double>(prompt.size() - 1);
        std::printf("tokens %zu | nll %.4f | perplexity %.4f\n", prompt.size(), -total / scored,
                    std::exp(-total / scored));
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    }

    const int n_generate = std::atoi(argv[4]);
    if (prompt.empty() || prompt.size() + static_cast<std::size_t>(std::max(n_generate, 0)) > kContext) {
        std::fprintf(stderr, "prompt is empty or does not fit the context\n");
        return 1;
    }
    print_ids(prompt);

    const bool one_by_one = std::getenv("LLAMA_REF_ONE_BY_ONE") != nullptr;
    const std::size_t step = one_by_one ? 1 : prompt.size();
    for (std::size_t i = 0; i < prompt.size(); i += step) {
        if (llama_decode(ctx, llama_batch_get_one(prompt.data() + i, static_cast<int32_t>(step))) != 0) {
            std::fprintf(stderr, "decode failed\n");
            return 1;
        }
    }
    const float* logits = llama_get_logits_ith(ctx, -1);
    std::ofstream(argv[5], std::ios::binary)
            .write(reinterpret_cast<const char*>(logits), static_cast<std::streamsize>(n_vocab) * 4);

    std::vector<llama_token> generated;
    for (int i = 0; i < n_generate; ++i) {
        logits = llama_get_logits_ith(ctx, -1);
        llama_token next = static_cast<llama_token>(std::max_element(logits, logits + n_vocab) - logits);
        generated.push_back(next);
        if (llama_decode(ctx, llama_batch_get_one(&next, 1)) != 0) {
            std::fprintf(stderr, "decode failed\n");
            return 1;
        }
    }
    print_ids(generated);

    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
