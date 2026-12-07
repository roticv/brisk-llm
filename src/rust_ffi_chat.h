#pragma once
// The C ABI of the chat templates (rust/src/ffi_chat.rs). Conventions as in rust_ffi.h;
// a conversation crosses as arrays of borrowed strings, a file as the metadata the chat code reads.
#include "rust_ffi.h"

extern "C" {

struct RsToolCall {
    RsStr name, arguments, id;
};
struct RsChatMessage {
    RsStr role, content, tool_call_id, reasoning;
    const RsToolCall* tool_calls;
    std::size_t n_tool_calls;
};
struct RsChatFile {
    RsStr template_, architecture;  // tokenizer.chat_template, general.architecture
    bool has_architecture;
};
struct RsChatOptions {
    bool think, think_requested, generation_prompt, empty_thought;
    const RsStr* tools;
    std::size_t n_tools;
    RsStr default_system, reasoning_effort;
};

bool brisk_rs_chat_render(std::uint32_t format, const RsChatMessage* messages, std::size_t n_messages,
                          const RsChatOptions* options, RsBuf* out, RsBuf* err);
bool brisk_rs_chat_render_file(const RsChatFile* file, const RsChatMessage* messages, std::size_t n_messages,
                               const RsChatOptions* options, RsBuf* out, RsBuf* err);
bool brisk_rs_chat_format_of(const RsChatFile* file, std::uint32_t* out, RsBuf* err);
bool brisk_rs_chat_default_system(const RsChatFile* file, RsBuf* out, RsBuf* err);
bool brisk_rs_chat_template_has_tools(const RsChatFile* file, bool* out, RsBuf* err);
bool brisk_rs_chat_format_has_tools(std::uint32_t format);
bool brisk_rs_gemma4_arguments_to_json(RsStr text, RsBuf* out, RsBuf* err);
// An OpenAI chat request's JSON rendered into the file's prompt, as brisk serve renders it.
bool brisk_rs_chat_render_request(const RsChatFile* file, RsStr request, RsBuf* out, RsBuf* err);

}  // extern "C"
