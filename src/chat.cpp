#include "chat.h"

#include <cstdint>

#include "rust_ffi_chat.h"

// The rendering is in Rust (rust/src/chat.rs); this passes the conversation across.

namespace brisk {

namespace {

RsChatFile chat_file(const GgufFile& file) {
    const auto architecture = file.get<std::string_view>("general.architecture");
    return {rs_str(file.get<std::string_view>("tokenizer.chat_template").value_or("")),
            rs_str(architecture.value_or("")), architecture.has_value()};
}

// The conversation as the C ABI's arrays, borrowing the strings.
struct Conversation {
    std::vector<RsToolCall> calls;
    std::vector<RsChatMessage> messages;
    std::vector<RsStr> tools;
    RsChatOptions options{};

    Conversation(const std::vector<ChatMessage>& in, const ChatOptions& o) {
        for (const ChatMessage& m : in) {
            for (const ToolCall& c : m.tool_calls) {
                calls.push_back({rs_str(c.name), rs_str(c.arguments), rs_str(c.id)});
            }
        }
        std::size_t next = 0;
        for (const ChatMessage& m : in) {
            messages.push_back({rs_str(m.role), rs_str(m.content), rs_str(m.tool_call_id), rs_str(m.reasoning),
                                calls.data() + next, m.tool_calls.size()});
            next += m.tool_calls.size();
        }
        for (const std::string& t : o.tools) {
            tools.push_back(rs_str(t));
        }
        options = {o.think,      o.think_requested, o.generation_prompt,      o.empty_thought,
                   tools.data(), tools.size(),      rs_str(o.default_system), rs_str(o.reasoning_effort)};
    }
};

}  // namespace

ChatFormat chat_format_of(const GgufFile& file) {
    const RsChatFile f = chat_file(file);
    std::uint32_t format = 0;
    RsBuf err{};
    rust_check(brisk_rs_chat_format_of(&f, &format, &err), err);
    return static_cast<ChatFormat>(format);
}

std::string default_system_of(const GgufFile& file) {
    const RsChatFile f = chat_file(file);
    RsBuf out{}, err{};
    rust_check(brisk_rs_chat_default_system(&f, &out, &err), err);
    return rs_take(out);
}

bool chat_format_has_tools(ChatFormat format) {
    return brisk_rs_chat_format_has_tools(static_cast<std::uint32_t>(format));
}

bool chat_template_has_tools(const GgufFile& file) {
    const RsChatFile f = chat_file(file);
    bool has = false;
    RsBuf err{};
    rust_check(brisk_rs_chat_template_has_tools(&f, &has, &err), err);
    return has;
}

std::string render_chat(ChatFormat format, const std::vector<ChatMessage>& messages, const ChatOptions& options) {
    const Conversation c(messages, options);
    RsBuf out{}, err{};
    rust_check(brisk_rs_chat_render(static_cast<std::uint32_t>(format), c.messages.data(), c.messages.size(),
                                    &c.options, &out, &err),
               err);
    return rs_take(out);
}

std::string render_chat(const GgufFile& file, const std::vector<ChatMessage>& messages, ChatOptions options) {
    const RsChatFile f = chat_file(file);
    const Conversation c(messages, options);
    RsBuf out{}, err{};
    rust_check(brisk_rs_chat_render_file(&f, c.messages.data(), c.messages.size(), &c.options, &out, &err), err);
    return rs_take(out);
}

std::string render_chat_request(const GgufFile& file, std::string_view request) {
    const RsChatFile f = chat_file(file);
    RsBuf out{}, err{};
    rust_check(brisk_rs_chat_render_request(&f, rs_str(request), &out, &err), err);
    return rs_take(out);
}

std::string gemma4_arguments_to_json(std::string_view text) {
    RsBuf out{}, err{};
    rust_check(brisk_rs_gemma4_arguments_to_json(rs_str(text), &out, &err), err);
    return rs_take(out);
}

}  // namespace brisk
