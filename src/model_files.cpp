#include "model_files.h"

#include <cstdio>
#include <stdexcept>

namespace brisk {

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("model files: " + what); }

// "dir/name-00001-of-00003.gguf" -> "dir/name-0000<n>-of-00003.gguf" (shards count from 1).
std::string shard_path(const std::string& first, std::size_t n, std::size_t count) {
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), "-%05zu-of-%05zu.gguf", std::size_t{1}, count);
    if (first.size() < std::string(suffix).size() ||
        first.compare(first.size() - std::string(suffix).size(), std::string::npos, suffix) != 0) {
        fail("'" + first + "' is a split model's shard, but not named <name>" + suffix);
    }
    const std::string stem = first.substr(0, first.size() - std::string(suffix).size());
    std::snprintf(suffix, sizeof(suffix), "-%05zu-of-%05zu.gguf", n, count);
    return stem + suffix;
}

}  // namespace

std::string_view lazy_tensor_name(const GgufFile& file) {
    if (file.get<std::string_view>("general.architecture") == "qwen4exp" &&
        file.tensor("per_layer_token_embd.weight") != nullptr) {
        return "per_layer_token_embd.weight";
    }
    return {};
}

ModelFiles::ModelFiles(const std::string& path) {
    maps_.emplace_back(path);
    file_ = GgufFile::parse(maps_.front().bytes());
    const std::uint16_t count = file_.get<std::uint16_t>("split.count").value_or(1);
    if (count <= 1) {
        return;
    }
    if (file_.get<std::uint16_t>("split.no").value_or(0) != 0) {
        fail("'" + path + "' is not the first shard of its model");
    }
    maps_.reserve(count);
    for (std::size_t n = 2; n <= count; ++n) {
        const std::string shard = shard_path(path, n, count);
        maps_.emplace_back(shard);
        const GgufFile part = GgufFile::parse(maps_.back().bytes());
        if (part.get<std::uint16_t>("split.no").value_or(0) != n - 1 ||
            part.get<std::uint16_t>("split.count").value_or(0) != count) {
            fail("'" + shard + "' is not shard " + std::to_string(n) + " of " + std::to_string(count));
        }
        file_.add_split(part);
    }
    if (const auto total = file_.get<std::int32_t>("split.tensors.count");
        total && static_cast<std::size_t>(*total) != file_.tensors().size()) {
        fail("the shards hold " + std::to_string(file_.tensors().size()) + " tensors, the first shard lists " +
             std::to_string(*total));
    }
}

std::span<const std::byte> ModelFiles::bytes() const {
    if (maps_.size() != 1) {
        fail("a split model cannot be given as one buffer (the GPU backend takes single-file models)");
    }
    return maps_.front().bytes();
}

std::size_t ModelFiles::prefetch(bool lock) const {
    // The lazy tensor's bytes, if any, in whichever shard holds them.
    std::span<const std::byte> skip;
    if (const std::string_view name = lazy_tensor_name(file_); !name.empty()) {
        skip = file_.tensor(name)->data;
    }
    std::size_t touched = 0;
    for (const MappedFile& map : maps_) {
        const std::span<const std::byte> all = map.bytes();
        const bool inside =
                !skip.empty() && skip.data() >= all.data() && skip.data() + skip.size() <= all.data() + all.size();
        if (!inside) {
            touched += map.prefetch(lock);
            continue;
        }
        const std::size_t begin = static_cast<std::size_t>(skip.data() - all.data());
        touched += map.prefetch(0, begin, lock);
        touched += map.prefetch(begin + skip.size(), all.size(), lock);
    }
    return touched;
}

}  // namespace brisk
