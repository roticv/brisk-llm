#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "gguf.h"
#include "mapped_file.h"

namespace brisk {

// A model's GGUF file, or every shard of a split one (name-00001-of-00003.gguf,
// as llama.cpp's gguf-split writes them: the first shard holds the metadata,
// each shard a part of the tensors). Each shard is mapped; their tensors are
// merged into one index. Give the path of the first shard.
class ModelFiles {
public:
    explicit ModelFiles(const std::string& path);

    ModelFiles(const ModelFiles&) = delete;
    ModelFiles& operator=(const ModelFiles&) = delete;

    const GgufFile& gguf() const { return file_; }
    std::size_t shard_count() const { return maps_.size(); }

    // The whole file's bytes, for the GPU backend, which maps one buffer.
    // Throws std::runtime_error for a split model.
    std::span<const std::byte> bytes() const;

    // Pages the weights in now (MappedFile::prefetch), each shard in turn. A
    // table read a few rows per token (Qwen4's n-gram embedding,
    // `lazy_tensor_name`) is left to be paged in on demand: it is larger than the
    // rest of the model and would only push the other weights out. Returns the
    // bytes touched.
    std::size_t prefetch(bool lock = false) const;

private:
    std::vector<MappedFile> maps_;
    GgufFile file_;
};

// The tensor that ModelFiles::prefetch and the memory estimate leave to the
// page cache, if the file has one (empty otherwise).
std::string_view lazy_tensor_name(const GgufFile& file);

}  // namespace brisk
