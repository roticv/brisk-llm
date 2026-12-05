#pragma once
// The model files brisk is checked against (tokenizer, perplexity and chat
// template against llama.cpp; pinned), by short name, for `brisk pull`.
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace brisk {

struct CatalogEntry {
    std::string_view name;  // what `brisk pull` takes
    std::string_view file;  // the file name under models/ (a split model's first shard)
    std::string_view url;   // where it comes from
    std::uint64_t bytes;    // its size, checked after the download (a split model's: all shards)
    std::string_view note;  // family and what the file is for
    // A split model (name-00001-of-0000N.gguf): each shard's size, in order.
    // The other shards' names and URLs are the first's with the shard number
    // replaced. Empty for a single file.
    std::span<const std::uint64_t> shard_bytes = {};
};

// The file name of shard `index` (from 1) of a split model whose first shard is `first`.
std::string shard_name(std::string_view first, std::size_t index);

std::span<const CatalogEntry> catalog();
const CatalogEntry* catalog_find(std::string_view name);

// Downloads an entry into `dir` (resuming a partial file; every shard of a
// split model), verifies the sizes and returns the path (a split model's
// first shard, which is what the other commands take). Uses the system's
// curl. Throws std::runtime_error.
std::string pull(const CatalogEntry& entry, const std::string& dir, bool quiet);

}  // namespace brisk
