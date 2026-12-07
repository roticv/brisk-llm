#include "catalog.h"

#include <vector>

#include "rust_ffi.h"

// The catalog and the downloads are in Rust (rust/src/catalog.rs).

namespace brisk {

std::span<const CatalogEntry> catalog() {
    static const std::vector<CatalogEntry> entries = [] {
        std::vector<CatalogEntry> out;
        for (std::size_t i = 0; i < brisk_rs_catalog_len(); ++i) {
            RsCatalogEntry e{};
            brisk_rs_catalog_entry(i, &e);  // static strings
            out.push_back({rs_view(e.name), rs_view(e.file), rs_view(e.url), e.bytes, rs_view(e.note),
                           std::span<const std::uint64_t>(e.shard_bytes, e.shard_count)});
        }
        return out;
    }();
    return entries;
}

const CatalogEntry* catalog_find(std::string_view name) {
    for (const CatalogEntry& e : catalog()) {
        if (e.name == name || e.file == name) {
            return &e;
        }
    }
    return nullptr;
}

std::string shard_name(std::string_view first, std::size_t index) {
    RsBuf out{}, err{};
    rust_check(brisk_rs_shard_name(rs_str(first), index, &out, &err), err);
    return rs_take(out);
}

std::string pull(const CatalogEntry& entry, const std::string& dir, bool quiet) {
    const std::span<const CatalogEntry> all = catalog();
    RsBuf out{}, err{};
    rust_check(brisk_rs_pull(static_cast<std::size_t>(&entry - all.data()), rs_str(dir), quiet, &out, &err), err);
    return rs_take(out);
}

}  // namespace brisk
