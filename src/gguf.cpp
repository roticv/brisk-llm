#include "gguf.h"

#include <bit>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "rust_ffi.h"

namespace brisk {

static_assert(std::endian::native == std::endian::little, "GGUF is little-endian; so must the host be");

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("gguf: " + what); }

template <typename T>
constexpr GgufType gguf_type_of() {
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return GgufType::U8;
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
        return GgufType::I8;
    } else if constexpr (std::is_same_v<T, std::uint16_t>) {
        return GgufType::U16;
    } else if constexpr (std::is_same_v<T, std::int16_t>) {
        return GgufType::I16;
    } else if constexpr (std::is_same_v<T, std::uint32_t>) {
        return GgufType::U32;
    } else if constexpr (std::is_same_v<T, std::int32_t>) {
        return GgufType::I32;
    } else if constexpr (std::is_same_v<T, float>) {
        return GgufType::F32;
    } else if constexpr (std::is_same_v<T, std::uint64_t>) {
        return GgufType::U64;
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
        return GgufType::I64;
    } else if constexpr (std::is_same_v<T, double>) {
        return GgufType::F64;
    } else {
        static_assert(sizeof(T) == 0, "unsupported array element type");
    }
}

}  // namespace

std::string_view to_string(GgufType type) {
    switch (type) {
        case GgufType::U8:
            return "u8";
        case GgufType::I8:
            return "i8";
        case GgufType::U16:
            return "u16";
        case GgufType::I16:
            return "i16";
        case GgufType::U32:
            return "u32";
        case GgufType::I32:
            return "i32";
        case GgufType::F32:
            return "f32";
        case GgufType::Bool:
            return "bool";
        case GgufType::String:
            return "string";
        case GgufType::Array:
            return "array";
        case GgufType::U64:
            return "u64";
        case GgufType::I64:
            return "i64";
        case GgufType::F64:
            return "f64";
    }
    return "unknown";
}

std::string_view to_string(TensorType type) {
    switch (type) {
        case TensorType::F32:
            return "F32";
        case TensorType::F16:
            return "F16";
        case TensorType::BF16:
            return "BF16";
        case TensorType::F64:
            return "F64";
        case TensorType::I8:
            return "I8";
        case TensorType::I16:
            return "I16";
        case TensorType::I32:
            return "I32";
        case TensorType::I64:
            return "I64";
        case TensorType::Q4_0:
            return "Q4_0";
        case TensorType::Q4_1:
            return "Q4_1";
        case TensorType::Q5_0:
            return "Q5_0";
        case TensorType::Q5_1:
            return "Q5_1";
        case TensorType::Q8_0:
            return "Q8_0";
        case TensorType::Q8_1:
            return "Q8_1";
        case TensorType::Q2_K:
            return "Q2_K";
        case TensorType::Q3_K:
            return "Q3_K";
        case TensorType::Q4_K:
            return "Q4_K";
        case TensorType::Q5_K:
            return "Q5_K";
        case TensorType::Q6_K:
            return "Q6_K";
        case TensorType::Q8_K:
            return "Q8_K";
        case TensorType::TQ1_0:
            return "TQ1_0";
        case TensorType::TQ2_0:
            return "TQ2_0";
        case TensorType::IQ4_NL:
            return "IQ4_NL";
    }
    return "unknown";
}

std::vector<std::string_view> GgufArray::strings() const {
    if (elem_type != GgufType::String) {
        fail("array does not hold strings");
    }
    // parse() bounds-checked every string, so count is at most the data's size / 8.
    std::vector<RsStr> raw(static_cast<std::size_t>(count));
    RsBuf err{};
    rust_check(brisk_rs_gguf_strings(data.data(), data.size(), count, raw.data(), &err), err);
    std::vector<std::string_view> out;
    out.reserve(raw.size());
    for (const RsStr& s : raw) {
        out.push_back(rs_view(s));
    }
    return out;
}

template <typename T>
std::vector<T> GgufArray::values() const {
    if (elem_type != gguf_type_of<T>()) {
        fail("array element type mismatch");
    }
    std::vector<T> out(static_cast<std::size_t>(count));
    if (!out.empty()) {
        std::memcpy(out.data(), data.data(), out.size() * sizeof(T));
    }
    return out;
}

template std::vector<std::uint8_t> GgufArray::values() const;
template std::vector<std::int8_t> GgufArray::values() const;
template std::vector<std::uint16_t> GgufArray::values() const;
template std::vector<std::int16_t> GgufArray::values() const;
template std::vector<std::uint32_t> GgufArray::values() const;
template std::vector<std::int32_t> GgufArray::values() const;
template std::vector<float> GgufArray::values() const;
template std::vector<std::uint64_t> GgufArray::values() const;
template std::vector<std::int64_t> GgufArray::values() const;
template std::vector<double> GgufArray::values() const;

std::uint64_t TensorInfo::n_elements() const {
    std::uint64_t n = 1;
    for (const std::uint64_t d : dims) {
        n *= d;  // parse() already rejected overflow
    }
    return n;
}

const GgufValue* GgufFile::find(std::string_view key) const {
    const auto it = metadata_index_.find(key);
    return it == metadata_index_.end() ? nullptr : &metadata_[it->second].second;
}

const TensorInfo* GgufFile::tensor(std::string_view name) const {
    const auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

void GgufFile::add_split(const GgufFile& shard) {
    for (const TensorInfo& info : shard.tensors_) {
        if (!tensor_index_.emplace(info.name, tensors_.size()).second) {
            fail("tensor '" + std::string(info.name) + "' is in more than one shard");
        }
        tensors_.push_back(info);
    }
}

GgufFile GgufFile::parse(std::span<const std::byte> bytes) {
    // The bytes are parsed and bounds-checked in Rust (rust/src/gguf.rs); the
    // results point into `bytes`, and are copied into this file's index here.
    RsGgufHandle* h = nullptr;
    RsBuf err{};
    rust_check(brisk_rs_gguf_parse(bytes.data(), bytes.size(), &h, &err), err);
    struct Free {
        void operator()(RsGgufHandle* p) const { brisk_rs_gguf_free(p); }
    };
    const std::unique_ptr<RsGgufHandle, Free> handle(h);

    GgufFile file;
    file.bytes_ = bytes;
    file.version_ = brisk_rs_gguf_version(h);
    const std::size_t kv_count = brisk_rs_gguf_metadata_count(h);
    file.metadata_.reserve(kv_count);
    for (std::size_t i = 0; i < kv_count; ++i) {
        RsGgufKv kv{};
        brisk_rs_gguf_metadata(h, i, &kv);
        GgufValue value;
        switch (static_cast<GgufType>(kv.kind)) {
            case GgufType::U8:
                value = static_cast<std::uint8_t>(kv.scalar_u);
                break;
            case GgufType::I8:
                value = static_cast<std::int8_t>(kv.scalar_u);
                break;
            case GgufType::U16:
                value = static_cast<std::uint16_t>(kv.scalar_u);
                break;
            case GgufType::I16:
                value = static_cast<std::int16_t>(kv.scalar_u);
                break;
            case GgufType::U32:
                value = static_cast<std::uint32_t>(kv.scalar_u);
                break;
            case GgufType::I32:
                value = static_cast<std::int32_t>(kv.scalar_u);
                break;
            case GgufType::F32:
                value = static_cast<float>(kv.scalar_f);
                break;
            case GgufType::Bool:
                value = kv.scalar_u != 0;
                break;
            case GgufType::String:
                value = rs_view(kv.text);
                break;
            case GgufType::Array:
                value = GgufArray{static_cast<GgufType>(kv.array_elem_type), kv.array_count,
                                  std::as_bytes(std::span(kv.array_data.ptr, kv.array_data.len))};
                break;
            case GgufType::U64:
                value = kv.scalar_u;
                break;
            case GgufType::I64:
                value = static_cast<std::int64_t>(kv.scalar_u);
                break;
            case GgufType::F64:
                value = kv.scalar_f;
                break;
        }
        const std::string_view key = rs_view(kv.key);
        file.metadata_index_.emplace(key, file.metadata_.size());
        file.metadata_.emplace_back(key, std::move(value));
    }
    const std::size_t tensor_count = brisk_rs_gguf_tensor_count(h);
    file.tensors_.reserve(tensor_count);
    for (std::size_t i = 0; i < tensor_count; ++i) {
        RsGgufTensor t{};
        brisk_rs_gguf_tensor(h, i, &t);
        TensorInfo info;
        info.name = rs_view(t.name);
        info.dims.assign(t.dims, t.dims + t.n_dims);
        info.type = static_cast<TensorType>(t.kind);
        info.offset = t.offset;
        info.data = std::as_bytes(std::span(t.data.ptr, t.data.len));
        file.tensor_index_.emplace(info.name, file.tensors_.size());
        file.tensors_.push_back(std::move(info));
    }
    return file;
}

}  // namespace brisk
