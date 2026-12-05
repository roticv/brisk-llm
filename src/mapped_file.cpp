#include "mapped_file.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace brisk {

namespace {

[[noreturn]] void fail(const std::string& what, const std::string& path) {
    throw std::runtime_error(what + " '" + path + "': " + std::strerror(errno));
}

}  // namespace

MappedFile::MappedFile(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        fail("cannot open", path);
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int saved = errno;
        ::close(fd);
        errno = saved;
        fail("cannot stat", path);
    }
    if (st.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error("file is empty: '" + path + "'");
    }

    const auto size = static_cast<std::size_t>(st.st_size);
    void* addr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        const int saved = errno;
        ::close(fd);
        errno = saved;
        fail("cannot mmap", path);
    }
    fd_ = fd;

    data_ = static_cast<const std::byte*>(addr);
    size_ = size;
}

std::size_t MappedFile::prefetch(std::size_t begin, std::size_t end, bool lock) const {
    end = std::min(end, size_);
    if (data_ == nullptr || begin >= end) {
        return 0;
    }
    const long page = ::sysconf(_SC_PAGESIZE);
    const std::size_t step = page > 0 ? static_cast<std::size_t>(page) : 4096;
    begin -= begin % step;  // madvise and mlock want a page-aligned start
    void* addr = const_cast<std::byte*>(data_ + begin);
    const std::size_t length = end - begin;
    // Sequential reads of 8 MB: the page cache the mapping shares fills at the disk's speed.
    constexpr std::size_t kChunk = std::size_t{8} << 20;
    std::vector<std::byte> buffer(std::min(kChunk, length));
    for (std::size_t at = begin; at < end;) {
        const ssize_t got = ::pread(fd_, buffer.data(), std::min(kChunk, end - at), static_cast<off_t>(at));
        if (got <= 0) {
            break;
        }
        at += static_cast<std::size_t>(got);
    }
    if (lock) {
        ::mlock(addr, length);  // best effort
    }
    return length;
}

MappedFile::~MappedFile() { reset(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      fd_(std::exchange(other.fd_, -1)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
}

void MappedFile::reset() noexcept {
    if (data_ != nullptr) {
        ::munmap(const_cast<std::byte*>(data_), size_);
        data_ = nullptr;
        size_ = 0;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

}  // namespace brisk
