#include "fn/mnfl/loader/map.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fn::mnfl {

mapped_file::~mapped_file() {
    release();
}

mapped_file::mapped_file(mapped_file && o) noexcept
    : data_(o.data_), size_(o.size_), path_(std::move(o.path_)), fd_(o.fd_) {
    o.fd_   = -1;
    o.data_ = nullptr;
    o.size_ = 0;
}

mapped_file & mapped_file::operator=(mapped_file && o) noexcept {
    if (this != &o) {
        release();
        data_   = o.data_;
        size_   = o.size_;
        path_   = std::move(o.path_);
        fd_     = o.fd_;
        o.fd_   = -1;
        o.data_ = nullptr;
        o.size_ = 0;
    }
    return *this;
}

void mapped_file::release() {
    if (data_ != nullptr) {
        munmap(const_cast<uint8_t *>(data_), static_cast<size_t>(size_));
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
    fd_   = -1;
    data_ = nullptr;
    size_ = 0;
}

bool mapped_file::open(const std::string & path, std::string & err) {
    release();
    path_ = path;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        err = path + ": " + (st.st_size <= 0 ? std::string("empty") : std::string(std::strerror(errno)));
        ::close(fd);
        return false;
    }
    void * p = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        err = path + ": mmap: " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    fd_   = fd;
    data_ = static_cast<const uint8_t *>(p);
    size_ = static_cast<uint64_t>(st.st_size);
    return true;
}

void mapped_file::advise_dontneed() const {
    if (data_ != nullptr && size_ > 0) {
        (void) madvise(const_cast<uint8_t *>(data_), static_cast<size_t>(size_), MADV_DONTNEED);
    }
}

bool mapped_file::read(uint64_t offset, uint64_t bytes, void * dst, std::string & err) const {
    if (fd_ < 0 || !covers(offset, bytes)) {
        err = path_ + ": read out of bounds";
        return false;
    }
    auto * d = static_cast<uint8_t *>(dst);
    uint64_t done = 0;
    while (done < bytes) {
        const ssize_t r = ::pread(fd_, d + done, static_cast<size_t>(bytes - done), static_cast<off_t>(offset + done));
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0) {
            err = path_ + ": pread failed";
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
    return true;
}

} // namespace fn::mnfl
