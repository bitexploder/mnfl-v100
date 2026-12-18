#pragma once

// Read-only mmap wrapper for consolidated safetensors shards (CPU-only).

#include <cstdint>
#include <string>

namespace fn::mnfl {

class mapped_file {
  public:
    mapped_file() = default;
    ~mapped_file();
    mapped_file(const mapped_file &) = delete;
    mapped_file & operator=(const mapped_file &) = delete;
    mapped_file(mapped_file && o) noexcept;
    mapped_file & operator=(mapped_file && o) noexcept;

    bool open(const std::string & path, std::string & err);
    bool read(uint64_t offset, uint64_t bytes, void * dst, std::string & err) const;
    void advise_dontneed() const;

    const uint8_t *     data() const { return data_; }
    uint64_t            size() const { return size_; }
    const std::string & path() const { return path_; }
    bool                covers(uint64_t offset, uint64_t bytes) const { return offset <= size_ && bytes <= size_ - offset; }

  private:
    void release();

    const uint8_t * data_ = nullptr;
    uint64_t        size_ = 0;
    std::string     path_;
    int             fd_ = -1;
};

} // namespace fn::mnfl
