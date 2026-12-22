// SafeTensors header reader + simple pread helpers.
#pragma once
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include "../util/json.hpp"

namespace xxq {

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;   // data offsets relative to payload base
    uint64_t file_offset() const { return 8 + header_size + begin; }
    uint64_t header_size = 0;      // filled by file reader (per file, not per tensor)
    // Note: header_size is stored per file; use SafetensorsFile::abs_begin()
};

class SafetensorsFile {
public:
    std::string path;
    uint64_t header_size = 0;
    uint64_t payload_offset = 0;
    std::map<std::string, TensorEntry> tensors;
    uint64_t file_size = 0;

    SafetensorsFile() = default;
    explicit SafetensorsFile(const std::string& p) { open(p); }

    void open(const std::string& p) {
        path = p;
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open failed: " + p + ": " + std::strerror(errno));
        struct stat st{};
        if (fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("fstat failed: " + p); }
        file_size = (uint64_t)st.st_size;
        uint64_t hsz = 0;
        if (pread_exact(fd, &hsz, 8, 0) != 8) { ::close(fd); throw std::runtime_error("short header read: " + p); }
        if (hsz > (1ull << 30)) { ::close(fd); throw std::runtime_error("header too large: " + p); }
        std::string hdr(hsz, '\0');
        if (pread_exact(fd, hdr.data(), hsz, 8) != (ssize_t)hsz) { ::close(fd); throw std::runtime_error("short header: " + p); }
        ::close(fd);
        header_size = hsz;
        payload_offset = 8 + hsz;
        Json j = Json::parse(hdr);
        if (!j.is_object()) throw std::runtime_error("bad safetensors header: " + p);
        for (auto& kv : j.obj) {
            if (kv.first == "__metadata__") continue;
            TensorEntry e;
            e.header_size = hsz;
            e.dtype = kv.second.at("dtype").as_string();
            for (auto& d : kv.second.at("shape").arr) e.shape.push_back(d.as_int());
            auto& off = kv.second.at("data_offsets").arr;
            if (off.size() != 2) throw std::runtime_error("bad data_offsets for " + kv.first);
            e.begin = (uint64_t)off[0].as_int();
            e.end = (uint64_t)off[1].as_int();
            if (e.end < e.begin || payload_offset + e.end > file_size)
                throw std::runtime_error("tensor out of file bounds: " + kv.first);
            tensors[kv.first] = std::move(e);
        }
    }

    uint64_t abs_begin(const TensorEntry& e) const { return payload_offset + e.begin; }
    uint64_t nbytes(const TensorEntry& e) const { return e.end - e.begin; }

    static ssize_t pread_exact(int fd, void* buf, size_t n, uint64_t off) {
        size_t done = 0;
        uint8_t* p = (uint8_t*)buf;
        while (done < n) {
            ssize_t r = ::pread(fd, p + done, n - done, (off_t)(off + done));
            if (r < 0) { if (errno == EINTR) continue; return -1; }
            if (r == 0) break;
            done += (size_t)r;
        }
        return (ssize_t)done;
    }
};

// Read tensor bytes from an open safetensors file using a reusable fd.
inline void read_file_range(const std::string& path, uint64_t off, uint64_t len, void* out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("open failed: " + path);
    ssize_t r = SafetensorsFile::pread_exact(fd, out, len, off);
    ::close(fd);
    if (r != (ssize_t)len) throw std::runtime_error("short read: " + path + " off " + std::to_string(off));
}

} // namespace xxq
