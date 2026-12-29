// Minimal pure C++20 GGUF v3 reader (single file, little-endian, default alignment 32).
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace xxq::ggml {

struct TensorInfo {
    std::string name;
    int type = 0;                // GGML type id
    std::vector<int64_t> shape;  // ne[0] is the fastest-varying dimension
    int file = 0;                // shard index from metadata "split.no" (0 when absent)
    uint64_t abs_offset = 0;     // absolute byte offset of tensor data in this file
    uint64_t size = 0;           // byte size derived from GGML block geometry
};

namespace detail {

// Internal metadata storage; use the typed GgufFile getters instead of touching this directly.
// Integer and bool values keep their raw 64-bit representation (signed values are sign-extended).
struct MetaValue {
    uint32_t type = 0;        // GGUF value type id (9 = array)
    uint32_t elem_type = 0;   // element type id when type == 9
    uint64_t u = 0;           // integer / bool scalar
    double f = 0.0;           // f32 / f64 scalar
    std::string s;            // string scalar
    std::vector<uint64_t> ints;    // integer / bool array
    std::vector<double> floats;    // f32 / f64 array
    std::vector<std::string> strs; // string array
};

}  // namespace detail

class GgufFile {
public:
    // Parse the header, metadata key/values, and tensor infos from `path`. Tensor data itself is
    // not read; each TensorInfo gets its absolute file offset and byte size. Throws
    // std::runtime_error on I/O or format errors (bad magic, non-v3, corrupt data, unknown types).
    void open(const std::string& path);

    const std::string& path() const { return path_; }
    const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }

    // GGUF data-section alignment and its absolute file offset.
    uint64_t alignment() const { return alignment_; }
    uint64_t data_offset() const { return data_offset_; }

    // Typed metadata accessors. All throw std::runtime_error when the key is missing or its
    // declared GGUF type does not match the requested type (integer getters accept any integer
    // width and bool; float getters accept f32/f64).
    bool has(const std::string& key) const;
    uint64_t get_u64(const std::string& key) const;
    int64_t get_i64(const std::string& key) const;
    double get_f64(const std::string& key) const;
    bool get_bool(const std::string& key) const;
    std::string get_str(const std::string& key) const;
    std::vector<int64_t> get_i64_array(const std::string& key) const;
    std::vector<double> get_f64_array(const std::string& key) const;
    std::vector<std::string> get_str_array(const std::string& key) const;

private:
    const detail::MetaValue& require(const std::string& key) const;

    std::string path_;
    uint64_t alignment_ = 32;
    uint64_t data_offset_ = 0;
    std::map<std::string, detail::MetaValue> meta_;
    std::map<std::string, TensorInfo> tensors_;
};

}  // namespace xxq::ggml
