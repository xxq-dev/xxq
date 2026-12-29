#include "gguf.hpp"

#include "ggml_quant.hpp"

#include <bit>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace xxq::ggml {
namespace {

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF" read as little-endian u32

class Reader {
public:
    Reader(std::istream& in, uint64_t size, const std::string& path)
        : in_(in), size_(size), path_(path) {}

    uint64_t pos() const { return pos_; }
    uint64_t remaining() const { return size_ - pos_; }

    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error(path_ + ": GGUF: " + msg + " (at byte offset " +
                                 std::to_string(pos_) + ")");
    }

    void read_bytes(void* dst, uint64_t n) {
        if (n > remaining()) fail("unexpected end of file");
        if (n != 0 && !in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n))) {
            fail("file read failed");
        }
        pos_ += n;
    }

    uint64_t uint_le(int bytes) {
        uint8_t b[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        read_bytes(b, static_cast<uint64_t>(bytes));
        uint64_t v = 0;
        for (int i = bytes - 1; i >= 0; --i) v = (v << 8) | b[i];
        return v;
    }

    uint8_t u8() { return static_cast<uint8_t>(uint_le(1)); }
    uint16_t u16() { return static_cast<uint16_t>(uint_le(2)); }
    uint32_t u32() { return static_cast<uint32_t>(uint_le(4)); }
    uint64_t u64() { return uint_le(8); }

    std::string str() {
        const uint64_t n = u64();
        if (n > remaining()) {
            fail("string length " + std::to_string(n) + " exceeds remaining file bytes");
        }
        std::string s(static_cast<std::size_t>(n), '\0');
        if (n != 0) read_bytes(s.data(), n);
        return s;
    }

private:
    std::istream& in_;
    uint64_t size_;
    const std::string& path_;
    uint64_t pos_ = 0;
};

// GGUF metadata value type ids: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool,
// 8 string, 9 array, 10 u64, 11 i64, 12 f64.
const char* meta_scalar_type_name(uint32_t type) {
    switch (type) {
        case 0: return "u8";
        case 1: return "i8";
        case 2: return "u16";
        case 3: return "i16";
        case 4: return "u32";
        case 5: return "i32";
        case 6: return "f32";
        case 7: return "bool";
        case 8: return "string";
        case 9: return "array";
        case 10: return "u64";
        case 11: return "i64";
        case 12: return "f64";
        default: return "unknown";
    }
}

bool is_signed_int_type(uint32_t type) {
    return type == 1 || type == 3 || type == 5 || type == 11;
}

bool is_float_type(uint32_t type) {
    return type == 6 || type == 12;
}

bool is_integer_type(uint32_t type) {
    return type <= 5 || type == 7 || type == 10 || type == 11;
}

int meta_fixed_size(uint32_t type) {
    switch (type) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;  // string, array, unknown
    }
}

std::string meta_type_desc(const detail::MetaValue& mv) {
    if (mv.type == 9) {
        return std::string("array:") + meta_scalar_type_name(mv.elem_type);
    }
    return meta_scalar_type_name(mv.type);
}

uint64_t read_meta_int(Reader& rd, uint32_t type) {
    switch (type) {
        case 0: return rd.u8();
        case 1: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(rd.u8())));
        case 2: return rd.u16();
        case 3: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(rd.u16())));
        case 4: return rd.u32();
        case 5: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(rd.u32())));
        case 7: return rd.u8() != 0 ? 1u : 0u;
        case 10:
        case 11: return rd.u64();
        default: throw std::logic_error("GGUF: read_meta_int called with non-integer type");
    }
}

double read_meta_float(Reader& rd, uint32_t type) {
    if (type == 6) {
        return static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(rd.uint_le(4))));
    }
    if (type == 12) {
        return std::bit_cast<double>(rd.uint_le(8));
    }
    throw std::logic_error("GGUF: read_meta_float called with non-float type");
}

detail::MetaValue parse_meta_value(Reader& rd, const std::string& key) {
    detail::MetaValue mv;
    mv.type = rd.u32();
    if (mv.type > 12) {
        rd.fail("metadata key '" + key + "' has unknown value type " + std::to_string(mv.type));
    }
    if (mv.type != 9) {
        if (mv.type == 8) {
            mv.s = rd.str();
        } else if (is_float_type(mv.type)) {
            mv.f = read_meta_float(rd, mv.type);
        } else {
            mv.u = read_meta_int(rd, mv.type);
        }
        return mv;
    }

    mv.elem_type = rd.u32();
    const bool valid_elem = mv.elem_type <= 8 || (mv.elem_type >= 10 && mv.elem_type <= 12);
    if (!valid_elem) {
        rd.fail("metadata key '" + key + "' has invalid array element type " +
                std::to_string(mv.elem_type));
    }
    const uint64_t count = rd.u64();
    if (mv.elem_type == 8) {
        if (count > rd.remaining() / 8) {
            rd.fail("metadata key '" + key + "' string array count " + std::to_string(count) +
                    " exceeds remaining file bytes");
        }
        mv.strs.reserve(static_cast<std::size_t>(count));
        for (uint64_t i = 0; i < count; ++i) mv.strs.push_back(rd.str());
    } else {
        const int esize = meta_fixed_size(mv.elem_type);
        if (count > rd.remaining() / static_cast<uint64_t>(esize)) {
            rd.fail("metadata key '" + key + "' array count " + std::to_string(count) +
                    " exceeds remaining file bytes");
        }
        if (is_float_type(mv.elem_type)) {
            mv.floats.reserve(static_cast<std::size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                mv.floats.push_back(read_meta_float(rd, mv.elem_type));
            }
        } else {
            mv.ints.reserve(static_cast<std::size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                mv.ints.push_back(read_meta_int(rd, mv.elem_type));
            }
        }
    }
    return mv;
}

[[noreturn]] void meta_fail(const std::string& path, const std::string& key,
                            const std::string& msg) {
    throw std::runtime_error(path + ": GGUF metadata '" + key + "': " + msg);
}

uint64_t meta_to_u64(const detail::MetaValue& mv, const std::string& key,
                     const std::string& path) {
    if (!is_integer_type(mv.type)) {
        meta_fail(path, key, "expected integer, found " + meta_type_desc(mv));
    }
    if (is_signed_int_type(mv.type) && static_cast<int64_t>(mv.u) < 0) {
        meta_fail(path, key,
                  "expected unsigned integer, found negative value " +
                      std::to_string(static_cast<int64_t>(mv.u)));
    }
    return mv.u;
}

int64_t meta_to_i64(const detail::MetaValue& mv, const std::string& key,
                    const std::string& path) {
    if (!is_integer_type(mv.type)) {
        meta_fail(path, key, "expected integer, found " + meta_type_desc(mv));
    }
    if (is_signed_int_type(mv.type)) {
        return static_cast<int64_t>(mv.u);
    }
    if (mv.u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        meta_fail(path, key, "value " + std::to_string(mv.u) + " does not fit int64");
    }
    return static_cast<int64_t>(mv.u);
}

}  // namespace

void GgufFile::open(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(path + ": cannot open GGUF file");

    in.seekg(0, std::ios::end);
    const std::streamoff end_off = in.tellg();
    if (end_off < 0) throw std::runtime_error(path + ": cannot determine GGUF file size");
    const uint64_t file_size = static_cast<uint64_t>(end_off);
    in.seekg(0, std::ios::beg);
    if (!in) throw std::runtime_error(path + ": cannot seek GGUF file");

    Reader rd(in, file_size, path);
    if (rd.u32() != kGgufMagic) throw std::runtime_error(path + ": not a GGUF file (bad magic)");
    const uint32_t version = rd.u32();
    if (version != 3) {
        throw std::runtime_error(path + ": unsupported GGUF version " + std::to_string(version) +
                                 " (only v3 is supported)");
    }
    const uint64_t n_tensors = rd.u64();
    const uint64_t n_kv = rd.u64();

    if (n_kv > rd.remaining() / 13) {
        rd.fail("metadata count " + std::to_string(n_kv) + " exceeds remaining file bytes");
    }

    std::map<std::string, detail::MetaValue> meta;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = rd.str();
        if (meta.find(key) != meta.end()) rd.fail("duplicate metadata key '" + key + "'");
        detail::MetaValue mv = parse_meta_value(rd, key);
        meta.emplace(std::move(key), std::move(mv));
    }

    uint64_t alignment = 32;
    auto align_it = meta.find("general.alignment");
    if (align_it != meta.end()) {
        alignment = meta_to_u64(align_it->second, "general.alignment", path);
        constexpr uint64_t kMaxAlignment = 1ull << 30;
        if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > kMaxAlignment) {
            throw std::runtime_error(path + ": GGUF general.alignment must be a power of two, got " +
                                     std::to_string(alignment));
        }
    }

    int file_index = 0;
    auto split_it = meta.find("split.no");
    if (split_it != meta.end()) {
        const uint64_t no = meta_to_u64(split_it->second, "split.no", path);
        if (no > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error(path + ": GGUF split.no out of range");
        }
        file_index = static_cast<int>(no);
    }

    if (n_tensors > rd.remaining() / 32) {
        rd.fail("tensor count " + std::to_string(n_tensors) + " exceeds remaining file bytes");
    }

    std::vector<TensorInfo> list;
    std::vector<uint64_t> rel_offsets;
    list.reserve(static_cast<std::size_t>(n_tensors));
    rel_offsets.reserve(static_cast<std::size_t>(n_tensors));

    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
        t.name = rd.str();
        if (t.name.empty()) rd.fail("tensor with an empty name");
        const uint32_t ndim = rd.u32();
        if (ndim == 0 || ndim > 4) {
            rd.fail("tensor '" + t.name + "' has invalid dimension count " + std::to_string(ndim));
        }
        t.shape.resize(ndim);
        uint64_t numel = 1;
        for (uint32_t d = 0; d < ndim; ++d) {
            const uint64_t dim = rd.u64();
            if (dim == 0 ||
                dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                rd.fail("tensor '" + t.name + "' has invalid dimension " + std::to_string(dim));
            }
            if (numel > UINT64_MAX / dim) {
                rd.fail("tensor '" + t.name + "' element count overflows");
            }
            numel *= dim;
            t.shape[d] = static_cast<int64_t>(dim);
        }
        const uint32_t type = rd.u32();
        if (type > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
            rd.fail("tensor '" + t.name + "' has invalid GGML type " + std::to_string(type));
        }
        t.type = static_cast<int>(type);
        const uint64_t rel = rd.u64();

        if (!type_valid(t.type)) {
            rd.fail("tensor '" + t.name + "' uses unsupported GGML type " +
                    std::to_string(t.type) + " (" + type_name(t.type) + ")");
        }
        const uint64_t be = static_cast<uint64_t>(type_block_elems(t.type));
        const uint64_t bb = static_cast<uint64_t>(type_block_bytes(t.type));
        if (static_cast<uint64_t>(t.shape[0]) % be != 0) {
            rd.fail("tensor '" + t.name + "' row length " + std::to_string(t.shape[0]) +
                    " is not a multiple of block size " + std::to_string(be) + " for " +
                    type_name(t.type));
        }
        if (numel / be > UINT64_MAX / bb) {
            rd.fail("tensor '" + t.name + "' byte size overflows");
        }
        t.size = (numel / be) * bb;
        list.push_back(std::move(t));
        rel_offsets.push_back(rel);
    }

    const uint64_t header_end = rd.pos();
    if (header_end > UINT64_MAX - (alignment - 1)) {
        throw std::runtime_error(path + ": GGUF data offset overflows");
    }
    const uint64_t data_start = (header_end + alignment - 1) & ~(alignment - 1);

    std::map<std::string, TensorInfo> tensors;
    for (std::size_t i = 0; i < list.size(); ++i) {
        TensorInfo& t = list[i];
        const uint64_t rel = rel_offsets[i];
        if (rel % alignment != 0) {
            throw std::runtime_error(path + ": GGUF: tensor '" + t.name + "' offset " +
                                     std::to_string(rel) + " is not aligned to " +
                                     std::to_string(alignment));
        }
        if (rel > UINT64_MAX - data_start) {
            throw std::runtime_error(path + ": GGUF: tensor '" + t.name + "' offset overflows");
        }
        const uint64_t abs = data_start + rel;
        if (abs > file_size || t.size > file_size - abs) {
            throw std::runtime_error(path + ": GGUF: tensor '" + t.name + "' data range [" +
                                     std::to_string(abs) + ", " + std::to_string(abs) + "+" +
                                     std::to_string(t.size) + ") exceeds file size " +
                                     std::to_string(file_size));
        }
        t.abs_offset = abs;
        t.file = file_index;
        if (tensors.find(t.name) != tensors.end()) {
            throw std::runtime_error(path + ": GGUF: duplicate tensor name '" + t.name + "'");
        }
        tensors.emplace(t.name, std::move(t));
    }

    path_ = path;
    alignment_ = alignment;
    data_offset_ = data_start;
    meta_ = std::move(meta);
    tensors_ = std::move(tensors);
}

const detail::MetaValue& GgufFile::require(const std::string& key) const {
    auto it = meta_.find(key);
    if (it == meta_.end()) {
        throw std::runtime_error(path_ + ": GGUF metadata key '" + key + "' not found");
    }
    return it->second;
}

bool GgufFile::has(const std::string& key) const {
    return meta_.find(key) != meta_.end();
}

uint64_t GgufFile::get_u64(const std::string& key) const {
    return meta_to_u64(require(key), key, path_);
}

int64_t GgufFile::get_i64(const std::string& key) const {
    return meta_to_i64(require(key), key, path_);
}

double GgufFile::get_f64(const std::string& key) const {
    const detail::MetaValue& mv = require(key);
    if (!is_float_type(mv.type)) {
        meta_fail(path_, key, "expected float, found " + meta_type_desc(mv));
    }
    return mv.f;
}

bool GgufFile::get_bool(const std::string& key) const {
    const detail::MetaValue& mv = require(key);
    if (mv.type != 7) {
        meta_fail(path_, key, "expected bool, found " + meta_type_desc(mv));
    }
    return mv.u != 0;
}

std::string GgufFile::get_str(const std::string& key) const {
    const detail::MetaValue& mv = require(key);
    if (mv.type != 8) {
        meta_fail(path_, key, "expected string, found " + meta_type_desc(mv));
    }
    return mv.s;
}

std::vector<int64_t> GgufFile::get_i64_array(const std::string& key) const {
    const detail::MetaValue& mv = require(key);
    if (mv.type != 9 || !is_integer_type(mv.elem_type)) {
        meta_fail(path_, key, "expected integer array, found " + meta_type_desc(mv));
    }
    const bool is_signed = is_signed_int_type(mv.elem_type);
    std::vector<int64_t> out;
    out.reserve(mv.ints.size());
    for (uint64_t raw : mv.ints) {
        if (is_signed) {
            out.push_back(static_cast<int64_t>(raw));
        } else {
            if (raw > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                meta_fail(path_, key, "array element " + std::to_string(raw) +
                                          " does not fit int64");
            }
            out.push_back(static_cast<int64_t>(raw));
        }
    }
    return out;
}

std::vector<double> GgufFile::get_f64_array(const std::string& key) const {
    const detail::MetaValue& mv = require(key);
    if (mv.type != 9 || !is_float_type(mv.elem_type)) {
        meta_fail(path_, key, "expected float array, found " + meta_type_desc(mv));
    }
    return mv.floats;
}

std::vector<std::string> GgufFile::get_str_array(const std::string& key) const {
    const detail::MetaValue& mv = require(key);
    if (mv.type != 9 || mv.elem_type != 8) {
        meta_fail(path_, key, "expected string array, found " + meta_type_desc(mv));
    }
    return mv.strs;
}

}  // namespace xxq::ggml
