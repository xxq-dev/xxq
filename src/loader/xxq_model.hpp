// Packed xxq model reader: parses the header + embedded manifest and exposes section/tensor/expert/PLE layout.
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
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../loader/safetensors.hpp"
#include "../util/json.hpp"

namespace xxq {

struct PackTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset = 0;   // absolute offset in model.xxq
    uint64_t size = 0;
};

struct PackSection {
    std::string name;
    uint64_t offset = 0, size = 0;
    std::string sha256;
    std::map<std::string, PackTensor> tensors;
    Json raw; // section object
};

struct ExpertLayout {
    uint64_t gate_trellis = 0, up_trellis = 0, down_trellis = 0;
    uint64_t gate_suh = 0, gate_svh = 0, gate_mul1 = 0;
    uint64_t up_suh = 0, up_svh = 0, up_mul1 = 0;
    uint64_t down_suh = 0, down_svh = 0, down_mul1 = 0;
};

class XxqModel {
public:
    std::string pack_dir;
    std::string pack_path;
    uint64_t file_size = 0;
    uint64_t data_offset = 0;
    Json manifest;
    std::map<std::string, PackSection> sections;
    // expert info
    int n_layers = 0, n_experts = 0;
    uint64_t expert_record_size = 0;
    ExpertLayout layout;
    // PLE
    int ple_shards = 0;
    uint64_t ple_rows_per_shard = 0, ple_pages_per_shard = 0, ple_rows_per_page = 62, ple_row_bytes = 66, ple_page_bytes = 4096, ple_pages_total = 0;
    uint64_t ple_pages_offset = 0;

    void open(const std::string& dir) {
        pack_dir = dir;
        pack_path = (std::filesystem::path(dir) / "model.xxq").string();
        int fd = ::open(pack_path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open pack failed: " + pack_path + ": " + strerror(errno));
        struct stat st{};
        if (fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("fstat failed: " + pack_path); }
        file_size = (uint64_t)st.st_size;
        uint8_t hdr[44];
        if (SafetensorsFile::pread_exact(fd, hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
            ::close(fd); throw std::runtime_error("short pack header");
        }
        if (memcmp(hdr, "XXQPACK1", 8) != 0) { ::close(fd); throw std::runtime_error("bad pack magic"); }
        uint32_t version = 0;
        memcpy(&version, hdr + 8, 4);
        if (version != 1) { ::close(fd); throw std::runtime_error("unsupported pack version"); }
        uint64_t hsz = 0, mlen = 0, moff = 0, total = 0;
        memcpy(&hsz, hdr + 12, 8);
        memcpy(&mlen, hdr + 20, 8);
        memcpy(&moff, hdr + 28, 8);
        memcpy(&total, hdr + 36, 8);
        if (total != file_size) { ::close(fd); throw std::runtime_error("pack size mismatch"); }
        if (hsz < 4096 || (hsz % 4096) != 0 || moff > file_size || mlen > file_size - moff) {
            ::close(fd); throw std::runtime_error("bad pack header offsets");
        }
        std::string mtxt(mlen, '\0');
        if (SafetensorsFile::pread_exact(fd, mtxt.data(), mlen, moff) != (ssize_t)mlen) {
            ::close(fd); throw std::runtime_error("short manifest read");
        }
        ::close(fd);
        data_offset = hsz;
        manifest = Json::parse(mtxt);
        if (manifest.at("format").as_string() != "xxq-pack") throw std::runtime_error("bad manifest format");
        parse_sections();
    }

    const PackSection& section(const std::string& name) const {
        auto it = sections.find(name);
        if (it == sections.end()) throw std::runtime_error("missing pack section " + name);
        return it->second;
    }
    bool has_section(const std::string& name) const { return sections.count(name) != 0; }
    const PackTensor& tensor(const std::string& section, const std::string& name) const {
        auto& s = this->section(section);
        auto it = s.tensors.find(name);
        if (it == s.tensors.end()) throw std::runtime_error("missing tensor " + name + " in section " + section);
        return it->second;
    }
    uint64_t expert_offset(int layer, int expert) const {
        if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_experts) throw std::runtime_error("expert index out of range");
        return section("experts").offset + (uint64_t)(layer * n_experts + expert) * expert_record_size;
    }
    static constexpr uint64_t kExpertTrellisBytes = 524288;
    uint64_t expert_part_offset(int layer, int expert, const std::string& key) const {
        uint64_t base = expert_offset(layer, expert);
        if (key == "gate_trellis") return base + layout.gate_trellis;
        if (key == "up_trellis") return base + layout.up_trellis;
        if (key == "down_trellis") return base + layout.down_trellis;
        if (key == "gate_suh") return base + layout.gate_suh;
        if (key == "gate_svh") return base + layout.gate_svh;
        if (key == "gate_mul1") return base + layout.gate_mul1;
        if (key == "up_suh") return base + layout.up_suh;
        if (key == "up_svh") return base + layout.up_svh;
        if (key == "up_mul1") return base + layout.up_mul1;
        if (key == "down_suh") return base + layout.down_suh;
        if (key == "down_svh") return base + layout.down_svh;
        if (key == "down_mul1") return base + layout.down_mul1;
        throw std::runtime_error("unknown expert part " + key);
    }
    // PLE raw row address inside the pack file
    uint64_t ple_row_offset(int shard, uint64_t row) const {
        if (shard < 0 || shard >= ple_shards) throw std::runtime_error("PLE shard out of range");
        if (row >= ple_rows_per_shard) throw std::runtime_error("PLE row out of range");
        uint64_t page = row / ple_rows_per_page;
        uint64_t within = row % ple_rows_per_page;
        uint64_t page_idx = (uint64_t)shard * ple_pages_per_shard + page;
        return ple_pages_offset + page_idx * ple_page_bytes + within * ple_row_bytes;
    }
    uint64_t ple_page_offset(int shard, uint64_t page) const {
        if (shard < 0 || shard >= ple_shards || page >= ple_pages_per_shard) throw std::runtime_error("PLE page out of range");
        return ple_pages_offset + ((uint64_t)shard * ple_pages_per_shard + page) * ple_page_bytes;
    }
    uint64_t embed_row_offset(uint32_t token_id) const {
        auto& e = tensor("embed", "model.language_model.embed_tokens.weight");
        if (token_id >= (uint64_t)e.shape[0]) throw std::runtime_error("token id out of range");
        return e.offset + (uint64_t)token_id * 4096;
    }

private:
    void parse_sections() {
        auto& secs = manifest.at("sections");
        if (!secs.is_object()) throw std::runtime_error("bad manifest sections");
        for (auto& kv : secs.obj) {
            PackSection s; s.name = kv.first; s.raw = kv.second;
            s.offset = (uint64_t)kv.second.at("offset").as_int();
            s.size = (uint64_t)kv.second.at("size").as_int();
            if (kv.second.contains("sha256")) s.sha256 = kv.second.at("sha256").as_string();
            if (s.offset + s.size > file_size) throw std::runtime_error("section out of bounds: " + kv.first);
            if (kv.second.contains("tensors")) {
                for (auto& tkv : kv.second.at("tensors").obj) {
                    PackTensor t; t.name = tkv.first;
                    t.dtype = tkv.second.at("dtype").as_string();
                    for (auto& d : tkv.second.at("shape").arr) t.shape.push_back(d.as_int());
                    t.offset = (uint64_t)tkv.second.at("offset").as_int();
                    t.size = (uint64_t)tkv.second.at("size").as_int();
                    if (t.offset + t.size > file_size) throw std::runtime_error("tensor out of bounds: " + t.name);
                    s.tensors[tkv.first] = std::move(t);
                }
            }
            sections[kv.first] = std::move(s);
        }
        if (has_section("experts")) {
            auto& ex = section("experts");
            n_layers = (int)ex.raw.at("n_layers").as_int();
            n_experts = (int)ex.raw.at("n_experts").as_int();
            expert_record_size = (uint64_t)ex.raw.at("record_size").as_int();
            if (ex.raw.contains("layout")) {
                auto& l = ex.raw.at("layout");
                layout.gate_trellis = (uint64_t)l.at("gate_trellis").as_int();
                layout.up_trellis = (uint64_t)l.at("up_trellis").as_int();
                layout.down_trellis = (uint64_t)l.at("down_trellis").as_int();
                layout.gate_suh = (uint64_t)l.at("gate_suh").as_int();
                layout.gate_svh = (uint64_t)l.at("gate_svh").as_int();
                layout.gate_mul1 = (uint64_t)l.at("gate_mul1").as_int();
                layout.up_suh = (uint64_t)l.at("up_suh").as_int();
                layout.up_svh = (uint64_t)l.at("up_svh").as_int();
                layout.up_mul1 = (uint64_t)l.at("up_mul1").as_int();
                layout.down_suh = (uint64_t)l.at("down_suh").as_int();
                layout.down_svh = (uint64_t)l.at("down_svh").as_int();
                layout.down_mul1 = (uint64_t)l.at("down_mul1").as_int();
            }
        }
        if (has_section("ple_pages")) {
            auto& p = section("ple_pages").raw;
            ple_shards = (int)p.at("n_shards").as_int();
            ple_rows_per_shard = (uint64_t)p.at("rows_per_shard").as_int();
            ple_pages_per_shard = (uint64_t)p.at("pages_per_shard").as_int();
            ple_rows_per_page = (uint64_t)p.at("rows_per_page").as_int();
            ple_row_bytes = (uint64_t)p.at("row_bytes").as_int();
            ple_page_bytes = (uint64_t)p.at("page_bytes").as_int();
            ple_pages_total = (uint64_t)p.at("pages_total").as_int();
            ple_pages_offset = section("ple_pages").offset;
        }
    }
};

} // namespace xxq
