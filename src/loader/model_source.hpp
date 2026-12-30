// Original EXL3 safetensors model reader (Mia-AiLab Qwen4-35B-A3B-EXL3-v3).
// Presents virtual, aligned sections for VRAM upload and resolves expert blocks / PLE rows directly
// from the original shard files, so no repacked model file is required.
#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <vector>
#include "../loader/safetensors.hpp"
#include "../util/json.hpp"
#include "../model/config.hpp"
#include "../ggml/gguf.hpp"
#include "../ggml/ggml_quant.hpp"

namespace xxq {

struct SourceTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    int file = -1;
    uint64_t src_offset = 0;  // absolute offset in the source shard
    uint64_t size = 0;
};

struct TensorMeta {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset = 0;      // virtual offset within the section (VRAM layout)
    uint64_t size = 0;
    int src_file = -1;
    uint64_t src_offset = 0;
    int ggml_type = -1;       // >= 0: quantized bytes copied directly from source
    bool host_blob = false;   // data held in ModelSource::raw_blobs[section + "/" + name]
};

struct GgufExpertLayout {
    int file = -1;
    int gate_type = 0, up_type = 0, down_type = 0;
    uint64_t gate_tensor = 0, up_tensor = 0, down_tensor = 0;  // abs offset of expert 0
    uint64_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;     // per expert
    uint32_t gate_off = 0, up_off = 0, down_off = 0;           // inside cache record
    uint64_t record_bytes = 0;
};

struct SectionMeta {
    std::string name;
    uint64_t offset = 0, size = 0;  // virtual section base is 0 (one VRAM allocation per section)
    std::map<std::string, TensorMeta> tensors;
    Json raw;
};

struct ExpertLayout {
    uint64_t gate_trellis = 0, up_trellis = 0, down_trellis = 0;
    uint64_t gate_suh = 0, gate_svh = 0, gate_mul1 = 0;
    uint64_t up_suh = 0, up_svh = 0, up_mul1 = 0;
    uint64_t down_suh = 0, down_svh = 0, down_mul1 = 0;
};

struct ExpertBlock {
    int file = -1;
    uint64_t offset = 0, bytes = 0;  // source block [offset, offset+bytes)
};

// External mmproj GGUF tensor mapping for the vision section. Source tensors are dequantized/
// converted to the canonical BF16 layout on read, so no host-side vision weight copy is retained.
struct VisionTensorSource {
    std::string src;
    std::string src2;       // second temporal patch-embedding tensor (patch_embed only)
    bool patch_embed = false;
    uint64_t out_bytes = 0;
};

struct ExpertPiece {
    uint32_t dst_offset = 0;  // offset in the cache record layout
    uint32_t src_rel = 0;     // offset relative to the expert's source block
    uint32_t size = 0;
};

class ModelSource {
public:
    enum class Format { Exl3, Gguf };
    Format format = Format::Exl3;
    std::string model_dir;
    std::vector<std::string> file_paths;
    std::vector<uint64_t> file_sizes;
    std::map<std::string, SectionMeta> sections;
    Json manifest;  // config.json for ModelConfig::from_manifest

    // experts
    int n_layers = 0, n_experts = 0;
    uint64_t expert_record_size = 0;
    ExpertLayout layout;
    std::vector<ExpertBlock> expert_blocks;
    std::vector<ExpertPiece> expert_pieces;
    uint64_t expert_source_bytes = 0;

    // PLE
    int ple_shards = 0;
    uint64_t ple_rows_per_shard = 0, ple_row_bytes = 66;
    int ple_file = -1;
    std::vector<uint64_t> ple_shard_offsets;
    uint64_t ple_bytes = 0;

    uint64_t total_source_bytes = 0;

    // GGUF state (empty for EXL3 checkpoints)
    bool ple_q8 = false;
    ggml::GgufFile gguf_main;
    ggml::GgufFile gguf_ngram;
    ggml::GgufFile gguf_vision;
    bool external_vision = false;
    int vision_file = -1;
    std::map<std::string, VisionTensorSource> vision_tensors;
    std::vector<GgufExpertLayout> gguf_expert;
    GgufExpertLayout gguf_mtp_expert;  // virtual offsets inside the "mtp" section
    std::map<std::string, std::vector<uint8_t>> raw_blobs;

    ModelSource() = default;
    ~ModelSource() { close(); }
    ModelSource(const ModelSource&) = delete;
    ModelSource& operator=(const ModelSource&) = delete;
    ModelSource(ModelSource&& o) noexcept { *this = std::move(o); }
    ModelSource& operator=(ModelSource&& o) noexcept {
        if (this != &o) {
            close();
            model_dir = std::move(o.model_dir);
            file_paths = std::move(o.file_paths);
            file_sizes = std::move(o.file_sizes);
            fds_ = std::move(o.fds_);
            sections = std::move(o.sections);
            manifest = o.manifest;
            n_layers = o.n_layers; n_experts = o.n_experts;
            expert_record_size = o.expert_record_size; layout = o.layout;
            expert_blocks = std::move(o.expert_blocks);
            expert_pieces = std::move(o.expert_pieces);
            expert_source_bytes = o.expert_source_bytes;
            ple_shards = o.ple_shards; ple_rows_per_shard = o.ple_rows_per_shard;
            ple_row_bytes = o.ple_row_bytes; ple_file = o.ple_file;
            ple_shard_offsets = std::move(o.ple_shard_offsets);
            ple_bytes = o.ple_bytes;
            total_source_bytes = o.total_source_bytes;
            format = o.format; ple_q8 = o.ple_q8;
            gguf_main = std::move(o.gguf_main); gguf_ngram = std::move(o.gguf_ngram);
            gguf_vision = std::move(o.gguf_vision);
            external_vision = o.external_vision; vision_file = o.vision_file;
            vision_tensors = std::move(o.vision_tensors);
            gguf_expert = std::move(o.gguf_expert); gguf_mtp_expert = o.gguf_mtp_expert;
            raw_blobs = std::move(o.raw_blobs);
            for (auto& fd : o.fds_) fd = -1;
            o.vision_file = -1;
            o.file_paths.clear(); o.file_sizes.clear();
        }
        return *this;
    }

    void close() {
        for (int& fd : fds_) {
            if (fd >= 0) { ::close(fd); fd = -1; }
        }
        fds_.clear();
    }

    int file_fd(int file) const { return fds_.at((size_t)file); }
    uint64_t file_size(int file) const { return file_sizes.at((size_t)file); }
    const std::string& file_path(int file) const { return file_paths.at((size_t)file); }
    int source_file_count() const { return (int)file_paths.size(); }

    void read_at(int file, void* dst, size_t n, uint64_t off) const {
        if (file < 0 || file >= (int)fds_.size()) throw std::runtime_error("model source: bad file index");
        if (off + n > file_sizes[(size_t)file]) throw std::runtime_error("model source: read out of bounds");
        size_t got = 0;
        while (got < n) {
            ssize_t r = ::pread(fds_[(size_t)file], (char*)dst + got, n - got, (off_t)(off + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("model source pread failed: ") + strerror(errno));
            }
            if (r == 0) throw std::runtime_error("unexpected EOF in model shard");
            got += (size_t)r;
        }
    }
    std::vector<uint8_t> read_at(int file, uint64_t off, size_t n) const {
        std::vector<uint8_t> b(n);
        if (n) read_at(file, b.data(), n, off);
        return b;
    }

    void open(const std::string& dir, const std::string& vision_path = std::string()) {
        close();
        sections.clear();
        external_vision = false;
        vision_file = -1;
        vision_tensors.clear();
        model_dir = dir;
        namespace fs = std::filesystem;
        if (!fs::is_directory(model_dir)) throw std::runtime_error("model directory not found: " + model_dir);
        format = Format::Exl3;
        bool has_exl3 = fs::exists(fs::path(model_dir) / "model.safetensors.index.json") ||
                        fs::exists(fs::path(model_dir) / "model.safetensors");
        if (!has_exl3) {
            for (auto& ent : fs::directory_iterator(model_dir)) {
                if (ent.is_regular_file() && ent.path().extension() == ".safetensors" &&
                    ent.path().filename() != "ngram_embedding.safetensors") { has_exl3 = true; break; }
            }
        }
        if (!has_exl3) {
            open_gguf(model_dir, vision_path);
            return;
        }
        if (!vision_path.empty())
            throw std::runtime_error("--vision PATH is only supported for GGUF models; EXL3 has a built-in vision tower");

        // config.json
        Json cfg_json = parse_json_file((fs::path(model_dir) / "config.json").string());
        manifest = Json::object();
        manifest["config"] = cfg_json;

        // Tensor index -> shards
        std::map<std::string, std::string> weight_map;
        const auto idx_path = fs::path(model_dir) / "model.safetensors.index.json";
        std::vector<std::string> shard_names;
        if (fs::exists(idx_path)) {
            Json idx = parse_json_file(idx_path.string());
            for (auto& kv : idx.at("weight_map").obj) {
                weight_map[kv.first] = kv.second.as_string();
            }
            std::set<std::string> unique;
            for (auto& kv : weight_map) unique.insert(kv.second);
            shard_names.assign(unique.begin(), unique.end());
        } else {
            // single-file model.safetensors or any *.safetensors shard in the directory
            for (auto& ent : fs::directory_iterator(model_dir)) {
                if (!ent.is_regular_file()) continue;
                const std::string fn = ent.path().filename().string();
                if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors" &&
                    fn != "ngram_embedding.safetensors") {
                    shard_names.push_back(fn);
                }
            }
            std::sort(shard_names.begin(), shard_names.end());
        }
        if (shard_names.empty()) throw std::runtime_error("no safetensors model shards found in " + model_dir);

        std::map<std::string, SourceTensor> model_tensors;
        total_source_bytes = 0;
        for (const auto& sh : shard_names) {
            const std::string path = (fs::path(model_dir) / sh).string();
            int fid = add_file(path);
            parse_safetensors_header(fid, path, &model_tensors, nullptr);
        }

        // Optional ngram embedding table + PLE aux tensors.
        std::map<std::string, SourceTensor> ngram_tensors;
        const std::string ngram_path = (fs::path(model_dir) / "ngram_embedding.safetensors").string();
        if (fs::exists(ngram_path)) {
            ple_file = add_file(ngram_path);
            parse_safetensors_header(ple_file, ngram_path, &ngram_tensors, nullptr);
            // PLE rows are random 66-byte gathers; disable readahead so they do not drag
            // 128 KiB chunks into page cache and evict expert/OS cache.
            (void)::posix_fadvise(file_fd(ple_file), 0, 0, POSIX_FADV_RANDOM);
        }

        // Build virtual sections. Offsets are 256-byte aligned inside one VRAM buffer per section.
        constexpr uint64_t kAlign = 256;
        auto build_section = [&](const std::string& name,
                                 const std::map<std::string, SourceTensor>& all,
                                 bool (*pred)(const std::string&)) {
            SectionMeta sec;
            sec.name = name;
            uint64_t off = 0;
            for (const auto& kv : all) {
                if (!pred(kv.first)) continue;
                TensorMeta t;
                t.name = kv.first;
                t.dtype = kv.second.dtype;
                t.shape = kv.second.shape;
                t.offset = off;
                t.size = kv.second.size;
                t.src_file = kv.second.file;
                t.src_offset = kv.second.src_offset;
                off = (off + t.size + kAlign - 1) / kAlign * kAlign;
                sec.tensors[kv.first] = std::move(t);
            }
            sec.offset = 0;
            sec.size = off;
            if (!sec.tensors.empty()) sections[name] = std::move(sec);
        };

        auto is_dense = [](const std::string& n) {
            return n.rfind("model.language_model.", 0) == 0 &&
                   n.find(".mlp.experts.") == std::string::npos &&
                   n != "model.language_model.embed_tokens.weight";
        };
        auto is_embed = [](const std::string& n) { return n == "model.language_model.embed_tokens.weight"; };
        auto is_lm_head = [](const std::string& n) { return n.rfind("lm_head.", 0) == 0; };
        auto is_mtp = [](const std::string& n) { return n.rfind("mtp.", 0) == 0; };
        auto is_vision = [](const std::string& n) { return n.rfind("model.visual.", 0) == 0; };
        build_section("dense", model_tensors, is_dense);
        build_section("embed", model_tensors, is_embed);
        build_section("lm_head", model_tensors, is_lm_head);
        build_section("mtp", model_tensors, is_mtp);
        build_section("vision", model_tensors, is_vision);

        // PLE aux tensors (small JSON-indexed tensors in ngram_embedding.safetensors)
        if (!ngram_tensors.empty()) {
            SectionMeta aux;
            aux.name = "ple_aux";
            uint64_t off = 0;
            for (const auto& kv : ngram_tensors) {
                if (kv.first.find(".ngram_embedding.") == std::string::npos) continue;
                if (kv.first.find(".shard_") != std::string::npos) continue;
                TensorMeta t;
                t.name = kv.first;
                t.dtype = kv.second.dtype;
                t.shape = kv.second.shape;
                t.offset = off;
                t.size = kv.second.size;
                t.src_file = kv.second.file;
                t.src_offset = kv.second.src_offset;
                off = (off + t.size + kAlign - 1) / kAlign * kAlign;
                aux.tensors[kv.first] = std::move(t);
            }
            aux.size = off;
            if (!aux.tensors.empty()) sections["ple_aux"] = std::move(aux);
        }

        // PLE table: 128 shard_<i>.trellis tensors, each rows_per_shard x 33 i16 (66 B per row).
        if (!ngram_tensors.empty()) {
            std::map<int, const SourceTensor*> shards;
            for (const auto& kv : ngram_tensors) {
                const std::string& n = kv.first;
                const std::string marker = ".ngram_embedding.shard_";
                const size_t p = n.rfind(marker);
                if (p == std::string::npos || n.size() < p + marker.size() + 2) continue;
                const std::string suffix = ".trellis";
                const size_t e = n.rfind(suffix);
                if (e == std::string::npos || e < p + marker.size()) continue;
                int idx = -1;
                try {
                    idx = std::stoi(n.substr(p + marker.size(), e - (p + marker.size())));
                } catch (...) { continue; }
                shards[idx] = &kv.second;
            }
            if (!shards.empty()) {
                ple_shards = (int)shards.size();
                ple_rows_per_shard = (uint64_t)shards.begin()->second->shape.at(0);
                const uint64_t r = (uint64_t)shards.begin()->second->shape.at(1);
                ple_row_bytes = r * 2;  // I16 elements
                ple_shard_offsets.resize((size_t)ple_shards);
                for (int s = 0; s < ple_shards; ++s) {
                    auto it = shards.find(s);
                    if (it == shards.end()) throw std::runtime_error("missing ngram embedding shard " + std::to_string(s));
                    if (it->second->file != ple_file) throw std::runtime_error("ngram shard in unexpected file");
                    if ((uint64_t)it->second->shape.at(0) != ple_rows_per_shard ||
                        (uint64_t)it->second->shape.at(1) != r)
                        throw std::runtime_error("ngram shard shape mismatch");
                    if (it->second->size != ple_rows_per_shard * ple_row_bytes)
                        throw std::runtime_error("ngram shard size mismatch");
                    ple_shard_offsets[(size_t)s] = it->second->src_offset;
                }
                ple_bytes = (uint64_t)ple_shards * ple_rows_per_shard * ple_row_bytes;
            }
        }

        // Experts: each expert's 12 tensors are a contiguous, uniformly ordered block in one shard.
        const ModelConfig cfg = ModelConfig::from_manifest(manifest);
        n_layers = cfg.num_hidden_layers;
        n_experts = cfg.num_experts;
        layout = ExpertLayout{};
        layout.gate_trellis = 0;
        layout.up_trellis = 524288;
        layout.down_trellis = 1048576;
        layout.gate_suh = 1572864;
        layout.gate_svh = 1576960;
        layout.gate_mul1 = 1577984;
        layout.up_suh = 1577988;
        layout.up_svh = 1582084;
        layout.up_mul1 = 1583108;
        layout.down_suh = 1583112;
        layout.down_svh = 1584136;
        layout.down_mul1 = 1588232;
        expert_record_size = 1589248;
        expert_blocks.assign((size_t)n_layers * (size_t)n_experts, ExpertBlock{});
        expert_pieces.clear();
        expert_source_bytes = 0;
        if (n_layers > 0 && n_experts > 0) {
            struct PieceName { const char* proj; const char* part; uint32_t dst_off; };
            const PieceName names[12] = {
                {"gate_proj", "trellis", (uint32_t)layout.gate_trellis},
                {"up_proj", "trellis", (uint32_t)layout.up_trellis},
                {"down_proj", "trellis", (uint32_t)layout.down_trellis},
                {"gate_proj", "suh", (uint32_t)layout.gate_suh},
                {"gate_proj", "svh", (uint32_t)layout.gate_svh},
                {"gate_proj", "mul1", (uint32_t)layout.gate_mul1},
                {"up_proj", "suh", (uint32_t)layout.up_suh},
                {"up_proj", "svh", (uint32_t)layout.up_svh},
                {"up_proj", "mul1", (uint32_t)layout.up_mul1},
                {"down_proj", "suh", (uint32_t)layout.down_suh},
                {"down_proj", "svh", (uint32_t)layout.down_svh},
                {"down_proj", "mul1", (uint32_t)layout.down_mul1},
            };
            std::array<uint32_t, 12> pattern_rel{};
            std::array<uint32_t, 12> pattern_size{};
            for (int l = 0; l < n_layers; ++l) {
                for (int e = 0; e < n_experts; ++e) {
                    const std::string pre = "model.language_model.layers." + std::to_string(l) +
                                            ".mlp.experts." + std::to_string(e) + ".";
                    struct SrcPiece { uint64_t off, size; uint32_t dst; };
                    std::vector<SrcPiece> pieces;
                    pieces.reserve(12);
                    for (const auto& pn : names) {
                        const std::string nm = pre + pn.proj + "." + pn.part;
                        auto it = model_tensors.find(nm);
                        if (it == model_tensors.end())
                            throw std::runtime_error("missing expert tensor: " + nm);
                        const SourceTensor& st = it->second;
                        pieces.push_back({st.src_offset, st.size, pn.dst_off});
                    }
                    const int file = model_tensors.find(pre + "gate_proj.trellis")->second.file;
                    uint64_t lo = UINT64_MAX, hi = 0, sum = 0;
                    for (const auto& pc : pieces) {
                        lo = std::min(lo, pc.off);
                        hi = std::max(hi, pc.off + pc.size);
                        sum += pc.size;
                    }
                    if (hi - lo != sum)
                        throw std::runtime_error("expert tensors are not contiguous in source shard: " +
                                                 pre + " (layout unsupported)");
                    // verify all pieces are in the same source file
                    int pf = -1;
                    for (const auto& pn : names) {
                        const auto& st = model_tensors.at(pre + pn.proj + "." + pn.part);
                        if (pf < 0) pf = st.file;
                        else if (pf != st.file) throw std::runtime_error("expert tensors span shards: " + pre);
                    }
                    if (pf != file) throw std::runtime_error("expert source file mismatch");
                    expert_blocks[(size_t)l * (size_t)n_experts + (size_t)e] = ExpertBlock{pf, lo, sum};
                    if (expert_pieces.empty()) {
                        bool all_4b = true;
                        for (int pi = 0; pi < 12; ++pi) {
                            const auto& pn = names[pi];
                            const auto& st = model_tensors.at(pre + pn.proj + "." + pn.part);
                            pattern_rel[(size_t)pi] = (uint32_t)(st.src_offset - lo);
                            pattern_size[(size_t)pi] = (uint32_t)st.size;
                            if ((pattern_rel[(size_t)pi] & 3u) != 0u) all_4b = false;
                        }
                        if (all_4b) {
                            // Identity layout: keep each expert in its exact contiguous safetensors
                            // order so io_uring reads 1 contiguous block directly into cache/staging
                            // with zero remap copy. (CUDA kernels use 4B-safe trellis loads.)
                            layout.gate_trellis = pattern_rel[0];
                            layout.up_trellis = pattern_rel[1];
                            layout.down_trellis = pattern_rel[2];
                            layout.gate_suh = pattern_rel[3];
                            layout.gate_svh = pattern_rel[4];
                            layout.gate_mul1 = pattern_rel[5];
                            layout.up_suh = pattern_rel[6];
                            layout.up_svh = pattern_rel[7];
                            layout.up_mul1 = pattern_rel[8];
                            layout.down_suh = pattern_rel[9];
                            layout.down_svh = pattern_rel[10];
                            layout.down_mul1 = pattern_rel[11];
                            expert_record_size = (sum + 255ull) & ~255ull;
                            for (int pi = 0; pi < 12; ++pi)
                                expert_pieces.push_back(ExpertPiece{pattern_rel[(size_t)pi],
                                                                    pattern_rel[(size_t)pi],
                                                                    pattern_size[(size_t)pi]});
                        } else {
                            for (int pi = 0; pi < 12; ++pi)
                                expert_pieces.push_back(ExpertPiece{names[pi].dst_off,
                                                                    pattern_rel[(size_t)pi],
                                                                    pattern_size[(size_t)pi]});
                        }
                        expert_source_bytes = sum;
                    } else {
                        if (sum != expert_source_bytes)
                            throw std::runtime_error("expert record size mismatch at " + pre);
                        int pi = 0;
                        for (const auto& pn : names) {
                            const auto& st = model_tensors.at(pre + pn.proj + "." + pn.part);
                            if ((uint32_t)st.size != pattern_size[(size_t)pi] ||
                                (uint32_t)(st.src_offset - lo) != pattern_rel[(size_t)pi])
                                throw std::runtime_error("varying expert source layout at " + pre);
                            ++pi;
                        }
                    }
                }
            }
            if ((int)expert_pieces.size() != 12) throw std::runtime_error("internal expert layout error");
        }
    }

    bool has_external_vision() const { return external_vision; }
    std::string external_vision_path() const {
        return (external_vision && vision_file >= 0) ? file_path(vision_file) : std::string();
    }
    // Read one canonical vision tensor as BF16 bytes from an external mmproj GGUF.
    void read_external_vision(const std::string& name, void* dst, uint64_t bytes) const;

    const SectionMeta& section(const std::string& name) const {
        auto it = sections.find(name);
        if (it == sections.end()) throw std::runtime_error("missing model section " + name);
        return it->second;
    }
    bool has_section(const std::string& name) const { return sections.count(name) != 0; }
    const TensorMeta& tensor(const std::string& section_name, const std::string& name) const {
        auto& s = section(section_name);
        auto it = s.tensors.find(name);
        if (it == s.tensors.end())
            throw std::runtime_error("missing tensor " + name + " in section " + section_name);
        return it->second;
    }
    uint64_t expert_offset(int layer, int expert) const {
        if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_experts)
            throw std::runtime_error("expert index out of range");
        return (uint64_t)(layer * n_experts + expert) * expert_record_size;
    }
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
    const ExpertBlock& expert_block(int layer, int expert) const {
        if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_experts)
            throw std::runtime_error("expert index out of range");
        return expert_blocks[(size_t)layer * (size_t)n_experts + (size_t)expert];
    }
    // Copy the 12 pieces from a contiguous source block into the aligned cache-record layout.
    void remap_expert_block(void* dst, const uint8_t* src_block) const {
        for (const auto& p : expert_pieces)
            std::memcpy((uint8_t*)dst + p.dst_offset, src_block + p.src_rel, p.size);
    }
    // Source offsets of an expert projection's trellis/suh/svh for CPU/dequant.
    struct Exl3Src { int file = -1; uint64_t trellis_off = 0, suh_off = 0, svh_off = 0; int kt = 0, nt = 0, words16 = 0; };
    Exl3Src expert_exl3_src(int layer, int expert, const std::string& proj) const {
        const ExpertBlock& b = expert_block(layer, expert);
        // Find source pieces matching this projection. Because the record layout is uniform, look up
        // the tensor metadata by name is unavailable here; store an index in expert_pieces via dst offsets.
        Exl3Src r;
        r.file = b.file;
        uint64_t tr_dst = 0, su_dst = 0, sv_dst = 0;
        if (proj == "gate") { tr_dst = layout.gate_trellis; su_dst = layout.gate_suh; sv_dst = layout.gate_svh; }
        else if (proj == "up") { tr_dst = layout.up_trellis; su_dst = layout.up_suh; sv_dst = layout.up_svh; }
        else { tr_dst = layout.down_trellis; su_dst = layout.down_suh; sv_dst = layout.down_svh; }
        bool have_tr = false, have_su = false, have_sv = false;
        for (const auto& p : expert_pieces) {
            if (p.dst_offset == tr_dst) { r.trellis_off = b.offset + p.src_rel; have_tr = true; }
            else if (p.dst_offset == su_dst) { r.suh_off = b.offset + p.src_rel; have_su = true; }
            else if (p.dst_offset == sv_dst) { r.svh_off = b.offset + p.src_rel; have_sv = true; }
        }
        if (!have_tr || !have_su || !have_sv) throw std::runtime_error("bad expert piece map");
        return r;
    }
    bool has_expert_piece_map() const { return !expert_pieces.empty(); }
    uint64_t ple_row_offset(int shard, uint64_t row) const {
        if (shard < 0 || shard >= ple_shards) throw std::runtime_error("PLE shard out of range");
        if (row >= ple_rows_per_shard) throw std::runtime_error("PLE row out of range");
        return ple_shard_offsets[(size_t)shard] + row * ple_row_bytes;
    }
    uint64_t ple_page_offset(int shard, uint64_t page) const {
        if (shard < 0 || shard >= ple_shards) throw std::runtime_error("PLE shard out of range");
        const uint64_t rows_per_page = 62;
        if (page * rows_per_page >= ple_rows_per_shard) throw std::runtime_error("PLE page out of range");
        return ple_row_offset(shard, page * rows_per_page);
    }
    uint64_t embed_row_offset(uint32_t token_id) const {
        auto& e = tensor("embed", "model.language_model.embed_tokens.weight");
        if (token_id >= (uint64_t)e.shape[0]) throw std::runtime_error("token id out of range");
        return e.src_offset + (uint64_t)token_id * (uint64_t)e.shape[1] * 2;
    }

    void open_gguf(const std::string& dir, const std::string& vision_path);

private:
    std::vector<int> fds_;

    static Json parse_json_file(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path + ": " + strerror(errno));
        struct stat st{};
        if (fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("stat failed: " + path); }
        std::string txt((size_t)st.st_size, '\0');
        if (SafetensorsFile::pread_exact(fd, txt.data(), txt.size(), 0) != (ssize_t)txt.size()) {
            ::close(fd); throw std::runtime_error("short read: " + path);
        }
        ::close(fd);
        return Json::parse(txt);
    }

    int add_file(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path + ": " + strerror(errno));
        struct stat st{};
        if (fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("stat failed: " + path); }
        file_paths.push_back(path);
        file_sizes.push_back((uint64_t)st.st_size);
        fds_.push_back(fd);
        total_source_bytes += (uint64_t)st.st_size;
        return (int)fds_.size() - 1;
    }

    void parse_safetensors_header(int fid, const std::string& path,
                                  std::map<std::string, SourceTensor>* out, void* /*unused*/) {
        uint64_t hsz = 0;
        if (SafetensorsFile::pread_exact(fds_[(size_t)fid], &hsz, 8, 0) != 8)
            throw std::runtime_error("short safetensors header: " + path);
        if (hsz > (1ull << 30)) throw std::runtime_error("safetensors header too large: " + path);
        std::string hdr(hsz, '\0');
        if (SafetensorsFile::pread_exact(fds_[(size_t)fid], hdr.data(), hsz, 8) != (ssize_t)hsz)
            throw std::runtime_error("short safetensors header: " + path);
        const uint64_t base = 8 + hsz;
        Json j = Json::parse(hdr);
        if (!j.is_object()) throw std::runtime_error("bad safetensors header: " + path);
        for (auto& kv : j.obj) {
            if (kv.first == "__metadata__") continue;
            SourceTensor t;
            t.name = kv.first;
            t.file = fid;
            t.dtype = kv.second.at("dtype").as_string();
            for (auto& d : kv.second.at("shape").arr) t.shape.push_back(d.as_int());
            auto& off = kv.second.at("data_offsets").arr;
            if (off.size() != 2) throw std::runtime_error("bad data_offsets for " + kv.first);
            const uint64_t a = (uint64_t)off[0].as_int(), b = (uint64_t)off[1].as_int();
            if (b < a || base + b > file_sizes[(size_t)fid])
                throw std::runtime_error("tensor out of shard bounds: " + kv.first);
            t.src_offset = base + a;
            t.size = b - a;
            (*out)[kv.first] = std::move(t);
        }
    }
};

}  // namespace xxq
