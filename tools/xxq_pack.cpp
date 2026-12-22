// xxq-pack: lossless repack of the Qwen4 EXL3 checkpoint into one aligned pack file.
// Usage:
//   xxq-pack inspect <model_dir>
//   xxq-pack pack <model_dir> <out_dir> [--no-hash]
//   xxq-pack verify <pack_dir>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <openssl/evp.h>

#include "loader/safetensors.hpp"
#include "util/json.hpp"

namespace fs = std::filesystem;
using namespace xxq;

static constexpr uint64_t kAlign = 4096;
static constexpr char kMagic[8] = {'X','X','Q','P','A','C','K','1'};
static constexpr uint32_t kVersion = 1;
static constexpr uint64_t kExpertRecordSize = 1589248; // 3 * 524288 trellis + 16384 metadata
static constexpr uint64_t kSmallBlockOff = 3 * 524288;
static constexpr uint64_t kSmallBlockSize = 16384;

static uint64_t align_up(uint64_t x, uint64_t a = kAlign) { return (x + a - 1) / a * a; }

static void die(const std::string& msg) {
    fprintf(stderr, "xxq-pack: error: %s\n", msg.c_str());
    exit(1);
}

static uint64_t file_size_of(const std::string& p) {
    struct stat st{};
    if (stat(p.c_str(), &st) != 0) throw std::runtime_error("stat failed: " + p);
    return (uint64_t)st.st_size;
}

// ---- SHA-256 streaming helper (OpenSSL EVP) ----
class Hasher {
public:
    Hasher() {
        ctx_ = EVP_MD_CTX_new();
        if (!ctx_) throw std::runtime_error("EVP_MD_CTX_new failed");
        if (EVP_DigestInit_ex(ctx_, EVP_sha256(), nullptr) != 1) throw std::runtime_error("EVP_DigestInit failed");
        ok_ = true;
    }
    ~Hasher() { if (ctx_) EVP_MD_CTX_free(ctx_); }
    void update(const void* data, size_t n) {
        if (!ok_) return;
        if (EVP_DigestUpdate(ctx_, data, n) != 1) throw std::runtime_error("EVP_DigestUpdate failed");
    }
    std::string hex() {
        uint8_t md[EVP_MAX_MD_SIZE]; unsigned int len = 0;
        if (EVP_DigestFinal_ex(ctx_, md, &len) != 1) throw std::runtime_error("EVP_DigestFinal failed");
        static const char* hx = "0123456789abcdef";
        std::string out; out.reserve(len * 2);
        for (unsigned i = 0; i < len; ++i) { out.push_back(hx[md[i] >> 4]); out.push_back(hx[md[i] & 15]); }
        ok_ = false;
        return out;
    }
private:
    EVP_MD_CTX* ctx_ = nullptr;
    bool ok_ = false;
};

// ---- output file writer with section hashing ----
class PackWriter {
public:
    explicit PackWriter(const std::string& path, bool hash) : path_(path), do_hash_(hash) {
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd_ < 0) throw std::runtime_error("cannot create " + path + ": " + strerror(errno));
        buf_.resize(8ull << 20);
    }
    ~PackWriter() { if (fd_ >= 0) ::close(fd_); }
    uint64_t pos() const { return pos_; }
    void begin_section() {
        section_start_ = pos_;
        section_data_started_ = false;
        if (do_hash_) hasher_ = std::make_unique<Hasher>();
    }
    void end_section(Json& sec) {
        flush();
        sec["offset"] = (int64_t)section_start_;
        sec["size"] = (int64_t)(pos_ - section_start_);
        if (do_hash_) sec["sha256"] = hasher_->hex();
        hasher_.reset();
        section_data_started_ = false;
    }
    void pad_to(uint64_t a) {
        uint64_t target = align_up(pos_, a);
        if (target > pos_) {
            size_t n = (size_t)(target - pos_);
            static const uint8_t zeros[4096] = {0};
            while (n) {
                size_t k = std::min(n, sizeof(zeros));
                if (hasher_) write_bytes(zeros, k); // padding inside a section is part of its hash
                else write_raw(zeros, k);
                n -= k;
            }
        }
    }
    void write_bytes(const void* p, size_t n) {
        write_raw((const uint8_t*)p, n);
        if (hasher_) hasher_->update(p, n);
    }
    void write_zeros(size_t n) {
        static const uint8_t z[4096] = {0};
        while (n) { size_t k = std::min(n, sizeof(z)); write_bytes(z, k); n -= k; }
    }
    void flush() {
        if (buf_used_) {
            size_t off = 0;
            while (off < buf_used_) {
                ssize_t r = ::write(fd_, buf_.data() + off, buf_used_ - off);
                if (r < 0) { if (errno == EINTR) continue; throw std::runtime_error(std::string("write failed: ") + strerror(errno)); }
                off += (size_t)r;
            }
            buf_used_ = 0;
        }
    }
    void finish() {
        flush();
        if (::fsync(fd_) != 0) throw std::runtime_error(std::string("fsync failed: ") + strerror(errno));
        ::close(fd_); fd_ = -1;
    }
private:
    void write_raw(const uint8_t* p, size_t n) {
        pos_ += n;
        while (n) {
            size_t room = buf_.size() - buf_used_;
            size_t k = std::min(room, n);
            memcpy(buf_.data() + buf_used_, p, k);
            buf_used_ += k; p += k; n -= k;
            if (buf_used_ == buf_.size()) flush();
        }
    }
    std::string path_;
    bool do_hash_;
    int fd_ = -1;
    uint64_t pos_ = 0, section_start_ = 0;
    bool section_data_started_ = false;
    std::vector<uint8_t> buf_;
    size_t buf_used_ = 0;
    std::unique_ptr<Hasher> hasher_;
};

// ---- reader over multiple safetensors files ----
struct SourceSet {
    std::string model_dir;
    std::map<std::string, std::unique_ptr<SafetensorsFile>> files;
    std::map<std::string, std::string> tensor_file; // tensor name -> filename
    std::map<std::string, int> open_fds;

    void add_file(const std::string& path) {
        auto st = std::make_unique<SafetensorsFile>(path);
        std::string fn = fs::path(path).filename().string();
        for (auto& kv : st->tensors) tensor_file[kv.first] = fn;
        files[fn] = std::move(st);
    }
    const TensorEntry& entry(const std::string& name) const {
        auto it = tensor_file.find(name);
        if (it == tensor_file.end()) throw std::runtime_error("missing tensor " + name);
        return files.at(it->second)->tensors.at(name);
    }
    uint64_t abs_off(const std::string& name) const {
        auto it = tensor_file.find(name);
        if (it == tensor_file.end()) throw std::runtime_error("missing tensor " + name);
        auto& f = files.at(it->second);
        return f->abs_begin(f->tensors.at(name));
    }
    uint64_t nbytes(const std::string& name) const {
        auto it = tensor_file.find(name);
        if (it == tensor_file.end()) throw std::runtime_error("missing tensor " + name);
        auto& f = files.at(it->second);
        return f->nbytes(f->tensors.at(name));
    }
    ssize_t read_tensor(const std::string& name, void* out) const {
        auto it = tensor_file.find(name);
        if (it == tensor_file.end()) throw std::runtime_error("missing tensor " + name);
        auto& f = files.at(it->second);
        auto& e = f->tensors.at(name);
        return SafetensorsFile::pread_exact(open_fd(it->second), out, e.end - e.begin, f->abs_begin(e));
    }
    int open_fd(const std::string& fn) const {
        auto& cache = const_cast<std::map<std::string, int>&>(open_fds);
        auto it = cache.find(fn);
        if (it != cache.end()) return it->second;
        std::string p = files.at(fn)->path;
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open " + p + ": " + strerror(errno));
        cache[fn] = fd;
        return fd;
    }
    ssize_t read_tensor_chunk(const std::string& name, uint64_t chunk_off, void* out, size_t n) const {
        auto it = tensor_file.find(name);
        if (it == tensor_file.end()) throw std::runtime_error("missing tensor " + name);
        auto& f = files.at(it->second);
        auto& e = f->tensors.at(name);
        if (chunk_off + n > e.end - e.begin) throw std::runtime_error("chunk out of tensor " + name);
        return SafetensorsFile::pread_exact(open_fd(it->second), out, n, f->abs_begin(e) + chunk_off);
    }
};

// ---- classification ----
struct ExpertKey {
    int layer = -1, expert = -1;
    std::string proj; // gate_proj/up_proj/down_proj
    std::string part; // trellis/suh/svh/mul1
    bool operator<(const ExpertKey& o) const {
        if (layer != o.layer) return layer < o.layer;
        if (expert != o.expert) return expert < o.expert;
        if (proj != o.proj) return proj < o.proj;
        return part < o.part;
    }
};

static bool parse_expert_name(const std::string& name, ExpertKey& k) {
    // model.language_model.layers.<L>.mlp.experts.<E>.<proj>.<part>
    static const std::regex re(R"(^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(trellis|suh|svh|mul1)$)");
    std::smatch m;
    if (!std::regex_match(name, m, re)) return false;
    k.layer = std::stoi(m[1].str());
    k.expert = std::stoi(m[2].str());
    k.proj = m[3].str();
    k.part = m[4].str();
    return true;
}

static bool parse_ngram_shard(const std::string& name, int& shard) {
    static const std::regex re(R"(\.ngram_embedding\.shard_(\d+)\.trellis$)");
    std::smatch m;
    if (!std::regex_search(name, m, re)) return false;
    shard = std::stoi(m[1].str());
    return true;
}

// Expert record small-block layout offsets (all trellis arrays at 0, 524288, 1048576).
struct ExpertLayout {
    uint64_t gate_trellis = 0;
    uint64_t up_trellis = 524288;
    uint64_t down_trellis = 1048576;
    uint64_t gate_suh = kSmallBlockOff + 0;
    uint64_t gate_svh = kSmallBlockOff + 4096;
    uint64_t gate_mul1 = kSmallBlockOff + 5120;
    uint64_t up_suh = kSmallBlockOff + 5124;
    uint64_t up_svh = kSmallBlockOff + 9220;
    uint64_t up_mul1 = kSmallBlockOff + 10244;
    uint64_t down_suh = kSmallBlockOff + 10248;
    uint64_t down_svh = kSmallBlockOff + 11272;
    uint64_t down_mul1 = kSmallBlockOff + 15368;
    // end = 15372, pad to 16384
};

static ExpertLayout kLayout;

static void fill_expert_record(SourceSet& src, int layer, int expert, std::vector<uint8_t>& rec) {
    rec.assign(kExpertRecordSize, 0);
    auto copy_part = [&](const std::string& proj, const std::string& part, uint64_t dst_off) {
        std::string name = "model.language_model.layers." + std::to_string(layer) +
                           ".mlp.experts." + std::to_string(expert) + "." + proj + "." + part;
        uint64_t n = src.nbytes(name);
        uint64_t expect = 0;
        if (part == "trellis") expect = 524288;
        else if (part == "mul1") expect = 4;
        else if (part == "suh") expect = (proj == "down_proj") ? 1024 : 4096;
        else if (part == "svh") expect = (proj == "down_proj") ? 4096 : 1024;
        if (n != expect) throw std::runtime_error("unexpected tensor size " + name + " got " + std::to_string(n) + " expect " + std::to_string(expect));
        if (dst_off + n > kExpertRecordSize) throw std::runtime_error("expert record overflow " + name);
        ssize_t r = src.read_tensor(name, rec.data() + dst_off);
        if (r != (ssize_t)n) throw std::runtime_error("short read " + name);
    };
    copy_part("gate_proj", "trellis", kLayout.gate_trellis);
    copy_part("up_proj", "trellis", kLayout.up_trellis);
    copy_part("down_proj", "trellis", kLayout.down_trellis);
    copy_part("gate_proj", "suh", kLayout.gate_suh);
    copy_part("gate_proj", "svh", kLayout.gate_svh);
    copy_part("gate_proj", "mul1", kLayout.gate_mul1);
    copy_part("up_proj", "suh", kLayout.up_suh);
    copy_part("up_proj", "svh", kLayout.up_svh);
    copy_part("up_proj", "mul1", kLayout.up_mul1);
    copy_part("down_proj", "suh", kLayout.down_suh);
    copy_part("down_proj", "svh", kLayout.down_svh);
    copy_part("down_proj", "mul1", kLayout.down_mul1);
}

static Json tensor_meta(const SourceSet& src, const std::string& name, uint64_t abs_offset) {
    auto& e = src.entry(name);
    Json t = Json::object();
    t["dtype"] = e.dtype;
    Json sh = Json::array();
    for (auto d : e.shape) sh.push(d);
    t["shape"] = sh;
    t["offset"] = (int64_t)abs_offset;
    t["size"] = (int64_t)src.nbytes(name);
    return t;
}

static void write_raw_section(PackWriter& w, SourceSet& src, Json& out, const std::vector<std::string>& names,
                              uint64_t &next_off) {
    w.pad_to(kAlign);
    uint64_t sec_off = w.pos();
    w.begin_section();
    Json tensors = Json::object();
    std::vector<uint8_t> buf(8ull << 20);
    for (const auto& name : names) {
        w.pad_to(kAlign);
        uint64_t off = w.pos();
        uint64_t n = src.nbytes(name);
        uint64_t done = 0;
        while (done < n) {
            size_t k = (size_t)std::min<uint64_t>(buf.size(), n - done);
            ssize_t r = src.read_tensor_chunk(name, done, buf.data(), k);
            if (r != (ssize_t)k) throw std::runtime_error("short read chunk " + name);
            w.write_bytes(buf.data(), k);
            done += k;
        }
        tensors[name] = tensor_meta(src, name, off);
    }
    w.end_section(out);
    out["tensors"] = tensors;
    (void)sec_off;
    next_off = w.pos();
}

struct PackOptions { bool do_hash = true; bool verbose = true; };

static void do_pack(const std::string& model_dir, const std::string& out_dir, const PackOptions& opt) {
    auto t_start = std::chrono::steady_clock::now();
    SourceSet src; src.model_dir = model_dir;
    // Load model shards from index
    std::string index_path = (fs::path(model_dir) / "model.safetensors.index.json").string();
    std::ifstream idxf(index_path);
    if (!idxf) die("cannot open " + index_path);
    std::string idx_txt((std::istreambuf_iterator<char>(idxf)), std::istreambuf_iterator<char>());
    Json idx = Json::parse(idx_txt);
    std::set<std::string> shard_files;
    for (auto& kv : idx.at("weight_map").obj) shard_files.insert(kv.second.as_string());
    for (auto& f : shard_files) src.add_file((fs::path(model_dir) / f).string());
    // ngram file (separate)
    std::string ngram_path = (fs::path(model_dir) / "ngram_embedding.safetensors").string();
    bool has_ngram = fs::exists(ngram_path);
    if (has_ngram) src.add_file(ngram_path);

    // classify all tensors
    std::vector<std::string> dense_names, lm_names, mtp_names, vision_names, aux_names, embed_names;
    std::map<std::pair<int,int>, std::map<std::pair<std::string,std::string>, std::string>> expert_parts;
    std::map<int, std::string> ple_shards;
    std::set<int> layers; int max_expert = -1;

    // model shards tensors (from weight_map keys; also validate all tensors in files belong)
    for (auto& kv : idx.at("weight_map").obj) {
        const std::string& name = kv.first;
        ExpertKey ek;
        if (parse_expert_name(name, ek)) {
            expert_parts[{ek.layer, ek.expert}][{ek.proj, ek.part}] = name;
            layers.insert(ek.layer);
            if (ek.expert > max_expert) max_expert = ek.expert;
        } else if (name == "model.language_model.embed_tokens.weight") {
            embed_names.push_back(name);
        } else if (name.rfind("lm_head.", 0) == 0) {
            lm_names.push_back(name);
        } else if (name.rfind("mtp.", 0) == 0) {
            mtp_names.push_back(name);
        } else if (name.rfind("model.visual.", 0) == 0) {
            vision_names.push_back(name);
        } else {
            dense_names.push_back(name);
        }
    }
    if (has_ngram) {
        for (auto& kv : src.files["ngram_embedding.safetensors"]->tensors) {
            int shard = -1;
            if (parse_ngram_shard(kv.first, shard)) ple_shards[shard] = kv.first;
            else aux_names.push_back(kv.first);
        }
    }
    int n_layers = layers.empty() ? 0 : (*layers.rbegin() + 1);
    int n_experts = max_expert + 1;
    if (opt.verbose) {
        printf("classify: dense=%zu lm_head=%zu embed=%zu mtp=%zu vision=%zu ple_aux=%zu ple_shards=%zu expert_records=%zu layers=%d experts/layer=%d\n",
               dense_names.size(), lm_names.size(), embed_names.size(), mtp_names.size(), vision_names.size(),
               aux_names.size(), ple_shards.size(), expert_parts.size(), n_layers, n_experts);
    }
    // Validate every expected expert part exists
    for (int l = 0; l < n_layers; ++l) {
        for (int e = 0; e < n_experts; ++e) {
            auto it = expert_parts.find({l, e});
            if (it == expert_parts.end()) die("missing expert " + std::to_string(l) + "/" + std::to_string(e));
            for (const char* proj : {"gate_proj", "up_proj", "down_proj"})
                for (const char* part : {"trellis", "suh", "svh", "mul1"})
                    if (!it->second.count({proj, part}))
                        die("missing expert part " + std::to_string(l) + "/" + std::to_string(e) + "/" + proj + "/" + part);
        }
    }

    // PLE parameters from shard
    uint64_t ple_rows = 0, ple_row_bytes = 66, ple_pages_per_shard = 0, ple_nshards = ple_shards.size();
    if (!ple_shards.empty()) {
        auto& e = src.entry(ple_shards.begin()->second);
        if (e.shape.size() != 2) die("bad PLE shard shape");
        ple_rows = (uint64_t)e.shape[0];
        if ((uint64_t)e.shape[1] * 2 != 66) die("unexpected PLE row bytes");
        if (src.nbytes(ple_shards.begin()->second) != ple_rows * 66) die("bad PLE shard bytes");
        for (auto& kv : ple_shards) if (src.nbytes(kv.second) != ple_rows * 66) die("PLE shard size mismatch");
        ple_pages_per_shard = (ple_rows + 62 - 1) / 62;
    }

    fs::create_directories(out_dir);
    std::string pack_path = (fs::path(out_dir) / "model.xxq").string();
    PackWriter w(pack_path, opt.do_hash);

    // Reserve file header: 8 magic + 4 version + 4 header_bytes + 8 manifest_len = 24 bytes; pad to 4096.
    {
        uint8_t hdr[4096] = {0};
        memcpy(hdr, kMagic, 8);
        memcpy(hdr + 8, &kVersion, 4);
        // header_bytes/manifest_len filled after sections? We need them before writing sections; can't know manifest length before writing.
        // Strategy: write placeholder 4096, write sections + manifest at end? Simpler: put manifest at END of file and header points to it.
        // But we've already designed manifest offsets absolute; append manifest at end, update header at finish.
        // We'll write a 4096-byte placeholder header now.
        w.write_bytes(hdr, sizeof(hdr));
    }
    // sections written sequentially; header placeholder stays; manifest appended at end (aligned), header patched at end.
    Json manifest = Json::object();
    manifest["format"] = "xxq-pack";
    manifest["version"] = (int64_t)kVersion;
    manifest["source_model_dir"] = fs::absolute(model_dir).string();
    manifest["align"] = (int64_t)kAlign;
    // copy selected config/quant info
    auto read_json_file = [&](const std::string& name) -> Json {
        std::ifstream f(fs::path(model_dir) / name);
        if (!f) return Json::object();
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        return Json::parse(s);
    };
    Json cfg = read_json_file("config.json");
    Json qc = read_json_file("quantization_config.json");
    if (!cfg.is_null() && cfg.is_object()) manifest["config"] = cfg;
    if (qc.contains("bits")) manifest["quant"] = Json::object();
    if (qc.contains("bits")) {
        manifest["quant"]["bits"] = qc.at("bits");
        if (qc.contains("head_bits")) manifest["quant"]["head_bits"] = qc.at("head_bits");
        if (qc.contains("mtp_bits")) manifest["quant"]["mtp_bits"] = qc.at("mtp_bits");
        if (qc.contains("codebook")) manifest["quant"]["codebook"] = qc.at("codebook");
    }
    manifest["source_bytes"] = (int64_t)(file_size_of(pack_path)); // placeholder overwritten later? use actual model sum below
    uint64_t src_bytes = 0;
    for (auto& kv : src.files) src_bytes += kv.second->file_size;
    manifest["source_bytes"] = (int64_t)src_bytes;

    Json sections = Json::object();

    // --- dense ---
    {
        Json sec = Json::object();
        uint64_t dummy = 0;
        std::sort(dense_names.begin(), dense_names.end());
        write_raw_section(w, src, sec, dense_names, dummy);
        sections["dense"] = sec;
        if (opt.verbose) printf("wrote dense: %s bytes=%lld\n", sec.at("sha256").is_string() ? "hashed" : "nohash", (long long)sec.at("size").as_int());
    }
    // --- embed ---
    {
        Json sec = Json::object(); uint64_t dummy = 0;
        write_raw_section(w, src, sec, embed_names, dummy);
        sec["row_bytes"] = 4096;
        sections["embed"] = sec;
        if (opt.verbose) printf("wrote embed: bytes=%lld\n", (long long)sec.at("size").as_int());
    }
    // --- lm_head ---
    {
        Json sec = Json::object(); uint64_t dummy = 0;
        std::sort(lm_names.begin(), lm_names.end());
        write_raw_section(w, src, sec, lm_names, dummy);
        sections["lm_head"] = sec;
        if (opt.verbose) printf("wrote lm_head: bytes=%lld\n", (long long)sec.at("size").as_int());
    }
    // --- experts ---
    {
        w.pad_to(kAlign);
        uint64_t sec_off = w.pos();
        w.begin_section();
        Json sec = Json::object();
        std::vector<uint8_t> rec;
        rec.reserve(kExpertRecordSize);
        uint64_t nwritten = 0;
        for (int l = 0; l < n_layers; ++l) {
            for (int e = 0; e < n_experts; ++e) {
                fill_expert_record(src, l, e, rec);
                w.write_bytes(rec.data(), rec.size());
                nwritten++;
            }
        }
        w.end_section(sec);
        sec["n_layers"] = n_layers;
        sec["n_experts"] = n_experts;
        sec["record_size"] = (int64_t)kExpertRecordSize;
        Json layout = Json::object();
        layout["gate_trellis"] = (int64_t)kLayout.gate_trellis;
        layout["up_trellis"] = (int64_t)kLayout.up_trellis;
        layout["down_trellis"] = (int64_t)kLayout.down_trellis;
        layout["gate_suh"] = (int64_t)kLayout.gate_suh;
        layout["gate_svh"] = (int64_t)kLayout.gate_svh;
        layout["gate_mul1"] = (int64_t)kLayout.gate_mul1;
        layout["up_suh"] = (int64_t)kLayout.up_suh;
        layout["up_svh"] = (int64_t)kLayout.up_svh;
        layout["up_mul1"] = (int64_t)kLayout.up_mul1;
        layout["down_suh"] = (int64_t)kLayout.down_suh;
        layout["down_svh"] = (int64_t)kLayout.down_svh;
        layout["down_mul1"] = (int64_t)kLayout.down_mul1;
        sec["layout"] = layout;
        sections["experts"] = sec;
        (void)sec_off;
        if (opt.verbose) printf("wrote experts: %llu records bytes=%lld\n", (unsigned long long)nwritten, (long long)sec.at("size").as_int());
    }
    // --- PLE aux + pages ---
    if (!ple_shards.empty()) {
        {
            Json sec = Json::object(); uint64_t dummy = 0;
            std::sort(aux_names.begin(), aux_names.end());
            write_raw_section(w, src, sec, aux_names, dummy);
            sections["ple_aux"] = sec;
        }
        {
            w.pad_to(kAlign);
            w.begin_section();
            Json sec = Json::object();
            std::vector<uint8_t> shard_buf, page(4096);
            const std::string& ng_file = "ngram_embedding.safetensors";
            auto& ng = *src.files.at(ng_file);
            int fd = src.open_fd(ng_file);
            uint64_t pages_total = 0;
            for (int s = 0; s < (int)ple_nshards; ++s) {
                auto it = ple_shards.find(s);
                if (it == ple_shards.end()) die("missing PLE shard " + std::to_string(s));
                auto& e = ng.tensors.at(it->second);
                shard_buf.resize(e.end - e.begin);
                ssize_t r = SafetensorsFile::pread_exact(fd, shard_buf.data(), shard_buf.size(), ng.abs_begin(e));
                if (r != (ssize_t)shard_buf.size()) die("short PLE shard read");
                for (uint64_t p = 0; p < ple_pages_per_shard; ++p) {
                    uint64_t row0 = p * 62;
                    uint64_t nrows = std::min<uint64_t>(62, ple_rows - row0);
                    page.assign(4096, 0);
                    if (nrows > 0) memcpy(page.data(), shard_buf.data() + row0 * 66, nrows * 66);
                    w.write_bytes(page.data(), 4096);
                    pages_total++;
                }
            }
            w.end_section(sec);
            sec["rows_per_page"] = 62;
            sec["row_bytes"] = 66;
            sec["page_bytes"] = 4096;
            sec["n_shards"] = (int64_t)ple_nshards;
            sec["rows_per_shard"] = (int64_t)ple_rows;
            sec["pages_per_shard"] = (int64_t)ple_pages_per_shard;
            sec["pages_total"] = (int64_t)pages_total;
            sections["ple_pages"] = sec;
            if (opt.verbose) printf("wrote ple_pages: %lld pages bytes=%lld\n", (long long)pages_total, (long long)sec.at("size").as_int());
        }
    }
    // --- mtp / vision raw sections (lazy) ---
    for (const char* secname : {"mtp", "vision"}) {
        Json sec = Json::object(); uint64_t dummy = 0;
        auto& names = std::string(secname) == "mtp" ? mtp_names : vision_names;
        std::sort(names.begin(), names.end());
        if (names.empty()) continue;
        write_raw_section(w, src, sec, names, dummy);
        sections[secname] = sec;
        if (opt.verbose) printf("wrote %s: bytes=%lld tensors=%zu\n", secname, (long long)sec.at("size").as_int(), names.size());
    }
    (void)src_bytes;
    manifest["sections"] = sections;

    // Append manifest JSON aligned, then patch file header.
    w.pad_to(kAlign);
    uint64_t manifest_off = w.pos();
    std::string manifest_txt = manifest.dump(2);
    w.write_bytes(manifest_txt.data(), manifest_txt.size());
    uint64_t total_size = w.pos();
    // patch header fields
    w.flush();
    // Need direct pwrite on fd; PackWriter hides fd, reopen path or add patch method. Use separate fd.
    w.finish();
    {
        uint64_t header_bytes = 24; // header placed in reserved 4096 at start; manifest appended at end
        uint32_t version = kVersion;
        uint64_t mlen = manifest_txt.size();
        uint64_t moff = manifest_off;
        int fd = ::open(pack_path.c_str(), O_RDWR);
        if (fd < 0) die("reopen pack failed");
        uint64_t hsz = kAlign; // data starts at 4096
        if (::pwrite(fd, &version, 4, 8) != 4) die("header patch version");
        if (::pwrite(fd, &hsz, 8, 12) != 8) die("header patch hsz"); // use 8 bytes; unaligned fine
        if (::pwrite(fd, &mlen, 8, 20) != 8) die("header patch mlen");
        if (::pwrite(fd, &moff, 8, 28) != 8) die("header patch moff");
        if (::pwrite(fd, &total_size, 8, 36) != 8) die("header patch total");
        ::fsync(fd); ::close(fd);
    }
    // update manifest with manifest_offset/total? Already have sections; external manifest copy gets same JSON but maybe include file info.
    {
        Json m2 = manifest;
        m2["manifest_offset"] = (int64_t)manifest_off;
        m2["manifest_size"] = (int64_t)manifest_txt.size();
        m2["total_size"] = (int64_t)total_size;
        m2["data_offset"] = (int64_t)kAlign;
        m2["pack_path"] = "model.xxq";
        std::ofstream mf(fs::path(out_dir) / "manifest.json");
        mf << m2.dump(2) << "\n";
    }
    // free fds in src
    for (auto& kv : src.open_fds) if (kv.second >= 0) ::close(kv.second);
    auto t_end = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t_end - t_start).count();
    printf("packed %s -> %s (%llu bytes, %.1f s, %.2f GB/s)\n", model_dir.c_str(), pack_path.c_str(),
           (unsigned long long)total_size, sec, total_size / sec / 1e9);
}

static void do_inspect(const std::string& model_dir) {
    SourceSet src;
    std::string index_path = (fs::path(model_dir) / "model.safetensors.index.json").string();
    std::ifstream idxf(index_path);
    if (!idxf) die("cannot open " + index_path);
    std::string txt((std::istreambuf_iterator<char>(idxf)), std::istreambuf_iterator<char>());
    Json idx = Json::parse(txt);
    std::set<std::string> shard_files;
    for (auto& kv : idx.at("weight_map").obj) shard_files.insert(kv.second.as_string());
    uint64_t model_bytes = 0;
    for (auto& f : shard_files) { std::string p = (fs::path(model_dir) / f).string(); src.add_file(p); model_bytes += file_size_of(p); }
    std::string ngram_path = (fs::path(model_dir) / "ngram_embedding.safetensors").string();
    uint64_t ngram_bytes = 0; bool has_ngram = fs::exists(ngram_path);
    if (has_ngram) { src.add_file(ngram_path); ngram_bytes = file_size_of(ngram_path); }
    std::map<std::pair<int,int>, int> experts; std::set<int> layers;
    std::vector<std::string> dense, lm, mtp, vision, chunks; int ple_shards = 0;
    uint64_t ple_rows = 0, ple_row_bytes = 0;
    for (auto& kv : idx.at("weight_map").obj) {
        const std::string& n = kv.first; ExpertKey ek;
        if (parse_expert_name(n, ek)) { experts[{ek.layer, ek.expert}]++; layers.insert(ek.layer); }
        else if (n.rfind("mtp.",0)==0) mtp.push_back(n);
        else if (n.rfind("model.visual.",0)==0) vision.push_back(n);
        else if (n.rfind("lm_head.",0)==0) lm.push_back(n);
        else if (n == "model.language_model.embed_tokens.weight") chunks.push_back("embed");
        else dense.push_back(n);
    }
    if (has_ngram) {
        for (auto& kv : src.files["ngram_embedding.safetensors"]->tensors) {
            int s; if (parse_ngram_shard(kv.first, s)) {
                ple_shards++; if (ple_rows == 0) { ple_rows = kv.second.shape[0]; ple_row_bytes = src.nbytes(kv.first) / std::max<uint64_t>(1, ple_rows); }
            }
        }
    }
    auto read_q = [&](const char* name) -> Json {
        std::ifstream f(fs::path(model_dir) / name);
        if (!f) return Json::object();
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        return Json::parse(s);
    };
    Json qc = read_q("quantization_config.json");
    printf("model_dir: %s\n", model_dir.c_str());
    printf("quant: bits=%s head_bits=%s mtp_bits=%s codebook=%s\n",
           qc.contains("bits") ? qc.at("bits").dump().c_str() : "?",
           qc.contains("head_bits") ? qc.at("head_bits").dump().c_str() : "?",
           qc.contains("mtp_bits") ? qc.at("mtp_bits").dump().c_str() : "?",
           qc.contains("codebook") ? qc.at("codebook").dump().c_str() : "?");
    printf("model_files=%zu bytes=%llu (%.3f GB / %.3f GiB)\n", shard_files.size(), (unsigned long long)model_bytes, model_bytes/1e9, model_bytes/1073741824.0);
    printf("ngram_bytes=%llu (%.3f GB / %.3f GiB) shards=%d rows=%llu row_bytes=%llu\n",
           (unsigned long long)ngram_bytes, ngram_bytes/1e9, ngram_bytes/1073741824.0, ple_shards,
           (unsigned long long)ple_rows, (unsigned long long)ple_row_bytes);
    printf("total_bytes=%llu (%.3f GB / %.3f GiB)\n", (unsigned long long)(model_bytes+ngram_bytes),
           (model_bytes+ngram_bytes)/1e9, (model_bytes+ngram_bytes)/1073741824.0);
    printf("experts=%zu layers=%zu dense_tensors=%zu lm_head_tensors=%zu mtp_tensors=%zu vision_tensors=%zu\n",
           experts.size(), layers.size(), dense.size(), lm.size(), mtp.size(), vision.size());
    printf("expert_record_bytes_raw=1588236 padded_4k=%llu\n", (unsigned long long)kExpertRecordSize);
    bool all_ok = true;
    for (auto& kv : src.files) for (auto& t : kv.second->tensors)
        if (kv.second->nbytes(t.second) != (uint64_t)(kv.second->file_size >= kv.second->payload_offset ? 0 : 0)) {}
    (void)all_ok;
}

static void do_verify(const std::string& pack_dir) {
    std::string mp = (fs::path(pack_dir) / "manifest.json").string();
    std::ifstream f(mp);
    if (!f) die("cannot open " + mp + " (verify currently uses external manifest.json)");
    std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Json m = Json::parse(txt);
    std::string pp = (fs::path(pack_dir) / "model.xxq").string();
    uint64_t fsz = file_size_of(pp);
    printf("pack: %s size=%llu manifest_total=%lld\n", pp.c_str(), (unsigned long long)fsz, (long long)m.at("total_size").as_int());
    if ((uint64_t)m.at("total_size").as_int() != fsz) die("size mismatch");
    if (m.contains("sections")) {
        for (auto& kv : m.at("sections").obj) {
            auto& sec = kv.second;
            uint64_t off = (uint64_t)sec.at("offset").as_int();
            uint64_t sz = (uint64_t)sec.at("size").as_int();
            if (off + sz > fsz) die("section out of bounds: " + kv.first);
            printf("section %-10s off=%-12llu size=%-12llu\n", kv.first.c_str(), (unsigned long long)off, (unsigned long long)sz);
        }
    }
    printf("verify basic structure: OK\n");
}

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            fprintf(stderr, "usage:\n  xxq-pack inspect <model_dir>\n  xxq-pack pack <model_dir> <out_dir> [--no-hash]\n  xxq-pack verify <pack_dir>\n");
            return 2;
        }
        std::string cmd = argv[1];
        if (cmd == "inspect") { do_inspect(argv[2]); return 0; }
        if (cmd == "pack") {
            if (argc < 4) { fprintf(stderr, "pack needs <model_dir> <out_dir>\n"); return 2; }
            PackOptions opt; for (int i = 4; i < argc; ++i) if (std::string(argv[i]) == "--no-hash") opt.do_hash = false;
            do_pack(argv[2], argv[3], opt); return 0;
        }
        if (cmd == "verify") { do_verify(argv[2]); return 0; }
        die("unknown command " + cmd);
    } catch (const std::exception& e) {
        fprintf(stderr, "xxq-pack: exception: %s\n", e.what());
        return 1;
    }
}
