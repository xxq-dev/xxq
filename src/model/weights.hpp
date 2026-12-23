// Model weight addressing and raw tensor loading for the packed xxq checkpoint.
#pragma once
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "../loader/xxq_model.hpp"
#include "../quant/exl3.hpp"
#include "../quant/fp16.hpp"
#include "config.hpp"

namespace xxq {

struct PackFile {
    int fd = -1;
    std::string path;
    uint64_t size = 0;
    void open(const std::string& p) {
        close();
        path = p;
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open pack failed: " + p + ": " + strerror(errno));
        struct stat st{};
        if (fstat(fd, &st) != 0) { close(); throw std::runtime_error("stat pack failed"); }
        size = (uint64_t)st.st_size;
    }
    void close() { if (fd >= 0) { ::close(fd); fd = -1; } }
    ~PackFile() { close(); }
    void pread(void* dst, size_t n, uint64_t off) const {
        if (off + n > size) throw std::runtime_error("pack pread out of range");
        size_t got = 0;
        while (got < n) {
            ssize_t r = ::pread(fd, (char*)dst + got, n - got, (off_t)(off + got));
            if (r < 0) { if (errno == EINTR) continue; throw std::runtime_error(std::string("pack pread failed: ") + strerror(errno)); }
            if (r == 0) throw std::runtime_error("unexpected EOF in pack");
            got += (size_t)r;
        }
    }
    std::vector<uint8_t> read(uint64_t off, size_t n) const {
        std::vector<uint8_t> b(n);
        if (n) pread(b.data(), n, off);
        return b;
    }
};

struct TensorRef {
    bool valid = false;
    std::string section;
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint64_t numel() const {
        uint64_t n = 1;
        for (auto d : shape) n *= (uint64_t)d;
        return shape.empty() ? 0 : n;
    }
};

struct Exl3Ref {
    bool valid = false;
    uint64_t trellis_off = 0, suh_off = 0, svh_off = 0;
    int kt = 0, nt = 0, words16 = 0, k2 = 0;
    int n_in = 0, n_out = 0;
    size_t trellis_bytes() const { return (size_t)kt * nt * words16 * 2; }
    size_t suh_bytes() const { return (size_t)n_in * 2; }
    size_t svh_bytes() const { return (size_t)n_out * 2; }
};

struct HCWeights {
    TensorRef hc_norm, down, up, inject;
    bool use_combine = true;
};

struct GdnWeights {
    Exl3Ref in_qkv, in_z, out_proj;
    TensorRef in_b, in_a, a_log, dt_bias, conv1d, norm;
};

struct QsaWeights {
    Exl3Ref q_proj, k_proj, v_proj, o_proj;
    TensorRef q_norm, k_norm;
    Exl3Ref index_qk;
    TensorRef q_layernorm, k_layernorm;
};

struct SharedMlpWeights {
    Exl3Ref gate, up, down;
};

struct MoeWeights {
    TensorRef gate;         // router [n_experts, H] F16
    TensorRef shared_gate;  // [1, H] F16
    SharedMlpWeights shared;
};

struct LayerWeights {
    std::string prefix;
    bool is_mtp = false;
    int layer_idx = -1;
    bool is_full = false;
    HCWeights attn_hc, mlp_hc;
    GdnWeights gdn;
    QsaWeights qsa;
    MoeWeights moe;
};

struct PleAux {
    std::vector<uint16_t> head_bias; // [16, 128] fp16 raw bits
    std::vector<int64_t> head_offsets;
    std::vector<int64_t> head_vocab_sizes;
    std::vector<int64_t> layer_multipliers;
    int num_heads = 16;
    int head_dim = 128;
};

struct PleWeights {
    TensorRef key_proj;    // [H*hc, ple_dim] F16 (checkpoint storage, out/in)
    TensorRef value_proj;  // [H, ple_dim] F16
    TensorRef conv1d;      // [H*hc, 1, 4] F16
    TensorRef norm_key, norm_query, norm_conv; // [H*hc] / [H] BF16
    PleAux aux;
};

struct MtpWeights {
    TensorRef pre_fc_norm_hidden;    // [H*hc] F16
    TensorRef pre_fc_norm_embedding; // [H] BF16
    Exl3Ref fc_hidden;               // [H*hc] -> [H]
    Exl3Ref fc_embedding;            // [H] -> [H]
    HCWeights mixer;                 // use_combine = false
    LayerWeights layer;
    bool present = false;
};

class ModelWeights {
public:
    XxqModel pack;
    PackFile file;
    ModelConfig cfg;
    TensorRef embed;
    HCWeights mixer;
    Exl3Ref lm_head;
    std::vector<LayerWeights> layers;
    bool has_ple = false;
    PleWeights ple;
    MtpWeights mtp;

    void open(const std::string& pack_dir) {
        pack.open(pack_dir);
        file.open(pack.pack_path);
        cfg = ModelConfig::from_manifest(pack.manifest);
        embed = resolve("embed", "model.language_model.embed_tokens.weight");
        mixer = load_hc("model.language_model.hyper_connection_mixer", false);
        lm_head = load_exl3("lm_head", "lm_head");
        layers.resize(cfg.num_hidden_layers);
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            std::string prefix = "model.language_model.layers." + std::to_string(i);
            layers[i] = load_layer(prefix, "dense", i, false, pack.manifest.contains("config"));
        }
        if (cfg.has_ple) {
            has_ple = true;
            std::string p = "model.language_model.layers.1.ple";
            ple.key_proj = resolve("dense", p + ".key_proj.weight");
            ple.value_proj = resolve("dense", p + ".value_proj.weight");
            ple.conv1d = resolve("dense", p + ".conv1d.weight");
            ple.norm_key = resolve("dense", p + ".norm_key.weight");
            ple.norm_query = resolve("dense", p + ".norm_query.weight");
            ple.norm_conv = resolve("dense", p + ".norm_conv.weight");
            std::string np = p + ".ple_embedding.ngram_embedding.";
            ple.aux.head_bias = read_u16(resolve("ple_aux", np + "head_bias"));
            read_i64(resolve("ple_aux", np + "head_offsets"), ple.aux.head_offsets);
            read_i64(resolve("ple_aux", np + "head_vocab_sizes"), ple.aux.head_vocab_sizes);
            read_i64(resolve("ple_aux", np + "layer_multipliers"), ple.aux.layer_multipliers);
            ple.aux.num_heads = (int)ple.aux.head_vocab_sizes.size();
            ple.aux.head_dim = cfg.ple_embed_dim / ple.aux.num_heads;
        }
        if (pack.has_section("mtp") && cfg.mtp_num_hidden_layers > 0) {
            mtp.present = true;
            mtp.pre_fc_norm_hidden = resolve("mtp", "mtp.pre_fc_norm_hidden.weight");
            mtp.pre_fc_norm_embedding = resolve("mtp", "mtp.pre_fc_norm_embedding.weight");
            mtp.fc_hidden = load_exl3("mtp", "mtp.fc_hidden");
            mtp.fc_embedding = load_exl3("mtp", "mtp.fc_embedding");
            mtp.mixer = load_hc("mtp.hyper_connection_mixer", false);
            mtp.layer = load_layer("mtp.layers.0", "mtp", 0, true, true);
        }
    }

    TensorRef resolve(const std::string& section, const std::string& name) const {
        TensorRef r;
        const PackSection& s = pack.section(section);
        auto it = s.tensors.find(name);
        if (it == s.tensors.end()) return r;
        r.valid = true; r.section = section; r.name = name; r.dtype = it->second.dtype;
        r.shape = it->second.shape; r.offset = it->second.offset; r.size = it->second.size;
        return r;
    }

    Exl3Ref load_exl3(const std::string& section, const std::string& prefix) const {
        Exl3Ref r;
        TensorRef tr = resolve(section, prefix + ".trellis");
        TensorRef su = resolve(section, prefix + ".suh");
        TensorRef sv = resolve(section, prefix + ".svh");
        if (!tr.valid || !su.valid || !sv.valid) return r;
        if (tr.shape.size() != 3) throw std::runtime_error("bad exl3 trellis shape: " + prefix);
        r.kt = (int)tr.shape[0]; r.nt = (int)tr.shape[1]; r.words16 = (int)tr.shape[2];
        r.k2 = exl3::k2_from_words(r.words16);
        if (!r.k2) throw std::runtime_error("unsupported EXL3 K for " + prefix);
        r.n_in = r.kt * 16; r.n_out = r.nt * 16;
        if ((int)su.shape[0] != r.n_in || (int)sv.shape[0] != r.n_out)
            throw std::runtime_error("exl3 scale length mismatch: " + prefix);
        r.trellis_off = tr.offset; r.suh_off = su.offset; r.svh_off = sv.offset;
        r.valid = true;
        return r;
    }

    Exl3Ref expert_exl3(int layer, int expert, const std::string& proj) const {
        const LayerWeights& lw = layers[layer];
        if (!lw.is_mtp) {
            Exl3Ref r;
            r.valid = true;
            // all main-checkpoint experts are 4-bit (words16 = 64): gate/up [H,interm], down [interm,H]
            int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
            r.words16 = 64; r.k2 = 8;
            if (proj == "gate" || proj == "up") {
                r.n_in = H; r.n_out = I;
            } else {
                r.n_in = I; r.n_out = H;
            }
            r.kt = r.n_in / 16; r.nt = r.n_out / 16;
            uint64_t base = pack.expert_offset(layer, expert);
            if (proj == "gate") {
                r.trellis_off = base + pack.layout.gate_trellis;
                r.suh_off = base + pack.layout.gate_suh;
                r.svh_off = base + pack.layout.gate_svh;
            } else if (proj == "up") {
                r.trellis_off = base + pack.layout.up_trellis;
                r.suh_off = base + pack.layout.up_suh;
                r.svh_off = base + pack.layout.up_svh;
            } else {
                r.trellis_off = base + pack.layout.down_trellis;
                r.suh_off = base + pack.layout.down_suh;
                r.svh_off = base + pack.layout.down_svh;
            }
            return r;
        }
        std::string pre = "mtp.layers.0.mlp.experts." + std::to_string(expert) + "." + proj + "_proj";
        return load_exl3("mtp", pre);
    }

    Exl3Ref mtp_expert_exl3(int expert, const std::string& proj) const {
        std::string pre = "mtp.layers.0.mlp.experts." + std::to_string(expert) + "." + proj + "_proj";
        return load_exl3("mtp", pre);
    }

    void read_bytes_into(const TensorRef& t, std::vector<uint8_t>& out) const {
        if (!t.valid) throw std::runtime_error("missing tensor for raw read");
        out.resize(t.size);
        file.pread(out.data(), t.size, t.offset);
    }
    void read_i64(const TensorRef& t, std::vector<int64_t>& out) const {
        if (!t.valid) throw std::runtime_error("missing i64 tensor");
        if (t.size % 8) throw std::runtime_error("bad i64 tensor size");
        out.resize(t.size / 8);
        file.pread(out.data(), t.size, t.offset);
    }
    std::vector<uint16_t> read_u16(const TensorRef& t, uint64_t count = 0) const {
        if (!t.valid) throw std::runtime_error("missing u16 tensor");
        uint64_t n = count ? count : t.size / 2;
        if (n * 2 > t.size) throw std::runtime_error("u16 read past tensor");
        std::vector<uint16_t> v(n);
        file.pread(v.data(), n * 2, t.offset);
        return v;
    }
    std::vector<float> read_f16_f32(const TensorRef& t, uint64_t count = 0) const {
        auto u = read_u16(t, count);
        std::vector<float> v(u.size());
        for (size_t i = 0; i < u.size(); ++i) v[i] = f16_to_f32(u[i]);
        return v;
    }
    // Reads F16 or BF16 tensor as fp32.
    std::vector<float> read_half_f32(const TensorRef& t, uint64_t count = 0) const {
        if (!t.valid) throw std::runtime_error("missing half tensor");
        uint64_t n = count ? count : t.size / 2;
        std::vector<uint16_t> u(n);
        file.pread(u.data(), n * 2, t.offset);
        std::vector<float> v(n);
        if (t.dtype == "BF16") for (size_t i = 0; i < n; ++i) v[i] = bf16_to_f32(u[i]);
        else for (size_t i = 0; i < n; ++i) v[i] = f16_to_f32(u[i]);
        return v;
    }
    std::vector<float> read_f32(const TensorRef& t) const {
        if (!t.valid) throw std::runtime_error("missing f32 tensor");
        std::vector<float> v(t.size / 4);
        file.pread(v.data(), t.size, t.offset);
        return v;
    }

    // Decode an EXL3 matrix to original-basis fp32 weights Wt[n_out][n_in].
    std::vector<float> dequant(const Exl3Ref& r) const {
        if (!r.valid) throw std::runtime_error("invalid exl3 ref");
        auto tr = file.read(r.trellis_off, r.trellis_bytes());
        auto su = file.read(r.suh_off, r.suh_bytes());
        auto sv = file.read(r.svh_off, r.svh_bytes());
        std::vector<float> w((size_t)r.n_in * r.n_out);
        exl3::dequant_weight((const uint16_t*)tr.data(), (const uint16_t*)su.data(), (const uint16_t*)sv.data(),
                             r.n_in, r.n_out, r.k2, w.data());
        return w;
    }

    std::vector<float> embed_row(int64_t token) const {
        if (!embed.valid) throw std::runtime_error("missing embed tensor");
        if (token < 0 || token >= embed.shape[0]) throw std::runtime_error("token id out of range");
        std::vector<uint16_t> raw(cfg.hidden_size);
        file.pread(raw.data(), raw.size() * 2, embed.offset + (uint64_t)token * raw.size() * 2);
        std::vector<float> out(cfg.hidden_size);
        // embed is BF16 in this checkpoint; fall back to fp16 if a variant stores F16
        if (embed.dtype == "BF16") for (int i = 0; i < cfg.hidden_size; ++i) out[i] = bf16_to_f32(raw[i]);
        else for (int i = 0; i < cfg.hidden_size; ++i) out[i] = f16_to_f32(raw[i]);
        return out;
    }

private:
    HCWeights load_hc(const std::string& prefix, bool combine) const {
        HCWeights h;
        h.use_combine = combine;
        h.hc_norm = resolve("dense", prefix + ".hc_norm.weight");
        if (!h.hc_norm.valid) h.hc_norm = resolve("mtp", prefix + ".hc_norm.weight");
        h.down = resolve("dense", prefix + ".input_mix_weight_down.weight");
        if (!h.down.valid) h.down = resolve("mtp", prefix + ".input_mix_weight_down.weight");
        h.up = resolve("dense", prefix + ".input_mix_weight_up.weight");
        if (!h.up.valid) h.up = resolve("mtp", prefix + ".input_mix_weight_up.weight");
        if (combine) {
            h.inject = resolve("dense", prefix + ".block_inject_weight.weight");
            if (!h.inject.valid) h.inject = resolve("mtp", prefix + ".block_inject_weight.weight");
        }
        if (!h.hc_norm.valid || !h.down.valid || !h.up.valid || (combine && !h.inject.valid))
            throw std::runtime_error("missing GatedResidual weights: " + prefix);
        return h;
    }

    LayerWeights load_layer(const std::string& prefix, const std::string& section, int idx, bool mtp,
                            bool /*cfg_present*/) const {
        LayerWeights lw;
        lw.prefix = prefix;
        lw.is_mtp = mtp;
        lw.layer_idx = idx;
        lw.is_full = mtp ? true : cfg.is_full_attention(idx);
        lw.attn_hc = load_hc(prefix + ".attn_hyper_connection", true);
        lw.mlp_hc = load_hc(prefix + ".mlp_hyper_connection", true);
        if (!lw.is_full) {
            std::string p = prefix + ".linear_attn";
            lw.gdn.in_qkv = load_exl3(section, p + ".in_proj_qkv");
            lw.gdn.in_z = load_exl3(section, p + ".in_proj_z");
            lw.gdn.out_proj = load_exl3(section, p + ".out_proj");
            lw.gdn.in_b = resolve(section, p + ".in_proj_b.weight");
            lw.gdn.in_a = resolve(section, p + ".in_proj_a.weight");
            lw.gdn.a_log = resolve(section, p + ".A_log");
            lw.gdn.dt_bias = resolve(section, p + ".dt_bias");
            lw.gdn.conv1d = resolve(section, p + ".conv1d.weight");
            lw.gdn.norm = resolve(section, p + ".norm.weight");
        } else {
            std::string p = prefix + ".self_attn";
            lw.qsa.q_proj = load_exl3(section, p + ".q_proj");
            lw.qsa.k_proj = load_exl3(section, p + ".k_proj");
            lw.qsa.v_proj = load_exl3(section, p + ".v_proj");
            lw.qsa.o_proj = load_exl3(section, p + ".o_proj");
            lw.qsa.q_norm = resolve(section, p + ".q_norm.weight");
            lw.qsa.k_norm = resolve(section, p + ".k_norm.weight");
            lw.qsa.index_qk = load_exl3(section, p + ".indexer.index_qk_proj");
            lw.qsa.q_layernorm = resolve(section, p + ".indexer.q_layernorm.weight");
            lw.qsa.k_layernorm = resolve(section, p + ".indexer.k_layernorm.weight");
        }
        lw.moe.gate = resolve(section, prefix + ".mlp.gate.weight");
        lw.moe.shared_gate = resolve(section, prefix + ".mlp.shared_expert_gate.weight");
        lw.moe.shared.gate = load_exl3(section, prefix + ".mlp.shared_expert.gate_proj");
        lw.moe.shared.up = load_exl3(section, prefix + ".mlp.shared_expert.up_proj");
        lw.moe.shared.down = load_exl3(section, prefix + ".mlp.shared_expert.down_proj");
        return lw;
    }
};

} // namespace xxq
