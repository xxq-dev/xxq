// Model weight addressing and raw tensor loading for the original EXL3 safetensors checkpoint.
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

#include "../loader/model_source.hpp"
#include "../quant/exl3.hpp"
#include "../quant/fp16.hpp"
#include "config.hpp"

namespace xxq {

struct TensorRef {
    bool valid = false;
    std::string section;
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset = 0;       // virtual offset within its VRAM section
    uint64_t size = 0;
    int src_file = -1;         // source shard index
    uint64_t src_offset = 0;   // absolute offset in the source shard
    int ggml_type = -1;        // >=0: GGML-quantized tensor bytes (dtype == "GGML")
    bool host_blob = false;    // data materialized in ModelSource::raw_blobs
    uint64_t numel() const {
        uint64_t n = 1;
        for (auto d : shape) n *= (uint64_t)d;
        return shape.empty() ? 0 : n;
    }
};

struct Exl3Ref {
    bool valid = false;
    uint64_t trellis_off = 0, suh_off = 0, svh_off = 0;  // virtual offsets for VRAM sections / cache record
    int src_file = -1;                                  // source shard for CPU/dequant reads
    uint64_t src_trellis_off = 0, src_suh_off = 0, src_svh_off = 0;
    int kt = 0, nt = 0, words16 = 0, k2 = 0;
    int n_in = 0, n_out = 0;
    size_t trellis_bytes() const { return (size_t)kt * nt * words16 * 2; }
    size_t suh_bytes() const { return (size_t)n_in * 2; }
    size_t svh_bytes() const { return (size_t)n_out * 2; }
};

// Generic matrix used by every projection (EXL3 trellis, GGML-quantized bytes, or raw
// F16/BF16/F32 rows). All variants store W as row-major [n_out][n_in].
struct LinearWeight {
    enum class Kind : uint8_t { kNone, kExl3, kGgml, kRaw };
    Kind kind = Kind::kNone;
    int n_in = 0, n_out = 0;
    std::string section;
    Exl3Ref exl3;
    TensorRef t;  // kRaw (dtype F16/BF16/F32) or kGgml (dtype "GGML", ggml_type set)
    bool valid() const { return kind != Kind::kNone; }
    bool is_exl3() const { return kind == Kind::kExl3; }
    bool is_ggml() const { return kind == Kind::kGgml; }
    bool is_raw() const { return kind == Kind::kRaw; }
};

struct HCWeights {
    TensorRef hc_norm;
    LinearWeight down, up, inject;
    bool use_combine = true;
};

struct GdnWeights {
    LinearWeight in_qkv, in_z, out_proj;
    TensorRef in_b, in_a, a_log, dt_bias, conv1d, norm;
    bool a_is_ssm_neg = false;  // GGUF stores ssm_a = -exp(A_log) in F32
    bool vhead_interleaved = false; // GGUF maps v-head h -> k-head h % nk
};

struct QsaWeights {
    LinearWeight q_proj, k_proj, v_proj, o_proj;
    TensorRef q_norm, k_norm;
    LinearWeight index_qk;
    TensorRef q_layernorm, k_layernorm;
};

struct SharedMlpWeights {
    LinearWeight gate, up, down;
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
    LinearWeight fc_hidden;          // [H*hc] -> [H]
    LinearWeight fc_embedding;       // [H] -> [H]
    HCWeights mixer;                 // use_combine = false
    LayerWeights layer;
    bool present = false;
};

class ModelWeights {
public:
    ModelSource source;
    ModelConfig cfg;
    TensorRef embed;
    HCWeights mixer;
    LinearWeight lm_head;
    bool is_gguf = false;
    std::vector<LayerWeights> layers;
    bool has_ple = false;
    PleWeights ple;
    MtpWeights mtp;

    void open(const std::string& model_dir, const std::string& vision_path = std::string()) {
        source.open(model_dir, vision_path);
        cfg = ModelConfig::from_manifest(source.manifest);
        embed = resolve("embed", "model.language_model.embed_tokens.weight");
        mixer = load_hc("model.language_model.hyper_connection_mixer", false);
        is_gguf = source.format == ModelSource::Format::Gguf;
        lm_head = load_linear("lm_head", "lm_head");
        layers.resize(cfg.num_hidden_layers);
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            std::string prefix = "model.language_model.layers." + std::to_string(i);
            layers[i] = load_layer(prefix, "dense", i, false, true);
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
        if (source.has_section("mtp") && cfg.mtp_num_hidden_layers > 0) {
            mtp.present = true;
            mtp.pre_fc_norm_hidden = resolve("mtp", "mtp.pre_fc_norm_hidden.weight");
            mtp.pre_fc_norm_embedding = resolve("mtp", "mtp.pre_fc_norm_embedding.weight");
            mtp.fc_hidden = load_linear("mtp", "mtp.fc_hidden");
            mtp.fc_embedding = load_linear("mtp", "mtp.fc_embedding");
            mtp.mixer = load_hc("mtp.hyper_connection_mixer", false);
            mtp.layer = load_layer("mtp.layers.0", "mtp", 0, true, true);
        }
    }

    TensorRef resolve(const std::string& section, const std::string& name) const {
        TensorRef r;
        auto sit = source.sections.find(section);
        if (sit == source.sections.end()) return r;
        auto it = sit->second.tensors.find(name);
        if (it == sit->second.tensors.end()) return r;
        r.valid = true; r.section = section; r.name = name; r.dtype = it->second.dtype;
        r.shape = it->second.shape; r.offset = it->second.offset; r.size = it->second.size;
        r.src_file = it->second.src_file; r.src_offset = it->second.src_offset;
        r.ggml_type = it->second.ggml_type; r.host_blob = it->second.host_blob;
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
        r.src_file = tr.src_file;
        r.src_trellis_off = tr.src_offset; r.src_suh_off = su.src_offset; r.src_svh_off = sv.src_offset;
        r.valid = true;
        return r;
    }

    LinearWeight load_linear(const std::string& section, const std::string& prefix) const {
        LinearWeight w;
        Exl3Ref r = load_exl3(section, prefix);
        if (r.valid) {
            w.kind = LinearWeight::Kind::kExl3;
            w.n_in = r.n_in; w.n_out = r.n_out;
            w.section = section;
            w.exl3 = r;
            return w;
        }
        TensorRef t = resolve(section, prefix + ".weight");
        if (t.valid) {
            if (t.ggml_type >= 0) {
                if (t.shape.size() != 2) throw std::runtime_error("GGML linear must be 2D: " + t.name);
                w.kind = LinearWeight::Kind::kGgml;
                w.n_out = (int)t.shape[0]; w.n_in = (int)t.shape[1]; w.t = t;
            } else {
                if (t.shape.size() != 2) throw std::runtime_error("raw linear must be 2D: " + t.name);
                w.kind = LinearWeight::Kind::kRaw;
                w.n_out = (int)t.shape[0]; w.n_in = (int)t.shape[1]; w.t = t;
            }
            return w;
        }
        return w;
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
            uint64_t base = source.expert_offset(layer, expert);
            if (proj == "gate") {
                r.trellis_off = base + source.layout.gate_trellis;
                r.suh_off = base + source.layout.gate_suh;
                r.svh_off = base + source.layout.gate_svh;
            } else if (proj == "up") {
                r.trellis_off = base + source.layout.up_trellis;
                r.suh_off = base + source.layout.up_suh;
                r.svh_off = base + source.layout.up_svh;
            } else {
                r.trellis_off = base + source.layout.down_trellis;
                r.suh_off = base + source.layout.down_suh;
                r.svh_off = base + source.layout.down_svh;
            }
            auto src = source.expert_exl3_src(layer, expert, proj);
            r.src_file = src.file;
            r.src_trellis_off = src.trellis_off; r.src_suh_off = src.suh_off; r.src_svh_off = src.svh_off;
            return r;
        }
        std::string pre = "mtp.layers.0.mlp.experts." + std::to_string(expert) + "." + proj + "_proj";
        return load_exl3("mtp", pre);
    }

    Exl3Ref mtp_expert_exl3(int expert, const std::string& proj) const {
        std::string pre = "mtp.layers.0.mlp.experts." + std::to_string(expert) + "." + proj + "_proj";
        return load_exl3("mtp", pre);
    }

    const std::vector<uint8_t>& host_blob(const TensorRef& t) const {
        if (!t.host_blob) throw std::runtime_error("not a host blob: " + t.name);
        auto it = source.raw_blobs.find(t.section + "/" + t.name);
        if (it == source.raw_blobs.end()) throw std::runtime_error("missing host blob: " + t.name);
        return it->second;
    }
    void read_raw(const TensorRef& t, void* dst, size_t n, uint64_t off = 0) const {
        if (t.host_blob) {
            const auto& b = host_blob(t);
            if (off + n > b.size()) throw std::runtime_error("host blob read past end: " + t.name);
            std::memcpy(dst, b.data() + off, n);
        } else {
            if (t.src_file < 0) throw std::runtime_error("missing tensor for raw read: " + t.name);
            source.read_at(t.src_file, dst, n, t.src_offset + off);
        }
    }
    void read_bytes_into(const TensorRef& t, std::vector<uint8_t>& out) const {
        if (!t.valid) throw std::runtime_error("missing tensor for raw read");
        out.resize(t.size);
        read_raw(t, out.data(), out.size());
    }
    void read_i64(const TensorRef& t, std::vector<int64_t>& out) const {
        if (!t.valid) throw std::runtime_error("missing i64 tensor");
        if (t.size % 8) throw std::runtime_error("bad i64 tensor size");
        out.resize(t.size / 8);
        read_raw(t, out.data(), t.size);
    }
    std::vector<uint16_t> read_u16(const TensorRef& t, uint64_t count = 0) const {
        if (!t.valid) throw std::runtime_error("missing u16 tensor");
        uint64_t n = count ? count : t.size / 2;
        if (n * 2 > t.size) throw std::runtime_error("u16 read past tensor");
        std::vector<uint16_t> v(n);
        read_raw(t, v.data(), n * 2);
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
        read_raw(t, u.data(), n * 2);
        std::vector<float> v(n);
        if (t.dtype == "BF16") for (size_t i = 0; i < n; ++i) v[i] = bf16_to_f32(u[i]);
        else for (size_t i = 0; i < n; ++i) v[i] = f16_to_f32(u[i]);
        return v;
    }
    std::vector<float> read_f32(const TensorRef& t) const {
        if (!t.valid) throw std::runtime_error("missing f32 tensor");
        std::vector<float> v(t.size / 4);
        read_raw(t, v.data(), t.size);
        return v;
    }

    // Decode a LinearWeight (EXL3 path) to original-basis fp32 Wt[n_out][n_in].
    std::vector<float> dequant(const LinearWeight& w) const { return dequant(w.exl3); }
    // Decode an EXL3 matrix to original-basis fp32 weights Wt[n_out][n_in].
    std::vector<float> dequant(const Exl3Ref& r) const {
        if (!r.valid || r.src_file < 0) throw std::runtime_error("invalid exl3 ref");
        auto tr = source.read_at(r.src_file, r.src_trellis_off, r.trellis_bytes());
        auto su = source.read_at(r.src_file, r.src_suh_off, r.suh_bytes());
        auto sv = source.read_at(r.src_file, r.src_svh_off, r.svh_bytes());
        std::vector<float> w((size_t)r.n_in * r.n_out);
        exl3::dequant_weight((const uint16_t*)tr.data(), (const uint16_t*)su.data(), (const uint16_t*)sv.data(),
                             r.n_in, r.n_out, r.k2, w.data());
        return w;
    }

    std::vector<float> embed_row(int64_t token) const {
        if (!embed.valid) throw std::runtime_error("missing embed tensor");
        if (token < 0 || token >= embed.shape[0]) throw std::runtime_error("token id out of range");
        std::vector<uint16_t> raw(cfg.hidden_size);
        read_raw(embed, raw.data(), raw.size() * 2, (uint64_t)token * raw.size() * 2);
        std::vector<float> out(cfg.hidden_size);
        // embed is BF16 in this checkpoint; fall back to fp16 if a variant stores F16
        if (embed.dtype == "BF16") for (int i = 0; i < cfg.hidden_size; ++i) out[i] = bf16_to_f32(raw[i]);
        else for (int i = 0; i < cfg.hidden_size; ++i) out[i] = f16_to_f32(raw[i]);
        return out;
    }

private:
    static TensorRef find_section(const ModelSource& src, const std::string& name) {
        for (const char* sec : {"dense", "mtp"}) {
            if (!src.has_section(sec)) continue;
            auto it = src.section(sec).tensors.find(name);
            if (it != src.section(sec).tensors.end()) {
                TensorRef r;
                r.valid = true; r.section = sec; r.name = name; r.dtype = it->second.dtype;
                r.shape = it->second.shape; r.offset = it->second.offset; r.size = it->second.size;
                r.src_file = it->second.src_file; r.src_offset = it->second.src_offset;
                r.ggml_type = it->second.ggml_type; r.host_blob = it->second.host_blob;
                return r;
            }
        }
        return {};
    }
    LinearWeight make_linear(const TensorRef& t) const {
        LinearWeight w;
        if (!t.valid || t.shape.size() != 2) return w;
        w.kind = t.ggml_type >= 0 ? LinearWeight::Kind::kGgml : LinearWeight::Kind::kRaw;
        w.n_out = (int)t.shape[0]; w.n_in = (int)t.shape[1]; w.section = t.section; w.t = t;
        return w;
    }
    HCWeights load_hc(const std::string& prefix, bool combine) const {
        HCWeights h;
        h.use_combine = combine;
        h.hc_norm = find_section(source, prefix + ".hc_norm.weight");
        h.down = make_linear(find_section(source, prefix + ".input_mix_weight_down.weight"));
        h.up = make_linear(find_section(source, prefix + ".input_mix_weight_up.weight"));
        if (combine) h.inject = make_linear(find_section(source, prefix + ".block_inject_weight.weight"));
        if (!h.hc_norm.valid || !h.down.valid() || !h.up.valid() || (combine && !h.inject.valid()))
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
            lw.gdn.in_qkv = load_linear(section, p + ".in_proj_qkv");
            lw.gdn.in_z = load_linear(section, p + ".in_proj_z");
            lw.gdn.out_proj = load_linear(section, p + ".out_proj");
            lw.gdn.in_b = resolve(section, p + ".in_proj_b.weight");
            lw.gdn.in_a = resolve(section, p + ".in_proj_a.weight");
            lw.gdn.a_log = resolve(section, p + ".A_log");
            lw.gdn.dt_bias = resolve(section, p + ".dt_bias");
            lw.gdn.conv1d = resolve(section, p + ".conv1d.weight");
            lw.gdn.norm = resolve(section, p + ".norm.weight");
            lw.gdn.a_is_ssm_neg = mtp ? false : (source.format == ModelSource::Format::Gguf);
            lw.gdn.vhead_interleaved = (source.format == ModelSource::Format::Gguf);
        } else {
            std::string p = prefix + ".self_attn";
            lw.qsa.q_proj = load_linear(section, p + ".q_proj");
            lw.qsa.k_proj = load_linear(section, p + ".k_proj");
            lw.qsa.v_proj = load_linear(section, p + ".v_proj");
            lw.qsa.o_proj = load_linear(section, p + ".o_proj");
            lw.qsa.q_norm = resolve(section, p + ".q_norm.weight");
            lw.qsa.k_norm = resolve(section, p + ".k_norm.weight");
            lw.qsa.index_qk = load_linear(section, p + ".indexer.index_qk_proj");
            lw.qsa.q_layernorm = resolve(section, p + ".indexer.q_layernorm.weight");
            lw.qsa.k_layernorm = resolve(section, p + ".indexer.k_layernorm.weight");
        }
        lw.moe.gate = resolve(section, prefix + ".mlp.gate.weight");
        lw.moe.shared_gate = resolve(section, prefix + ".mlp.shared_expert_gate.weight");
        lw.moe.shared.gate = load_linear(section, prefix + ".mlp.shared_expert.gate_proj");
        lw.moe.shared.up = load_linear(section, prefix + ".mlp.shared_expert.up_proj");
        lw.moe.shared.down = load_linear(section, prefix + ".mlp.shared_expert.down_proj");
        return lw;
    }
};

} // namespace xxq
