// GGUF (Qwen4 GSQ-RCO) model directory reader. Populates the same ModelSource view used by
// ModelWeights: canonical raw tensor blobs, GGML-quantized linear weights, expert layouts, and
// the PLE n-gram table. Weight bytes are never re-quantized or reordered.
#include "model_source.hpp"

#include "../quant/fp16.hpp"
#include "../ggml/ggml_quant.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <unordered_map>

namespace xxq {
namespace fs = std::filesystem;

namespace {

struct VisionTensorSpec {
    std::string target;
    std::string src;
    std::string src2;
    bool patch_embed = false;
    std::vector<int64_t> shape;
};

uint64_t shape_elems(const std::vector<int64_t>& shape) {
    uint64_t n = 1;
    for (int64_t d : shape) n *= (uint64_t)d;
    return n;
}

std::vector<VisionTensorSpec> vision_tensor_specs() {
    constexpr int kBlocks = 27, kHidden = 1152, kMlp = 4304, kMerger = 4608, kProj = 2048;
    std::vector<VisionTensorSpec> specs;
    specs.reserve((size_t)kBlocks * 12 + 9);
    auto add = [&](const std::string& target, const std::string& src,
                   const std::string& src2, bool patch, std::vector<int64_t> shape) {
        specs.push_back({target, src, src2, patch, std::move(shape)});
    };
    for (int i = 0; i < kBlocks; ++i) {
        const std::string vp = "v.blk." + std::to_string(i) + ".";
        const std::string cp = "model.visual.blocks." + std::to_string(i) + ".";
        add(cp + "attn.qkv.weight", vp + "attn_qkv.weight", "", false, {3 * kHidden, kHidden});
        add(cp + "attn.qkv.bias", vp + "attn_qkv.bias", "", false, {3 * kHidden});
        add(cp + "attn.proj.weight", vp + "attn_out.weight", "", false, {kHidden, kHidden});
        add(cp + "attn.proj.bias", vp + "attn_out.bias", "", false, {kHidden});
        add(cp + "mlp.linear_fc1.weight", vp + "ffn_up.weight", "", false, {kMlp, kHidden});
        add(cp + "mlp.linear_fc1.bias", vp + "ffn_up.bias", "", false, {kMlp});
        add(cp + "mlp.linear_fc2.weight", vp + "ffn_down.weight", "", false, {kHidden, kMlp});
        add(cp + "mlp.linear_fc2.bias", vp + "ffn_down.bias", "", false, {kHidden});
        add(cp + "norm1.weight", vp + "ln1.weight", "", false, {kHidden});
        add(cp + "norm1.bias", vp + "ln1.bias", "", false, {kHidden});
        add(cp + "norm2.weight", vp + "ln2.weight", "", false, {kHidden});
        add(cp + "norm2.bias", vp + "ln2.bias", "", false, {kHidden});
    }
    add("model.visual.patch_embed.proj.weight", "v.patch_embd.weight",
        "v.patch_embd.weight.1", true, {kHidden, 1536});
    add("model.visual.patch_embed.proj.bias", "v.patch_embd.bias", "", false, {kHidden});
    add("model.visual.pos_embed.weight", "v.position_embd.weight", "", false, {2304, kHidden});
    add("model.visual.merger.norm.weight", "v.post_ln.weight", "", false, {kHidden});
    add("model.visual.merger.norm.bias", "v.post_ln.bias", "", false, {kHidden});
    add("model.visual.merger.linear_fc1.weight", "mm.0.weight", "", false, {kMerger, kMerger});
    add("model.visual.merger.linear_fc1.bias", "mm.0.bias", "", false, {kMerger});
    add("model.visual.merger.linear_fc2.weight", "mm.2.weight", "", false, {kProj, kMerger});
    add("model.visual.merger.linear_fc2.bias", "mm.2.bias", "", false, {kProj});
    return specs;
}

}  // namespace

void ModelSource::open_gguf(const std::string& dir, const std::string& vision_path) {
    format = Format::Gguf;
    sections.clear();
    raw_blobs.clear();
    gguf_expert.clear();
    external_vision = false;
    vision_file = -1;
    vision_tensors.clear();
    file_paths.clear(); file_sizes.clear(); fds_.clear();
    total_source_bytes = 0;
    model_dir = dir;
    if (!fs::is_directory(model_dir)) throw std::runtime_error("model directory not found: " + model_dir);

    // --- discover main model GGUF (qwen4exp) and the ngram table GGUF ---
    std::string main_path, ngram_path;
    for (auto& ent : fs::directory_iterator(model_dir)) {
        if (!ent.is_regular_file() || ent.path().extension() != ".gguf") continue;
        try {
            ggml::GgufFile cand;
            cand.open(ent.path().string());
            if (cand.has("general.architecture") &&
                cand.get_str("general.architecture") == "qwen4exp" &&
                cand.tensors().count("token_embd.weight")) {
                if (main_path.empty() || ent.path().string() < main_path) main_path = ent.path().string();
            }
        } catch (...) {
        }
    }
    if (main_path.empty()) throw std::runtime_error("no qwen4exp main .gguf found in " + model_dir);
    // ngram table: look in ngram/ first, then any other .gguf containing the tensor
    std::vector<std::string> cand_paths;
    const fs::path ng_dir = fs::path(model_dir) / "ngram";
    if (fs::is_directory(ng_dir)) {
        for (auto& ent : fs::directory_iterator(ng_dir))
            if (ent.is_regular_file() && ent.path().extension() == ".gguf")
                cand_paths.push_back(ent.path().string());
    }
    for (auto& ent : fs::directory_iterator(model_dir))
        if (ent.is_regular_file() && ent.path().extension() == ".gguf" &&
            ent.path().string() != main_path)
            cand_paths.push_back(ent.path().string());
    for (const auto& p : cand_paths) {
        try {
            ggml::GgufFile cand;
            cand.open(p);
            if (cand.tensors().count("per_layer_token_embd.weight")) { ngram_path = p; break; }
        } catch (...) {
        }
    }
    gguf_main.open(main_path);
    const int main_file = add_file(main_path);
    if (!ngram_path.empty()) {
        gguf_ngram.open(ngram_path);
        ple_file = add_file(ngram_path);
    }

    // --- optional external vision tower (mmproj GGUF, colocated or explicit --vision PATH) ---
    std::string chosen_vision = vision_path;
    if (chosen_vision.empty()) {
        std::vector<std::string> cands;
        for (auto& ent : fs::directory_iterator(model_dir)) {
            if (!ent.is_regular_file() || ent.path().extension() != ".gguf") continue;
            const std::string p = ent.path().string();
            if (p == main_path || p == ngram_path) continue;
            try {
                ggml::GgufFile cand;
                cand.open(p);
                if (cand.has("general.architecture") &&
                    cand.get_str("general.architecture") == "clip" &&
                    cand.has("clip.has_vision_encoder") &&
                    cand.get_bool("clip.has_vision_encoder"))
                    cands.push_back(p);
            } catch (...) {
            }
        }
        std::sort(cands.begin(), cands.end());
        if (!cands.empty()) chosen_vision = cands.front();
    }
    if (!chosen_vision.empty()) {
        gguf_vision.open(chosen_vision);
        const auto& gv = gguf_vision;
        if (!gv.has("general.architecture") || gv.get_str("general.architecture") != "clip" ||
            !gv.has("clip.has_vision_encoder") || !gv.get_bool("clip.has_vision_encoder"))
            throw std::runtime_error("vision file is not a Qwen4 vision projector: " + chosen_vision);
        if (gv.has("clip.projector_type") && gv.get_str("clip.projector_type") != "qwen3vl_merger")
            throw std::runtime_error("unsupported vision projector type: " + gv.get_str("clip.projector_type"));
        auto require_meta = [&](const char* key, int64_t want) {
            if (!gv.has(key) || gv.get_i64(key) != want)
                throw std::runtime_error(std::string("vision projector metadata mismatch: ") + key);
        };
        require_meta("clip.vision.block_count", 27);
        require_meta("clip.vision.embedding_length", 1152);
        require_meta("clip.vision.feed_forward_length", 4304);
        require_meta("clip.vision.attention.head_count", 16);
        require_meta("clip.vision.projection_dim", 2048);
        require_meta("clip.vision.patch_size", 16);
        require_meta("clip.vision.spatial_merge_size", 2);
        if (gv.has("clip.vision.is_deepstack_layers")) {
            for (int64_t v : gv.get_i64_array("clip.vision.is_deepstack_layers"))
                if (v != 0) throw std::runtime_error("deepstack vision projectors are not supported");
        }
        vision_file = add_file(chosen_vision);
        SectionMeta sec;
        sec.name = "vision";
        const auto& gvt = gv.tensors();
        for (const auto& spec : vision_tensor_specs()) {
            const uint64_t out_elems = shape_elems(spec.shape);
            const uint64_t src_elems = spec.patch_embed ? out_elems / 2 : out_elems;
            auto check_src = [&](const std::string& name) {
                auto it = gvt.find(name);
                if (it == gvt.end())
                    throw std::runtime_error("vision projector missing tensor: " + name);
                const auto& t = it->second;
                if (!ggml::type_valid(t.type))
                    throw std::runtime_error("unsupported vision tensor type in " + name);
                if (shape_elems(t.shape) != src_elems)
                    throw std::runtime_error("vision tensor shape mismatch: " + name);
            };
            check_src(spec.src);
            if (spec.patch_embed) check_src(spec.src2);
            const uint64_t bytes = out_elems * 2;
            uint64_t off = (sec.size + 255ull) & ~255ull;
            TensorMeta tm;
            tm.name = spec.target;
            tm.dtype = "BF16";
            tm.shape = spec.shape;
            tm.offset = off;
            tm.size = bytes;
            tm.src_file = -1;
            tm.src_offset = 0;
            tm.ggml_type = -1;
            tm.host_blob = true;
            sec.tensors[spec.target] = std::move(tm);
            sec.size = off + bytes;
            vision_tensors[spec.target] = VisionTensorSource{
                spec.src, spec.src2, spec.patch_embed, bytes};
        }
        sec.offset = 0;
        sections["vision"] = std::move(sec);
        external_vision = true;
    }

    const auto& gm = gguf_main;
    const auto& gt = gm.tensors();

    // --- config.json view for ModelConfig::from_manifest ---
    Json cfg = Json::object();
    auto meta_u = [&](const std::string& k, int64_t def) -> int64_t {
        return gm.has(k) ? gm.get_i64(k) : def;
    };
    auto meta_d = [&](const std::string& k, double def) -> double {
        return gm.has(k) ? gm.get_f64(k) : def;
    };
    const std::string arch = "qwen4exp";
    const int64_t block_count = meta_u(arch + ".block_count", 41);
    const int64_t nextn = meta_u(arch + ".nextn_predict_layers", 1);
    const int64_t n_layers_cfg = block_count - nextn;
    const int n_layers = (int)n_layers_cfg;
    cfg["model_type"] = "qwen4_moe_text";
    cfg["hidden_size"] = (int)meta_u(arch + ".embedding_length", 2048);
    cfg["num_hidden_layers"] = n_layers;
    cfg["vocab_size"] = (int)gt.at("token_embd.weight").shape.at(1);
    cfg["hc_count"] = (int)meta_u(arch + ".hyper_connection.count", 4);
    cfg["hc_lowrank"] = (int)meta_u(arch + ".hyper_connection.low_rank", 256);
    cfg["head_dim"] = (int)meta_u(arch + ".attention.key_length", 256);
    cfg["num_attention_heads"] = (int)meta_u(arch + ".attention.head_count", 16);
    cfg["num_key_value_heads"] = (int)meta_u(arch + ".attention.head_count_kv", 2);
    cfg["rope_theta"] = meta_d(arch + ".rope.freq_base", 1e7);
    cfg["partial_rotary_factor"] = (double)meta_u(arch + ".rope.dimension_count", 64) /
                                   (double)meta_u(arch + ".attention.key_length", 256);
    cfg["rms_norm_eps"] = meta_d(arch + ".attention.layer_norm_rms_epsilon", 1e-6);
    cfg["output_gate_type"] = "sigmoid";
    cfg["linear_conv_kernel_dim"] = (int)meta_u(arch + ".ssm.conv_kernel", 4);
    cfg["linear_key_head_dim"] = (int)meta_u(arch + ".ssm.state_size", 128);
    cfg["linear_num_key_heads"] = (int)meta_u(arch + ".ssm.group_count", 16);
    cfg["linear_num_value_heads"] = (int)meta_u(arch + ".ssm.time_step_rank", 32);
    cfg["linear_value_head_dim"] = (int)meta_u(arch + ".ssm.state_size", 128);
    cfg["moe_intermediate_size"] = (int)meta_u(arch + ".expert_feed_forward_length", 512);
    cfg["num_experts"] = (int)meta_u(arch + ".expert_count", 256);
    cfg["num_experts_per_tok"] = (int)meta_u(arch + ".expert_used_count", 8);
    cfg["shared_expert_intermediate_size"] = (int)meta_u(arch + ".expert_shared_feed_forward_length", 512);
    cfg["indexer_n_heads"] = (int)meta_u(arch + ".attention.indexer.head_count", 4);
    cfg["indexer_kv_heads"] = 1;
    cfg["indexer_head_dim"] = (int)meta_u(arch + ".attention.indexer.key_length", 128);
    cfg["indexer_budget"] = (int)meta_u(arch + ".attention.indexer.top_k", 2048);
    int comp_ratio = 4;
    if (gm.has(arch + ".attention.compress_ratios")) {
        auto cr = gm.get_i64_array(arch + ".attention.compress_ratios");
        for (int64_t v : cr) if (v > 0) { comp_ratio = (int)v; break; }
    }
    cfg["indexer_compress_ratio"] = comp_ratio;
    // Layer types (linear vs full attention) for the trunk
    Json ltypes = Json::array();
    if (gm.has(arch + ".attention.recurrent_layers")) {
        auto rec = gm.get_i64_array(arch + ".attention.recurrent_layers");
        for (int i = 0; i < n_layers; ++i)
            ltypes.push(Json((i < (int)rec.size() && rec[(size_t)i]) ? "linear_attention" : "full_attention"));
    } else {
        int64_t interval = meta_u(arch + ".full_attention_interval", 4);
        for (int i = 0; i < n_layers; ++i)
            ltypes.push(Json(((i + 1) % interval == 0) ? "full_attention" : "linear_attention"));
    }
    cfg["layer_types"] = ltypes;
    // PLE metadata
    int ple_heads = 0, ple_head_dim = 0;
    bool has_ple_meta = false;
    if (gm.has(arch + ".ple.layers")) {
        has_ple_meta = true;
        auto pl = gm.get_i64_array(arch + ".ple.layers");
        Json ids = Json::array();
        for (int64_t id : pl) ids.push(Json((int)id + 1));  // engine uses 1-based ids
        cfg["ple_layer_ids"] = ids;
        int ngram_size = (int)meta_u(arch + ".ple.ngram_size", 3);
        int per = (int)meta_u(arch + ".ple.heads_per_ngram", 8);
        ple_head_dim = (int)meta_u(arch + ".embedding_length_per_layer_input", 128);
        ple_heads = (ngram_size - 1) * per;
        cfg["ple_embed_dim"] = ple_heads * ple_head_dim;
        cfg["ple_conv_kernel_size"] = (int)meta_u(arch + ".ple.conv_kernel", 4);
        cfg["ngram_size"] = ngram_size;
        cfg["heads_per_ngram"] = per;
    }
    cfg["bos_token_id"] = meta_u(arch + ".ple.eos_token_id", 248044);
    cfg["eos_token_id"] = meta_u(arch + ".ple.eos_token_id", 248044);
    // MTP is present in the GGUF file; expose only once its weights are registered.
    cfg["mtp_num_hidden_layers"] = 0;
    cfg["mtp_use_dedicated_embeddings"] = false;
    manifest = Json::object();
    manifest["config"] = cfg;

    // PLE hashing metadata lives in GGUF key/value metadata (not tensors). Materialize the
    // same ple_aux interface the EXL3 reader uses; GGUF PLE rows are Q8_0 with no head bias.
    if (has_ple_meta) {
        const int n_ple_heads = (int)((meta_u(arch + ".ple.ngram_size", 3) - 1) *
                                      meta_u(arch + ".ple.heads_per_ngram", 8));
        auto muli = gm.get_i64_array(arch + ".ple.layer_multipliers");
        auto hoff = gm.get_i64_array(arch + ".ple.head_offsets");
        auto hvsz = gm.get_i64_array(arch + ".ple.head_vocab_sizes");
        auto put_aux = [&](const std::string& suffix, const void* data, size_t bytes,
                           const std::string& dtype, std::vector<int64_t> shape) {
            const std::string name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding." + suffix;
            std::vector<uint8_t> b(bytes);
            if (bytes) std::memcpy(b.data(), data, bytes);
            raw_blobs["ple_aux/" + name] = std::move(b);
            SectionMeta& sec = sections["ple_aux"];
            if (sec.name.empty()) sec.name = "ple_aux";
            uint64_t off = (sec.size + 255ull) & ~255ull;
            TensorMeta tm;
            tm.name = name; tm.dtype = dtype; tm.shape = std::move(shape);
            tm.offset = off; tm.size = bytes; tm.src_file = -1; tm.src_offset = 0;
            tm.host_blob = true;
            sec.tensors[name] = std::move(tm);
            sec.size = off + bytes;
        };
        std::vector<uint16_t> zeros((size_t)n_ple_heads * 128, 0);
        put_aux("head_bias", zeros.data(), zeros.size() * 2, "F16",
                {(int64_t)n_ple_heads, 128});
        put_aux("head_offsets", hoff.data(), hoff.size() * 8, "I64", {(int64_t)hoff.size()});
        put_aux("head_vocab_sizes", hvsz.data(), hvsz.size() * 8, "I64", {(int64_t)hvsz.size()});
        put_aux("layer_multipliers", muli.data(), muli.size() * 8, "I64", {(int64_t)muli.size()});
    }

    // --- helpers to register canonical tensors in sections ---
    auto& sec_map = sections;
    auto ensure_sec = [&](const std::string& n) -> SectionMeta& {
        SectionMeta& s = sec_map[n];
        if (s.name.empty()) s.name = n;
        return s;
    };
    auto put_meta = [&](const std::string& sec_name, const std::string& name,
                        std::vector<int64_t> shape, const std::string& dtype, int ggml_type,
                        int file, uint64_t src_off, uint64_t size, bool host_blob) -> uint64_t {
        SectionMeta& sec = ensure_sec(sec_name);
        uint64_t off = (sec.size + 255ull) & ~255ull;
        TensorMeta tm;
        tm.name = name; tm.dtype = dtype; tm.shape = std::move(shape);
        tm.offset = off; tm.size = size; tm.src_file = file; tm.src_offset = src_off;
        tm.ggml_type = ggml_type; tm.host_blob = host_blob;
        sec.tensors[name] = std::move(tm);
        sec.size = off + size;
        return off;
    };
    auto read_gt = [&](const std::string& name) -> std::vector<uint8_t> {
        const auto& t = gt.at(name);
        return read_at(main_file, t.abs_offset, (size_t)t.size);
    };
    auto put_blob = [&](const std::string& sec, const std::string& name,
                        std::vector<int64_t> shape, const std::string& dtype,
                        std::vector<uint8_t>&& bytes) {
        const uint64_t sz = bytes.size();
        raw_blobs[sec + "/" + name] = std::move(bytes);
        put_meta(sec, name, std::move(shape), dtype, -1, -1, 0, sz, true);
    };
    // Raw copy of a tensor whose storage dtype already matches the engine payload
    // (possibly with swapped [out, in] metadata order; memory layout is unchanged).
    auto put_direct = [&](const std::string& sec, const std::string& name,
                          std::vector<int64_t> shape, const std::string& src_name,
                          const std::string& dtype) {
        const auto& t = gt.at(src_name);
        put_meta(sec, name, std::move(shape), dtype, -1, main_file, t.abs_offset, t.size, false);
    };
    // F32/F16/BF16 source -> F16/BF16 (optionally subtracting the folded 1.0 gamma offset).
    auto f32_to_half = [&](const std::string& src_name, bool out_bf16, bool sub_one) {
        const auto& t = gt.at(src_name);
        auto raw = read_gt(src_name);
        size_t n = 0;
        if (t.type == ggml::kF32) n = raw.size() / 4;
        else if (t.type == ggml::kF16 || t.type == ggml::kBF16) n = raw.size() / 2;
        else throw std::runtime_error("unsupported source type for half conversion: " + src_name);
        std::vector<uint8_t> out(n * 2);
        uint16_t* dst = reinterpret_cast<uint16_t*>(out.data());
        if (t.type == ggml::kF32) {
            const float* src = reinterpret_cast<const float*>(raw.data());
            for (size_t i = 0; i < n; ++i) {
                float v = src[i];
                if (sub_one) v -= 1.0f;
                dst[i] = out_bf16 ? bf16_from_f32(v) : f16_from_f32(v);
            }
        } else if (t.type == ggml::kBF16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) {
                float v = bf16_to_f32(src[i]);
                if (sub_one) v -= 1.0f;
                dst[i] = out_bf16 ? bf16_from_f32(v) : f16_from_f32(v);
            }
        } else {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) {
                float v = f16_to_f32(src[i]);
                if (sub_one) v -= 1.0f;
                dst[i] = out_bf16 ? bf16_from_f32(v) : f16_from_f32(v);
            }
        }
        return out;
    };
    auto ggml_row = [](int type, uint64_t n_in) -> uint64_t {
        return ggml::row_bytes(type, n_in);
    };
    // Quantized linear slice (rows [row0, row0+n_out) of a GGUF tensor shaped [n_in, n_out_total, ...]).
    auto put_quant_rows = [&](const std::string& sec, const std::string& canon,
                              const std::string& src_name, int n_in, int n_out,
                              uint64_t row0, uint64_t total_rows) {
        const auto& t = gt.at(src_name);
        if (!ggml::type_valid(t.type)) throw std::runtime_error("unsupported GGML type in " + src_name);
        if ((int)t.shape[0] != n_in) throw std::runtime_error("GGUF input dim mismatch: " + src_name);
        (void)total_rows;
        const uint64_t rb = ggml_row(t.type, (uint64_t)n_in);
        if (row0 + (uint64_t)n_out > (uint64_t)t.shape[1])
            throw std::runtime_error("GGUF quant slice out of range: " + canon);
        put_meta(sec, canon, {(int64_t)n_out, (int64_t)n_in}, "GGML", t.type, main_file,
                 t.abs_offset + row0 * rb, (uint64_t)n_out * rb, false);
    };
    auto put_quant_full = [&](const std::string& sec, const std::string& canon,
                              const std::string& src_name, int n_in, int n_out) {
        put_quant_rows(sec, canon, src_name, n_in, n_out, 0, (uint64_t)n_out);
    };
    auto put_quant_blob = [&](const std::string& sec, const std::string& name,
                              std::vector<int64_t> shape, int ggml_type,
                              std::vector<uint8_t>&& bytes) {
        const uint64_t sz = bytes.size();
        raw_blobs[sec + "/" + name] = std::move(bytes);
        put_meta(sec, name, std::move(shape), "GGML", ggml_type, -1, 0, sz, true);
    };
    auto put_raw_direct_2d = [&](const std::string& sec, const std::string& canon,
                                 const std::string& src_name, const std::string& dtype) {
        const auto& t = gt.at(src_name);
        if (t.shape.size() != 2) throw std::runtime_error("expected 2D GGUF tensor " + src_name);
        put_direct(sec, canon, {t.shape[1], t.shape[0]}, src_name, dtype);
    };
    auto make_folded_norm = [&](const std::string& sec, const std::string& canon,
                                const std::string& src_name, bool bf16,
                                std::vector<int64_t> shape) {
        put_blob(sec, canon, std::move(shape), bf16 ? "BF16" : "F16",
                 f32_to_half(src_name, bf16, true));
    };
    auto make_plain_norm_f32_to_half = [&](const std::string& sec, const std::string& canon,
                                           const std::string& src_name, bool bf16,
                                           std::vector<int64_t> shape) {
        put_blob(sec, canon, std::move(shape), bf16 ? "BF16" : "F16",
                 f32_to_half(src_name, bf16, false));
    };

    // --- embed + lm_head ---
    {
        const auto& e = gt.at("token_embd.weight");
        put_direct("embed", "model.language_model.embed_tokens.weight",
                   {e.shape.at(1), e.shape.at(0)}, "token_embd.weight", "BF16");
        const auto& o = gt.at("output.weight");
        put_quant_full("lm_head", "lm_head.weight", "output.weight",
                       (int)o.shape.at(0), (int)o.shape.at(1));
    }

    // --- output hyper-connection mixer ---
    {
        make_folded_norm("dense", "model.language_model.hyper_connection_mixer.hc_norm.weight",
                         "output_hc_norm.weight", false, {8192});
        put_raw_direct_2d("dense", "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                          "output_hc_down.weight", "BF16");
        put_raw_direct_2d("dense", "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                          "output_hc_up.weight", "BF16");
    }

    // --- per-layer canonical tensors ---
    const int n_experts = (int)meta_u(arch + ".expert_count", 256);
    const int hidden = (int)meta_u(arch + ".embedding_length", 2048);
    const int moe_i = (int)meta_u(arch + ".expert_feed_forward_length", 512);
    this->n_layers = n_layers;
    this->n_experts = n_experts;
    auto register_layer = [&](const std::string& sec, const std::string& gp,
                              const std::string& cp, bool is_full) {
        for (int hc = 0; hc < 2; ++hc) {
            const std::string hcn = hc == 0 ? "attn_hyper_connection" : "mlp_hyper_connection";
            const std::string g_hc = gp + (hc == 0 ? "hc_attn_norm.weight" : "hc_ffn_norm.weight");
            make_folded_norm(sec, cp + hcn + ".hc_norm.weight", g_hc, false, {8192});
            const std::string g_di = gp + (hc == 0 ? "hc_attn_down_inject.weight" : "hc_ffn_down_inject.weight");
            put_quant_rows(sec, cp + hcn + ".input_mix_weight_down.weight", g_di, 8192, 256, 0, 260);
            put_quant_rows(sec, cp + hcn + ".block_inject_weight.weight", g_di, 8192, 4, 256, 260);
            const std::string g_up = gp + (hc == 0 ? "hc_attn_up.weight" : "hc_ffn_up.weight");
            put_quant_full(sec, cp + hcn + ".input_mix_weight_up.weight", g_up, 256, 8192);
        }
        if (!is_full) {
            put_quant_rows(sec, cp + "linear_attn.in_proj_qkv.weight",
                           gp + "attn_qkv_gate.weight", 2048, 8192, 0, 12288);
            put_quant_rows(sec, cp + "linear_attn.in_proj_z.weight",
                           gp + "attn_qkv_gate.weight", 2048, 4096, 8192, 12288);
            put_quant_full(sec, cp + "linear_attn.out_proj.weight", gp + "ssm_out.weight", 4096, 2048);
            {
                const auto& ba = gt.at(gp + "ssm_beta_alpha.weight");
                if (ba.type != ggml::kBF16 || ba.shape.size() != 2 || ba.shape[0] != 2048 || ba.shape[1] != 64)
                    throw std::runtime_error("unexpected ssm_beta_alpha layout in " + gp);
                const uint64_t rowb = 2048ull * 2;
                put_meta(sec, cp + "linear_attn.in_proj_b.weight", {32, 2048}, "BF16", -1,
                         main_file, ba.abs_offset, 32ull * rowb, false);
                put_meta(sec, cp + "linear_attn.in_proj_a.weight", {32, 2048}, "BF16", -1,
                         main_file, ba.abs_offset + 32ull * rowb, 32ull * rowb, false);
            }
            {
                const auto& sa = gt.at(gp + "ssm_a");
                if (sa.type != ggml::kF32) throw std::runtime_error("ssm_a must be F32 in " + gp);
                put_direct(sec, cp + "linear_attn.A_log", {32}, gp + "ssm_a", "F32");
                const auto& dt = gt.at(gp + "ssm_dt.bias");
                if (dt.type != ggml::kF32) throw std::runtime_error("ssm_dt.bias must be F32 in " + gp);
                put_blob(sec, cp + "linear_attn.dt_bias", {32}, "BF16",
                         f32_to_half(gp + "ssm_dt.bias", true, false));
                put_blob(sec, cp + "linear_attn.conv1d.weight", {8192, 1, 4}, "BF16",
                         f32_to_half(gp + "ssm_conv1d.weight", true, false));
                make_plain_norm_f32_to_half(sec, cp + "linear_attn.norm.weight",
                                            gp + "ssm_norm.weight", true, {128});
            }
        } else {
            put_quant_full(sec, cp + "self_attn.q_proj.weight", gp + "attn_q.weight", 2048, 8192);
            put_raw_direct_2d(sec, cp + "self_attn.k_proj.weight", gp + "attn_k.weight", "BF16");
            put_raw_direct_2d(sec, cp + "self_attn.v_proj.weight", gp + "attn_v.weight", "BF16");
            put_quant_full(sec, cp + "self_attn.o_proj.weight", gp + "attn_output.weight", 4096, 2048);
            make_folded_norm(sec, cp + "self_attn.q_norm.weight", gp + "attn_q_norm.weight", true, {256});
            make_folded_norm(sec, cp + "self_attn.k_norm.weight", gp + "attn_k_norm.weight", true, {256});
            {
                const auto& qp = gt.at(gp + "indexer.q_proj.weight");
                const auto& kp = gt.at(gp + "indexer.k_proj.weight");
                if (qp.type != ggml::kBF16 || kp.type != ggml::kBF16)
                    throw std::runtime_error("expected BF16 indexer projections in " + gp);
                auto qb = read_gt(gp + "indexer.q_proj.weight");
                auto kb = read_gt(gp + "indexer.k_proj.weight");
                std::vector<uint8_t> cat;
                cat.reserve(qb.size() + kb.size());
                cat.insert(cat.end(), qb.begin(), qb.end());
                cat.insert(cat.end(), kb.begin(), kb.end());
                put_blob(sec, cp + "self_attn.indexer.index_qk_proj.weight",
                         {640, 2048}, "BF16", std::move(cat));
            }
            make_folded_norm(sec, cp + "self_attn.indexer.q_layernorm.weight",
                             gp + "indexer.q_norm.weight", true, {128});
            make_folded_norm(sec, cp + "self_attn.indexer.k_layernorm.weight",
                             gp + "indexer.k_norm.weight", true, {128});
        }
        put_blob(sec, cp + "mlp.gate.weight", {256, 2048}, "F16",
                 f32_to_half(gp + "ffn_gate_inp.weight", false, false));
        put_blob(sec, cp + "mlp.shared_expert_gate.weight", {1, 2048}, "F16",
                 f32_to_half(gp + "ffn_gate_inp_shexp.weight", false, false));
        put_quant_full(sec, cp + "mlp.shared_expert.gate_proj.weight",
                       gp + "ffn_gate_shexp.weight", 2048, moe_i);
        put_quant_full(sec, cp + "mlp.shared_expert.up_proj.weight",
                       gp + "ffn_up_shexp.weight", 2048, moe_i);
        put_quant_full(sec, cp + "mlp.shared_expert.down_proj.weight",
                       gp + "ffn_down_shexp.weight", moe_i, 2048);
    };

    gguf_expert.resize((size_t)n_layers);
    uint64_t max_record = 0;
    for (int l = 0; l < n_layers; ++l) {
        const std::string gp = "blk." + std::to_string(l) + ".";
        const std::string cp = "model.language_model.layers." + std::to_string(l) + ".";
        const bool is_full = cfg.at("layer_types").arr[(size_t)l].as_string() == "full_attention";
        register_layer("dense", gp, cp, is_full);
        if (has_ple_meta && l == 1) {
            const std::string pp = cp + "ple.";
            put_raw_direct_2d("dense", pp + "key_proj.weight", gp + "ple_key.weight", "BF16");
            put_raw_direct_2d("dense", pp + "value_proj.weight", gp + "ple_value.weight", "BF16");
            put_blob("dense", pp + "conv1d.weight", {8192, 1, 4}, "F16",
                     f32_to_half(gp + "ple_conv1d.weight", false, false));
            make_folded_norm("dense", pp + "norm_key.weight", gp + "ple_norm_key.weight", true, {8192});
            make_folded_norm("dense", pp + "norm_query.weight", gp + "ple_norm_query.weight", true, {8192});
            make_folded_norm("dense", pp + "norm_conv.weight", gp + "ple_norm_conv.weight", true, {8192});
        }
        // Routed experts layout for this layer: three disjoint source ranges per expert.
        {
            const std::string gn = gp + "ffn_gate_exps.weight";
            const std::string un = gp + "ffn_up_exps.weight";
            const std::string dn = gp + "ffn_down_exps.weight";
            const auto& tg = gt.at(gn);
            const auto& tu = gt.at(un);
            const auto& td = gt.at(dn);
            if (tg.shape.size() != 3 || tu.shape.size() != 3 || td.shape.size() != 3 ||
                tg.shape[2] != n_experts || tu.shape[2] != n_experts || td.shape[2] != n_experts ||
                (int)tg.shape[0] != hidden || (int)tg.shape[1] != moe_i ||
                (int)tu.shape[0] != hidden || (int)tu.shape[1] != moe_i ||
                (int)td.shape[0] != moe_i || (int)td.shape[1] != hidden)
                throw std::runtime_error("unexpected routed expert tensor shape in " + gp);
            GgufExpertLayout el;
            el.file = main_file;
            el.gate_type = tg.type; el.up_type = tu.type; el.down_type = td.type;
            el.gate_bytes = ggml_row(tg.type, (uint64_t)hidden) * (uint64_t)moe_i;
            el.up_bytes = ggml_row(tu.type, (uint64_t)hidden) * (uint64_t)moe_i;
            el.down_bytes = ggml_row(td.type, (uint64_t)moe_i) * (uint64_t)hidden;
            el.gate_tensor = tg.abs_offset; el.up_tensor = tu.abs_offset; el.down_tensor = td.abs_offset;
            if ((uint64_t)tg.size != el.gate_bytes * (uint64_t)n_experts ||
                (uint64_t)tu.size != el.up_bytes * (uint64_t)n_experts ||
                (uint64_t)td.size != el.down_bytes * (uint64_t)n_experts)
                throw std::runtime_error("routed expert strides mismatch in " + gp);
            el.gate_off = 0;
            el.up_off = (uint32_t)((el.gate_bytes + 255ull) & ~255ull);
            el.down_off = (uint32_t)((el.up_off + el.up_bytes + 255ull) & ~255ull);
            el.record_bytes = ((uint64_t)el.down_off + el.down_bytes + 255ull) & ~255ull;
            gguf_expert[(size_t)l] = el;
            max_record = std::max(max_record, el.record_bytes);
        }
    }

    // --- MTP draft block (blk.<n_layers>) ---
    if ((int64_t)block_count == (int64_t)n_layers + nextn && nextn >= 1) {
        const int mtp_blk = n_layers;
        const std::string gp = "blk." + std::to_string(mtp_blk) + ".";
        const std::string nxt = gp + "nextn.";
        const std::string cp = "mtp.layers.0.";
        register_layer("mtp", gp, cp, true);
        make_folded_norm("mtp", "mtp.pre_fc_norm_hidden.weight", nxt + "hnorm.weight", false, {8192});
        make_folded_norm("mtp", "mtp.pre_fc_norm_embedding.weight", nxt + "enorm.weight", true, {2048});
        make_folded_norm("mtp", "mtp.hyper_connection_mixer.hc_norm.weight",
                         nxt + "hc_head_norm.weight", false, {8192});
        put_quant_full("mtp", "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                       nxt + "hc_head_down.weight", 8192, 256);
        put_quant_full("mtp", "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                       nxt + "hc_head_up.weight", 256, 8192);
        // nextn.eh_proj is [e_norm | h_norm] fused: split each output row into the embedding
        // and hidden halves so the engine's fc_embedding/fc_hidden dense path matches exactly.
        {
            const std::string src = nxt + "eh_proj.weight";
            const auto& t = gt.at(src);
            if (t.shape.size() != 2 || t.shape[0] != 2 * hidden || t.shape[1] != hidden)
                throw std::runtime_error("unexpected nextn.eh_proj layout");
            const uint64_t rb_full = ggml_row(t.type, (uint64_t)(2 * hidden));
            const uint64_t rb_half = ggml_row(t.type, (uint64_t)hidden);
            auto raw = read_gt(src);
            std::vector<uint8_t> emb((size_t)hidden * rb_half), hid((size_t)hidden * rb_half);
            for (int64_t o = 0; o < t.shape[1]; ++o) {
                std::memcpy(emb.data() + (size_t)o * rb_half, raw.data() + (size_t)o * rb_full,
                            rb_half);
                std::memcpy(hid.data() + (size_t)o * rb_half,
                            raw.data() + (size_t)o * rb_full + rb_half, rb_half);
            }
            put_quant_blob("mtp", "mtp.fc_embedding.weight", {hidden, hidden}, t.type,
                           std::move(emb));
            put_quant_blob("mtp", "mtp.fc_hidden.weight", {hidden, hidden}, t.type,
                           std::move(hid));
        }
        {
            const std::string gn = gp + "ffn_gate_exps.weight";
            const std::string un = gp + "ffn_up_exps.weight";
            const std::string dn = gp + "ffn_down_exps.weight";
            const auto& tg = gt.at(gn);
            const auto& tu = gt.at(un);
            const auto& td = gt.at(dn);
            if (tg.shape.size() != 3 || tu.shape.size() != 3 || td.shape.size() != 3 ||
                tg.shape[2] != n_experts || tu.shape[2] != n_experts || td.shape[2] != n_experts ||
                (int)tg.shape[0] != hidden || (int)tg.shape[1] != moe_i ||
                (int)tu.shape[0] != hidden || (int)tu.shape[1] != moe_i ||
                (int)td.shape[0] != moe_i || (int)td.shape[1] != hidden)
                throw std::runtime_error("unexpected MTP expert tensor shape");
            GgufExpertLayout el;
            el.file = main_file;
            el.gate_type = tg.type; el.up_type = tu.type; el.down_type = td.type;
            el.gate_bytes = ggml_row(tg.type, (uint64_t)hidden) * (uint64_t)moe_i;
            el.up_bytes = ggml_row(tu.type, (uint64_t)hidden) * (uint64_t)moe_i;
            el.down_bytes = ggml_row(td.type, (uint64_t)moe_i) * (uint64_t)hidden;
            el.gate_tensor = tg.abs_offset;
            el.up_tensor = tu.abs_offset;
            el.down_tensor = td.abs_offset;
            el.gate_off = 0;
            el.up_off = (uint32_t)((el.gate_bytes + 255ull) & ~255ull);
            el.down_off = (uint32_t)((el.up_off + el.up_bytes + 255ull) & ~255ull);
            el.record_bytes = ((uint64_t)el.down_off + el.down_bytes + 255ull) & ~255ull;
            gguf_mtp_expert = el;
        }
        cfg["mtp_num_hidden_layers"] = 1;
        manifest["config"] = cfg;
    }
    expert_record_size = max_record;
    expert_source_bytes = 0;
    for (auto& el : gguf_expert) expert_source_bytes += el.record_bytes;

    // PLE n-gram table (Q8_0 rows of 128 values) from the separate ngram GGUF file
    if (!ngram_path.empty()) {
        const auto& ng = gguf_ngram;
        auto it = ng.tensors().find("per_layer_token_embd.weight");
        if (it == ng.tensors().end()) throw std::runtime_error("ngram file missing per_layer_token_embd");
        const auto& nt = it->second;
        if (nt.type != ggml::kQ8_0 || nt.shape.size() != 2 || nt.shape[0] != 128)
            throw std::runtime_error("unexpected ngram table layout");
        ple_shards = 1;
        ple_rows_per_shard = (uint64_t)nt.shape[1];
        ple_row_bytes = (uint64_t)nt.size / ple_rows_per_shard;
        ple_shard_offsets.assign(1, nt.abs_offset);
        ple_bytes = nt.size;
        ple_q8 = true;
        (void)::posix_fadvise(file_fd(ple_file), 0, 0, POSIX_FADV_RANDOM);
    }
}

void ModelSource::read_external_vision(const std::string& name, void* dst, uint64_t bytes) const {
    if (!external_vision || vision_file < 0)
        throw std::runtime_error("model has no external vision projector");
    auto mit = vision_tensors.find(name);
    if (mit == vision_tensors.end())
        throw std::runtime_error("vision tensor missing: " + name);
    const VisionTensorSource& vm = mit->second;
    if (!dst || bytes != vm.out_bytes)
        throw std::runtime_error("vision tensor size mismatch: " + name);
    const auto& gvt = gguf_vision.tensors();

    auto read_f32 = [&](const std::string& src) -> std::vector<float> {
        auto it = gvt.find(src);
        if (it == gvt.end()) throw std::runtime_error("vision source tensor missing: " + src);
        const auto& t = it->second;
        const uint64_t elems = shape_elems(t.shape);
        std::vector<float> out((size_t)elems);
        if (t.size == 0) return out;
        std::vector<uint8_t> raw = read_at(vision_file, t.abs_offset, (size_t)t.size);
        if (t.type == ggml::kF32) {
            if (raw.size() != elems * 4) throw std::runtime_error("bad F32 vision tensor size: " + src);
            std::memcpy(out.data(), raw.data(), (size_t)elems * 4);
        } else if (t.type == ggml::kF16) {
            if (raw.size() != elems * 2) throw std::runtime_error("bad F16 vision tensor size: " + src);
            const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < elems; ++i) out[(size_t)i] = f16_to_f32(p[i]);
        } else if (t.type == ggml::kBF16) {
            if (raw.size() != elems * 2) throw std::runtime_error("bad BF16 vision tensor size: " + src);
            const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < elems; ++i) out[(size_t)i] = bf16_to_f32(p[i]);
        } else {
            if (!ggml::type_valid(t.type))
                throw std::runtime_error("unsupported vision source type in " + src);
            ggml::dequant_row(t.type, raw.data(), (size_t)elems, out.data());
        }
        return out;
    };

    uint16_t* out = reinterpret_cast<uint16_t*>(dst);
    if (vm.patch_embed) {
        auto a = read_f32(vm.src);
        auto b = read_f32(vm.src2);
        constexpr uint64_t kVH = 1152, kC = 3, kPatch = 256;
        if (a.size() != kVH * kC * kPatch || b.size() != a.size())
            throw std::runtime_error("vision patch embedding layout mismatch");
        for (uint64_t o = 0; o < kVH; ++o) {
            for (uint64_t c = 0; c < kC; ++c) {
                const uint64_t src_base = (o * kC + c) * kPatch;
                const uint64_t dst_base = o * 1536 + c * (2 * kPatch);
                for (uint64_t p = 0; p < kPatch; ++p) {
                    out[dst_base + p] = bf16_from_f32(a[src_base + p]);
                    out[dst_base + kPatch + p] = bf16_from_f32(b[src_base + p]);
                }
            }
        }
    } else {
        auto a = read_f32(vm.src);
        if (a.size() != bytes / 2) throw std::runtime_error("vision tensor element mismatch: " + name);
        for (size_t i = 0; i < a.size(); ++i) out[i] = bf16_from_f32(a[i]);
    }
}

}  // namespace xxq
