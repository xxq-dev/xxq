// Qwen4 model configuration parsed from the embedded pack manifest config.
#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "../util/json.hpp"

namespace xxq {

struct ModelConfig {
    std::string model_type;
    int hidden_size = 2048;
    int num_hidden_layers = 40;
    std::vector<std::string> layer_types;
    int hc_count = 4;
    int hc_lowrank = 256;

    int head_dim = 256;
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    double partial_rotary_factor = 0.25;
    double rope_theta = 10000000.0;
    int rotary_dim = 64;
    std::string rope_type = "default";
    bool mrope_interleaved = false;
    std::vector<int> mrope_section;
    double rms_norm_eps = 1e-6;
    std::string output_gate_type = "silu";

    int linear_conv_kernel_dim = 4;
    int linear_key_head_dim = 128;
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 32;
    int linear_value_head_dim = 128;

    int moe_intermediate_size = 512;
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int shared_expert_intermediate_size = 512;

    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;

    bool has_ple = false;
    std::vector<int> ple_layer_ids; // 1-based, as in the config
    int ple_embed_dim = 2048;
    int ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;

    int vocab_size = 248320;
    int64_t bos_token_id = 248044;
    int64_t eos_token_id = 248044;

    int mtp_num_hidden_layers = 0;
    bool mtp_use_dedicated_embeddings = false;

    // derived
    int n_linear_layers = 0;
    int n_full_layers = 0;
    int indexer_block_topk = 512;
    int indexer_sparse_threshold = 2051;

    bool is_full_attention(int layer) const {
        return layer >= 0 && layer < (int)layer_types.size() && layer_types[layer] == "full_attention";
    }
    bool is_linear_attention(int layer) const { return !is_full_attention(layer); }
    bool ple_before_layer(int layer0) const {
        // PLE keys are indexed by the next layer's 0-based index: ple_layer_ids=[2] inserts before layer 1.
        for (int id : ple_layer_ids) if (id - 1 == layer0) return true;
        return false;
    }

    static ModelConfig from_manifest(const Json& manifest) {
        const Json& cfg = manifest.at("config");
        const Json* tc = &cfg;
        if (cfg.contains("text_config")) tc = &cfg.at("text_config");
        ModelConfig c;
        auto get_i = [&](const char* k, int def) -> int {
            return tc->contains(k) && !tc->at(k).is_null() ? (int)tc->at(k).as_int() : def;
        };
        auto get_d = [&](const char* k, double def) -> double {
            return tc->contains(k) && !tc->at(k).is_null() ? tc->at(k).as_double() : def;
        };
        auto get_s = [&](const char* k, const std::string& def) -> std::string {
            return tc->contains(k) && tc->at(k).is_string() ? tc->at(k).as_string() : def;
        };
        c.model_type = get_s("model_type", "qwen4_moe_text");
        c.hidden_size = get_i("hidden_size", 2048);
        c.num_hidden_layers = get_i("num_hidden_layers", 40);
        if (tc->contains("layer_types")) {
            for (auto& e : tc->at("layer_types").arr) c.layer_types.push_back(e.as_string());
        }
        if ((int)c.layer_types.size() != c.num_hidden_layers) {
            c.layer_types.assign(c.num_hidden_layers, "linear_attention");
            for (int i = 0; i < c.num_hidden_layers; ++i)
                if ((i + 1) % 4 == 0) c.layer_types[i] = "full_attention";
        }
        c.hc_count = get_i("hc_count", 4);
        c.hc_lowrank = get_i("hc_lowrank", 256);
        c.head_dim = get_i("head_dim", 256);
        c.num_attention_heads = get_i("num_attention_heads", 16);
        c.num_key_value_heads = get_i("num_key_value_heads", 2);
        c.partial_rotary_factor = get_d("partial_rotary_factor", 0.25);
        c.rope_theta = get_d("rope_theta", 10000000.0);
        c.rms_norm_eps = get_d("rms_norm_eps", 1e-6);
        c.output_gate_type = get_s("output_gate_type", "silu");
        if (tc->contains("rope_parameters") && tc->at("rope_parameters").is_object()) {
            auto& rp = tc->at("rope_parameters");
            if (rp.contains("rope_theta") && rp.at("rope_theta").is_number()) c.rope_theta = rp.at("rope_theta").as_double();
            if (rp.contains("rope_type") && rp.at("rope_type").is_string()) c.rope_type = rp.at("rope_type").as_string();
            if (rp.contains("partial_rotary_factor") && rp.at("partial_rotary_factor").is_number())
                c.partial_rotary_factor = rp.at("partial_rotary_factor").as_double();
            if (rp.contains("mrope_interleaved")) c.mrope_interleaved = rp.at("mrope_interleaved").as_bool();
            if (rp.contains("mrope_section") && rp.at("mrope_section").is_array())
                for (auto& v : rp.at("mrope_section").arr) c.mrope_section.push_back((int)v.as_int());
        }
        c.rotary_dim = (int)std::floor(c.head_dim * c.partial_rotary_factor);
        if (tc->contains("rotary_dim") && !tc->at("rotary_dim").is_null()) c.rotary_dim = (int)tc->at("rotary_dim").as_int();

        c.linear_conv_kernel_dim = get_i("linear_conv_kernel_dim", 4);
        c.linear_key_head_dim = get_i("linear_key_head_dim", 128);
        c.linear_num_key_heads = get_i("linear_num_key_heads", 16);
        c.linear_num_value_heads = get_i("linear_num_value_heads", 32);
        c.linear_value_head_dim = get_i("linear_value_head_dim", 128);

        c.moe_intermediate_size = get_i("moe_intermediate_size", 512);
        c.num_experts = get_i("num_experts", 256);
        c.num_experts_per_tok = get_i("num_experts_per_tok", 8);
        c.shared_expert_intermediate_size = get_i("shared_expert_intermediate_size", 512);

        c.indexer_n_heads = get_i("indexer_n_heads", 4);
        c.indexer_kv_heads = get_i("indexer_kv_heads", 1);
        c.indexer_head_dim = get_i("indexer_head_dim", 128);
        c.indexer_budget = get_i("indexer_budget", 2048);
        c.indexer_compress_ratio = get_i("indexer_compress_ratio", 4);
        c.indexer_block_topk = c.indexer_budget / c.indexer_compress_ratio;
        c.indexer_sparse_threshold = 4 * c.indexer_block_topk + 3;

        if (tc->contains("ple_layer_ids") && tc->at("ple_layer_ids").is_array()) {
            for (auto& v : tc->at("ple_layer_ids").arr) c.ple_layer_ids.push_back((int)v.as_int());
        }
        c.has_ple = !c.ple_layer_ids.empty();
        c.ple_embed_dim = get_i("ple_embed_dim", c.hidden_size);
        c.ple_conv_kernel_size = get_i("ple_conv_kernel_size", 4);
        c.ngram_size = get_i("ngram_size", 3);
        c.heads_per_ngram = get_i("heads_per_ngram", 8);

        c.vocab_size = get_i("vocab_size", 248320);
        if (tc->contains("bos_token_id") && tc->at("bos_token_id").is_number()) c.bos_token_id = tc->at("bos_token_id").as_int();
        if (tc->contains("eos_token_id") && tc->at("eos_token_id").is_number()) c.eos_token_id = tc->at("eos_token_id").as_int();
        else if (tc->contains("eos_token_id") && tc->at("eos_token_id").is_array() && !tc->at("eos_token_id").arr.empty())
            c.eos_token_id = tc->at("eos_token_id").at(0).as_int();
        c.mtp_num_hidden_layers = get_i("mtp_num_hidden_layers", 0);
        c.mtp_use_dedicated_embeddings = tc->contains("mtp_use_dedicated_embeddings") && tc->at("mtp_use_dedicated_embeddings").as_bool();

        for (int i = 0; i < c.num_hidden_layers; ++i) {
            if (c.layer_types[i] == "full_attention") ++c.n_full_layers; else ++c.n_linear_layers;
        }
        return c;
    }
};

} // namespace xxq
