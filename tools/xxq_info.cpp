// xxq-info: inspect an original EXL3 safetensors model directory.
#include <cstdio>
#include <string>
#include "loader/model_source.hpp"
#ifndef XXQ_VERSION_STR
#define XXQ_VERSION_STR "dev"
#endif
using namespace xxq;
int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--version") { std::printf("xxq-info " XXQ_VERSION_STR "\n"); return 0; }
    try {
        if (argc < 2) { fprintf(stderr, "usage: %s <model_dir>\n", argv[0]); return 2; }
        ModelSource m;
        m.open(argv[1]);
        printf("model_dir: %s\n", m.model_dir.c_str());
        printf("source_bytes: %llu (%.3f GiB)\n", (unsigned long long)m.total_source_bytes,
               m.total_source_bytes / 1073741824.0);
        printf("sections:\n");
        for (auto& kv : m.sections) {
            auto& s = kv.second;
            printf("  %-10s size=%-12llu tensors=%zu\n", s.name.c_str(),
                   (unsigned long long)s.size, s.tensors.size());
        }
        printf("experts: layers=%d experts/layer=%d record=%llu source_block=%llu\n", m.n_layers,
               m.n_experts, (unsigned long long)m.expert_record_size,
               (unsigned long long)m.expert_source_bytes);
        printf("ple: shards=%d rows/shard=%llu row_bytes=%llu bytes=%llu file=%d\n", m.ple_shards,
               (unsigned long long)m.ple_rows_per_shard, (unsigned long long)m.ple_row_bytes,
               (unsigned long long)m.ple_bytes, m.ple_file);
        if (m.has_section("embed")) {
            auto& e = m.tensor("embed", "model.language_model.embed_tokens.weight");
            printf("embed: size=%llu shape=[%lld,%lld] src_offset=%llu\n", (unsigned long long)e.size,
                   (long long)e.shape[0], (long long)e.shape[1], (unsigned long long)e.src_offset);
        }
        if (m.manifest.contains("config")) printf("config: loaded (%zu keys)\n",
                                                  m.manifest.at("config").obj.size());
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "xxq-info: %s\n", e.what());
        return 1;
    }
}
