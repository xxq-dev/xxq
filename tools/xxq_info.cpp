// xxq-info: inspect a packed xxq model directory.
#include <cstdio>
#include <string>
#include "loader/xxq_model.hpp"
using namespace xxq;
int main(int argc, char** argv) {
    try {
        if (argc < 2) { fprintf(stderr, "usage: %s <pack_dir>\n", argv[0]); return 2; }
        XxqModel m; m.open(argv[1]);
        printf("pack_dir: %s\n", m.pack_dir.c_str());
        printf("file_size: %llu (%.3f GiB)\n", (unsigned long long)m.file_size, m.file_size / 1073741824.0);
        printf("sections:\n");
        for (auto& kv : m.sections) {
            auto& s = kv.second;
            printf("  %-10s off=%-12llu size=%-12llu tensors=%zu sha=%s\n", s.name.c_str(),
                   (unsigned long long)s.offset, (unsigned long long)s.size, s.tensors.size(),
                   s.sha256.empty() ? "-" : s.sha256.substr(0, 12).c_str());
        }
        printf("experts: layers=%d experts/layer=%d record=%llu total=%d\n", m.n_layers, m.n_experts,
               (unsigned long long)m.expert_record_size, m.n_layers * m.n_experts);
        printf("ple: shards=%d rows/shard=%llu pages/shard=%llu rows/page=%llu row_bytes=%llu pages_total=%llu\n",
               m.ple_shards, (unsigned long long)m.ple_rows_per_shard, (unsigned long long)m.ple_pages_per_shard,
               (unsigned long long)m.ple_rows_per_page, (unsigned long long)m.ple_row_bytes, (unsigned long long)m.ple_pages_total);
        if (m.has_section("embed")) {
            auto& e = m.tensor("embed", "model.language_model.embed_tokens.weight");
            printf("embed: offset=%llu size=%llu shape=[%lld,%lld]\n", (unsigned long long)e.offset, (unsigned long long)e.size,
                   (long long)e.shape[0], (long long)e.shape[1]);
        }
        if (m.manifest.contains("config")) printf("config: embedded (%zu keys)\n", m.manifest.at("config").obj.size());
        else printf("config: NOT embedded\n");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "xxq-info: %s\n", e.what());
        return 1;
    }
}
