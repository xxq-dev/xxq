// Small shared helpers for the xxq engine translation units.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include <cuda_runtime_api.h>

#include "engine_log.hpp"
#include "../cuda/ops.hpp"
#include "../model/weights.hpp"

namespace xxq {
constexpr size_t kArenaFloats = 12u * 1024u * 1024u;  // 48 MiB decode activation bump arena
inline void cuda_ok(cudaError_t e, const char* what) { cuda::check_cuda(e, what); }
inline bool is_bf16(const TensorRef& t) { return t.dtype == "BF16"; }
inline bool ram_exclusive_mode() { return true; }
inline bool keep_decode_page_cache() { return true; }

inline size_t read_meminfo_bytes(const char* key) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t got = 0;
    const size_t klen = std::strlen(key);
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, key, klen) == 0) {
            unsigned long long v = 0;
            if (std::sscanf(line + klen, ": %llu kB", &v) == 1) { got = (size_t)v * 1024u; break; }
        }
    }
    std::fclose(f);
    return got;
}
inline size_t read_mem_available_bytes() { return read_meminfo_bytes("MemAvailable"); }
inline size_t read_mem_total_bytes() { return read_meminfo_bytes("MemTotal"); }
inline void lru_unlink(int s, std::vector<int>& prev, std::vector<int>& next, int& head, int& tail) {
    const int p = prev[(size_t)s], n = next[(size_t)s];
    if (p >= 0) next[(size_t)p] = n; else head = n;
    if (n >= 0) prev[(size_t)n] = p; else tail = p;
    prev[(size_t)s] = next[(size_t)s] = -1;
}
inline void lru_push_front(int s, std::vector<int>& prev, std::vector<int>& next, int& head, int& tail) {
    prev[(size_t)s] = -1;
    next[(size_t)s] = head;
    if (head >= 0) prev[(size_t)head] = s; else tail = s;
    head = s;
}
inline void lru_touch(int s, std::vector<int>& prev, std::vector<int>& next, int& head, int& tail) {
    if (head == s) return;
    lru_unlink(s, prev, next, head, tail);
    lru_push_front(s, prev, next, head, tail);
}
inline int lru_pop_back(std::vector<int>& prev, std::vector<int>& next, int& head, int& tail) {
    const int s = tail;
    lru_unlink(s, prev, next, head, tail);
    return s;
}
}  // namespace xxq
