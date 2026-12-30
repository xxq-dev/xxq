#include "gpu_model.hpp"
#include "engine_common.hpp"
#include "engine_log.hpp"

#include "../cuda/vision_ops.hpp"
#include "../vision/preprocess.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <liburing.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>

#include "../cuda/exl3_gemv.hpp"
#include "../cuda/ggml_gemv.hpp"
#include "../cuda/prefill_ops.hpp"
#include "../cuda/qsa_indexer.hpp"
#include "../cuda/ops.hpp"
#include "../model/ngram.hpp"
#include "../quant/exl3.hpp"
#include "../quant/fp16.hpp"

namespace xxq {

void GpuModel::stage_mtp_experts_gguf(const int32_t* sel, int K) {
    const auto& el = W_.source.gguf_mtp_expert;
    const size_t rec = (size_t)el.record_bytes;
    if (!mtp_stage_dev_ || !mtp_stage_pin_ || K > mtp_stage_k_ || rec != mtp_stage_rec_)
        throw std::runtime_error("MTP GGUF expert staging buffer missing");
    for (int k = 0; k < K; ++k) {
        const uint64_t e = (uint64_t)sel[k];
        uint8_t* dst = mtp_stage_pin_ + (size_t)k * rec;
        if (mtp_exp_cache_host_ && e < (uint64_t)W_.cfg.num_experts) {
            std::memcpy(dst, mtp_exp_cache_host_ + e * rec, rec);
        } else {
            W_.source.read_at(el.file, dst + el.gate_off, (size_t)el.gate_bytes,
                              el.gate_tensor + e * el.gate_bytes);
            W_.source.read_at(el.file, dst + el.up_off, (size_t)el.up_bytes,
                              el.up_tensor + e * el.up_bytes);
            W_.source.read_at(el.file, dst + el.down_off, (size_t)el.down_bytes,
                              el.down_tensor + e * el.down_bytes);
        }
    }
    cuda_ok(cudaMemcpy(mtp_stage_dev_, mtp_stage_pin_, (size_t)K * rec,
                       cudaMemcpyHostToDevice),
            "mtp gguf expert stage h2d");
}

void GpuModel::gdn_layer_verify(const LayerWeights& lw, LayerStateDev& ls, const float* x_batch,
                                int m, float* out_batch) {
    const ModelConfig& cfg = W_.cfg;
    const int nk = cfg.linear_num_key_heads, nv = cfg.linear_num_value_heads;
    const int kd = cfg.linear_key_head_dim, vd = cfg.linear_value_head_dim;
    const int channels = 2 * nk * kd + nv * vd;
    const int zn = nv * vd;
    float* qkv = alloc_f32((size_t)m * channels);
    dense_gemv_rows(lw.gdn.in_qkv, x_batch, m, qkv, false);
    float* z = alloc_f32((size_t)m * zn);
    dense_gemv_rows(lw.gdn.in_z, x_batch, m, z, false);
    float* beta = alloc_f32((size_t)m * nv);
    float* gv = alloc_f32((size_t)m * nv);
    if (lw.gdn.a_is_ssm_neg) {
        cuda::gdn_ba_fused_batch_f32a(tensor_dev_u16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.in_a),
                                      is_bf16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.dt_bias),
                                      reinterpret_cast<const float*>(tensor_dev_ptr(lw.gdn.a_log)),
                                      x_batch, m, beta, gv, nv, D_);
    } else {
        cuda::gdn_ba_fused_batch(tensor_dev_u16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.in_a),
                                 is_bf16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.dt_bias),
                                 tensor_dev_u16(lw.gdn.a_log), x_batch, m, beta, gv, nv, D_);
    }
    float* conv_out = alloc_f32((size_t)m * channels);
    cuda::gdn_conv_chunk(qkv, tensor_dev_u16(lw.gdn.conv1d), ls.conv, conv_out, m, channels,
                         cfg.linear_conv_kernel_dim, 0);
    float* core = alloc_f32((size_t)m * zn);
    cuda::gdn_recurrence_chunk(conv_out, gv, beta, ls.gdn, core, m, nk, nv, kd, vd,
                               lw.gdn.vhead_interleaved, 0);
    float* norm_half = alloc_f32((size_t)m * zn);
    cuda::gated_rms_norm_sigmoid(core, tensor_dev_u16(lw.gdn.norm), z, norm_half, m * nv, vd,
                                 (float)cfg.rms_norm_eps, 0);
    dense_gemv_rows(lw.gdn.out_proj, norm_half, m, out_batch, false);

}

void GpuModel::moe_layer_verify(const LayerWeights& lw, int layer_idx, const float* x_batch,
                                int m, float* out_batch) {
    if (fc_swap_pending_) wait_pending_forecast_swaps();
    const ModelConfig& cfg = W_.cfg;
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts, K = cfg.num_experts_per_tok;
    // Gate logits: multi-row raw matvec preserves the exact single-row FMA order per row.
    float* logits = alloc_f32((size_t)m * E);
    cuda::matvec_raw_rows(tensor_dev_u16(lw.moe.gate), is_bf16(lw.moe.gate), x_batch, m, D_,
                          logits, E, 0, 0.0f);
    int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32((size_t)m * K));
    float* rw_dev = alloc_f32((size_t)m * K);
    cuda::moe_route_batch(logits, m, E, K, sel_dev, rw_dev, 0);
    cuda_ok(cudaEventRecord(route_kernel_ev_, 0), "verify route event");
    cuda_ok(cudaStreamWaitEvent(aux_stream_, route_kernel_ev_, 0), "verify aux wait route");
    cuda_ok(cudaMemcpyAsync(verify_sel_pin_, sel_dev, (size_t)m * K * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, aux_stream_), "verify sel d2h");
    cuda_ok(cudaMemcpyAsync(verify_rw_pin_, rw_dev, (size_t)m * K * sizeof(float),
                            cudaMemcpyDeviceToHost, aux_stream_), "verify rw d2h");
    cuda_ok(cudaEventRecord(route_copy_ev_, aux_stream_), "verify route copy event");

    // Shared expert (overlaps the route readback). In the default Q8 mode it is folded into the
    // grouped MoE kernels as extra expert tasks; in exact FP16 mode it keeps the per-row dense
    // path so reference greedy tokens are unchanged.
    const int kt_gu = H / 16, nt_gu = I / 16;
    const int kt_d = I / 16, nt_d = H / 16;
    const bool is_exl3_fmt = W_.source.format == ModelSource::Format::Exl3;
    const bool grouped = is_exl3_fmt && K <= 16 && kt_gu == 128 && nt_gu == 32 && kt_d == 32 &&
                         nt_d == 128;
    // Shared expert (5-bit EXL3 dense weights) overlaps the route readback.
    float* sg = alloc_f32((size_t)m);
    cuda::matvec_raw_rows(tensor_dev_u16(lw.moe.shared_gate), is_bf16(lw.moe.shared_gate),
                          x_batch, m, D_, sg, 1, 0, 0.0f);
    float* sdown = alloc_f32((size_t)m * H);
    float* sgy = alloc_f32((size_t)m * I);
    float* suy = alloc_f32((size_t)m * I);
    auto gemv_split_rows = [&](const LinearWeight& ref, const float* xin, int rows, float* yout,
                               bool round) {
        const int nout = ref.n_out;
        for (int off = 0; off < rows; off += 4096) {
            const int part = std::min(4096, rows - off);
            dense_gemv_rows(ref, xin + (size_t)off * D_, part,
                                 yout + (size_t)off * nout, round);
        }
    };
    gemv_split_rows(lw.moe.shared.gate, x_batch, m, sgy, true);
    gemv_split_rows(lw.moe.shared.up, x_batch, m, suy, true);
    if (W_.is_gguf) cuda::silu_mul_f32(sgy, suy, sgy, m * I, 0);
    else cuda::silu_mul_half(sgy, suy, sgy, m * I, 0);
    gemv_split_rows(lw.moe.shared.down, sgy, m, sdown, false);

    cuda_ok(cudaEventSynchronize(route_copy_ev_), "verify route sync");
    if ((trace_writer_.enabled() || forecaster_.loaded()) && !in_prefill_ && layer_idx >= 0 &&
        layer_idx < W_.cfg.num_hidden_layers) {
        const size_t L = (size_t)W_.cfg.num_hidden_layers;
        const size_t need = (size_t)m * L * (size_t)K;
        if (trace_ver_sel_.size() < need) {
            trace_ver_sel_.assign(need, 0);
            if (trace_writer_.enabled()) trace_ver_rw_.assign(need, 0);
        }
        for (int t = 0; t < m; ++t) {
            const size_t dst = ((size_t)t * L + (size_t)layer_idx) * (size_t)K;
            for (int k = 0; k < K; ++k) {
                trace_ver_sel_[dst + (size_t)k] = (uint8_t)verify_sel_pin_[(size_t)t * K + k];
                if (trace_writer_.enabled())
                    trace_ver_rw_[dst + (size_t)k] =
                        TraceWriter::float_to_f16(verify_rw_pin_[(size_t)t * K + k]);
            }
        }
    }
    for (int s : zc_pin_slots_) ram_protected_[(size_t)s] &= (uint8_t)~2u;
    zc_pin_slots_.clear();
    if (packed_experts_ && layer_idx >= 0 && layer_idx < W_.cfg.num_hidden_layers) {
        protect_clear();
        for (int i = 0; i < m * K; ++i)
            protect_add(layer_idx * E + verify_sel_pin_[(size_t)i]);
    }
    const ExpertLayout& L = W_.source.layout;
    const bool fast_multi = grouped && m >= 2 && m <= 8 && K == 8;
    const bool gguf_verify_fast = W_.is_gguf && m >= 1 && m * K <= 16 && H == 2048 && I == 512;
    if (!fast_multi && !gguf_verify_fast) {
        if (!in_prefill_) prefetch_experts_host_decode(layer_idx, verify_sel_pin_, m * K);
    }
    std::vector<uint8_t*> bases((size_t)m * K);
    if (!fast_multi && !gguf_verify_fast) {
        for (int t = 0; t < m; ++t)
            for (int k = 0; k < K; ++k) {
                const int ex = verify_sel_pin_[(size_t)t * K + k];
                const int key = layer_idx * E + ex;
                (void)key;
                uint8_t* bp = expert_slot_base(layer_idx, ex);
                if (!bp) bp = decode_expert_ptr(layer_idx, ex);
                bases[(size_t)t * K + (size_t)k] = bp;
            }
        finish_expert_copies(layer_idx);
    }
    if (fast_multi) {
        // 2..4 verified rows: resolve experts with the zero-copy/admission policy, launch the hit
        // subset while disk misses are prefetched and promoted misses are copied, then run the
        // remaining experts. Same per-expert kernels and split-K order as single-token decode.
        const int NR = m * K;
        constexpr uint64_t admit_k_v = 0;
        constexpr bool demote_v = true;
        const bool no_draft_promote = dflash2_.loaded();
        const bool use_zc = ram_slots_ > 0 && ram_pinned_ && !in_prefill_;
        const bool use_fc_admit_v = use_zc && forecaster_.ready() && fc_admit_on_;
        const bool layer_has_free_v = exp_layer_has_free(layer_idx);
        const float victim_s_v = (use_fc_admit_v && !layer_has_free_v)
                                 ? peek_vram_victim_score(layer_idx) : 0.0f;
        const uint32_t victim_f = (use_zc && !use_fc_admit_v && !layer_has_free_v)
                                  ? peek_vram_victim_freq(layer_idx) : 0;
        auto admitted_v = [&](int midx) {
            if (layer_has_free_v) return true;
            if (packed_experts_ && (layer_idx < 0 || exp_layer_slots_[(size_t)layer_idx] == 0))
                return false;
            if (use_fc_admit_v) return forecaster_.score(midx) >= victim_s_v + fc_admit_margin_;
            return admit_k_v == 0 ||
                   (uint64_t)(exp_freq_[(size_t)midx] + 8u) >= (uint64_t)victim_f * admit_k_v;
        };
        uint8_t is_row0[256];
        if (no_draft_promote) {
            std::memset(is_row0, 0, sizeof(is_row0));
            for (int e = 0; e < K && e < NR; ++e) is_row0[verify_sel_pin_[(size_t)e]] = 1;
        }
        std::vector<int> hit_e, miss_e, disk_pos;
        std::vector<int> disk_unique;
        std::vector<uint8_t*> bases_v((size_t)NR, nullptr);
        // Resolve each unique expert ID once so duplicates share the same VRAM/RAM/disk decision
        // and are never prefetched or promoted multiple times in one layer.
        std::vector<int8_t> exp_state((size_t)E, -1);  // -1=unseen, 0=hit, 1=miss, 2=disk
        std::vector<uint8_t*> exp_base_cache((size_t)E, nullptr);
        int pending_midx[64];
        int n_pending = 0;
        auto is_pending = [&](int mkey) {
            for (int i = 0; i < n_pending; ++i)
                if (pending_midx[i] == mkey) return true;
            return false;
        };
        for (int e = 0; e < NR; ++e) {
            const int expert = verify_sel_pin_[(size_t)e];
            if (exp_state[(size_t)expert] >= 0) {
                bases_v[(size_t)e] = exp_base_cache[(size_t)expert];
                if (exp_state[(size_t)expert] == 0) hit_e.push_back(e);
                else if (exp_state[(size_t)expert] == 1) miss_e.push_back(e);
                else disk_pos.push_back(e);
                continue;
            }
            const int midx = layer_idx * E + expert;
            const int slot = (midx >= 0 && midx < (int)exp_map_.size()) ? exp_map_[(size_t)midx] : -1;
            if (!use_zc) {
                exp_state[(size_t)expert] = 1;
                miss_e.push_back(e);
            } else if (slot >= 0) {
                uint8_t* b = expert_slot_base(layer_idx, expert);
                bases_v[(size_t)e] = exp_base_cache[(size_t)expert] = b;
                // If an earlier row promoted this same expert in this loop, keep it behind sync.
                if (is_pending(midx)) { exp_state[(size_t)expert] = 1; miss_e.push_back(e); }
                else { exp_state[(size_t)expert] = 0; hit_e.push_back(e); }
            } else if (midx >= 0 && midx < (int)ram_map_.size() && ram_map_[(size_t)midx] >= 0) {
                const bool allow_p = !no_draft_promote || is_row0[expert];
                if (allow_p && admitted_v(midx)) {
                    uint8_t* b = demote_v ? promote_expert_demote(layer_idx, expert)
                                          : expert_slot_base(layer_idx, expert);
                    bases_v[(size_t)e] = exp_base_cache[(size_t)expert] = b;
                    if (n_pending < 64) pending_midx[n_pending++] = midx;
                    exp_state[(size_t)expert] = 1;
                    miss_e.push_back(e);
                } else {
                    uint8_t* b = decode_expert_ptr(layer_idx, expert);
                    bases_v[(size_t)e] = exp_base_cache[(size_t)expert] = b;
                    exp_state[(size_t)expert] = 0;
                    hit_e.push_back(e);
                }
            } else {
                exp_state[(size_t)expert] = 2;
                disk_unique.push_back(expert);
                disk_pos.push_back(e);
            }
        }
        float* dy_all = alloc_f32((size_t)NR * H);
        auto run_set = [&](const std::vector<int>& es) {
            const int total = (int)es.size();
            if (total <= 0) return;
            // Group assignment indices in `es` by unique expert ID (reads each weight once).
            int exp_to_u[256];
            std::memset(exp_to_u, -1, sizeof(exp_to_u));
            cuda::MoeDedupGuItem gu_items[64];
            cuda::MoeDedupDownItem dn_items[64];
            int n_unique = 0;
            for (int i = 0; i < total; ++i) {
                const int e = es[(size_t)i];
                const int expert = verify_sel_pin_[(size_t)e];
                int u = exp_to_u[expert];
                if (u < 0) {
                    u = n_unique++;
                    exp_to_u[expert] = u;
                    uint8_t* base = bases_v[(size_t)e];
                    auto u16 = [&](uint64_t o) { return reinterpret_cast<const uint16_t*>(base + o); };
                    gu_items[u].gate_trellis = u16(L.gate_trellis);
                    gu_items[u].gate_suh = u16(L.gate_suh);
                    gu_items[u].gate_svh = u16(L.gate_svh);
                    gu_items[u].up_trellis = u16(L.up_trellis);
                    gu_items[u].up_suh = u16(L.up_suh);
                    gu_items[u].up_svh = u16(L.up_svh);
                    gu_items[u].n_rows = 0;
                    dn_items[u].down_trellis = u16(L.down_trellis);
                    dn_items[u].down_suh = u16(L.down_suh);
                    dn_items[u].down_svh = u16(L.down_svh);
                    dn_items[u].n_rows = 0;
                }
                const int r = gu_items[u].n_rows++;
                gu_items[u].tok_rows[r] = e / K;
                gu_items[u].out_slots[r] = i;
                dn_items[u].n_rows = r + 1;
                dn_items[u].in_slots[r] = i;
                dn_items[u].out_slots[r] = e;
            }
            const size_t saved_a = arena_used_;
            float* gu_gate = alloc_f32((size_t)total * I);
            float* gu_up = alloc_f32((size_t)total * I);
            cuda::moe_gate_up_dedup(gu_items, n_unique, x_batch, D_, gu_gate, gu_up, I,
                                    kt_gu, nt_gu, exl3_ws_, 0);
            cuda::silu_mul_half(gu_gate, gu_up, gu_gate, total * I);
            cuda::moe_down_dedup(dn_items, n_unique, gu_gate, I, dy_all, H,
                                 kt_d, nt_d, exl3_ws_, 0);
            arena_used_ = saved_a;
        };
        // Hit + zero-copy experts first (shared expert runs on the dense path while the route is
        // read back), overlapping prefetch/promotion of disk misses.
        run_set(hit_e);
        if (!disk_unique.empty()) {
            std::vector<int32_t> dsel(disk_unique.size());
            for (size_t i = 0; i < disk_unique.size(); ++i) dsel[i] = disk_unique[i];
            prefetch_experts_host_decode(layer_idx, dsel.data(), (int)dsel.size());
            for (int expert : disk_unique) {
                const int midx = layer_idx * E + expert;
                const bool allow_p = !no_draft_promote || is_row0[expert];
                uint8_t* b = (allow_p && admitted_v(midx))
                    ? (demote_v ? promote_expert_demote(layer_idx, expert)
                                : expert_slot_base(layer_idx, expert))
                    : decode_expert_ptr(layer_idx, expert);
                exp_base_cache[(size_t)expert] = b;
            }
            for (int e : disk_pos) {
                bases_v[(size_t)e] = exp_base_cache[(size_t)verify_sel_pin_[(size_t)e]];
                miss_e.push_back(e);
            }
        }
        if (!miss_e.empty()) {
            if (!use_zc) {
                std::vector<int32_t> msel;
                msel.reserve(miss_e.size());
                std::vector<uint8_t> seen((size_t)E, 0);
                for (int e : miss_e) {
                    const int ex = verify_sel_pin_[(size_t)e];
                    if (!seen[(size_t)ex]) { seen[(size_t)ex] = 1; msel.push_back(ex); }
                }
                if (!in_prefill_) prefetch_experts_host_decode(layer_idx, msel.data(), (int)msel.size());
                for (int ex : msel) exp_base_cache[(size_t)ex] = expert_slot_base(layer_idx, ex);
                for (int e : miss_e)
                    bases_v[(size_t)e] = exp_base_cache[(size_t)verify_sel_pin_[(size_t)e]];
            }
            finish_expert_copies(layer_idx);
            run_set(miss_e);
        }
        cuda::moe_weighted_finalize_grouped_multi(dy_all, rw_dev, sdown, sg, out_batch, m, H, K, 0);
        return;
    }
    if (gguf_verify_fast) {
        const GgufExpertLayout& el = W_.source.gguf_expert.at((size_t)layer_idx);
        const int NR = m * K;
        // Resolve every selected expert zero-copy (VRAM slot, pinned RAM record, or disk load),
        // without promoting draft-only experts or issuing per-expert host prefetch copies.
        for (int e = 0; e < NR; ++e) {
            const int ex = verify_sel_pin_[(size_t)e];
            const int midx = layer_idx * E + ex;
            uint8_t* bp = nullptr;
            if (midx >= 0 && midx < (int)exp_map_.size() && exp_map_[(size_t)midx] >= 0)
                bp = expert_slot_base(layer_idx, ex);
            else
                bp = decode_expert_ptr(layer_idx, ex);
            bases[(size_t)e] = bp;
        }
        float* dy_all_v = alloc_f32((size_t)NR * H);
        float* act_all_v = alloc_f32((size_t)NR * I);
        cuda::GgmlGroupedGateUp gup{};
        cuda::GgmlGroupedDown gdn{};
        gup.n_in = H;
        gup.n_out = I;
        gdn.n_in = I;
        gdn.n_out = H;
        for (int t = 0; t < m; ++t) {
            for (int k = 0; k < K; ++k) {
                const int e = t * K + k;
                const uint8_t* base = bases[(size_t)e];
                if (!base) throw std::runtime_error("verify expert pointer missing");
                gup.gate[e] = base + el.gate_off;
                gup.up[e] = base + el.up_off;
                gup.act[e] = act_all_v + (size_t)e * I;
                gup.x[e] = x_batch + (size_t)t * D_;
                gdn.down[e] = base + el.down_off;
                gdn.x[e] = act_all_v + (size_t)e * I;
                gdn.y[e] = dy_all_v + (size_t)e * H;
            }
        }
        if (!cuda::ggml_moe_gate_up_silu_grouped(gup, NR, el.gate_type, 0))
            throw std::runtime_error("ggml grouped verify gate/up failed");
        if (!cuda::ggml_moe_down_grouped(gdn, NR, el.down_type, 0))
            throw std::runtime_error("ggml grouped verify down failed");
        cuda::moe_weighted_finalize_grouped_multi(dy_all_v, rw_dev, sdown, sg, out_batch, m, H, K, 0);
        for (int s_ : zc_pin_slots_) ram_protected_[(size_t)s_] &= (uint8_t)~2u;
        zc_pin_slots_.clear();
        return;
    }
    for (int t = 0; t < m; ++t) {
        const float* x_row = x_batch + (size_t)t * D_;
        float* out_row = out_batch + (size_t)t * D_;
        if (grouped) {
            cuda::MoeGateUpExpert gu[32];
            for (int k = 0; k < K; ++k) {
                uint8_t* base = bases[(size_t)t * K + k];
                auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
                gu[k].gate_trellis = u16(L.gate_trellis);
                gu[k].gate_suh = u16(L.gate_suh);
                gu[k].gate_svh = u16(L.gate_svh);
                gu[k].up_trellis = u16(L.up_trellis);
                gu[k].up_suh = u16(L.up_suh);
                gu[k].up_svh = u16(L.up_svh);
            }
            float* gu_gate = alloc_f32((size_t)K * I);
            float* gu_up = alloc_f32((size_t)K * I);
            cuda::moe_gate_up_grouped(gu, K, kt_gu, nt_gu, 8, x_row, gu_gate, gu_up, I, exl3_ws_, 0);
            cuda::silu_mul_half(gu_gate, gu_up, gu_gate, K * I);
            float* dy_all = alloc_f32((size_t)K * H);
            cuda::MoeDownExpert dn[32];
            for (int k = 0; k < K; ++k) {
                uint8_t* base = bases[(size_t)t * K + k];
                auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
                dn[k].down_trellis = u16(L.down_trellis);
                dn[k].down_suh = u16(L.down_suh);
                dn[k].down_svh = u16(L.down_svh);
                dn[k].x = gu_gate + (size_t)k * I;
                dn[k].y = dy_all + (size_t)k * H;
            }
            cuda::moe_down_grouped(dn, K, kt_d, nt_d, 4, exl3_ws_, 0);
            cuda::moe_weighted_finalize_grouped(dy_all, rw_dev + (size_t)t * K,
                                                sdown + (size_t)t * H, sg + (size_t)t, out_row, H, K);
        } else {
            float* routed = alloc_f32(H);
            cuda_ok(cudaMemset(routed, 0, H * sizeof(float)), "memset routed");
            for (int k = 0; k < K; ++k) {
                uint8_t* base = bases[(size_t)t * K + k];
                float* gy = alloc_f32(I);
                if (!is_exl3_fmt) {
                    expert_gemv(base, layer_idx, 0, x_row, gy, false);
                    float* uy = alloc_f32(I);
                    expert_gemv(base, layer_idx, 1, x_row, uy, false);
                    cuda::silu_mul_f32(gy, uy, gy, I);
                    float* dy = alloc_f32(H);
                    expert_gemv(base, layer_idx, 2, gy, dy, false);
                    cuda::weighted_add(routed, dy, verify_rw_pin_[(size_t)t * K + k], H);
                } else {
                    auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
                    gemv_exl3_ptrs(u16(L.gate_trellis), u16(L.gate_suh), u16(L.gate_svh), kt_gu, nt_gu,
                                   64, x_row, gy, 1);
                    float* uy = alloc_f32(I);
                    gemv_exl3_ptrs(u16(L.up_trellis), u16(L.up_suh), u16(L.up_svh), kt_gu, nt_gu, 64,
                                   x_row, uy, 1);
                    cuda::silu_mul_half(gy, uy, gy, I);
                    float* dy = alloc_f32(H);
                    gemv_exl3_ptrs(u16(L.down_trellis), u16(L.down_suh), u16(L.down_svh), kt_d, nt_d, 64,
                                   gy, dy, 0);
                    cuda::weighted_add(routed, dy, verify_rw_pin_[(size_t)t * K + k], H);
                }
            }
            cuda::moe_finalize(routed, sdown + (size_t)t * H, sg + (size_t)t, out_row, H);
        }
    }
}

void GpuModel::hc_mix_verify(const HCWeights& hc, const float* streams_batch, int m, bool combine,
                             float* post_batch, float* mixed_batch) {
    const int hc_dim = H_ * D_;
    const int rank = hc.down.n_out;
    if (hc.down.n_in != hc_dim) throw std::runtime_error("hc down shape");
    float* normed = alloc_f32(m * hc_dim);
    cuda::rms_norm(streams_batch, tensor_dev_u16(hc.hc_norm), is_bf16(hc.hc_norm), normed, m * H_,
                   D_, H_, 1.0f, (float)W_.cfg.rms_norm_eps, 1, false);
    float* dm = alloc_f32(m * rank);
    if (combine && !hc.inject.valid()) throw std::runtime_error("hc inject missing");
    const bool raw_fast = hc.down.is_raw() && hc.up.is_raw() &&
                          (!combine || hc.inject.is_raw()) &&
                          (hc.down.t.dtype == "F16" || hc.down.t.dtype == "BF16");
    if (raw_fast && m <= 8 && (hc_dim & 7) == 0 && (rank & 7) == 0 && H_ == 4 &&
        (size_t)m * rank <= 4096) {
        cuda::hc_down_inject_multi(tensor_dev_u16(hc.down.t), is_bf16(hc.down.t),
                                   combine ? tensor_dev_u16(hc.inject.t) : nullptr,
                                   combine ? is_bf16(hc.inject.t) : false,
                                   normed, dm, post_batch, m, rank, H_, hc_dim, 0);
        cuda::hc_up_mixed_multi(tensor_dev_u16(hc.up.t), is_bf16(hc.up.t),
                                dm, normed, mixed_batch, m, rank, H_, D_, 0);
        return;
    }
    dense_gemv_rows(hc.down, normed, m, dm, false);
    cuda::silu_div(dm, dm, m * rank, (float)H_);
    float* g = alloc_f32(m * hc_dim);
    dense_gemv_rows(hc.up, dm, m, g, false);
    cuda::hc_mixed_batch(normed, g, mixed_batch, m, H_, D_, 0);
    if (combine) {
        float* dinj = alloc_f32(m * H_);
        dense_gemv_rows(hc.inject, normed, m, dinj, false);
        cuda::hc_post_batch(dinj, post_batch, m, H_, 0);
    }
}

void GpuModel::ensure_verify_buffers() {
    if (verify_buffers_allocated_) return;
    const ModelConfig& cfg = W_.cfg;
    if ((int)gdn_layer_ord_.size() != cfg.num_hidden_layers) {
        gdn_layer_ord_.assign((size_t)cfg.num_hidden_layers, -1);
        n_gdn_layers_ = 0;
        for (int i = 0; i < cfg.num_hidden_layers; ++i)
            if (!W_.layers[i].is_full) gdn_layer_ord_[(size_t)i] = n_gdn_layers_++;
    }
    const size_t hc = (size_t)H_ * D_;
    const size_t conv_bytes = (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                       cfg.linear_num_value_heads * cfg.linear_value_head_dim) *
                              cfg.linear_conv_kernel_dim * 2;
    const size_t gdn_bytes = (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                             cfg.linear_value_head_dim * 2;
    snap_gdn_bytes_ = (size_t)n_gdn_layers_ * (conv_bytes + gdn_bytes);
    cuda_ok(cudaMalloc(&snap_gdn_, snap_gdn_bytes_), "mtp snap gdn");
    if (W_.has_ple) {
        int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        snap_ple_bytes_ = hc * (size_t)win * 2;
        cuda_ok(cudaMalloc(&snap_ple_, snap_ple_bytes_), "mtp snap ple");
    }
    cuda_ok(cudaMalloc(&verify_hidden_dev_, (size_t)max_verify_rows_ * hc * sizeof(float)),
             "mtp verify hidden");
    cuda_ok(cudaMalloc(&verify_gdn_mixed_,
                       (size_t)n_gdn_layers_ * (size_t)max_verify_rows_ * D_ * sizeof(float)),
             "mtp verify gdn mixed");
    cuda_ok(cudaMalloc(&verify_ple_normed_, (size_t)max_verify_rows_ * hc * sizeof(float)),
             "mtp verify ple normed");
    const size_t raw_slot_bytes = (size_t)4 * cfg.indexer_head_dim * 2;
    cuda_ok(cudaMalloc(&snap_qsa_raw_, (size_t)n_qsa_ * raw_slot_bytes), "mtp snap qsa raw");
    cuda_ok(cudaMalloc(&verify_qsa_raw_,
                       (size_t)n_qsa_ * (size_t)max_verify_rows_ * cfg.indexer_head_dim * 2),
             "mtp verify qsa raw");
    cuda_ok(cudaHostAlloc(&verify_sel_pin_,
                          (size_t)max_verify_rows_ * (size_t)cfg.num_experts_per_tok * sizeof(int32_t),
                          cudaHostAllocDefault), "verify sel pin");
    cuda_ok(cudaHostAlloc(&verify_rw_pin_,
                          (size_t)max_verify_rows_ * (size_t)cfg.num_experts_per_tok * sizeof(float),
                          cudaHostAllocDefault), "verify rw pin");
    ensure_argmax_buffers(max_verify_rows_);
    vram_bytes_ += snap_gdn_bytes_ + snap_ple_bytes_ +
                   (size_t)max_verify_rows_ * hc * sizeof(float) * 2 +
                   (size_t)n_gdn_layers_ * (size_t)max_verify_rows_ * D_ * sizeof(float) +
                   (size_t)n_qsa_ * raw_slot_bytes +
                   (size_t)n_qsa_ * (size_t)max_verify_rows_ * cfg.indexer_head_dim * 2;
    verify_buffers_allocated_ = true;
}

void GpuModel::ensure_argmax_buffers(int rows) {
    const int want = std::max(rows, max_verify_rows_);
    if (argmax_scratch_ && argmax_capacity_rows_ >= want) return;
    const size_t per_row = (size_t)cuda::kArgmaxBlocks * 2 * sizeof(float) + sizeof(int32_t);
    const size_t old_bytes = (size_t)argmax_capacity_rows_ * per_row;
    if (argmax_scratch_) { cudaFree(argmax_scratch_); argmax_scratch_ = nullptr; }
    if (argmax_out_dev_) { cudaFree(argmax_out_dev_); argmax_out_dev_ = nullptr; }
    if (argmax_pin_) { cudaFreeHost(argmax_pin_); argmax_pin_ = nullptr; }
    const size_t am_scratch = (size_t)want * cuda::kArgmaxBlocks * 2 * sizeof(float);
    cuda_ok(cudaMalloc(&argmax_scratch_, am_scratch), "cudaMalloc argmax scratch");
    cuda_ok(cudaMalloc(&argmax_out_dev_, (size_t)want * sizeof(int32_t)),
             "cudaMalloc argmax out");
    cuda_ok(cudaHostAlloc(&argmax_pin_, (size_t)want * sizeof(int32_t), cudaHostAllocDefault),
             "argmax pin");
    const size_t new_bytes = (size_t)want * per_row;
    vram_bytes_ = vram_bytes_ + new_bytes - old_bytes;
    argmax_capacity_rows_ = want;
}

void GpuModel::replay_target_state(int k, const int64_t* tokens, const int64_t saved_ple_ids[2]) {
    const ModelConfig& cfg = W_.cfg;
    const size_t conv_bytes = (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                       cfg.linear_num_value_heads * cfg.linear_value_head_dim) *
                              cfg.linear_conv_kernel_dim * 2;
    const size_t gdn_bytes = (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                             cfg.linear_value_head_dim * 2;
    const size_t layer_bytes = conv_bytes + gdn_bytes;
    // Restore recurrent snapshots (GDN conv+gdn and PLE conv).
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        const int g = gdn_layer_ord_[(size_t)i];
        if (g < 0) continue;
        LayerStateDev& ls = state_dev_[(size_t)i];
        const uint8_t* src = snap_gdn_ + (size_t)g * layer_bytes;
        cuda_ok(cudaMemcpyAsync(ls.conv, src, conv_bytes, cudaMemcpyDeviceToDevice, 0), "restore conv");
        cuda_ok(cudaMemcpyAsync(ls.gdn, src + conv_bytes, gdn_bytes, cudaMemcpyDeviceToDevice, 0),
                "restore gdn");
    }
    if (W_.has_ple && snap_ple_) {
        cuda_ok(cudaMemcpyAsync(ple_conv_state_, snap_ple_, snap_ple_bytes_,
                                cudaMemcpyDeviceToDevice, 0), "restore ple conv");
    }
    // Replay accepted GDN layers with the exact mixed inputs captured during verification.
    arena_used_ = 0;
    float* dummy_out = alloc_f32((size_t)k * D_);
    const size_t base = arena_used_;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        const int g = gdn_layer_ord_[(size_t)i];
        if (g < 0) continue;
        const float* mixed = verify_gdn_mixed_ +
            ((size_t)g * (size_t)max_verify_rows_ * (size_t)D_);
        for (int t = 0; t < k; ++t) {
            arena_used_ = base;
            gdn_layer_gpu(W_.layers[i], state_dev_[(size_t)i], mixed + (size_t)t * D_,
                          dummy_out + (size_t)t * D_);
        }
    }
    if (W_.has_ple) {
        const int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        const int hc_dim = H_ * D_;
        for (int t = 0; t < k; ++t) {
            cuda::ple_conv_push(ple_conv_state_, verify_ple_normed_ + (size_t)t * hc_dim,
                                hc_dim, win, 0);
        }
        // Advance PLE token history by the accepted tokens.
        int64_t a = saved_ple_ids[0], b = saved_ple_ids[1];
        for (int t = 0; t < k; ++t) {
            const int64_t tok = tokens[t];
            a = b; b = tok;
            (void)a;
        }
        ple_ids_[0] = (k == 1) ? saved_ple_ids[1] : tokens[k - 2];
        ple_ids_[1] = tokens[k - 1];
    }
    // Restore QSA raw_block per layer and replay accepted raw rows into their slots.
    const int id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const size_t raw_slot_u16 = (size_t)4 * id;
    const int64_t pos0 = cache_len_;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (!W_.layers[i].is_full) continue;
        const int slot = qsa_slot_.at(i);
        LayerStateDev& ls = state_dev_[(size_t)i];
        if (!ls.raw_block || !verify_qsa_raw_) continue;
        cuda_ok(cudaMemcpyAsync(ls.raw_block, snap_qsa_raw_ + (size_t)slot * raw_slot_u16,
                                raw_slot_u16 * 2, cudaMemcpyDeviceToDevice, 0),
                "restore qsa raw snap");
        cuda::restore_index_raw_slots(
            verify_qsa_raw_ + ((size_t)slot * (size_t)max_verify_rows_ * (size_t)id), k, pos0,
            cr, id, ls.raw_block, 0);
    }
    arena_used_ = 0;
}

void GpuModel::qsa_layer_verify(const LayerWeights& lw, LayerStateDev& ls,
                                const float* mixed_batch, int m, int64_t pos0, float* out_batch) {
    const ModelConfig& cfg = W_.cfg;
    const int qh = cfg.num_attention_heads, kvh = cfg.num_key_value_heads, hd = cfg.head_dim;
    const int qdim = qh * hd, kvdim = kvh * hd;
    const int ih = cfg.indexer_n_heads, id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const float eps = (float)cfg.rms_norm_eps;
    const int layer_idx = (int)(&ls - state_dev_.data());
    const int slot = qsa_slot_.at(layer_idx);
    const int qk_stride = (ih + 1) * id;
    const int nmax = 2060;

    float* qk_all = alloc_f32((size_t)m * qk_stride);
    dense_gemv_rows(lw.qsa.index_qk, mixed_batch, m, qk_all, true);
    if (verify_qsa_raw_) {
        cuda::capture_index_raw_rows(qk_all, m, qk_stride, ih, id,
            verify_qsa_raw_ + ((size_t)slot * (size_t)max_verify_rows_ * (size_t)id), 0);
    }
    float* qg_all = alloc_f32((size_t)m * qh * 2 * hd);
    dense_gemv_rows(lw.qsa.q_proj, mixed_batch, m, qg_all, true);
    float* kp_all = alloc_f32((size_t)m * kvdim);
    dense_gemv_rows(lw.qsa.k_proj, mixed_batch, m, kp_all, true);
    float* vp_all = alloc_f32((size_t)m * kvdim);
    dense_gemv_rows(lw.qsa.v_proj, mixed_batch, m, vp_all, true);

    // Update raw block / pooled indexer state for the batch (arbitrary pos0 alignment).
    const size_t raw_bytes = (size_t)cr * id * sizeof(uint16_t);
    float* raw_old = alloc_f32((int)((raw_bytes + 3) / 4));
    cuda_ok(cudaMemcpyAsync(raw_old, ls.raw_block, raw_bytes, cudaMemcpyDeviceToDevice, 0),
            "verify raw snap");
    cuda::qsa_raw_tail(qk_all, ls.raw_block, pos0, m, cr, qk_stride, ih, 0);
    const int64_t bi_first = pos0 / cr;
    const int64_t nb_done = (pos0 + (int64_t)m) / cr - pos0 / cr;
    if (nb_done > 0) {
        if ((uint64_t)(bi_first + nb_done - 1) >= pooled_blocks_cap_)
            throw std::runtime_error("verify QSA pooled capacity exceeded");
        cuda::qsa_pool_batch(qk_all, raw_old, tensor_dev_u16(lw.qsa.k_layernorm),
                             is_bf16(lw.qsa.k_layernorm), ls.pooled, pos0, bi_first, nb_done,
                             qk_stride, ih, eps, inv_freq_dev_, mrope_ptr(), 0);
    }

    float* qrope_all = alloc_f32((size_t)m * qdim);
    float* gg_all = alloc_f32((size_t)m * qdim);
    cuda::qsa_q_prep_batch(qg_all, qrope_all, gg_all, tensor_dev_u16(lw.qsa.q_norm),
                           is_bf16(lw.qsa.q_norm), pos0, m, qh, eps, inv_freq_dev_, mrope_ptr(), 0);
    float* qidx_all = alloc_f32((size_t)m * ih * id);
    cuda::qsa_index_q_prep(qk_all, tensor_dev_u16(lw.qsa.q_layernorm),
                           is_bf16(lw.qsa.q_layernorm), qidx_all, pos0, 0, m, qk_stride, ih, id,
                           eps, inv_freq_dev_, mrope_ptr(), 0);

    // fp16 K/V for this batch.
    const size_t kv_u16 = (size_t)m * kvdim;
    uint16_t* temp_k = reinterpret_cast<uint16_t*>(alloc_f32((int)((kv_u16 * 2 + 3) / 4)));
    uint16_t* temp_v = reinterpret_cast<uint16_t*>(alloc_f32((int)((kv_u16 * 2 + 3) / 4)));
    cuda::qsa_kv_prep_batch(kp_all, vp_all, tensor_dev_u16(lw.qsa.k_norm),
                            is_bf16(lw.qsa.k_norm), temp_k, temp_v, pos0, m, kvh, kvdim, eps,
                            inv_freq_dev_, mrope_ptr(), 0);
    int8_t* temp_kq = nullptr;
    int8_t* temp_vq = nullptr;
    uint16_t* temp_ks = nullptr;
    uint16_t* temp_vs = nullptr;
    if (kv_q8_) {
        const size_t qbytes = (size_t)m * (size_t)kvdim;
        temp_kq = reinterpret_cast<int8_t*>(alloc_f32((int)((qbytes + 3) / 4)));
        temp_vq = reinterpret_cast<int8_t*>(alloc_f32((int)((qbytes + 3) / 4)));
        temp_ks = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)m * kv_scale_count_ * sizeof(uint16_t) + 3) / 4)));
        temp_vs = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)m * kv_scale_count_ * sizeof(uint16_t) + 3) / 4)));
        cuda::quantize_kv_half_to_q8(temp_k, temp_v, temp_kq, temp_vq, temp_ks, temp_vs, m,
                                     kvdim, kv_heads_, 0);
        // Keep GPU mirror populated for positions within mirror capacity.
        if (ls.kq_cache && pos0 < gpu_kv_cap_) {
            const int m1 = (int)std::min<int64_t>(m, (int64_t)gpu_kv_cap_ - pos0);
            if (m1 > 0) {
                cuda_ok(cudaMemcpyAsync(ls.kq_cache + (size_t)pos0 * kvdim, temp_kq,
                                        (size_t)m1 * kvdim, cudaMemcpyDeviceToDevice, 0),
                         "verify q8 mirror k");
                cuda_ok(cudaMemcpyAsync(ls.vq_cache + (size_t)pos0 * kvdim, temp_vq,
                                        (size_t)m1 * kvdim, cudaMemcpyDeviceToDevice, 0),
                         "verify q8 mirror v");
                cuda_ok(cudaMemcpyAsync(ls.kq_scale + (size_t)pos0 * kv_scale_count_, temp_ks,
                                        (size_t)m1 * kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "verify q8 mirror ks");
                cuda_ok(cudaMemcpyAsync(ls.vq_scale + (size_t)pos0 * kv_scale_count_, temp_vs,
                                        (size_t)m1 * kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "verify q8 mirror vs");
            }
        }
        if (kv_gpu_mapped_) {
            if (!ensure_kv_registered(slot, (pos0 + m - 1) / 4))
                throw std::runtime_error("verify KV chunk registration failed");
            const size_t blk_b = (size_t)kv_block_bytes();
            uint8_t* slot_map = reinterpret_cast<uint8_t*>(kv_map_dev_) +
                                (size_t)slot * (size_t)kv_.max_blocks() * blk_b;
            cuda::store_kv_planar_batch_q8(temp_kq, temp_vq, temp_ks, temp_vs, slot_map, pos0, m,
                                           kvdim, kv_heads_, 0);
        } else {
            std::vector<int8_t> hk((size_t)m * kvdim), hv((size_t)m * kvdim);
            std::vector<uint16_t> hks((size_t)m * kv_scale_count_),
                hvs((size_t)m * kv_scale_count_);
            cuda_ok(cudaMemcpyAsync(hk.data(), temp_kq, (size_t)m * kvdim,
                                    cudaMemcpyDeviceToHost, 0), "verify q8 kv k d2h");
            cuda_ok(cudaMemcpyAsync(hv.data(), temp_vq, (size_t)m * kvdim,
                                    cudaMemcpyDeviceToHost, 0), "verify q8 kv v d2h");
            cuda_ok(cudaMemcpyAsync(hks.data(), temp_ks,
                                    (size_t)m * kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, 0), "verify q8 kv ks d2h");
            cuda_ok(cudaMemcpyAsync(hvs.data(), temp_vs,
                                    (size_t)m * kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, 0), "verify q8 kv vs d2h");
            cuda_ok(cudaStreamSynchronize(0), "verify q8 kv d2h sync");
            for (int t = 0; t < m; ++t)
                kv_.append_token_q8(slot, pos0 + t, hk.data() + (size_t)t * kvdim,
                                    hv.data() + (size_t)t * kvdim,
                                    hks.data() + (size_t)t * kv_scale_count_,
                                    hvs.data() + (size_t)t * kv_scale_count_);
        }
    } else {
        // Keep GPU mirror populated for positions within mirror capacity.
        if (ls.k_cache && pos0 < gpu_kv_cap_) {
            const int m1 = (int)std::min<int64_t>(m, (int64_t)gpu_kv_cap_ - pos0);
            if (m1 > 0) {
                cuda_ok(cudaMemcpyAsync(ls.k_cache + (size_t)pos0 * kvdim, temp_k,
                                        (size_t)m1 * kvdim * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "verify mirror k");
                cuda_ok(cudaMemcpyAsync(ls.v_cache + (size_t)pos0 * kvdim, temp_v,
                                        (size_t)m1 * kvdim * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "verify mirror v");
            }
        }
        // Authoritative host RAM KV store write (mapped fast path or CPU copy).
        if (kv_gpu_mapped_) {
            if (!ensure_kv_registered(slot, (pos0 + m - 1) / 4))
                throw std::runtime_error("verify KV chunk registration failed");
            const size_t slot_u16 = (size_t)slot * (size_t)kv_.max_blocks() * (size_t)(8 * kvdim);
            cuda::store_kv_planar_batch(temp_k, temp_v, kv_map_dev_ + slot_u16, pos0, m, kvdim, 0);
        } else {
            std::vector<uint16_t> hk(kv_u16), hv(kv_u16);
            cuda_ok(cudaMemcpyAsync(hk.data(), temp_k, kv_u16 * 2, cudaMemcpyDeviceToHost, 0),
                    "verify kv k d2h");
            cuda_ok(cudaMemcpyAsync(hv.data(), temp_v, kv_u16 * 2, cudaMemcpyDeviceToHost, 0),
                    "verify kv v d2h");
            cuda_ok(cudaStreamSynchronize(0), "verify kv d2h sync");
            for (int t = 0; t < m; ++t)
                kv_.append_token(slot, pos0 + t, hk.data() + (size_t)t * kvdim,
                                 hv.data() + (size_t)t * kvdim);
        }
    }

    float* o_pre_all = alloc_f32((size_t)m * qdim);
    const int max_nb = (int)((pos0 + m + cr - 1) / cr) + 1;
    const float scale = 1.0f / std::sqrt((float)hd);
    const int64_t slot_base_u16 = (size_t)slot * (size_t)kv_.max_blocks() * (size_t)(8 * kvdim);
    const int64_t slot_base_blocks = (int64_t)slot * (int64_t)kv_.max_blocks();

    // Fast deduplicated m=2 sparse Q8 mapped path (200K/300K/512K MTP verify):
    //   1. Single pooled[] scan scores both rows (2x less indexer DRAM traffic).
    //   2. Row 0 gathers its full K/V block set over PCIe once; row 1 only fetches blocks absent
    //      from row 0 (typically ~5-15% of blocks), then attends directly on the L2 union buffer.
    const bool sparse_m2_q8 =
        (m == 2 && kv_q8_ && kv_gpu_mapped_ &&
         (pos0 + 1) > cfg.indexer_sparse_threshold &&
         !(ls.kq_cache != nullptr && (pos0 + 2) <= gpu_kv_cap_));
    if (sparse_m2_q8) {
        const int64_t vis0 = pos0 + 1, vis1 = pos0 + 2;
        const int64_t nb0 = vis0 / cr, nb1 = vis1 / cr;
        if ((uint64_t)nb1 > pooled_blocks_cap_)
            throw std::runtime_error("verify QSA pooled nb capacity");
        const int ksel0 = (int)std::min<int64_t>(cfg.indexer_block_topk, nb0);
        const int ksel1 = (int)std::min<int64_t>(cfg.indexer_block_topk, nb1);
        const int tail0 = (int)(vis0 - nb0 * cr);
        const int tail1 = (int)(vis1 - nb1 * cr);
        const int n0 = ksel0 * cr + tail0;
        const int n1 = ksel1 * cr + tail1;
        if (ksel0 == ksel1 && n0 <= gather_cap_tokens_ && n1 <= gather_cap_tokens_) {
            float* bsc0 = alloc_f32(max_nb);
            float* bsc1 = alloc_f32(max_nb);
            int32_t* sel0 = reinterpret_cast<int32_t*>(alloc_f32(512));
            int32_t* sel1 = reinterpret_cast<int32_t*>(alloc_f32(512));
            int32_t* idx0 = reinterpret_cast<int32_t*>(alloc_f32(gather_cap_tokens_));
            int32_t* new_toks = reinterpret_cast<int32_t*>(alloc_f32(gather_cap_tokens_));
            int32_t* new_cnt = reinterpret_cast<int32_t*>(alloc_f32(1));
            int32_t* r1_remap = reinterpret_cast<int32_t*>(alloc_f32(gather_cap_tokens_));
            cuda::qsa_block_scores_m2(qidx_all, qidx_all + (size_t)ih * id, ls.pooled,
                                      (int)nb0, (int)nb1, ih, id,
                                      1.0f / std::sqrt((float)id), bsc0, bsc1, 0);
            cuda::qsa_topk_blocks(bsc0, (int)nb0, ksel0, sel0, 0);
            cuda::qsa_topk_blocks(bsc1, (int)nb1, ksel1, sel1, 0);
            cuda::qsa_expand_indices(sel0, ksel0, (int)nb0, (int)vis0, cr, idx0, n0, 0);
            cuda::kv_gather_planar_q8(kv_map_dev_, slot_base_blocks, idx0, n0,
                                      gather_kq_dev_, gather_vq_dev_, gather_ks_dev_,
                                      gather_vs_dev_, kvdim, kvh, 0);
            cuda::qsa_plan_gather_m2(sel0, sel1, ksel0, (int)nb0, tail0, (int)nb1, tail1, cr,
                                     new_toks, new_cnt, r1_remap, 0);
            const int max_new = std::min(gather_cap_tokens_, ksel1 * cr + cr);
            cuda::kv_gather_planar_q8_indirect(
                kv_map_dev_, slot_base_blocks, new_toks, new_cnt, max_new,
                gather_kq_dev_ + (size_t)n0 * kvdim,
                gather_vq_dev_ + (size_t)n0 * kvdim,
                gather_ks_dev_ + (size_t)n0 * kv_scale_count_,
                gather_vs_dev_ + (size_t)n0 * kv_scale_count_, kvdim, kvh, 0);
            float* asc0 = alloc_f32((size_t)qh * n0);
            float* apr0 = alloc_f32((size_t)qh * n0);
            cuda::attn_scores_q8(qrope_all, gather_kq_dev_, gather_ks_dev_, nullptr, n0,
                                 kvdim, qh, kvh, hd, scale, asc0, 0);
            cuda::attn_softmax(asc0, apr0, n0, qh, 0);
            cuda::attn_pv_q8(apr0, gather_vq_dev_, gather_vs_dev_, nullptr, n0,
                             kvdim, qh, kvh, hd, o_pre_all, 0);
            float* asc1 = alloc_f32((size_t)qh * n1);
            float* apr1 = alloc_f32((size_t)qh * n1);
            cuda::attn_scores_q8(qrope_all + qdim, gather_kq_dev_, gather_ks_dev_, r1_remap, n1,
                                 kvdim, qh, kvh, hd, scale, asc1, 0);
            cuda::attn_softmax(asc1, apr1, n1, qh, 0);
            cuda::attn_pv_q8(apr1, gather_vq_dev_, gather_vs_dev_, r1_remap, n1,
                             kvdim, qh, kvh, hd, o_pre_all + qdim, 0);
            cuda::sigmoid_gate_mul_half(o_pre_all, gg_all, m * qdim, 0);
            dense_gemv_rows(lw.qsa.o_proj, o_pre_all, m, out_batch, false);
            return;
        }
    }

    float* bscores = alloc_f32(max_nb);
    int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32(512));
    int32_t* idx_buf = reinterpret_cast<int32_t*>(alloc_f32(gather_cap_tokens_));
    for (int r = 0; r < m; ++r) {
        const int64_t visible = pos0 + r + 1;
        const bool sparse = visible > cfg.indexer_sparse_threshold;
        int n_tokens = 0;
        const int32_t* indices_dev = nullptr;
        if (!sparse) {
            n_tokens = (int)visible;
        } else {
            const int64_t nb = visible / cr;
            if ((uint64_t)nb > pooled_blocks_cap_)
                throw std::runtime_error("verify QSA pooled nb capacity");
            const float* qidx_r = qidx_all + (size_t)r * ih * id;
            cuda::qsa_block_scores(qidx_r, ls.pooled, (int)nb, ih, id, 1.0f / std::sqrt((float)id),
                                   bscores, 0);
            const int ksel = (int)std::min<int64_t>(cfg.indexer_block_topk, nb);
            cuda::qsa_topk_blocks(bscores, (int)nb, ksel, sel_dev, 0);
            const int64_t tail = visible - nb * cr;
            n_tokens = (int)((int64_t)ksel * cr + tail);
            cuda::qsa_expand_indices(sel_dev, ksel, (int)nb, (int)visible, cr, idx_buf, n_tokens, 0);
            indices_dev = idx_buf;
        }
        if (n_tokens > gather_cap_tokens_) throw std::runtime_error("verify QSA gather capacity");
        float* asc = alloc_f32((size_t)qh * n_tokens);
        float* aprobs = alloc_f32((size_t)qh * n_tokens);
        if (kv_q8_) {
            const int8_t* kq_src = nullptr;
            const int8_t* vq_src = nullptr;
            const uint16_t* ks_src = nullptr;
            const uint16_t* vs_src = nullptr;
            const int32_t* q8_indices = nullptr;
            const bool use_mirror = (ls.kq_cache != nullptr && visible <= gpu_kv_cap_);
            if (use_mirror) {
                kq_src = ls.kq_cache;
                vq_src = ls.vq_cache;
                ks_src = ls.kq_scale;
                vs_src = ls.vq_scale;
                q8_indices = indices_dev;
            } else if (kv_gpu_mapped_) {
                cuda::kv_gather_planar_q8(kv_map_dev_, slot_base_blocks, indices_dev, n_tokens,
                                          gather_kq_dev_, gather_vq_dev_, gather_ks_dev_,
                                          gather_vs_dev_, kvdim, kvh, 0);
                kq_src = gather_kq_dev_;
                vq_src = gather_vq_dev_;
                ks_src = gather_ks_dev_;
                vs_src = gather_vs_dev_;
            } else {
                std::vector<int32_t> host_tokens((size_t)n_tokens);
                if (!sparse) {
                    for (int i = 0; i < n_tokens; ++i) host_tokens[(size_t)i] = i;
                } else {
                    cuda_ok(cudaMemcpyAsync(indices_pin_, indices_dev,
                                            (size_t)n_tokens * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, 0), "verify idx d2h");
                    cuda_ok(cudaStreamSynchronize(0), "verify idx sync");
                    std::memcpy(host_tokens.data(), indices_pin_,
                                (size_t)n_tokens * sizeof(int32_t));
                }
                gather_qsa_q8_kv_to_device(slot, host_tokens.data(), n_tokens);
                kq_src = gather_kq_dev_;
                vq_src = gather_vq_dev_;
                ks_src = gather_ks_dev_;
                vs_src = gather_vs_dev_;
            }
            cuda::attn_scores_q8(qrope_all + (size_t)r * qdim, kq_src, ks_src, q8_indices, n_tokens,
                                 kvdim, qh, kvh, hd, scale, asc, 0);
            cuda::attn_softmax(asc, aprobs, n_tokens, qh, 0);
            cuda::attn_pv_q8(aprobs, vq_src, vs_src, q8_indices, n_tokens, kvdim, qh, kvh, hd,
                             o_pre_all + (size_t)r * qdim, 0);
        } else {
            const uint16_t* k_src = nullptr;
            const uint16_t* v_src = nullptr;
            const int32_t* attn_indices = nullptr;
            const bool use_mirror = (ls.k_cache != nullptr && visible <= gpu_kv_cap_);
            if (use_mirror) {
                k_src = ls.k_cache;
                v_src = ls.v_cache;
                attn_indices = indices_dev;
            } else if (kv_gpu_mapped_) {
                cuda::kv_gather_planar(kv_map_dev_ + slot_base_u16, 0, indices_dev, n_tokens,
                                       gather_k_dev_, gather_v_dev_, kvdim, 0);
                k_src = gather_k_dev_;
                v_src = gather_v_dev_;
            } else {
                std::vector<int32_t> host_tokens((size_t)n_tokens);
                if (!sparse) {
                    for (int i = 0; i < n_tokens; ++i) host_tokens[(size_t)i] = i;
                } else {
                    cuda_ok(cudaMemcpyAsync(indices_pin_, indices_dev,
                                            (size_t)n_tokens * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, 0), "verify idx d2h");
                    cuda_ok(cudaStreamSynchronize(0), "verify idx sync");
                    std::memcpy(host_tokens.data(), indices_pin_,
                                (size_t)n_tokens * sizeof(int32_t));
                }
                gather_qsa_kv_to_device(slot, host_tokens.data(), n_tokens);
                k_src = gather_k_dev_;
                v_src = gather_v_dev_;
            }
            cuda::attn_scores(qrope_all + (size_t)r * qdim, k_src, attn_indices, n_tokens, kvdim, qh,
                              kvh, hd, scale, asc, 0);
            cuda::attn_softmax(asc, aprobs, n_tokens, qh, 0);
            cuda::attn_pv(aprobs, v_src, attn_indices, n_tokens, kvdim, qh, kvh, hd,
                          o_pre_all + (size_t)r * qdim, 0);
        }
        (void)nmax;
    }
    cuda::sigmoid_gate_mul_half(o_pre_all, gg_all, m * qdim, 0);
    dense_gemv_rows(lw.qsa.o_proj, o_pre_all, m, out_batch, false);
}

void GpuModel::forward_verify_greedy(const std::vector<int64_t>& tokens,
                                     std::vector<int32_t>& argmax_out) {
    const ModelConfig& cfg = W_.cfg;
    const int m = (int)tokens.size();
    if (m <= 0 || m > max_verify_rows_) throw std::runtime_error("verify batch size out of range");
    ensure_verify_buffers();
    if ((int)gdn_layer_ord_.size() != cfg.num_hidden_layers) {
        gdn_layer_ord_.assign((size_t)cfg.num_hidden_layers, -1);
        n_gdn_layers_ = 0;
        for (int i = 0; i < cfg.num_hidden_layers; ++i)
            if (!W_.layers[i].is_full) gdn_layer_ord_[(size_t)i] = n_gdn_layers_++;
    }
    const bool vprof = opts_.profile;
    auto vnow = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double vt_embed=0, vt_ple=0, vt_hc=0, vt_gdn=0, vt_qsa=0, vt_apply=0, vt_moe=0, vt_head=0;
    auto vmark = [&]() { if (vprof) cudaStreamSynchronize(0); return vnow(); };
    double vtp = vmark();
    const int64_t pos0 = cache_len_;
    ple_ids_before_verify_[0] = ple_ids_[0];
    ple_ids_before_verify_[1] = ple_ids_[1];
    const size_t hc = (size_t)H_ * D_;
    const size_t conv_bytes = (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                       cfg.linear_num_value_heads * cfg.linear_value_head_dim) *
                              cfg.linear_conv_kernel_dim * 2;
    const size_t gdn_bytes = (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                             cfg.linear_value_head_dim * 2;
    const size_t layer_bytes = conv_bytes + gdn_bytes;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        const int g = gdn_layer_ord_[(size_t)i];
        if (g < 0) continue;
        const LayerStateDev& ls = state_dev_[(size_t)i];
        uint8_t* dst = snap_gdn_ + (size_t)g * layer_bytes;
        cuda_ok(cudaMemcpyAsync(dst, ls.conv, conv_bytes, cudaMemcpyDeviceToDevice, 0),
                "verify snap conv");
        cuda_ok(cudaMemcpyAsync(dst + conv_bytes, ls.gdn, gdn_bytes, cudaMemcpyDeviceToDevice, 0),
                "verify snap gdn");
    }
    if (W_.has_ple && snap_ple_) {
        cuda_ok(cudaMemcpyAsync(snap_ple_, ple_conv_state_, snap_ple_bytes_,
                                cudaMemcpyDeviceToDevice, 0), "verify snap ple");
    }
    const size_t raw_slot_bytes = (size_t)4 * cfg.indexer_head_dim * 2;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (!W_.layers[i].is_full) continue;
        const int slot = qsa_slot_.at(i);
        if (state_dev_[(size_t)i].raw_block)
            cuda_ok(cudaMemcpyAsync(snap_qsa_raw_ + (size_t)slot * (raw_slot_bytes / 2),
                                    state_dev_[(size_t)i].raw_block, raw_slot_bytes,
                                    cudaMemcpyDeviceToDevice, 0), "verify snap qsa raw");
    }
    arena_used_ = 0;
    float* streams = alloc_f32((size_t)m * hc);
    {
        std::vector<float> emb_host((size_t)m * D_);
        for (int t = 0; t < m; ++t) {
            auto emb = W_.embed_row(tokens[(size_t)t]);
            std::memcpy(emb_host.data() + (size_t)t * D_, emb.data(), (size_t)D_ * sizeof(float));
        }
        float* emb_dev = alloc_f32((size_t)m * D_);
        cuda_ok(cudaMemcpyAsync(emb_dev, emb_host.data(), emb_host.size() * sizeof(float),
                                cudaMemcpyHostToDevice, 0), "verify emb h2d");
        cuda::expand_streams_batch(emb_dev, m, streams, H_, D_, 0);
    }
    { double t = vmark(); vt_embed += t - vtp; vtp = t; }
    const size_t persist_end = arena_used_;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        arena_used_ = persist_end;
        const LayerWeights& lw = W_.layers[i];
        if (W_.has_ple && cfg.ple_before_layer(i)) {
            float* ple_emb = alloc_f32((size_t)m * cfg.ple_embed_dim);
            ple_prepare_emb_batch(tokens.data(), m, ple_emb);
            ple_prefill_exact(ple_emb, m, streams, verify_ple_normed_);
            { double t = vmark(); vt_ple += t - vtp; vtp = t; }
            arena_used_ = persist_end;
        }
        float* post = alloc_f32((size_t)m * H_);
        float* mixed = alloc_f32((size_t)m * D_);
        hc_mix_verify(lw.attn_hc, streams, m, true, post, mixed);
        if (dflash2_.loaded()) {
            const int dslot = dflash2_tap_slot(i);
            if (dslot >= 0) {
                const int tld = dflash2_.tap_ld();
                cuda_ok(cudaMemcpy2DAsync(df_ver_taps_dev_ + (size_t)dslot * D_,
                                          (size_t)tld * sizeof(float), mixed,
                                          (size_t)D_ * sizeof(float), (size_t)D_ * sizeof(float),
                                          (size_t)m, cudaMemcpyDeviceToDevice, 0),
                        "dflash2 ver tap");
            }
        }
        { double t = vmark(); vt_hc += t - vtp; vtp = t; }
        float* attn_out = alloc_f32((size_t)m * D_);
        double vt_attn0 = vmark(); vtp = vt_attn0;
        if (!lw.is_full) {
            const int g = gdn_layer_ord_[(size_t)i];
            cuda_ok(cudaMemcpyAsync(verify_gdn_mixed_ +
                                        (size_t)g * (size_t)max_verify_rows_ * (size_t)D_,
                                    mixed, (size_t)m * D_ * sizeof(float),
                                    cudaMemcpyDeviceToDevice, 0), "verify capture gdn mixed");
            gdn_layer_verify(lw, state_dev_[(size_t)i], mixed, m, attn_out);
            { double t = vmark(); vt_gdn += t - vtp; vtp = t; }
        } else {
            qsa_layer_verify(lw, state_dev_[(size_t)i], mixed, m, pos0, attn_out);
            { double t = vmark(); vt_qsa += t - vtp; vtp = t; }
        }
        cuda::apply_streams_batch(streams, post, attn_out, m, H_, D_, 0);
        { double t = vmark(); vt_apply += t - vtp; vtp = t; }
        float* post2 = alloc_f32((size_t)m * H_);
        float* mixed2 = alloc_f32((size_t)m * D_);
        hc_mix_verify(lw.mlp_hc, streams, m, true, post2, mixed2);
        { double t = vmark(); vt_hc += t - vtp; vtp = t; }
        float* mlp_out = alloc_f32((size_t)m * D_);
        moe_layer_verify(lw, i, mixed2, m, mlp_out);
        { double t = vmark(); vt_moe += t - vtp; vtp = t; }
        cuda::apply_streams_batch(streams, post2, mlp_out, m, H_, D_, 0);
        { double t = vmark(); vt_apply += t - vtp; vtp = t; }
    }
    cuda::round_half_f32(verify_hidden_dev_, streams, m * (int)hc, 0);
    arena_used_ = persist_end;
    float* final_mixed = alloc_f32((size_t)m * D_);
    hc_mix_verify(W_.mixer, streams, m, false, nullptr, final_mixed);
    if ((trace_writer_.enabled() || forecaster_.loaded()) && !in_prefill_) {
        const size_t hd = (size_t)m * (size_t)D_;
        trace_hidden_f32_.resize(hd);
        cuda_ok(cudaMemcpyAsync(trace_hidden_f32_.data(), final_mixed, hd * sizeof(float),
                                cudaMemcpyDeviceToHost, 0),
                "trace verify hidden d2h");
        cuda_ok(cudaStreamSynchronize(0), "trace verify hidden sync");
        if (trace_writer_.enabled()) {
            trace_ver_hidden_.resize(hd);
            for (size_t i = 0; i < hd; ++i)
                trace_ver_hidden_[i] = TraceWriter::float_to_f16(trace_hidden_f32_[i]);
        }
        trace_ver_rows_ = m;
    }
    float* logits = alloc_f32((size_t)m * cfg.vocab_size);
    dense_gemv_rows(W_.lm_head, final_mixed, m, logits, false);
    cuda::argmax_rows(logits, m, cfg.vocab_size, argmax_out_dev_, argmax_scratch_, 0);
    cuda_ok(cudaMemcpyAsync(argmax_pin_, argmax_out_dev_, (size_t)m * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, 0), "verify argmax d2h");
    cuda_ok(cudaStreamSynchronize(0), "verify argmax sync");
    argmax_out.assign(argmax_pin_, argmax_pin_ + m);
    { double t = vmark(); vt_head += t - vtp; vtp = t;
      if (vprof)
        std::fprintf(stderr, "vprof[m=%d]: embed=%.2f ple=%.2f hc=%.2f gdn=%.2f qsa=%.2f apply=%.2f moe=%.2f head=%.2f total=%.2f ms\n",
                     m, vt_embed, vt_ple, vt_hc, vt_gdn, vt_qsa, vt_apply, vt_moe, vt_head,
                     vt_embed+vt_ple+vt_hc+vt_gdn+vt_qsa+vt_apply+vt_moe+vt_head); }
    arena_used_ = 0;
}

void GpuModel::mtp_prepare_kv_batch(const int64_t* tokens, const float* hidden_batch_dev,
                                    int64_t pos0, int m, bool update_len) {
    if (!mtp_spec_) throw std::runtime_error("MTP speculative mode not enabled");
    const ModelConfig& cfg = W_.cfg;
    const LayerWeights& lw = W_.mtp.layer;
    LayerStateDev& ls = state_dev_[(size_t)mtp_state_idx_];
    const int hc = H_ * D_;
    const int ih = cfg.indexer_n_heads, id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const int kvh = cfg.num_key_value_heads, kvdim = kvh * cfg.head_dim;
    const float eps = (float)cfg.rms_norm_eps;
    const int qk_stride = (ih + 1) * id;
    const size_t saved = arena_used_;
    static const bool mpp = opts_.profile;
    auto mnow = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double mp0 = mpp ? (cudaStreamSynchronize(0), mnow()) : 0.0;

    float* streams = alloc_f32((size_t)m * hc);
    float* hout = alloc_f32((size_t)m * hc);
    float* eh = alloc_f32((size_t)m * D_);
    const size_t after_first = arena_used_;
    {
        std::vector<float> emb_host((size_t)m * D_);
        for (int t = 0; t < m; ++t) {
            auto emb = W_.embed_row(tokens[t]);
            for (auto& v : emb) v = f16_to_f32(f16_from_f32(v));
            std::memcpy(emb_host.data() + (size_t)t * D_, emb.data(), (size_t)D_ * sizeof(float));
        }
        float* emb_dev = alloc_f32((size_t)m * D_);
        cuda_ok(cudaMemcpyAsync(emb_dev, emb_host.data(), emb_host.size() * sizeof(float),
                                cudaMemcpyHostToDevice, 0), "mtp prep emb h2d");
        float* en = alloc_f32((size_t)m * D_);
        cuda::mtp_norm_flat_batch(emb_dev, tensor_dev_u16(W_.mtp.pre_fc_norm_embedding),
                                  is_bf16(W_.mtp.pre_fc_norm_embedding), en, m, D_, eps, true, true,
                                  0);
        dense_gemv_rows_pad(W_.mtp.fc_embedding, en, m, eh, true);
        arena_used_ = after_first;
    }
    double mp1 = 0; if (mpp) { cudaStreamSynchronize(0); mp1 = mnow(); }
    {
        float* normed = alloc_f32((size_t)m * hc);
        cuda::mtp_norm_flat_batch(hidden_batch_dev, tensor_dev_u16(W_.mtp.pre_fc_norm_hidden),
                                  is_bf16(W_.mtp.pre_fc_norm_hidden), normed, m, hc, eps, false, true,
                                  0);
        dense_gemv_rows(W_.mtp.fc_hidden, normed, m * H_, hout, true);
        arena_used_ = after_first;
    }
    double mp2 = 0; if (mpp) { cudaStreamSynchronize(0); mp2 = mnow(); }
    cuda::mtp_add_broadcast_batch(hout, eh, streams, m, H_, D_, 0);
    arena_used_ = saved + (size_t)m * hc;  // keep streams only; release hout/eh
    float* mixed = alloc_f32((size_t)m * D_);
    const size_t after_mixed = arena_used_;
    hc_mix_prefill(lw.attn_hc, streams, false, nullptr, mixed, m);
    arena_used_ = after_mixed;
    double mp3 = 0; if (mpp) { cudaStreamSynchronize(0); mp3 = mnow(); }
    float* qk_all = alloc_f32((size_t)m * qk_stride);
    dense_gemv_rows_pad(lw.qsa.index_qk, mixed, m, qk_all, true);
    float* kp_all = alloc_f32((size_t)m * kvdim);
    dense_gemv_rows_pad(lw.qsa.k_proj, mixed, m, kp_all, true);
    float* vp_all = alloc_f32((size_t)m * kvdim);
    dense_gemv_rows_pad(lw.qsa.v_proj, mixed, m, vp_all, true);

    const size_t raw_bytes = (size_t)cr * id * sizeof(uint16_t);
    float* raw_old = alloc_f32((int)((raw_bytes + 3) / 4));
    cuda_ok(cudaMemcpyAsync(raw_old, ls.raw_block, raw_bytes, cudaMemcpyDeviceToDevice, 0),
            "mtp raw snap");
    cuda::qsa_raw_tail(qk_all, ls.raw_block, pos0, m, cr, qk_stride, ih, 0);
    const int64_t bi_first = pos0 / cr;
    const int64_t nb_done = (pos0 + (int64_t)m) / cr - pos0 / cr;
    if (nb_done > 0) {
        cuda::qsa_pool_batch(qk_all, raw_old, tensor_dev_u16(lw.qsa.k_layernorm),
                             is_bf16(lw.qsa.k_layernorm), ls.pooled, pos0, bi_first, nb_done,
                             qk_stride, ih, eps, inv_freq_dev_, mrope_ptr(), 0);
    }
    const size_t kv_u16 = (size_t)m * kvdim;
    uint16_t* temp_k = reinterpret_cast<uint16_t*>(alloc_f32((int)((kv_u16 * 2 + 3) / 4)));
    uint16_t* temp_v = reinterpret_cast<uint16_t*>(alloc_f32((int)((kv_u16 * 2 + 3) / 4)));
    cuda::qsa_kv_prep_batch(kp_all, vp_all, tensor_dev_u16(lw.qsa.k_norm),
                            is_bf16(lw.qsa.k_norm), temp_k, temp_v, pos0, m, kvh, kvdim, eps,
                            inv_freq_dev_, mrope_ptr(), 0);
    if (kv_q8_) {
        const size_t qbytes = (size_t)m * (size_t)kvdim;
        int8_t* tkq = reinterpret_cast<int8_t*>(alloc_f32((int)((qbytes + 3) / 4)));
        int8_t* tvq = reinterpret_cast<int8_t*>(alloc_f32((int)((qbytes + 3) / 4)));
        uint16_t* tks = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)m * kv_scale_count_ * sizeof(uint16_t) + 3) / 4)));
        uint16_t* tvs = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)m * kv_scale_count_ * sizeof(uint16_t) + 3) / 4)));
        cuda::quantize_kv_half_to_q8(temp_k, temp_v, tkq, tvq, tks, tvs, m, kvdim, kv_heads_, 0);
        if (!ensure_mtp_kv_registered((pos0 + m - 1) / 4))
            throw std::runtime_error("MTP KV registration failed");
        cuda::store_kv_planar_batch_q8(tkq, tvq, tks, tvs, reinterpret_cast<void*>(mtp_kv_dev_),
                                       pos0, m, kvdim, kv_heads_, 0);
        double mp4 = 0; if (mpp) { cudaStreamSynchronize(0); mp4 = mnow();
            std::fprintf(stderr, "mtp_prep[m=%d]: emb=%.3f hid=%.3f hc=%.3f qkv=%.3f total=%.3f ms\n",
                         m, mp1-mp0, mp2-mp1, mp3-mp2, mp4-mp3, mp4-mp0); }
        if (ls.kq_cache && pos0 < gpu_kv_cap_) {
            const int m1 = (int)std::min<int64_t>(m, (int64_t)gpu_kv_cap_ - pos0);
            if (m1 > 0) {
                cuda_ok(cudaMemcpyAsync(ls.kq_cache + (size_t)pos0 * kvdim, tkq,
                                        (size_t)m1 * kvdim, cudaMemcpyDeviceToDevice, 0),
                         "mtp q8 mirror k");
                cuda_ok(cudaMemcpyAsync(ls.vq_cache + (size_t)pos0 * kvdim, tvq,
                                        (size_t)m1 * kvdim, cudaMemcpyDeviceToDevice, 0),
                         "mtp q8 mirror v");
                cuda_ok(cudaMemcpyAsync(ls.kq_scale + (size_t)pos0 * kv_scale_count_, tks,
                                        (size_t)m1 * kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror ks");
                cuda_ok(cudaMemcpyAsync(ls.vq_scale + (size_t)pos0 * kv_scale_count_, tvs,
                                        (size_t)m1 * kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror vs");
            }
        }
    } else {
        if (!ensure_mtp_kv_registered((pos0 + m - 1) / 4))
            throw std::runtime_error("MTP KV registration failed");
        cuda::store_kv_planar_batch(temp_k, temp_v, mtp_kv_dev_, pos0, m, kvdim, 0);
        double mp4 = 0; if (mpp) { cudaStreamSynchronize(0); mp4 = mnow();
            std::fprintf(stderr, "mtp_prep[m=%d]: emb=%.3f hid=%.3f hc=%.3f qkv=%.3f total=%.3f ms\n",
                         m, mp1-mp0, mp2-mp1, mp3-mp2, mp4-mp3, mp4-mp0); }
        if (ls.k_cache && pos0 < gpu_kv_cap_) {
            const int m1 = (int)std::min<int64_t>(m, (int64_t)gpu_kv_cap_ - pos0);
            if (m1 > 0) {
                cuda_ok(cudaMemcpyAsync(ls.k_cache + (size_t)pos0 * kvdim, temp_k,
                                        (size_t)m1 * kvdim * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "mtp mirror k");
                cuda_ok(cudaMemcpyAsync(ls.v_cache + (size_t)pos0 * kvdim, temp_v,
                                        (size_t)m1 * kvdim * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "mtp mirror v");
            }
        }
    }
    if (update_len) mtp_len_ = pos0 + m;
    arena_used_ = saved;
}

void GpuModel::mtp_prepare_prompt_superchunk(const int64_t* tokens, const float* streams, int S,
                                             int64_t pos0) {
    if (!mtp_spec_) return;
    const int hc = H_ * D_;
    if (mtp_len_ != pos0)
        throw std::runtime_error("MTP prompt prep length mismatch (expected mtp_len == cache_len)");
    const int base = (int)arena_used_;
    const int sub = 256;
    for (int off = 0; off < S; off += sub) {
        const int m = std::min(sub, S - off);
        arena_used_ = base;
        float* hidden = alloc_f32((size_t)m * hc);
        if (off == 0) {
            if (m > 0)
                cuda_ok(cudaMemcpyAsync(hidden, target_last_hidden_dev_,
                                        (size_t)hc * sizeof(float), cudaMemcpyDeviceToDevice, 0),
                        "mtp shift carry");
            if (m > 1)
                cuda::round_half_f32(hidden + hc, streams, (m - 1) * hc, 0);
        } else {
            cuda::round_half_f32(hidden, streams + (size_t)(off - 1) * hc, m * hc, 0);
        }
        mtp_prepare_kv_batch(tokens + off, hidden, pos0 + off, m, false);
        arena_used_ = base;
    }
    cuda_ok(cudaMemcpyAsync(target_last_hidden_dev_, streams + (size_t)(S - 1) * hc,
                            (size_t)hc * sizeof(float), cudaMemcpyDeviceToDevice, 0),
            "mtp chunk carry");
    cuda::round_half_f32(target_last_hidden_dev_, target_last_hidden_dev_, hc, 0);
    mtp_len_ = pos0 + S;
    arena_used_ = base;
}

void GpuModel::mtp_qsa_draft(const LayerWeights& lw, LayerStateDev& ls, const float* x_half,
                             int64_t pos, float* out) {
    const ModelConfig& cfg = W_.cfg;
    const int qh = cfg.num_attention_heads, kvh = cfg.num_key_value_heads, hd = cfg.head_dim;
    const int qdim = qh * hd, kvdim = kvh * hd;
    const int ih = cfg.indexer_n_heads, id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const float eps = (float)cfg.rms_norm_eps;
    float* qk = alloc_f32((ih + 1) * id);
    dense_gemv(lw.qsa.index_qk, x_half, qk, 1);
    cuda::store_half_bits(qk + (size_t)ih * id, ls.raw_block + (size_t)(pos % cr) * id, id);
    float* qln = alloc_f32((size_t)ih * id);
    cuda::rms_norm(qk, tensor_dev_u16(lw.qsa.q_layernorm), is_bf16(lw.qsa.q_layernorm), qln, ih, id, 1,
                   1.0f, eps, 0, true);
    float* qidx = alloc_f32((size_t)ih * id);
    cuda::rope_apply(qln, qidx, ih, id, cfg.rotary_dim, pos, inv_freq_dev_, mrope_ptr());
    if ((pos + 1) % cr == 0) {
        const int64_t block_idx = pos / cr;
        if ((uint64_t)block_idx >= pooled_blocks_cap_)
            throw std::runtime_error("MTP QSA pooled capacity exceeded");
        float* mean = alloc_f32(id);
        cuda::pool_mean4(ls.raw_block, mean, id);
        float* pnorm = alloc_f32(id);
        cuda::rms_norm(mean, tensor_dev_u16(lw.qsa.k_layernorm), is_bf16(lw.qsa.k_layernorm), pnorm, 1,
                       id, 1, 1.0f, eps, 0, true);
        float* prope = alloc_f32(id);
        cuda::rope_apply(pnorm, prope, 1, id, cfg.rotary_dim, pos + 1 - cr, inv_freq_dev_, mrope_ptr());
        cuda::store_half_bits(prope, ls.pooled + (size_t)block_idx * id, id);
    }
    float* qg = alloc_f32(qh * 2 * hd);
    dense_gemv(lw.qsa.q_proj, x_half, qg, 1);
    float* kp = alloc_f32(kvdim);
    dense_gemv(lw.qsa.k_proj, x_half, kp, 1);
    float* vp = alloc_f32(kvdim);
    dense_gemv(lw.qsa.v_proj, x_half, vp, 1);
    float* qraw = alloc_f32(qdim);
    float* gg = alloc_f32(qdim);
    cuda::deinterleave_qg(qg, qraw, gg, qh, hd);
    float* qrope = alloc_f32(qdim);
    cuda::norm_rope_fused(qraw, qrope, qh, hd, cfg.rotary_dim, tensor_dev_u16(lw.qsa.q_norm), 1.0f, eps,
                          pos, inv_freq_dev_, mrope_ptr());
    float* krope = alloc_f32(kvdim);
    cuda::norm_rope_fused(kp, krope, kvh, hd, cfg.rotary_dim, tensor_dev_u16(lw.qsa.k_norm), 1.0f, eps,
                          pos, inv_freq_dev_, mrope_ptr());
    if (kv_q8_) {
        int8_t* kq = reinterpret_cast<int8_t*>(alloc_f32((int)((kvdim + 3) / 4)));
        int8_t* vq = reinterpret_cast<int8_t*>(alloc_f32((int)((kvdim + 3) / 4)));
        const int sc_bytes = kv_scale_count_ * (int)sizeof(uint16_t);
        uint16_t* ks = reinterpret_cast<uint16_t*>(alloc_f32((sc_bytes + 3) / 4));
        uint16_t* vs = reinterpret_cast<uint16_t*>(alloc_f32((sc_bytes + 3) / 4));
        cuda::quantize_kv_f32_to_q8(krope, vp, kq, vq, ks, vs, 1, kvdim, kvh, 0);
        if (!ensure_mtp_kv_registered(pos / 4))
            throw std::runtime_error("MTP draft KV registration failed");
        const int64_t block = pos / 4;
        const int loc = (int)(pos % 4);
        uint8_t* blk = mtp_kv_host_ + (size_t)block * (size_t)mtp_kv_block_bytes_;
        cuda::store_q8_planar_token(kq, vq, ks, vs, blk, loc, kvdim, kvh, 0);
        if (ls.kq_cache && pos < gpu_kv_cap_) {
            cuda_ok(cudaMemcpyAsync(ls.kq_cache + (size_t)pos * kvdim, kq, (size_t)kvdim,
                                    cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror k");
            cuda_ok(cudaMemcpyAsync(ls.vq_cache + (size_t)pos * kvdim, vq, (size_t)kvdim,
                                    cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror v");
            cuda_ok(cudaMemcpyAsync(ls.kq_scale + (size_t)pos * kv_scale_count_, ks,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror ks");
            cuda_ok(cudaMemcpyAsync(ls.vq_scale + (size_t)pos * kv_scale_count_, vs,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror vs");
        }
    } else {
        if (!ensure_mtp_kv_registered(pos / 4))
            throw std::runtime_error("MTP draft KV registration failed");
        {
            const int64_t block = pos / 4;
            const int loc = (int)(pos % 4);
            uint16_t* blk = mtp_kv_dev_ + (size_t)block * (size_t)(8 * kvdim);
            cuda::store_half_planar_kv(krope, vp, blk + (size_t)loc * kvdim,
                                       blk + (size_t)(4 * kvdim + loc * kvdim), kvdim, 0);
        }
        if (ls.k_cache && pos < gpu_kv_cap_) {
            cuda::store_half_bits(krope, ls.k_cache + (size_t)pos * kvdim, kvdim);
            cuda::store_half_bits(vp, ls.v_cache + (size_t)pos * kvdim, kvdim);
        }
    }
    const int64_t visible = pos + 1;
    const bool sparse = visible > cfg.indexer_sparse_threshold;
    int n_tokens = 0;
    const int32_t* indices_dev = nullptr;
    if (!sparse) {
        n_tokens = (int)visible;
    } else {
        const int64_t nb = visible / cr;
        float* bscores = alloc_f32((int)nb);
        cuda::qsa_block_scores(qidx, ls.pooled, (int)nb, ih, id, 1.0f / std::sqrt((float)id), bscores);
        const int ksel = (int)std::min<int64_t>(cfg.indexer_block_topk, nb);
        int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32(ksel));
        cuda::qsa_topk_blocks(bscores, (int)nb, ksel, sel_dev);
        const int64_t tail = visible - nb * cr;
        n_tokens = (int)((int64_t)ksel * cr + tail);
        int32_t* idx_buf = reinterpret_cast<int32_t*>(alloc_f32(n_tokens));
        cuda::qsa_expand_indices(sel_dev, ksel, (int)nb, (int)visible, cr, idx_buf, n_tokens);
        indices_dev = idx_buf;
    }
    if (n_tokens > gather_cap_tokens_) throw std::runtime_error("MTP QSA gather capacity");
    float* o_pre = alloc_f32(qdim);
    float* asc = alloc_f32((size_t)qh * n_tokens);
    float* aprobs = alloc_f32((size_t)qh * n_tokens);
    if (kv_q8_) {
        const int8_t* kq_src = nullptr;
        const int8_t* vq_src = nullptr;
        const uint16_t* ks_src = nullptr;
        const uint16_t* vs_src = nullptr;
        const int32_t* q8_indices = nullptr;
        const bool use_mirror = (ls.kq_cache != nullptr && visible <= gpu_kv_cap_);
        if (use_mirror) {
            kq_src = ls.kq_cache;
            vq_src = ls.vq_cache;
            ks_src = ls.kq_scale;
            vs_src = ls.vq_scale;
            q8_indices = indices_dev;
        } else {
            cuda::kv_gather_planar_q8(mtp_kv_dev_, 0, indices_dev, n_tokens, gather_kq_dev_,
                                      gather_vq_dev_, gather_ks_dev_, gather_vs_dev_, kvdim, kvh,
                                      0);
            kq_src = gather_kq_dev_;
            vq_src = gather_vq_dev_;
            ks_src = gather_ks_dev_;
            vs_src = gather_vs_dev_;
        }
        cuda::attn_scores_q8(qrope, kq_src, ks_src, q8_indices, n_tokens, kvdim, qh, kvh, hd,
                             1.0f / std::sqrt((float)hd), asc);
        cuda::attn_softmax(asc, aprobs, n_tokens, qh);
        cuda::attn_pv_q8(aprobs, vq_src, vs_src, q8_indices, n_tokens, kvdim, qh, kvh, hd, o_pre);
    } else {
        const uint16_t* k_src = nullptr;
        const uint16_t* v_src = nullptr;
        const int32_t* attn_indices = nullptr;
        const bool use_mirror = (ls.k_cache != nullptr && visible <= gpu_kv_cap_);
        if (use_mirror) {
            k_src = ls.k_cache;
            v_src = ls.v_cache;
            attn_indices = indices_dev;
        } else {
            cuda::kv_gather_planar(mtp_kv_dev_, 0, indices_dev, n_tokens, gather_k_dev_,
                                   gather_v_dev_, kvdim, 0);
            k_src = gather_k_dev_;
            v_src = gather_v_dev_;
        }
        cuda::attn_scores(qrope, k_src, attn_indices, n_tokens, kvdim, qh, kvh, hd,
                          1.0f / std::sqrt((float)hd), asc);
        cuda::attn_softmax(asc, aprobs, n_tokens, qh);
        cuda::attn_pv(aprobs, v_src, attn_indices, n_tokens, kvdim, qh, kvh, hd, o_pre);
    }
    cuda::sigmoid_gate_mul_half(o_pre, gg, qdim);
    dense_gemv(lw.qsa.o_proj, o_pre, out, 0);
    mtp_len_ = pos + 1;
}

int32_t GpuModel::mtp_argmax_from_head(const float* stack_half_dev) {
    const ModelConfig& cfg = W_.cfg;
    float* mpost = alloc_f32(H_);
    float* final_mixed = alloc_f32(D_);
    hc_mix_gpu(W_.mtp.mixer, stack_half_dev, false, mpost, final_mixed);
    float* logits = alloc_f32(cfg.vocab_size);
    dense_gemv(W_.lm_head, final_mixed, logits, 1);
    ensure_argmax_buffers(1);
    cuda::argmax_rows(logits, 1, cfg.vocab_size, argmax_out_dev_, argmax_scratch_, 0);
    cuda_ok(cudaMemcpyAsync(argmax_pin_, argmax_out_dev_, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, 0), "mtp argmax d2h");
    cuda_ok(cudaStreamSynchronize(0), "mtp argmax sync");
    return argmax_pin_[0];
}

void GpuModel::mtp_draft_token(int64_t token, int64_t pos, const float* target_hidden_dev,
                               bool write_kv, int32_t* argmax_out, float* stack_out_dev) {
    if (!mtp_spec_) throw std::runtime_error("MTP speculative mode not enabled");
    const ModelConfig& cfg = W_.cfg;
    const LayerWeights& lw = W_.mtp.layer;
    LayerStateDev& ls = state_dev_[(size_t)mtp_state_idx_];
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts, K = cfg.num_experts_per_tok;
    const int hc = H_ * D_;
    const float eps = (float)cfg.rms_norm_eps;
    const size_t saved_arena = arena_used_;
    arena_used_ = 0;

    float* hc_normed = alloc_f32(hc);
    cuda::mtp_norm_flat_batch(target_hidden_dev, tensor_dev_u16(W_.mtp.pre_fc_norm_hidden),
                              is_bf16(W_.mtp.pre_fc_norm_hidden), hc_normed, 1, hc, eps, false, true,
                              0);
    float* hout = alloc_f32(hc);
    dense_gemv_rows(W_.mtp.fc_hidden, hc_normed, H_, hout, true);
    auto emb = W_.embed_row(token);
    for (auto& v : emb) v = f16_to_f32(f16_from_f32(v));
    float* emb_dev = alloc_f32(D_);
    cuda_ok(cudaMemcpyAsync(emb_dev, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice, 0),
            "mtp draft emb h2d");
    float* en = alloc_f32(D_);
    cuda::mtp_norm_flat_batch(emb_dev, tensor_dev_u16(W_.mtp.pre_fc_norm_embedding),
                              is_bf16(W_.mtp.pre_fc_norm_embedding), en, 1, D_, eps, true, true, 0);
    float* eh = alloc_f32(D_);
    dense_gemv_rows_pad(W_.mtp.fc_embedding, en, 1, eh, true);
    float* streams = alloc_f32(hc);
    cuda::mtp_add_broadcast_batch(hout, eh, streams, 1, H_, D_, 0);
    float* post = alloc_f32(H_);
    float* mixed = alloc_f32(D_);
    hc_mix_gpu(lw.attn_hc, streams, true, post, mixed);
    float* attn_out = alloc_f32(D_);
    mtp_qsa_draft(lw, ls, mixed, pos, attn_out);
    cuda::apply_streams(streams, post, attn_out, H_, D_, 0);
    float* post2 = alloc_f32(H_);
    float* mixed2 = alloc_f32(D_);
    hc_mix_gpu(lw.mlp_hc, streams, true, post2, mixed2);
    {
        float* logits = alloc_f32(E);
        cuda::matvec_raw_fast(tensor_dev_u16(lw.moe.gate), is_bf16(lw.moe.gate), mixed2, logits, E, D_);
        float* route_dev = alloc_f32(K + K);
        int32_t* sel_dev = reinterpret_cast<int32_t*>(route_dev);
        float* rw_dev = route_dev + K;
        cuda::moe_route(logits, E, K, sel_dev, rw_dev, 0);
        cuda_ok(cudaMemcpyAsync(route_pin_, route_dev, (K + K) * 4, cudaMemcpyDeviceToHost, 0),
                "mtp route d2h");
        cuda_ok(cudaStreamSynchronize(0), "mtp route sync");
        int32_t sel[64];
        std::memcpy(sel, route_pin_, K * sizeof(int32_t));
        float* sg = alloc_f32(1);
        cuda::matvec_raw_fast(tensor_dev_u16(lw.moe.shared_gate), is_bf16(lw.moe.shared_gate),
                              mixed2, sg, 1, D_);
        float* sgy = alloc_f32(I);
        dense_gemv(lw.moe.shared.gate, mixed2, sgy, 1);
        float* suy = alloc_f32(I);
        dense_gemv(lw.moe.shared.up, mixed2, suy, 1);
        if (W_.is_gguf) cuda::silu_mul_f32(sgy, suy, sgy, I);
        else cuda::silu_mul_half(sgy, suy, sgy, I);
        float* sdown = alloc_f32(D_);
        dense_gemv(lw.moe.shared.down, sgy, sdown, 0);
        float* gate_rows = alloc_f32((size_t)K * I);
        float* up_rows = alloc_f32((size_t)K * I);
        float* dy = alloc_f32((size_t)K * D_);
        if (W_.is_gguf) {
            const auto& el = W_.source.gguf_mtp_expert;
            const size_t rec = (size_t)el.record_bytes;
            stage_mtp_experts_gguf(sel, K);
            for (int k = 0; k < K; ++k) {
                uint8_t* base = mtp_stage_dev_ + (size_t)k * rec;
                const void* gp = base + el.gate_off;
                const void* up = base + el.up_off;
                if (!cuda::ggml_gemv(gp, el.gate_type, mixed2, gate_rows + (size_t)k * I, I, H, 0) ||
                    !cuda::ggml_gemv(up, el.up_type, mixed2, up_rows + (size_t)k * I, I, H, 0))
                    throw std::runtime_error("gguf MTP gate/up gemv failed");
            }
            cuda::silu_mul_f32(gate_rows, up_rows, gate_rows, K * I, 0);
            for (int k = 0; k < K; ++k) {
                uint8_t* base = mtp_stage_dev_ + (size_t)k * rec;
                const void* dp = base + el.down_off;
                if (!cuda::ggml_gemv(dp, el.down_type, gate_rows + (size_t)k * I,
                                     dy + (size_t)k * D_, D_, I, 0))
                    throw std::runtime_error("gguf MTP down gemv failed");
            }
        } else {
            cuda::MoeGateUpExpert gu[16];
            for (int k = 0; k < K; ++k) {
                Exl3Ref g = W_.mtp_expert_exl3(sel[k], "gate");
                Exl3Ref u = W_.mtp_expert_exl3(sel[k], "up");
                if (!g.valid || !u.valid) throw std::runtime_error("mtp expert refs missing");
                gu[k].gate_trellis = exl3_ptr("mtp", g.trellis_off);
                gu[k].gate_suh = exl3_ptr("mtp", g.suh_off);
                gu[k].gate_svh = exl3_ptr("mtp", g.svh_off);
                gu[k].up_trellis = exl3_ptr("mtp", u.trellis_off);
                gu[k].up_suh = exl3_ptr("mtp", u.suh_off);
                gu[k].up_svh = exl3_ptr("mtp", u.svh_off);
            }
            cuda::moe_gate_up_grouped(gu, K, H / 16, I / 16, 4, mixed2, gate_rows, up_rows, I,
                                      exl3_ws_, 0);
            cuda::silu_mul_half(gate_rows, up_rows, gate_rows, K * I);
            cuda::MoeDownExpert dn[16];
            for (int k = 0; k < K; ++k) {
                Exl3Ref d = W_.mtp_expert_exl3(sel[k], "down");
                if (!d.valid) throw std::runtime_error("mtp expert down missing");
                dn[k].down_trellis = exl3_ptr("mtp", d.trellis_off);
                dn[k].down_suh = exl3_ptr("mtp", d.suh_off);
                dn[k].down_svh = exl3_ptr("mtp", d.svh_off);
                dn[k].x = gate_rows + (size_t)k * I;
                dn[k].y = dy + (size_t)k * D_;
            }
            cuda::moe_down_grouped(dn, K, I / 16, D_ / 16, 2, exl3_ws_, 0);
        }
        float* mlp_out = alloc_f32(D_);
        cuda::moe_weighted_finalize_grouped(dy, rw_dev, sdown, sg, mlp_out, D_, K, 0);
        cuda::apply_streams(streams, post2, mlp_out, H_, D_, 0);
    }
    cuda::round_half_f32(stack_out_dev, streams, hc, 0);
    if (argmax_out) *argmax_out = mtp_argmax_from_head(stack_out_dev);
    if (write_kv) mtp_len_ = pos + 1;
    arena_used_ = saved_arena;
}

void GpuModel::commit_verify_greedy(const std::vector<int64_t>& tokens,
                                    std::vector<int32_t>& argmax_out) {
    const int64_t K = cache_len_;
    forward_verify_greedy(tokens, argmax_out);
    cache_len_ = K + (int64_t)tokens.size();
    if (mtp_spec_) {
        cuda_ok(cudaMemcpyAsync(target_last_hidden_dev_,
                                verify_hidden_dev_ + (size_t)(tokens.size() - 1) * (size_t)H_ * D_,
                                (size_t)H_ * D_ * sizeof(float), cudaMemcpyDeviceToDevice, 0),
                "verify commit hidden");
        const int64_t saved[2] = {ple_ids_before_verify_[0], ple_ids_before_verify_[1]};
        (void)saved;
    }
}

SpecRoundOutput GpuModel::forward_spec_greedy_round(int64_t pending_token, int draft_w) {
    if (!mtp_spec_) throw std::runtime_error("MTP speculative mode not enabled");
    if (draft_w < 1 || draft_w > max_verify_rows_ - 1)
        throw std::runtime_error("draft width out of range");
    SpecRoundOutput out;
    const int64_t K = cache_len_;
    if (mtp_len_ != K)
        throw std::runtime_error("MTP speculative state desynchronized (mtp_len != cache_len)");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> drafts((size_t)draft_w);
    const float* hidden = target_last_hidden_dev_;
    float* cur = mtp_stack_prev_dev_;
    float* next = mtp_stack_cur_dev_;
    for (int w = 0; w < draft_w; ++w) {
        const int64_t tok = (w == 0) ? pending_token : (int64_t)drafts[(size_t)w - 1];
        mtp_draft_token(tok, K + w, hidden, true, &drafts[(size_t)w], cur);
        hidden = cur;
        std::swap(cur, next);
    }
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<int64_t> vtokens((size_t)draft_w + 1);
    vtokens[0] = pending_token;
    for (int w = 0; w < draft_w; ++w) vtokens[(size_t)w + 1] = drafts[(size_t)w];
    std::vector<int32_t> varg;
    forward_verify_greedy(vtokens, varg);
    const auto t2 = std::chrono::steady_clock::now();
    int accepted = 0;
    while (accepted < draft_w && drafts[(size_t)accepted] == varg[(size_t)accepted]) ++accepted;
    const int k = accepted + 1;
    if ((trace_writer_.enabled() || forecaster_.loaded()) &&
        trace_ver_rows_ == (int)vtokens.size() && k >= 1 && k <= trace_ver_rows_) {
        if (trace_writer_.enabled()) {
            const uint16_t* h = trace_ver_hidden_.data() + (size_t)(k - 1) * (size_t)D_;
            trace_writer_.write_record((int32_t)trace_ver_rows_, (int32_t)k, trace_new_req_, h,
                                       trace_ver_sel_.data(), trace_ver_rw_.data());
            trace_new_req_ = false;
        }
        if (forecaster_.loaded()) {
            const float* h = trace_hidden_f32_.data() + (size_t)(k - 1) * (size_t)D_;
            forecaster_.submit_window(trace_ver_sel_.data(), nullptr, trace_ver_rows_,
                                      W_.cfg.num_experts_per_tok, h, false);
            forecast_swap_step();
        }
        trace_ver_rows_ = 0;
    }
    const int next_tok = varg[(size_t)accepted];
    out.tokens.reserve((size_t)k);
    for (int i = 0; i < accepted; ++i) out.tokens.push_back(drafts[(size_t)i]);
    out.tokens.push_back(next_tok);
    out.accepted = accepted;
    out.drafted = draft_w;
    if (k < (int)vtokens.size()) {
        int64_t saved_ids[2] = {ple_ids_before_verify_[0], ple_ids_before_verify_[1]};
        replay_target_state(k, vtokens.data(), saved_ids);
    } else if (W_.has_ple) {
        // All verify tokens were accepted; ple_ids_ is already correct.
    }
    cache_len_ = K + k;
    cuda_ok(cudaMemcpyAsync(target_last_hidden_dev_,
                            verify_hidden_dev_ + (size_t)(k - 1) * (size_t)H_ * D_,
                            (size_t)H_ * D_ * sizeof(float), cudaMemcpyDeviceToDevice, 0),
            "spec target hidden update");
    if (accepted > 0) {
        mtp_prepare_kv_batch(vtokens.data() + 1, verify_hidden_dev_, K + 1, accepted, false);
    }
    mtp_len_ = K + k;
    const auto t3 = std::chrono::steady_clock::now();
    out.draft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.verify_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    out.repair_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    return out;
}

SpecRoundOutput GpuModel::forward_dflash2_greedy_round(int64_t pending_token, int draft_w) {
    if (!dflash2_.loaded()) throw std::runtime_error("DFlash2 drafter not enabled");
    const int max_w = std::min(dflash2_.max_draft_w(), max_verify_rows_ - 1);
    if (draft_w < 1 || draft_w > max_w)
        throw std::runtime_error("DFlash2 draft width out of range");
    const int64_t K = cache_len_;
    if (dflash2_.ctx_len() != K)
        throw std::runtime_error("DFlash2 state desynchronized (ctx_len != cache_len)");
    SpecRoundOutput out;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> anchor_emb = W_.embed_row(pending_token);
    std::vector<int32_t> drafts((size_t)draft_w);
    dflash2_.draft_block((int32_t)pending_token, anchor_emb.data(), df_mask_emb_host_.data(),
                         K, draft_w,
                         [&](const float* x_last, int m, float* logits_dev) {
                             dense_gemv_rows(W_.lm_head, x_last, m, logits_dev,
                                                  false);
                         },
                         drafts.data(), 0);
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<int64_t> vtokens((size_t)draft_w + 1);
    vtokens[0] = pending_token;
    for (int w = 0; w < draft_w; ++w) vtokens[(size_t)w + 1] = drafts[(size_t)w];
    std::vector<int32_t> varg;
    forward_verify_greedy(vtokens, varg);
    const auto t2 = std::chrono::steady_clock::now();
    int accepted = 0;
    while (accepted < draft_w && drafts[(size_t)accepted] == varg[(size_t)accepted]) ++accepted;
    const int k = accepted + 1;
    if ((trace_writer_.enabled() || forecaster_.loaded()) &&
        trace_ver_rows_ == (int)vtokens.size() && k >= 1 && k <= trace_ver_rows_) {
        if (trace_writer_.enabled()) {
            const uint16_t* h = trace_ver_hidden_.data() + (size_t)(k - 1) * (size_t)D_;
            trace_writer_.write_record((int32_t)trace_ver_rows_, (int32_t)k, trace_new_req_, h,
                                       trace_ver_sel_.data(), trace_ver_rw_.data());
            trace_new_req_ = false;
        }
        if (forecaster_.loaded()) {
            const float* h = trace_hidden_f32_.data() + (size_t)(k - 1) * (size_t)D_;
            forecaster_.submit_window(trace_ver_sel_.data(), nullptr, trace_ver_rows_,
                                      W_.cfg.num_experts_per_tok, h, false);
            forecast_swap_step();
        }
        trace_ver_rows_ = 0;
    }
    const int next_tok = varg[(size_t)accepted];
    out.tokens.reserve((size_t)k);
    for (int i = 0; i < accepted; ++i) out.tokens.push_back(drafts[(size_t)i]);
    out.tokens.push_back(next_tok);
    out.accepted = accepted;
    out.drafted = draft_w;
    if (k < (int)vtokens.size()) {
        int64_t saved_ids[2] = {ple_ids_before_verify_[0], ple_ids_before_verify_[1]};
        replay_target_state(k, vtokens.data(), saved_ids);
    }
    cache_len_ = K + k;
    dflash2_.commit_context(df_ver_taps_dev_, K, k, 0);
    const auto t3 = std::chrono::steady_clock::now();
    out.draft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.verify_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    out.repair_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    return out;
}

std::vector<float> GpuModel::mtp_get_last_trunk_hidden() {
    if (!mtp_probe_) throw std::runtime_error("MTP probe not enabled");
    std::vector<float> out((size_t)H_ * D_);
    cuda_ok(cudaMemcpy(out.data(), mtp_last_hidden_dev_, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost), "mtp hidden d2h");
    return out;
}

std::vector<float> GpuModel::mtp_probe_forward(int64_t token, int64_t pos,
                                               const std::vector<float>* target_hidden) {
    if (!mtp_probe_) throw std::runtime_error("MTP probe not enabled");
    const ModelConfig& cfg = W_.cfg;
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts, K = cfg.num_experts_per_tok;
    const int hc_dim = H_ * D_;
    const float eps = (float)cfg.rms_norm_eps;
    arena_used_ = 0;
    const std::vector<float>& thr = target_hidden ? *target_hidden : mtp_last_stack_half_;
    if ((int)thr.size() != hc_dim) throw std::runtime_error("mtp target_hidden size mismatch");
    float* th = alloc_f32(hc_dim);
    cuda_ok(cudaMemcpyAsync(th, thr.data(), (size_t)hc_dim * sizeof(float), cudaMemcpyHostToDevice, 0),
            "mtp hidden h2d");
    float* normed = alloc_f32(hc_dim);
    cuda::mtp_norm_flat(th, tensor_dev_u16(W_.mtp.pre_fc_norm_hidden),
                        is_bf16(W_.mtp.pre_fc_norm_hidden), normed, hc_dim, eps, false, true, 0);
    float* hout = alloc_f32(hc_dim);
    dense_gemv_rows(W_.mtp.fc_hidden, normed, H_, hout, true);
    auto emb = W_.embed_row(token);
    for (auto& v : emb) v = f16_to_f32(f16_from_f32(v));
    float* emb_dev = alloc_f32(D_);
    cuda_ok(cudaMemcpyAsync(emb_dev, emb.data(), (size_t)D_ * sizeof(float), cudaMemcpyHostToDevice, 0),
            "mtp emb h2d");
    float* en = alloc_f32(D_);
    cuda::mtp_norm_flat(emb_dev, tensor_dev_u16(W_.mtp.pre_fc_norm_embedding),
                        is_bf16(W_.mtp.pre_fc_norm_embedding), en, D_, eps, true, true, 0);
    float* eh = alloc_f32(D_);
    dense_gemv_rows(W_.mtp.fc_embedding, en, 1, eh, true);
    float* streams = alloc_f32(hc_dim);
    cuda::mtp_add_broadcast(hout, eh, streams, H_, D_, 0);

    const LayerWeights& lw = W_.mtp.layer;
    if (!lw.is_full) throw std::runtime_error("MTP layer weights not full-attention");
    LayerStateDev& ls = state_dev_[(size_t)mtp_state_idx_];
    float* post = alloc_f32(H_);
    float* mixed = alloc_f32(D_);
    hc_mix_gpu(lw.attn_hc, streams, true, post, mixed);
    float* attn_out = alloc_f32(D_);
    const bool saved_skip = skip_kv_write_;
    skip_kv_write_ = true;
    try {
        qsa_layer_gpu(lw, ls, mixed, pos, attn_out);
    } catch (...) {
        skip_kv_write_ = saved_skip;
        throw;
    }
    skip_kv_write_ = saved_skip;
    cuda::apply_streams(streams, post, attn_out, H_, D_, 0);
    float* post2 = alloc_f32(H_);
    float* mixed2 = alloc_f32(D_);
    hc_mix_gpu(lw.mlp_hc, streams, true, post2, mixed2);

    // MTP MoE (all weights resident in uploaded mtp section; no expert cache involvement).
    {
        float* logits = alloc_f32(E);
        cuda::matvec_raw_fast(tensor_dev_u16(lw.moe.gate), is_bf16(lw.moe.gate), mixed2, logits, E, D_);
        float* route_dev = alloc_f32(K + K);
        int32_t* sel_dev = reinterpret_cast<int32_t*>(route_dev);
        float* rw_dev = route_dev + K;
        cuda::moe_route(logits, E, K, sel_dev, rw_dev);
        cuda_ok(cudaMemcpyAsync(route_pin_, route_dev, (K + K) * 4, cudaMemcpyDeviceToHost, 0),
                "mtp route d2h");
        cuda_ok(cudaStreamSynchronize(0), "mtp route sync");
        int32_t sel[64];
        std::memcpy(sel, route_pin_, K * sizeof(int32_t));
        float* sg = alloc_f32(1);
        cuda::matvec_raw_fast(tensor_dev_u16(lw.moe.shared_gate), is_bf16(lw.moe.shared_gate),
                              mixed2, sg, 1, D_);
        float* sgy = alloc_f32(I);
        dense_gemv(lw.moe.shared.gate, mixed2, sgy, 1);
        float* suy = alloc_f32(I);
        dense_gemv(lw.moe.shared.up, mixed2, suy, 1);
        if (W_.is_gguf) cuda::silu_mul_f32(sgy, suy, sgy, I);
        else cuda::silu_mul_half(sgy, suy, sgy, I);
        float* sdown = alloc_f32(D_);
        dense_gemv(lw.moe.shared.down, sgy, sdown, 0);
        float* gate_rows = alloc_f32((size_t)K * I);
        float* up_rows = alloc_f32((size_t)K * I);
        float* dy = alloc_f32((size_t)K * D_);
        if (W_.is_gguf) {
            const auto& el = W_.source.gguf_mtp_expert;
            const size_t rec = (size_t)el.record_bytes;
            stage_mtp_experts_gguf(sel, K);
            for (int k = 0; k < K; ++k) {
                uint8_t* base = mtp_stage_dev_ + (size_t)k * rec;
                const void* gp = base + el.gate_off;
                const void* up = base + el.up_off;
                if (!cuda::ggml_gemv(gp, el.gate_type, mixed2, gate_rows + (size_t)k * I, I, H, 0) ||
                    !cuda::ggml_gemv(up, el.up_type, mixed2, up_rows + (size_t)k * I, I, H, 0))
                    throw std::runtime_error("gguf MTP gate/up gemv failed");
            }
            cuda::silu_mul_f32(gate_rows, up_rows, gate_rows, K * I, 0);
            for (int k = 0; k < K; ++k) {
                uint8_t* base = mtp_stage_dev_ + (size_t)k * rec;
                const void* dp = base + el.down_off;
                if (!cuda::ggml_gemv(dp, el.down_type, gate_rows + (size_t)k * I,
                                     dy + (size_t)k * D_, D_, I, 0))
                    throw std::runtime_error("gguf MTP down gemv failed");
            }
        } else {
            cuda::MoeGateUpExpert gu[16];
            for (int k = 0; k < K; ++k) {
                Exl3Ref g = W_.mtp_expert_exl3(sel[k], "gate");
                Exl3Ref u = W_.mtp_expert_exl3(sel[k], "up");
                if (!g.valid || !u.valid) throw std::runtime_error("mtp expert refs missing");
                gu[k].gate_trellis = exl3_ptr("mtp", g.trellis_off);
                gu[k].gate_suh = exl3_ptr("mtp", g.suh_off);
                gu[k].gate_svh = exl3_ptr("mtp", g.svh_off);
                gu[k].up_trellis = exl3_ptr("mtp", u.trellis_off);
                gu[k].up_suh = exl3_ptr("mtp", u.suh_off);
                gu[k].up_svh = exl3_ptr("mtp", u.svh_off);
            }
            cuda::moe_gate_up_grouped(gu, K, H / 16, I / 16, 4, mixed2, gate_rows, up_rows, I,
                                      exl3_ws_, 0);
            cuda::silu_mul_half(gate_rows, up_rows, gate_rows, K * I);
            cuda::MoeDownExpert dn[16];
            for (int k = 0; k < K; ++k) {
                Exl3Ref d = W_.mtp_expert_exl3(sel[k], "down");
                if (!d.valid) throw std::runtime_error("mtp expert down missing");
                dn[k].down_trellis = exl3_ptr("mtp", d.trellis_off);
                dn[k].down_suh = exl3_ptr("mtp", d.suh_off);
                dn[k].down_svh = exl3_ptr("mtp", d.svh_off);
                dn[k].x = gate_rows + (size_t)k * I;
                dn[k].y = dy + (size_t)k * D_;
            }
            cuda::moe_down_grouped(dn, K, I / 16, D_ / 16, 2, exl3_ws_, 0);
        }
        float* mlp_out = alloc_f32(D_);
        cuda::moe_weighted_finalize_grouped(dy, rw_dev, sdown, sg, mlp_out, D_, K, 0);
        cuda::apply_streams(streams, post2, mlp_out, H_, D_, 0);
    }

    float* stack_half = alloc_f32(hc_dim);
    cuda::round_half_f32(stack_half, streams, hc_dim, 0);
    mtp_last_stack_half_.resize((size_t)hc_dim);
    cuda_ok(cudaMemcpyAsync(mtp_last_stack_half_.data(), stack_half,
                            (size_t)hc_dim * sizeof(float), cudaMemcpyDeviceToHost, 0),
            "mtp stack d2h");
    float* mpost = alloc_f32(H_);
    float* final_mixed = alloc_f32(D_);
    hc_mix_gpu(W_.mtp.mixer, stack_half, false, mpost, final_mixed);
    float* logits = alloc_f32(cfg.vocab_size);
    dense_gemv(W_.lm_head, final_mixed, logits, 1);
    std::vector<float> out((size_t)cfg.vocab_size);
    cuda_ok(cudaMemcpy(out.data(), logits, out.size() * sizeof(float), cudaMemcpyDeviceToHost),
            "mtp logits d2h");
    arena_used_ = 0;
    return out;
}

}  // namespace xxq
