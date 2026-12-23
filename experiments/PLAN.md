# xxq experiments — PLAN log

Timestamped log of every experiment, numbers, verdict, reason.

## Targets & constraints (2026-12-22)
- Model: `/home/e0u/Projects/models/Qwen4-35B-A3B-EXL3-v3-24GB` (4.04 bpw / 24 GB tier, measured 29.11 GiB).
- Hardware: RTX 4050 Laptop 6 GB (sm_89, 60 W), Ryzen 7 7735HS AVX2-only, 16 GB DDR5, NVMe0 root XFS/LUKS2 + NVMe1 ext4 unmounted.
- Lossless only: no additional weight/KV/activation quantization; exact speculative verification.
- Hard requirement: entire KV authoritative on disk; target native 1M context (min gate 200K, target 1M).
- Serving: Strata HTTP layer; engine native C++/CUDA daemon.
- Metrics: c1 decode, prefill at several lengths, TTFT, startup, memory cap (VRAM 6,141 MiB, daemon RSS 9.0 GiB), long-context stability.
- Measurement hygiene: AC power, fixed performance profile if possible, idle host, one GPU job at a time, >=6 decode samples median, control-candidate-control ABBA, watchdog on RSS/VRAM/pswpout.

## Environment (fresh inventory 2026-12-22)
- GPU idle: 101 MiB used, 5,722 MiB free; `hex` Electron app closed. 36 C, 3 W idle.
- CUDA toolkit found at `/opt/cuda` (release 13.5, V13.5.79) incl. nvcc, cuBLAS; cmake/ninja/fio/nvme-cli absent; make, g++, Python 3.14, uv present.
- Host RAM: 14 GiB total, 2.9 GiB used, 12 GiB available, swap 1.2 MiB used. Power profile: balanced; AC online=1, battery not charging.
- Root XFS-on-LUKS2 398.8 GB free; NVMe1 unmounted (mount permission pending).

## Entries

### E0 — P0 hardware microbenchmarks (2026-12-22 19:17–19:25)
- Commands: `make tools`; `powerprofilesctl set performance; ./build/bench_gpu`; `./build/bench_cpu`; `./build/bench_io ...` (root XFS/LUKS2).
- **GPU (RTX 4050 Laptop, CUDA 13.5, sm_89, 20 SMs):**
  - HBM read-only 163.3 GB/s (best grid 2048, 512 MiB); write-only 158.1 GB/s; D2D copy 150.5 GB/s (r+w).
  - Pinned H2D 13.40 GB/s (128 MiB).
  - cuBLAS FP16→FP32 GEMM: 2048³ 25.5 TFLOPS, 4096³ 26.0 TFLOPS, 8192³ 26.2 TFLOPS (post-bench 40.5 W, 42 C, 2610 MHz SM, 8001 MHz mem).
  - CUDA reported 5,821.8 MiB total / 5,633.4 MiB free (vs nvidia-smi 6,141 MiB; context/overhead ~188–319 MiB).
  - Note: `powerprofilesctl set performance` succeeded without sudo; restored balanced afterwards.
- **CPU (Ryzen 7 7735HS):** DRAM read 23.9 GB/s (1T) → 29.8–30.4 GB/s (2–4T); copy r+w 18.2 GB/s (4T). More threads (12–16T) slightly lower (~27.5 GB/s read). No AVX-512.
- **IO (root XFS/LUKS2, 1 GiB random file, O_DIRECT + io_uring):**
  - 4 KiB: 13,068 IOPS @QD1 (53.5 MB/s) → 268,193 IOPS @QD64 (1.10 GB/s).
  - 8 KiB: 13,029 @QD1 (106.7 MB/s) → 191,479 @QD64 (1.57 GB/s).
  - 1.6 MiB: 1,493 IOPS @QD1 (2.45 GB/s) → 1,849 @QD8 (3.03 GB/s).
  - A first run on a `posix_fallocate`-only file returned impossible 88 TB/s (unwritten extents/zeros); discarded and replaced with `/dev/urandom` + fsync file.
- **Verdict:** baseline recorded; **CPU is not the bottleneck for DRAM (~30 GB/s), GPU read bandwidth 163 GB/s ≈ 85% of 192 GB/s spec**, H2D 13.4 GB/s, FP16 GEMM 26.2 TFLOPS (practical prefill ceiling ~13.1 TFLOPS at 50% MFU). Exit P0 hardware measurements green. Root drive random 8 KiB performance is workable even through LUKS; NVMe1 unencrypted still preferred once mounted.

### Decision — from-scratch implementation, no vendoring (2026-12-22 ~20:40)
- User clarified: engine must be written from scratch; borrowing ideas/algorithms/reference implementations is allowed, but do NOT vendor third-party code. Removed the experimental `third_party/exllamav3` copy (EXL3 GEMV kernel extraction) and its test harness before committing.
- ExLlamaV3 remains the numerical oracle/baseline only (installed in `.venv`, never linked into xxq). All kernels/model ops in `xxq/src` will be original implementations based on the documented EXL3/Qwen4 math.

### E1 — CPU reference forward + unit/smoke tests (2026-12-23)
- Added `src/engine/cpu_reference.hpp/.cpp` (original code): incremental token forward over persistent session state (GDN conv+fp16 recurrence, PLE conv+id history, QSA fp16 K/V + raw/pooled indexer planes), GatedResidual mix/apply, GDN, QSA dense/sparse, MoE top-8 + shared expert, final combine-less mixer, lm_head subset/full.
- EXL3 matrices are consumed directly in the rotated domain (same algebra as the CUDA GEMV): `xh = half(H_k(x*suh)/sqrt(128))`, trellis tile dot per 128-output block, `H_n/sqrt(128)*svh`. No full reconstructed matrix is materialised; per-call memory is bounded by one 128-column block per worker and the raw trellis bytes (lm_head trellis 382 MB). Non-EXL3 F16/BF16 weights use AVX2/F16C fp32-accumulation matvecs.
- Fixed PLE loader: checkpoint stores `key_proj/value_proj` as F16 `.weight` (not EXL3), matching `PleWeights` now using `TensorRef`. PLE uses the fused decode-path semantics: F16 mm -> half key/value, grouped RMS (+1) gate with signed-sqrt sigmoid, grouped RMS conv norm, dilated depthwise k=4 dilation=3 half state, fp32 conv+silu added to fp32 streams.
- GDN matches the split-projection decode path: qkv projection consumed as fp32 by the causal conv (bf16 state + bf16 state update + bf16 output), z/b/a fp32, beta bf16 RN, g fp32, recurrence fp32 with fp16 RN state storage load/store per token, bf16 RZ output, sigmoid GatedRMSNorm -> half, o_proj fp32.
- QSA: fused q/k RMSNorm(+1)+partial NEOX rope (half boundaries), fp16 K/V cache, indexer q/raw planes, pooled keys (mean->half->norm->half->rope at block start), top-512 complete blocks by score desc/index asc + forced tail, dense until visible<=2051, sparse above; attention output half -> sigmoid gate half; o_proj fp32.
- MoE: router gate F16 raw dot in fp32, top-8 fp32 logits with lowest-index tie break, global-max softmax +1e-20 -> half weights, per-expert gate/up half -> half silu_mul -> down fp32, weighted fp32 sum in selection order, shared gate F16 fp32 dot -> sigmoid, shared MLP same half SwiGLU -> fp32, final `routed + shared*sigmoid`.
- Tests added (`build/xxq-test-cpu-ref`):
  - Synthetic unit tests: Hadamard involution; n-gram hash with eos segmentation and int64 wraparound/remainder; PLE row trellis decode vs independent bit-array formulation; MoE routing tie/order/weights; QSA block selection top-k/tie/tail/all-blocks.
  - Real pack tests: GatedResidual zero-stream identities + scale invariance + half-representability; two-token forward trace shapes/finiteness; PLE/GDN state population; QSA dense cache growth; prefilled pos=2051 sparse path smoke; subset-vs-full logits bit-match.
- Results: all tests pass in 13 s wall on 8 threads under `timeout 240 prlimit --as=6 GiB`; full-vocab one-token forward 2.68 s (`xxq-cpu-ref`, token 5, 8 threads) incl. lm_head; subset logits `{0,123,5000,248319}` 3.0 s cold; sparse-QSA prefilled forward finite/nonzero (layer3 attn_out rms 0.187).
- Verdict: green. CPU reference available as numerical oracle for CUDA op/layer parity (trace binary XXQREF01). Note: sequential-token CPU state rounds fp16 recurrent state per token (matches decode passes), not once per prefill chunk; QSA attention math is fp32-softmax oracle (device flash kernels have expected rounding near-ties documented in THEORY).

### E2 — Original CUDA elementwise/reduction ops + GpuModel one-token forward parity (2026-12-23)
- Added `src/cuda/ops.hpp/.cu` (original kernels): fp32 activation copy/round-half; raw F16/BF16 row-major matvec (fp32 accumulation); grouped RMSNorm (both `(x*(w+b))*rmf` and `(x*rmf)*(w+b)` orderings, half-rounded output option); sigmoid-gated RMSNorm; partial NEOX rope (half-rounded values) and fused RMSNorm+rope; int8? no — Q/G deinterleave; PLE gate + dilated conv/fp16-state/silu/streams add; GDN bf16 conv step (fp32 qkv input, bf16 state/output), beta/g, fp16-state fp32 recurrence (bf16 RZ output), half silu_mul; GatedResidual mix/post/apply helpers; MoE single-thread top-k/softmax matching tie rule, weighted add, shared finalize; pos0 QSA single-key path + sigmoid gate half mul.
- Added `src/model/ngram.hpp/.cpp` host PLE hash row decode shared by CPU reference and GPU engine.
- Added `src/engine/gpu_model.hpp/.cpp`: uploads dense (1.56 GiB) + lm_head (0.356 GiB) sections to VRAM in 8 MiB pread chunks; 48 MiB bump arena; 32 MiB GDN fp16/bf16 persistent states; 512-slot expert LRU cache (813 MiB VRAM, 8 experts/layer loaded via pread+memcpy; records are 1,589,248 B); host PLE row fetch/decode; full decode path for trunk layers incl HC mix/apply, PLE, GDN, QSA pos0 dense, MoE top8+shared, final mixer, full lm_head. Static VRAM 2815.5 MiB total reported.
- Added `build/xxq-test-gpu-parity <pack> <XXQREF01 trace>`: runs GPU forward and compares trace fields + logits subset/full to CPU reference.
- Results token 5 pos0 (8-thread CPU trace, subset rows {0,123,5000,248319}), GPU 1.33 s wall incl section upload + 320 expert loads (cold), expert cache loaded=320:
  - embed exact (0); streams_ple rel_l2 3.15e-4; final_mixed rel_l2 1.42e-3.
  - 40 layers: worst field rel_l2 3.03e-3 (layer16 attn_out); mlp_out rel 1e-4..2e-3; streams rel <=1.36e-3.
  - logits: n=4, ref_rms 3.77, max_abs 6.84e-3, rel_l2 1.27e-3.
  - Verdict: parity green under rel_l2 <= 0.01, establishing that GPU kernel semantics match the audited CPU oracle. Residual differences are fp32 reduction-order/transcendental near-ties, no systematic error.
- Note GpuModel currently supports position 0 single-token only; QSA indexer planes, multi-token caches, dense/sparse attention kernels and persistent session state are next.

### E3 — Multi-token GPU state, QSA planes/attention kernels, near-tie routing diagnostics (2026-12-23)
- GpuModel now keeps per-sequence state across forward calls: GDN conv/bf16-state and fp16 recurrent state (VRAM), PLE conv state + host id history, QSA fp16 K/V caches (GPU-resident capacity `max_context_tokens`, default 8192), current 4-token raw indexer block, and fp16 pooled indexer keys plane. New constructor arg `max_context_tokens`; static VRAM 2980.5 MiB default.
- QSA indexer path implemented on GPU: index_qk projection half-rounded -> raw_k current-block store + q_layernorm (BF16+1, half out) + rope; block completion -> pool_mean4 (fp32 mean of 4 fp16 keys -> half) -> k_layernorm -> rope at block start -> fp16 store. Dense path for visible<=2051 uses all cached tokens; sparse (>2051) runs block scores (relu(q·k) sum * 1/sqrt(128)), deterministic top-512 block selection (score desc, index asc; marks retired scores), token expansion + tail, gathered attention. Iterative O(k*N/256) top-k kernel is correct for parity; radix/partial top-k optimization deferred.
- New original CUDA kernels (`src/cuda/ops.cu`): store_half_bits, pool_mean4, qsa_block_scores, qsa_topk_blocks, qsa_expand_indices, attn_scores (warp per head/token), attn_softmax, attn_pv. QSA dense/sparse attention output rounded half then sigmoid gate half.
- Trace format extended with per-layer `moe_k` + selected expert list for near-tie diagnostics. CPU and GPU traces now both record routing selections.
- Op-level test (`build/xxq-test-gpu-ops`): attention dense and sparse identity/indexed (17 tokens, q16/kv2/hd256) exact vs double CPU reference (rel 0), QSA block selection nb=513 top512 matches CPU token set (mism 0), tie selection picks lower index.
- Full model parity: single token 5 strict rel<=0.01 passes (worst layer 16 rel 3.03e-3, logits rel 1.27e-3, max_abs 6.84e-3); route ORDER differs at layers 4/5 only (same expert set, logit near-tie). Prompt 5,6,7,8: GPU wall 1.96 s total incl upload, last step 0.274 s, 512 expert slots loaded; layer 39 routing SET differs (CPU 8th expert 162 vs GPU 227) because CPU router margin 8th-9th was only **1.91e-4** (independently checked from trace mlp_in/layer39 gate: logit162 -4.514133, logit227 -4.514324), downstream layer39 mlp_out rel 0.084 / final_mixed rel 0.0587 / logits rel 0.0199. With `--allow-routing-near-tie`, parity passes; all pre-routing layers <=0.0066 rel. This is the unavoidable fp32 near-tie documented in THEORY, not a semantic bug.
- Verdict: green (op tests exact; single-token strict parity; multi-token all fields agree within 0.66% until documented routing near-tie).

### E4 — Strata external engine protocol, tokenizer dir, HTTP smoke (2026-12-23)
- Added `build/xxq` server mode (`tools/xxq_server.cpp`): `--serve --pack DIR [--max-context N] [--experts N]`; prints `INFO engine=xxq-0.1`, `READY <ctx> stop`; reads stdin commands via a reader thread (`GEN <max_new> [key=value ...] <ids,...>`, `STOP`, `QUIT`), streams `PP`/`RESUME`/`T <id>` and `DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> 0 0 <reused> 0 0 0 0 0.0 <prompt_read> 0`. Implements greedy + temperature/top_p/top_k/min_p/seed/repetition/frequency/presence penalties; EOS ids 248044/248046; prompt prefix reuse when new prompt begins with all processed tokens (otherwise reset/replay; checkpoint rewind pending).
- Added `tools/build_serve_tokenizer.py`: builds Strata serve tokenizer dir from HF tokenizer.json (248,320 ids incl. reserved placeholder fill) + copied Qwen4 chat template (local `tokenizer_qwen4/`, gitignored). Installed Strata runtime Python deps into `.venv` via uv (jinja2, regex, numpy, pillow, etc.); no torch.
- End-to-end smoke through real Strata server (`python -m serve.server --engine strata --config experiments/xxq_serve_test.json --port 8097`): `POST /v1/chat/completions` prompt "Say hello." (25 tokens) max_tokens=8 temperature=0 -> HTTP 200, coherent reasoning content ("The user just said \"Say hello.\""), finish length (cut while thinking), timing: prompt 25 tokens 7.68 s (3.3 tok/s token-loop), 8 decode tokens 2.10 s (3.8 tok/s). Server logs/gateway/tokenizer/template all work.
- Known gaps: prefill is still token-loop (needs batched GEMM prefill), QSA K/V & pooled planes are GPU-only up to max_context (needs disk-authoritative store for 200K/1M), expert cache 512 slots causes VRAM miss rates, MTP/vision not wired, sampling GPU-side not yet. Stop server cleanly verified; VRAM returned to 101 MiB.
- Verdict: end-to-end Strata serving path green; optimization/disk-KV/long-context/speculative work continues.

### E5 — Exact-codebook fast EXL3 GEMV v2, RAM expert cache, grouped MoE decode (2026-12-23)
- Rewrote `src/cuda/exl3_gemv.cu` original kernels: 64-thread/128-col or 128-thread/256-col blocks, 8 lanes per 16x16 trellis tile each handling two output columns; K=4 direct coalesced `uint4` loads + warp-shuffle previous-word for tail-biting 16-bit sliding-window states; K=5/6 4-kt shared staging with vectorized copies; exact mul1 codebook via `state*0x83DCD12D` + dp4a(0x6400) + `__hfma2` (bit-identical to the 65536-entry table on all states, tested); warp-shuffle H128 output; split-K with last-block atomic reduction using a zero-reset counter; half-rounded rotated activations still match the CPU oracle.
- Added host RAM expert cache (mmap/MADV_HUGEPAGE 4096 slots = 6.2 GiB logical, touched-on-demand) + pinned staging; expert VRAM cache remains 512 slots; workspace enlarged to fixed-shape layout (xh cap 8192, partials 65536 f32, counters 8192 int) so counters stay zero across differing shapes; found/fixed expert-record `up_svh` 4-byte (not 8-byte) alignment.
- Added grouped K=4 MoE decode kernels (`moe_gate_up_grouped`, `moe_down_grouped`): one launch per phase over all 8 selected experts, 256 threads covering 512 output columns, fused per-block activation H128 (warp transform, same tree/rounding as prep_x), split-K reduction, half-rounded gate/up outputs; shared MLP unchanged; new fused `moe_weighted_finalize_grouped` sums per-expert down outputs in selection order + shared gate sigmoid.
- Tests: `xxq-test-exl3-gemv` dense K5 m=1/3, expert K4 gate/up/down, lm_head K6 all bad=0 (rel ~2e-4 vs double reconstructed reference); `xxq-test-gpu-ops` pass; token-5 parity worst layer rel 0.00517, logits rel 0.00154 (threshold 0.01); near-tie route-order diagnostics unchanged.
- Per-kernel microbench (real packed tensors, L2-hot repeats; lm_head 382 MB HBM-bound): layer0 qkv(2048x8192 K5) 49.4 us (~213 GB/s L2-hot), z 27.5 us, out_proj(4096x2048) 27.4 us, shared gate 9.1 us, expert gate/up 8.4 us, expert down 7.5 us, lm_head 2376 us (160.7 GB/s ≈ measured HBM read peak 163 GB/s). Old v1: qkv 756-914 us, expert gate ~181-199 us, lm_head 13.2 ms.
- Full decode bench (`xxq-bench --experts 512 --ram-experts 4096 --max-context 4096 --steps 32`): median 0.0477 s/token (20.9 tok/s; mean 0.0541, min 0.0354, max 0.1353), 8280 VRAM hits / 1960 misses, ram 733 hits / 1227 misses. Earlier baseline with same RAM cache/512 slots was 0.265 s (3.7 tok/s); old 512-slot no-RAM baseline 0.272 s. Dominant remaining cost in profile: expert record misses (disk/pread + H2D), HC raw matvec/launches, dense GEMV small-shaped overhead/efficiency, shared MoE, QSA/GDN tiny kernels; prefill still token-loop, disk KV/MTP/vision pending.
- Verdict: green; exact math validated, ~5.5x decode speedup from baseline.

### E6 — Disk-authoritative QSA KV + pooled indexer sidecar store (2026-12-23)
- Added `src/engine/kv_disk.hpp/.cpp` (`KvDiskStore`): two backing files (`<kv>.bin`, `<kv>.bin.pooled`), layout KV `[qsa_slot][4-token block][4 x (K fp16[512], V fp16[512])]` = 8 KiB/block, pooled `[qsa_slot][block][fp16[128]]` = 256 B/block; per-token 2 KiB buffered pwrite makes even incomplete blocks authoritative on disk immediately; 64 MiB direct-mapped host block cache (8192 blocks) + per-slot pending block; session reset truncates both files and clears cache; `sync()` fdatasync hook.
- GpuModel now always writes QSA K/V and pooled blocks through `KvDiskStore`; GPU K/V plane reduced to a mirror cache of `min(max_context, 8192)` tokens (override `XXQ_GPU_KV_TOKENS=0` forces disk gather path at any context), pooled GPU plane sized for full `max_context` (128 MiB at 200K, 640 MiB at 1M). When visible exceeds mirror cap, sparse selection indices are copied to host, selected K/V rows are gathered from the disk/cache store into pinned staging (block-granular), copied to GPU and attention runs with null indices. GPU-cache-path token K/V copies are queued async and appended/truncated at end of forward flush (`flush_kv_disk`); pooled sidecar writes are deferred to the same flush.
- Tests: token-5 parity identical bits/results on GPU-cache path and forced disk-gather path (worst layer rel 0.0051651, logits rel 0.0015409, threshold 0.01); 4-token prompt 5,6,7,8 parity with `--tokens 5,6,7,8 --allow-routing-near-tie` passes on forced disk path (worst layer 0.1435 with documented layer39 near-tie margin 1.91e-4; logits rel 0.0232); 4-token pooled file physically 40 KiB / logically 4.7 MiB sparse, KV 80 KiB physical. Default GPU path vram unchanged at 2980.5 MiB ctx8192; forced disk path instance ctx8192 vram 2824.7 MiB (mirror removed).
- Known gaps: long-context (>2051 sparse / >8192 disk) correctness and 200K/1M prefill not yet exercised; current top-512 block selection is O(k*nb) single-block and block-score kernel launches nb blocks (must optimize for 200K/1M); disk gather currently synchronous per QSA layer + host block-gather copies; prefill still token-loop.
- Verdict: green (functional disk-authoritative KV with exact gather parity at short context); long-context optimization continues.

### E7 — Fast QSA block scores + O(nb) radix top-k selection (2026-12-23)
- Replaced QSA indexer block-score kernel: one 256-thread block scores 32 pooled keys with q_idx staged once in shared, pooled keys loaded coalesced as uint4, one warp per key with 4-head FMA + warp reductions (generic fallback kept for ih>4 or id!=128 used by small unit tests).
- Replaced iterative O(K*nb) top-k kernel with single-block 4-pass 8-bit MSD radix select over non-negative float bits (per-warp shared histograms), exact tie handling: strictly-greater collected then lowest-index equal-score ties collected in index order, followed by bitonic sort of selected block indices ascending (matches CPU reference token expansion order).
- New test/tool `tools/xxq_test_gpu_qsa_perf.cpp`: exact match vs CPU partial_sort with forced many ties at nb=513/50000/250000 (mism=0), timings: top-k 24.4 us @513, 71.5 us @50K, 167.7 us @250K; block_scores 3.0/60.9/410.3 us (250K reads 64 MB pooled = near-bandwidth bound). Old top-k was ~K full passes over scores.
- `xxq-test-gpu-ops` pass (attention dense/sparse rel 0, selection nb513+513 tie ok); token-5 parity unchanged (logits rel 0.0015409). Verdict: green.
