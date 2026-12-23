# xxq — Ceilings (updated with P0 measurements)

## Measured hardware (P0, 2026-12-22)
- GPU read bandwidth (512 MiB kernel): **163.3 GB/s** (192 GB/s spec, 85%); write 158.1 GB/s; D2D copy 150.5 GB/s r+w; pinned H2D **13.4 GB/s**.
- GPU FP16→FP32 GEMM (cuBLAS): **26.2 TFLOPS** at 8192³ (25.5 at 2048³) under 40.5 W observed; practical prefill at 50% MFU = **13.1 TFLOPS**.
- CPU DRAM read: **30.4 GB/s** (4T), copy r+w 18.2 GB/s.
- Root NVMe through LUKS/XFS O_DIRECT: 8 KiB random 191k IOPS @QD64 (1.57 GB/s), 4 KiB 268k IOPS @QD64 (1.10 GB/s), 1.6 MiB 3.03 GB/s @QD8. NVMe1 unmounted.

## Model bytes (checkpoint audit)
- Dense trunk 1.508 GiB = **1.619 GB**/token (HC 0.631 + GDN 0.596 + QSA 0.168 + shared/router 0.113 + PLE proj 0.039 GiB).
- lm_head 6-bit 0.355 GiB = **0.381 GB**/token.
- Routed experts 15.147 GiB = 16.264 GB / 10,240 experts (1.588 MB raw, 1.589 MB 4KiB-padded); 320 active/token = 0.508 GB/token.
- Active linear params estimate ~2.45B → 4.9 GFLOP/token linear; shared/QSA/GDN included in dense. (TODO refine from exact tensor shapes / FLOPs.)
- QSA KV fp16 20,480 B/token; sparse attention reads 512 blocks x 10 layers x 8 KiB = **40 MiB/token** working set at any long context (not N x 20 KB!).
- QSA pooled indexer keys 640 B/token → **0.640 GiB (0.671 GB)** scanned/token at 1M; GDN state R+W est ~128 MiB/token.
- Indexer FLOPs: 2,560 * N/token decode (2.684 GFLOP @1M); prefill sum ~1,280 * N^2 (1.407 PFLOP @1M).
- PLE 16 rows x 66 B; embed row 4096 B.

## Decode ceiling (memory-bound, c1)
- Short context (weights only): 1.619+0.381+0.508 = 2.508 GB/token → **65.1 tok/s** at 163.3 GB/s measured read; 76.6 tok/s at 192 GB/s spec.
- At 1M incl. pooled scan 0.671 GB + selected KV 0.042 GB + GDN R/W 0.134 GB: 3.355 GB/token → **48.7 tok/s** pure GPU-traffic ceiling (all experts in VRAM, no offload/schedule).
- With RAM/SSD experts the CPU AVX2/PCIe/SSD/IO path dominates; see plan projections (32K 14–22, 200K 11–19, 1M 8–15 tok/s, to be measured).
- Speculative MTP: verify bytes grows as union experts 1-(1-8/256)^(k+1); draft overhead includes full lm_head unless drafting head pruned/GPU-side; measure acceptance.

## Prefill ceiling (compute-bound) — note generic skill ceiling.py assumes dense attention and overestimates QSA long-context FLOPs
- Linear GEMM: ~4.9 GFLOP/token (active 2.45B) → at 13.1 TFLOPS practical = 2,673 tok/s base; 1M tokens = 374 s linear alone.
- Plus QSA indexer (2.560*N FLOP/token average? total 1,280 N²) + sparse attention (~0.335 GFLOP/token at 1M) + GDN/misc.
- At 1M total ~7.9 GFLOP/token avg → **~1,660 tok/s** practical ideal if perfect MFU; 1M prefill compute floor ~10.1 min (plus I/O). Realistic plan estimate 12–20 min cold TTFT.
- Generic ceiling.py output for reference: 4K 2502 tok/s, 32K 1727, 128K 838; its 200K–1M numbers ignore QSA sparsity and KV-dependent terms, so use the QSA-aware numbers above for long context.
- Startup floor: 29.1 GiB weights from NVMe at ~3 GB/s = ~10.4 s cold; less with page cache/NVMe1; pack loading TODO.

## CPU reference semantics / unavoidable rounding boundaries (E1)
- Oracle is `src/engine/cpu_reference.cpp` (original, single-token incremental). Weight multiplication is evaluated in the EXL3 rotated domain exactly like the planned CUDA GEMV (`xh` half after `H_k(x*suh)/sqrt(128)`, inner fp16 mul1 dot in fp32, output `H_n/sqrt(128)*svh`), so no reconstructed full-weight matrix is stored.
- Rounding boundaries modelled from the device paths:
  - activations between modules are half values; GDN conv state/updates/outputs are bf16 (input x is fp32 qkv straight into conv; state stores bf16), beta bf16 RN, recurrent output bf16 RZ, recurrent state pool fp16 RN load once/store once per token pass; GDN norm output half.
  - PLE n-gram row decode: fp16 mul1 codebook * fp16 scale, head bias fp16 add, half RN; PLE key/value projections half; grouped RMS weights BF16+1 in fp32; normed conv half; conv state/output accumulation fp32 with fp32 silu added to fp32 streams.
  - QSA q/k fused RMSNorm+rope and q_layernorm/k_layernorm/pool mean/norm/rope each round to half at their documented points; attention output half; interleaved gate `half(o * sigmoid(g))`; o_proj fp32.
  - MoE router logits fp32 from F16 weights × half x; selection ties lowest index; softmax uses global max then selected exp sum+1e-20 and half RN weights; expert/shared SwiGLU half (silu in half steps); down fp32; weighted sum selection order fp32.
  - GatedResidual `_mix_ref`: fp32 normed = x * rsqrt(mean(x^2)+eps) * (raw F16 + 1), fp32 down/inject/up (F16 tables -> fp32), silu, sigmoid, mixed = half(mean_H(w*normed)), post fp32 2*sigmoid(inject/H).
- Unavoidable near-ties: fp32 vector reduction order (AVX2 tree in CPU ref vs fixed-order/tensor-core in CUDA), libm vs device fast exp/sigmoid, half transcendentals in SwiGLU/gate kernels, flash-attention softmax/tile order, and QSA top-k block boundary ties. Oracle comparisons should use relative tolerances and report exact-mismatch counts near routing/top-k boundaries; no additional quantization is introduced.
- Sparse threshold: dense exact through visible tokens <= 4*block_topk+3 = 2051; sparse from visible >= 2052 (top 512 complete 4-token blocks + incomplete tail tokens).

## GPU kernel parity (E2)
- Original CUDA ops mirror CPU reference rounding boundaries; GPU GEMV uses the validated rotated-domain K=4/5/6 kernel; raw F16/BF16 matvecs use fp32 accumulation.
- Token-5 pos0 trace parity: embed exact; streams_ple rel 3.2e-4; 40-layer worst rel 3.0e-3; logits max_abs 6.8e-3 (rel 1.3e-3). Residual is reduction order/exp/sigmoid-ulp drift, not semantic mismatch.
- Static VRAM at 512 expert slots: dense 1.558 GiB + lm_head 0.356 GiB + expert cache 0.776 GiB + arena/states 0.08 GiB = 2815.5 MiB reported (leaves ~2.8 GiB of 5.7 GiB free for MTP/vision/workspace on this laptop).

## Multi-token GPU state and near-tie routing (E3)
- QSA indexer pooled keys: GPU keeps raw current-block 4x128 fp16 and pooled fp16 [blocks][128] (GPU-resident for now at max_context=8192; disk sidecar + hot cache still required for 200K/1M). K/V GPU-resident fp16 same capacity until disk-authoritative KV is wired.
- Dense/sparse attention GPU kernels match double CPU reference at 17-token op test (rel 0) and full-model dense multi-token trace agrees with CPU oracle.
- Router near-tie evidence (token 8, layer 39): 8th vs 9th logit margin 1.91e-4 while accumulated layer input rel diff ~2.3e-3, flipping expert 162 -> 227 (layer39 mlp_out rel 0.084, logits rel 0.020 downstream). Any fp32 reduction-order or transcendental difference can flip such margins; exact speculative verification / quality gates must report routing disagreement rates rather than demand bitwise parity. Thresholds for routing-sensitive logs: top-8 set mismatch triggers near-tie allowance 0.25 layer / 0.10 final/logits in parity tool.

## Measured engine results vs ceilings (through E10, 2026-12-23)
- Decode (short ctx, 512 expert VRAM slots, 4096 RAM slots, 16 steps median): **0.0459 s/token = 21.8 tok/s** (bench median 0.0448-0.0477 s over runs, min ~0.030 s). Pure HBM ceiling for 2.508 GB/token is 65 tok/s at measured 163.3 GB/s; measured short decode is **~33% of traffic ceiling** because compute-bound EXL3 decode + per-layer host routing sync + expert-load misses (~19% miss rate) dominate. Compute breakdown (profiled): HC ~12 ms, GDN ~7 ms, QSA ~2.6 ms, MoE ~13 ms, lm_head ~2.4 ms, PLE ~0.6 ms; cached-expert misses each add 1.59 MB H2D + host/disk read.
- 8K-context decode after chunked prefill: ~0.06-0.13 s/token; sparse 2,048-token attention now uses batched two-pass kernels (2 blocks/kv-head) and io_uring batched KV block gather on disk path.
- Prefill (chunked layer-major, batched EXL3/raw GEMM, grouped expert task GEMM, io_uring PLE rows, batch sparse QSA attention): 1K 82 tok/s; 2K 151 tok/s; 4K 169 tok/s; 8K 133-174 tok/s; 20K 227 tok/s; **200K 199,999 tokens in 778.2 s = 257 tok/s**. Ceiling linear-only ~2673 tok/s ideal at 13.1 TFLOPS; measured ~10% of linear ceiling; dominant costs: cold expert record streaming (15.2 GiB per superchunk from disk/RAM at ~1.5-2.5 GB/s), per-token SIMT indexer selection block scores/topk at long context, and batched EXL3 GEMV SIMT throughput (~1.9 TFLOP/s).
- 200K disk KV physically 3.9 GiB + 123 MiB pooled; peak VRAM ~5.1 GiB during prefill, ~3.1 GiB model decode; RSS ~6.7 GiB with 4096 RAM slots (caused swap pressure) / ~3.7 GiB with 2048 slots (no swap growth in needle run).
- Vision tower packed BF16 893.6 MB and MTP packed 458.7 MB fit in free VRAM at 200K and 1M when loaded lazily (model 1M vram 3590 MiB, free ~2.2 GiB on 5.8 GiB CUDA-visible card), but neither inference path is wired yet.

## Updated measurements after E13-E22 (2026-12-24)
- Decode: auto VRAM cache 1971 slots + 4096 pinned RAM slots (6.2 GiB) at short ctx: steady warm-800 median 28.4 ms/token = 34.7 tok/s (mean 28.8 ms, min ~25.7 ms); cold warm-8 median 48.7 ms/token because ~19 cold unique experts/token still require random 1.59 MiB O_DIRECT reads (1.1 ms each; LUKS workqueue/QD1-limited; parallel/split preads do not improve throughput). Phase profile (warm-300): hc ~5.7 ms, gdn ~5.0 ms, qsa ~2.1 ms, moe 12-16 ms (GPU expert compute ~3 ms after K4 prefetch; remainder host/disk expert fetch gaps), head ~2.3 ms (381 MB at 166 GB/s), ple/apply ~0.7 ms. Non-MoE compute is within ~20% of the ~12 ms weight-bandwidth floor; main remaining gap is cold expert I/O under strict layer dependency. Exact lossless alternatives to reduce it: static layer pinning (implemented, half of RAM slots protect early layers), larger RAM residency (limited by 15.6 GB RAM and tmpfs KV pressure), LUKS no-workqueue tuning (not applied; requires dm-crypt refresh), MTP speculation (probe done, net-negative on this offloaded MoE).
- Prefill: n=20k 42.8 s = 467 tok/s at locked 2400 MHz; stages: PLE 3.82 s (66-byte random rows, io_uring QD1024), HC 5.39 s (FP32xFP16 scalar raw_gemm 2.5-3.4 TFLOP/s, memory/wavefront bound), GDN 6.05 s (EXL3 5-bit TC ~12 TFLOP/s + bit-identical packed recurrence 682 us/m=256/layer), QSA 7.93 s (sparse 2048-token attention memory bound ~178 GB/s + batched indexer scores/top-k), MoE 18.87 s (2 superchunks: expert disk reload ~12.8 s + TC task compute). Dense EXL3 TC w4 =12 TFLOP/s (114 regs, 32% occupancy, shared/compute ~65%); lm_head K6 =9.9 TFLOP/s. 200K needle gate: 199,186 tokens in 604 s =329.8 tok/s, exact answer retrieved; long-context decode at 200K 0.192 s/tok.
- Ceilings: prefill 200K at 330 tok/s is ~12% of the ideal linear+sparse compute ceiling (~1660 tok/s at 1M scale) but dominated by unavoidable expert streaming (16.3 GB per superchunk at 1.1-2.5 GB/s), QSA per-query KV reads (4 MB/query/layer sparse budget), and exact FP32 HC/EXL3 decode math. 1M prefill remains unrun (~memory-fit only).
- Lossless status: all new kernels verify against per-token ops / CPU oracle within documented fp32 reduction-order/transcendental drift; GDN recurrence v2, batch QSA prep, MoE TC w4 vs w8, and layer-pin/tiled-score selection are bit-identical to prior/pre-token kernels on random fixtures; prompt4 prefill logits rel 2.73e-3, token5 6.79e-4; no new activation/KV/weight quantization introduced.

## Post-E24 ceilings and tier guidance (2026-12-24)
- Measured device bandwidth: ~148-166 GB/s VRAM read; LUKS NVMe random 1.59 MiB expert record ~1.1 ms = 1.48 GB/s single-read floor (parallel 8-record ~1.8 GB/s; splitting a record did not help). Dense+lm_head read floor 2.05 GB / 160 GB/s ≈ 12.8 ms; active 8 experts * 40 layers * 1.59 MB = 509 MB ≈ 3.1 ms; per-token pure compute floor ~23 ms, observed non-I/O ~30 ms (hc5.6/gdn5.0/qsa6.9/moe pure~8/head2.3/ple0.4/apply0.4).
- 200K memory ceiling: fp16 QSA KV = 3.82 GiB (10 layers); experts = 15.54 GiB; total14 GiB host + 6 GiB VRAM cannot hold both. Lazy KV chunks keep actual pinned KV ~0.3 GiB at 11k, leaving RAM for expert cache/page cache; at full200K KV pins 3.82 GiB. Host RAM expert budget ~6.1 GiB pinned + page cache; VRAM expert cache ~3.1-3.3 GiB (2081/2134 slots) after freeing mirror, reserve128 MiB. Unique expert capacity ~6.5k/10.2k at200K and ~8-9k at 11k-64K. Thus 200K decode is bounded by unavoidable first-touch expert record reads: ~52 misses/token *1.1 ms ≈ 57 ms + ~30 ms compute ~87 ms (~11.5 tok/s); best observed late-token 53.4 ms (18.7 tok/s) as cache/page cache warm. 200K prefill 3 balanced 66k sweeps reading 22.9 GiB total (cached hot experts reduce from ~39 GiB); KV disk writes <1 MiB (RAM backend).
- Tier table: A maxctx65,536 (RAM KV 1.25 GiB; auto RAM6114/VRAM2134; 11k prefill362 tok/s, decode median21.2 tok/s); B maxctx200,000 (gate-tested, 200K needle 511.9 tok/s prefill, decode mean10.2/late18.7 tok/s, zero KV disk); C maxctx384,000 (RAM KV7.32 GiB; fits host ~12.5 GiB; projected ~8 sweeps/~15 min prefill, slower decode, not gate-tested); 1M maxctx1,048,576 disk KV20 GiB, VRAM fits (3590 MiB, free2020 MiB) but prefill staging2 GiB forces ~16.5k chunks/~64 sweeps/hundreds GiB reads — capacity-only, not recommended.
- Lossless checks: GQA scores bit-diff0; planar gather/store unit bad0; token5 rel6.79e-4; prompt4 prefill rel2.73e-3; forced-long seed7 rel2.03e-3 (seed11 near-tie route flip documented); 200K needle exact output QX-74931-ALPHA. No new quantization; unavoidable fp32 reduction-order / near-tie routing drift noted.
