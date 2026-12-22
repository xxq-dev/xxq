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
