# xxq — Ceilings (working theory, updated with measurements)

## Measured checkpoint components (bytes, from safetensors headers)
- Dense trunk (HC 0.631 + GDN 0.596 + QSA 0.168 + shared/router 0.113 + PLE proj 0.039 GiB) = 1.508 GiB/token.
- lm_head 6-bit = 0.355 GiB/token.
- Routed experts: 15.147 GiB / 10,240 experts = 1.515 MiB/expert; 320 active/token = 0.473 GiB/token.
- embed row = 4 KiB; PLE 16 rows x 66 B = 1 KiB payload (16 x 4 KiB reads on miss).
- QSA KV fp16 = 20,480 B/token (10 layers x 2 blocks/token/layer... see plan §2).
- QSA pooled indexer keys = 640 B/token total (128-d fp16 per 4-token block per layer x 10).
- Indexer FLOPs: decode 2,560 * N FLOP/token (2.684 GFLOP @1M); prefill ~1,280 * N^2 total (1.407 PFLOP @1M).

## Decode ceiling (memory-bound)
- Short context weights only: 2.336 GiB/token -> at 192 GB/s spec = 76.6 tok/s; at measured bandwidth B_eff: B_eff / 2.508e9 bytes * 1e9 tok/s (TODO insert measured).
- At 1M add pooled scan 640 MiB + selected KV 40 MiB + GDN R/W traffic (~128 MiB est) -> ~3.13 GiB/token.
- Speculative MTP: verify bytes increases with expert union 1-(1-8/256)^(k+1); draft adds MTP bytes (0.42 GiB layer+head if full head; prune candidate rows separately).

## Prefill ceiling (compute-bound)
- Active linear params ~2.4-3.1B => ~5-6.3 GFLOP/token; 1M => 5.2-6.6 PFLOP; plus indexer 1.41 PFLOP; plus GDN/QSA terms.
- Practical ~50% of measured FP16/EXL3-dequant throughput at 60 W (measure peak GEMM first).
