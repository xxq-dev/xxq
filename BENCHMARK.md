# Benchmarks

One table from one harness: [`benchmark/bench.py`](benchmark/bench.py). It runs the real HTTP server (`xxq serve`) with a real tokenizer, real coding/prose prompts and greedy decoding (`temperature=0`), restarting the server for each `--max-context`. Throughput numbers come from the engine's own timings (`XXQ_METRICS_FILE`); TTFT and Wall include tokenization and HTTP.

## Setup

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop (`6141 MiB` VRAM, driver `620.85.02`, max SM `3105 MHz`) |
| CPU / RAM | AMD Ryzen 7 7735HS with Radeon Graphics (16 threads) / `15280 MiB` |
| OS / CUDA | CachyOS (`Linux 7.3.9`) / CUDA `13.5` |
| Model | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` GGUF (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`) |
| Quant / KV | GSQ-RCO IQ3_XXS / default INT8 RAM KV |
| Flags | `--no-vision`, greedy, `--mtp 0`, auto expert caches, warmup |
| Forecaster | Table rows were measured with `qwen4-35b-a3b-exl3-v3-24gb-forecaster-v1.xxqf1`; the command below uses `qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1` (recommended for GSQ-RCO IQ3_XXS; same format and placement interface) |
| Request | one measured `/v1/chat/completions` per domain/context, `max_tokens=192`, preceded by one unmeasured warm request |

## Standard profile

```bash
python3 benchmark/bench.py \
  --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --profile standard --decode-tokens 192 --mtp 0 \
  --forecaster ~/models/Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER/qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1
```

| Max ctx | Domain | Prompt tok | VRAM slots | RAM slots | Prefill tok/s | Decode tok/s | TTFT s | Wall s | VRAM hit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | coding | 2,851 | 3,143 | 7,577 | 1209 | 35.7 | 2.4 | 7.8 | 87.0% |
| 4k | prose | 2,826 | 3,143 | 7,577 | 1148 | 37.3 | 2.5 | 7.6 | 90.1% |
| 32k | coding | 31,184 | 3,021 | 7,475 | 1573 | 34.8 | 19.8 | 25.5 | 89.4% |
| 32k | prose | 30,885 | 3,021 | 7,475 | 1593 | 36.4 | 19.4 | 24.8 | 92.5% |
| 128k | coding | 121,707 | 2,888 | 6,597 | 1390 | 32.3 | 87.5 | 93.9 | 88.1% |
| 128k | prose | 121,739 | 2,888 | 6,597 | 1407 | 34.8 | 86.5 | 92.6 | 91.8% |
| 200k | coding | 192,061 | 2,754 | 6,194 | 1277 | 30.2 | 150.4 | 157.5 | 86.6% |
| 200k | prose | 191,830 | 2,754 | 6,194 | 1208 | 33.6 | 158.8 | 165.3 | 91.0% |
| 512k | coding | 503,859 | 2,292 | 4,396 | **1564** | **30.9** | 322.3 | 330.3 | 89.6% |

The 512k row is from revision `5a58ca7`; the 4k–200k rows above were not re-run after that revision. The 512k run used the EXL3-v3 forecaster checkpoint, auto caches (2,292 VRAM / 4,396 RAM slots), `--mtp 0`, greedy.

## Settings matrix (200k–512k, coding)

Fresh runs at revision `1665760` (same model/caches/GPU, one measured request per context, `max_tokens=192`, greedy, `--no-vision`). Prefill / decode in tok/s; the last column is VRAM expert-cache hit rate at 200k / 300k / 512k.

| Setting | 200k prefill / decode | 300k prefill / decode | 512k prefill / decode | VRAM hit |
|---|---:|---:|---:|---:|
| no forecaster | 1507 / **24.9** | 1566 / **23.3** | 1579 / **19.6** | 66.3 / 65.8 / 63.3% |
| **forecaster** | 1492 / **39.6** | 1558 / **35.7** | 1568 / **29.1** | **87.4 / 87.3 / 87.4%** |
| MTP 1 | 1489 / 21.6 | 1532 / 19.7 | 1555 / 13.2 | 58.9 / 55.2 / 58.9% |
| MTP 1 + forecaster | 1477 / 29.5 | 1543 / 23.9 | 1546 / 20.7 | 79.2 / 70.4 / 81.4% |
| DFlash2 (default adaptive width) | 1509 / 11.0 | 1567 / 9.8 | 1561 / 9.9 | 74.9 / 73.5 / 76.3% |
| DFlash2 + forecaster | 1525 / 15.4 | 1590 / 14.6 | 1547 / 12.3 | 85.5 / 86.4 / 88.2% |

- **Forecaster is the dominant win**: +59% / +53% / +49% decode at 200k / 300k / 512k versus off, raising VRAM expert hits from ~63–66% to ~87% and cutting RAM misses (e.g. 512k 4,488 → 1,473).
- **Speculation is slower on this GGUF setup**: MTP1 still has 54–67% draft acceptance and DFlash2 52–66%, but each verify batch multiplies expert work/misses and spec buffers shrink VRAM/RAM cache slots (512k startup: 2,259 VRAM / 4,513 RAM baseline and forecaster vs 2,152 / 3,650 MTP1 and 1,736 / 4,289 DFlash2). With forecaster, decode falls 39.6 → 29.5 (MTP1) / 15.4 (DFlash2) at 200k, 35.7 → 23.9 / 14.6 at 300k, and 29.1 → 20.7 / 12.3 at 512k. Prefill is essentially unchanged across all combinations.
- The earlier full two-domain run with forecaster (`0eaa38b`) showed the same forecaster advantage in prose: 200k 39.7, 300k 36.3, 512k 29.0 decode tok/s. The settings matrix itself was run on coding only.

## Notes

- Each `Max ctx` row is a fresh server with that exact `--max-context`; VRAM/RAM slot counts are from the engine log. Smaller contexts leave more room for the activation arena and therefore larger prefill chunks: the planner derives chunk sizes from actual free VRAM after KV/workspace reservations rather than a context threshold.
- The revision above (commit `48b4b41`, EXL3-v3 forecaster checkpoint) adds a bit-exact `BN=64` fused quantized expert GEMM, shared F16 activations/weights across sibling dense projections, cached GDN/shared-expert F16 weights, batched vectorized grouped gather, 10-expert MoE group packing, deferred MoE residual folded into the next HC RMSNorm, HC arena intermediates, direct F16 GDN/QSA output-projection inputs, and a pinned host `lm_head` mirror whose reload is prefetched during prefill (restore 0.49s → 0.04s). Versus the previous table: 4k prefill +10–16%, 32k +8–9%, 128k +2%, 200k +6–7%; decode 30–37 tok/s across all contexts (+4–6%).
- Follow-up `150be43` applies temporal prediction to QSA selected-KV caching (two-token history slabs): profiled gather drops 0.9 → 0.5 ms per 10 layers and 64k/maxctx512 testbed decode rises 31.5 → 32.3 tok/s (with `1f6e9aa` post-prefill VRAM reserve 64 MiB giving 2,834 post-prefill VRAM slots). Full 512k repeats show 29.9–30.9 tok/s as available RAM/page cache varies (4,326–4,403 RAM slots); the 30.9 table row is the verified best full run for `5a58ca7`.
- `5a58ca7` also speeds up the decode path used by smaller contexts (bit-exact codec loads, staged experts, prompt-count cache refresh, greedy argmax-only path), but the 512k row is the verified long-context result for this revision.
- The 2k prefill / 40+ decode stretch targets were not reached. Dense FP16 TC GEMM is already ~90% of the RTX 4050 FP32-accumulate tensor-core ceiling (~25.6 TFLOPS), and fused quant expert GEMM is ~19.3 TFLOPS (75%); decode at 200k remains bounded by VRAM capacity/SSD misses (2.75k VRAM + 6.19k RAM expert slots).
- `coding` corpora are unique source text at every length (`unique_ratio=1.00`); `prose` wraps beyond ~119k unique repo-doc tokens (see `benchmark/README.md`).
- Decode is non-speculative (`--mtp 0`): on GGUF, MTP and DFlash2 verification cost more than accepted drafts save at 200k–512k (see settings matrix). MTP remains available as an opt-in with greedy token equality verified (`xxq-test-mtp-spec`: tokens_same=1; 4k DFlash2 greedy parity also verified at `1665760`).
- Quality validation is separate from this speed table: see `CHANGELOG.md` and `docs/BUILD.md` for the GGML codec/GEMV/fused-GEMM/grouped-MoE/HC parity tests, prefill-vs-token-loop checks, independent llama.cpp reference comparison, MTP token-equality checks, and forecaster parity/validation.
