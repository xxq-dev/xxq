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
| Flags | `--no-vision`, greedy, `--mtp 0`, `--forecaster v3_r1.xxqf1` (published Qwen4 forecaster model), auto expert caches, warmup |
| Request | one measured `/v1/chat/completions` per domain/context, `max_tokens=192`, preceded by one unmeasured warm request |

## Standard profile

```bash
python3 benchmark/bench.py \
  --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --profile standard --decode-tokens 192 --mtp 0 \
  --forecaster ~/models/Qwen4-35B-A3B-EXL3-v3-24GB-FORECASTER/qwen4-35b-a3b-exl3-v3-24gb-forecaster.xxqf1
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

The 512k row is from revision `5a58ca7`; the 4k–200k rows above were not re-run after that revision. The 512k run used the published v4 forecaster checkpoint at the same model path, auto caches (2,292 VRAM / 4,396 RAM slots), `--mtp 0`, greedy.

## Notes

- Each `Max ctx` row is a fresh server with that exact `--max-context`; VRAM/RAM slot counts are from the engine log. Smaller contexts leave more room for the activation arena and therefore larger prefill chunks: the planner derives chunk sizes from actual free VRAM after KV/workspace reservations rather than a context threshold.
- The revision above (commit `48b4b41`, v4 forecaster checkpoint) adds a bit-exact `BN=64` fused quantized expert GEMM, shared F16 activations/weights across sibling dense projections, cached GDN/shared-expert F16 weights, batched vectorized grouped gather, 10-expert MoE group packing, deferred MoE residual folded into the next HC RMSNorm, HC arena intermediates, direct F16 GDN/QSA output-projection inputs, and a pinned host `lm_head` mirror whose reload is prefetched during prefill (restore 0.49s → 0.04s). Versus the previous table: 4k prefill +10–16%, 32k +8–9%, 128k +2%, 200k +6–7%; decode 30–37 tok/s across all contexts (+4–6%).
- Follow-up `150be43` applies temporal prediction to QSA selected-KV caching (two-token history slabs): profiled gather drops 0.9 → 0.5 ms per 10 layers and 64k/maxctx512 testbed decode rises 31.5 → 32.3 tok/s (with `1f6e9aa` post-prefill VRAM reserve 64 MiB giving 2,834 post-prefill VRAM slots). Full 512k repeats show 29.9–30.9 tok/s as available RAM/page cache varies (4,326–4,403 RAM slots); the 30.9 table row is the verified best full run for `5a58ca7`.
- `5a58ca7` also speeds up the decode path used by smaller contexts (bit-exact codec loads, staged experts, prompt-count cache refresh, greedy argmax-only path), but the 512k row is the verified long-context result for this revision.
- The 2k prefill / 40+ decode stretch targets were not reached. Dense FP16 TC GEMM is already ~90% of the RTX 4050 FP32-accumulate tensor-core ceiling (~25.6 TFLOPS), and fused quant expert GEMM is ~19.3 TFLOPS (75%); decode at 200k remains bounded by VRAM capacity/SSD misses (2.75k VRAM + 6.19k RAM expert slots).
- `coding` corpora are unique source text at every length (`unique_ratio=1.00`); `prose` wraps beyond ~119k unique repo-doc tokens (see `benchmark/README.md`).
- Decode is non-speculative (`--mtp 0`): on GGUF, MTP verification currently costs more than accepted drafts save. MTP remains available as an opt-in (`--mtp 1`) with greedy token equality verified separately (`xxq-test-mtp-spec`: tokens_same=1, 4/4 accepted drafts, but 14.9 vs 20.2 tok/s on the small check).
- Quality validation is separate from this speed table: see `CHANGELOG.md` and `docs/BUILD.md` for the GGML codec/GEMV/fused-GEMM/grouped-MoE/HC parity tests, prefill-vs-token-loop checks, independent llama.cpp reference comparison, MTP token-equality checks, and forecaster parity/validation.
