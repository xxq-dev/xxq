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
| 4k | coding | 2,851 | 3,127 | 7,593 | 1041 | 33.8 | 2.7 | 8.4 | 87.2% |
| 4k | prose | 2,858 | 3,127 | 7,593 | 1040 | 35.4 | 2.7 | 8.2 | 90.9% |
| 32k | coding | 31,184 | 3,003 | 7,703 | 1458 | 32.6 | 21.4 | 27.4 | 87.8% |
| 32k | prose | 30,906 | 3,003 | 7,703 | 1458 | 34.7 | 21.2 | 26.9 | 92.0% |
| 128k | coding | 121,707 | 2,869 | 6,823 | 1359 | 31.0 | 89.5 | 96.2 | 87.3% |
| 128k | prose | 121,731 | 2,869 | 6,823 | 1386 | 33.3 | 87.8 | 94.2 | 91.3% |
| 200k | coding | 192,061 | 2,735 | 6,153 | 1216 | 28.8 | 157.9 | 165.3 | 87.0% |
| 200k | prose | 191,860 | 2,735 | 6,153 | 1136 | 31.6 | 168.9 | 175.8 | 90.4% |

## Notes

- Each `Max ctx` row is a fresh server with that exact `--max-context`; VRAM/RAM slot counts are from the engine log. Smaller contexts leave more room for the activation arena and therefore larger prefill chunks: the planner derives chunk sizes from actual free VRAM after KV/workspace reservations rather than a context threshold. Fused quantized expert GEMM, streaming MoE finalize, and phase-aliased activation buffers raised long-context prefill from ~0.87–1.02k tok/s (previous run) to 1.14–1.46k tok/s; 200k prefill improved ~34%.
- `coding` corpora are unique source text at every length (`unique_ratio=1.00`); `prose` wraps beyond ~119k unique repo-doc tokens (see `benchmark/README.md`).
- Decode is non-speculative (`--mtp 0`): on GGUF, MTP verification currently costs more than accepted drafts save. MTP remains available as an opt-in (`--mtp 1`) with greedy token equality verified separately. Decode is 29–35 tok/s across contexts (200k timing varies with cache/residency within a few tok/s).
- Quality validation is separate from this speed table: see `CHANGELOG.md` and `docs/BUILD.md` for the GGML codec/GEMV/fused-GEMM/grouped-MoE/HC parity tests, prefill-vs-token-loop checks, independent llama.cpp reference comparison, MTP token-equality checks, and forecaster parity/validation.
