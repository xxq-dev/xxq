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
| 4k | coding | 2,851 | 3,121 | 7,599 | 970 | 36.8 | 2.9 | 8.2 | 90.1% |
| 4k | prose | 2,860 | 3,121 | 7,599 | 989 | 36.9 | 2.9 | 8.1 | 89.4% |
| 32k | coding | 31,184 | 3,020 | 7,700 | 1,024 | 34.0 | 30.4 | 36.2 | 87.9% |
| 32k | prose | 30,899 | 3,020 | 7,700 | 1,001 | 35.7 | 30.9 | 36.3 | 91.4% |
| 128k | coding | 121,707 | 2,886 | 7,081 | 972 | 32.6 | 125.2 | 131.5 | 87.1% |
| 128k | prose | 121,728 | 2,886 | 7,081 | 1,007 | 34.1 | 120.9 | 127.0 | 90.0% |
| 200k | coding | 192,061 | 2,753 | 6,320 | 910 | 30.4 | 211.1 | 218.1 | 86.3% |
| 200k | prose | 191,903 | 2,753 | 6,320 | 871 | 33.6 | 220.3 | 226.8 | 90.1% |

## Notes

- Each `Max ctx` row is a fresh server with that exact `--max-context`; VRAM/RAM slot counts are from the engine log. Smaller contexts leave more room for the activation arena and therefore larger prefill chunks; the planner derives chunk sizes from actual free VRAM rather than a context threshold.
- `coding` corpora are unique source text at every length (`unique_ratio=1.00`); `prose` wraps beyond ~119k unique repo-doc tokens (see `benchmark/README.md`).
- Decode is non-speculative (`--mtp 0`): on GGUF, MTP verification currently costs more than accepted drafts save. MTP remains available as an opt-in (`--mtp 1`) with greedy token equality verified separately.
- Quality validation is separate from this speed table: see `CHANGELOG.md` and `docs/BUILD.md` for the GGML codec/GEMV/grouped-MoE/HC parity tests, prefill-vs-token-loop greedy checks, MTP token-equality checks, and forecaster parity/validation.
