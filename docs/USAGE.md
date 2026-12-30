# Using xxq

## Serve a model

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

From a source checkout, use `./xxq`. The server listens on `http://127.0.0.1:8097` (API base `http://127.0.0.1:8097/v1`, chat page `/`). `--model` is optional when `XXQ_MODEL` is set or a supported checkpoint is in the current directory or `~/models/<name>`. Download links are in the [Models table](../README.md#models).

Checkpoint layout:
- **GGUF:** main `*.gguf` (qwen4exp), `ngram/*.gguf` Q8_0 PLE table, `tokenizer/`; optional colocated `mmproj-*.gguf`.
- **EXL3:** `config.json`, safetensors shards + index, `ngram_embedding.safetensors`, `tokenizer.json`.

Tokenizer caches are built on first launch under `~/.cache/xxq/` (`$XDG_CACHE_HOME/xxq`).

### Server options

| Option | Default | Meaning |
|---|---|---|
| `--model DIR` | auto-detected | EXL3 checkpoint or GSQ-RCO GGUF directory. |
| `--host HOST` | `127.0.0.1` | Bind address. |
| `--port PORT` | `8097` | HTTP port. |
| `--max-context N` | `200000` | Context capacity in tokens. |
| `--experts N` | `0` (auto) | VRAM expert cache slot budget; auto uses all safe free VRAM. |
| `--ram-experts N` | `0` (auto) | Pinned RAM expert cache slot budget; auto uses available RAM. |
| `--kv-file PATH` | ignored | Deprecated; RAM-only KV. |
| `--gpu-kv-tokens N` | auto | Device KV mirror tokens; `0` disables. |
| `--kv-fp16` | off (INT8 KV) | Use FP16 KV instead of default INT8 KV. |
| `--mtp [W]` | `0` (off) | Optional greedy MTP speculative draft width; accepted output is identical to greedy decode. |
| `--dflash2 PATH` / `--draft-w N` | off | Optional DFlash2 drafter (replaces MTP). |
| `--forecaster PATH` | off (`XXQ_FORECASTER`) | Optional XXQF1 expert-placement forecaster. |
| `--vision [PATH]` / `--no-vision` | on | Enable Qwen4 vision. Without `PATH`, uses the built-in EXL3 tower or auto-detects a colocated `mmproj-*.gguf` next to a GGUF model; with `PATH`, uses that mmproj GGUF (file or directory). `--no-vision` disables image input. |
| `--vision-max-pixels N` | `4194304` | Image pixel cap, max 16M. |
| `--warmup` / `--no-warmup` | on | Warm expert caches with 512 calibration tokens at startup. |
| `--log-level LEVEL` | `info` | `error`, `warn`, `info`, `debug`. |
| `--log-file PATH` | `~/.cache/xxq/engine.log` | Append engine logs here. |
| `--api-key KEY` | unset | Require key on `/v1/*` (`XXQ_API_KEY`). |
| `--engine PATH` | auto (`XXQ_ENGINE`) | Override engine binary. |

Environment variables honored by the launcher: `XXQ_MODEL`, `XXQ_ENGINE`, `XXQ_PYTHON`, `XXQ_FORECASTER`, `XXQ_DFLASH2`, `XXQ_VISION_MAX_PIXELS`, `XXQ_LOG_LEVEL`, `XXQ_LOG_FILE`, `XXQ_API_KEY`; the engine also writes metrics to `XXQ_METRICS_FILE` when set. The launcher and server need Python 3.10+ and its standard library only.

## API

OpenAI-compatible example:

```bash
curl -s http://127.0.0.1:8097/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-xxq","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64,"temperature":0}'
```

Routes: `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/messages`, `GET /v1/models`, `GET /health`, `GET /slots`. Add `"stream": true` for SSE. One generation runs at a time; later requests queue. For remote access use `--host 0.0.0.0 --api-key KEY` behind TLS/firewall; non-loopback requests without a key are refused unless listed in `XXQ_ALLOWED_HOSTS`.

## Memory and context

Experts are tiered across VRAM and pinned host RAM (with the checkpoint files as fallback). GGUF uses packed per-layer caches (each layer has its own proportional slot pool); EXL3 keeps global LRU tiers.

- **Auto sizing:** VRAM budget is derived from real free VRAM after static weights/KV reservations and keeps safety headroom for workspaces and prefill. The pinned RAM cache uses up to 65% of total RAM, capped at `MemAvailable − 1 GiB`, after reserving KV and host drafter memory. Explicit positive `--experts` / `--ram-experts` override sizing.
- **Startup warmup:** default warmup runs 512 calibration tokens (`--no-warmup` to skip); it fills hot expert slots and makes first-request cache statistics representative.
- **Adaptive prefill planner:** the activation arena and streaming chunk size are computed top-down from the VRAM actually free after reservations; long-context prefill reserves a single-layer K/V staging buffer and splits into the largest chunks that fit, so smaller contexts continuously get larger chunks.
- **KV:** RAM-only (no disk/mmap KV writes). Default INT8 per-token, per-KV-head, per-32-dim-block with FP16 scales; FP16 is opt-in (`--kv-fp16`). Rough KV RAM: 200K ≈ 2.1 GiB, 512K ≈ 5.4 GiB (INT8).

## Expert forecaster

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --forecaster ~/models/Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER/qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1
```

The XXQF1 v3 model predicts per-layer expert use over the next 64 decode steps from routing/topic context. The engine runs it asynchronously on CPU (no VRAM) and uses scores only for cache admission and proactive VRAM/RAM placement; weights, routing math, and generated tokens are unchanged. Published checkpoints:
- `Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER/qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1` — recommended for GSQ-RCO IQ3_XXS; validation wBCE `0.099935`, top-8 `0.508936`, future-capture@512/1024 `0.529235 / 0.703537`, ~3.0 ms/window CPU.
- `Qwen4-35B-A3B-EXL3-v3-24GB-FORECASTER/qwen4-35b-a3b-exl3-v3-24gb-forecaster-v1.xxqf1` — recommended for EXL3-v3-24GB; validation wBCE `0.101067`, top-8 `0.499812`, capture@512/1024 `0.523584 / 0.697349`.

Both share the Qwen4-35B-A3B geometry and load on any supported quant (GGUF or EXL3 v3); use the model matching the target quant's training traces for best accuracy. Future-routing prediction is inherently uncertain, so capture is far from 100%.

## MTP speculative decoding

Off by default. Enable greedy speculation when you want it:

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB --mtp 1
```

The checkpoint MTP layer drafts tokens that are verified against the target model, so accepted greedy output is identical to ordinary greedy decoding. Non-greedy requests use normal decoding, and low-acceptance workloads pause speculation automatically. On GGUF, non-speculative greedy decode is currently faster than MTP with the same cache because verification costs more than the accepted drafts save.

## Vision

Vision uses Qwen4's BF16 vision tower. The EXL3 checkpoint has it built in. GGUF checkpoints use the separate `mmproj-Qwen4-35B-A3B-*.gguf` projector: if it is in the same directory as the main GGUF, `--vision` auto-detects it; `--vision PATH` selects a specific projector file (or a directory containing one). `--no-vision` disables image input. Q8_0/F16/F32/BF16 projector tensors are converted to the vision tower's canonical BF16 layout on read.

Images are accepted as OpenAI `image_url` parts (base64 data URL, `http(s)` URL, local path) or Anthropic image blocks. `--vision-max-pixels` caps input pixels (default 4M). When VRAM allows, the first image builds a persistent weight cache (~900 MiB VRAM); on small-VRAM setups without room for the cache, weights stream from the vision file per image. Encoded embeddings and repeated prompt/image prefixes are cached by the server.

## Direct engine mode

```bash
xxq engine --serve --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF --max-context 200000
```

The engine prints `READY <max_context> stop`, reads `GEN <max_new> [key=value ...] <ids,...>`, `STOP` or `QUIT`, and replies with `T <token>` lines then `DONE ...`. Additional engine-only diagnostic options include `--profile`, `--trace PATH`, `--warmup-tokens N`, `--experts`, `--ram-experts`, `--gpu-kv-tokens`, `--kv-fp16`, `--no-ram-cache`.

## Upgrade

```bash
xxq upgrade --check
xxq upgrade
xxq upgrade --yes
```

Downloads `install-manifest.txt` and the release archive, verifies SHA-256, unpacks under `${XDG_DATA_HOME:-~/.local/share}/xxq/<version>`, and updates `~/.local/bin/xxq` (`XXQ_FEED`, `XXQ_REPO`, `XXQ_DATA_DIR`, `XXQ_BIN_DIR`).
