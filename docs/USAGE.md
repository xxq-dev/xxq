# Using xxq

## Serve a model

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

From a source checkout, use `./xxq`. The server listens on `http://127.0.0.1:8097`; the API base is `http://127.0.0.1:8097/v1` and the built-in chat page is at `/`.

The model directory must be a complete original checkpoint: `config.json`, `model-*.safetensors`, its index, `tokenizer.json` and `ngram_embedding.safetensors`. `--model` is optional when `XXQ_MODEL` is set or the checkpoint is found in the current directory, `./Qwen4-35B-A3B-EXL3-v3-24GB`, `~/models/Qwen4-35B-A3B-EXL3-v3-24GB` or `~/Qwen4-35B-A3B-EXL3-v3-24GB`. The tokenizer cache is built on first launch under `~/.cache/xxq/tokenizer` (or `$XDG_CACHE_HOME/xxq/tokenizer`).

### Server options

| Option | Meaning |
|---|---|
| `--model DIR` | Model directory. |
| `--host HOST` | Bind address, default `127.0.0.1`. |
| `--port PORT` | HTTP port, default `8097`. |
| `--max-context N` | Context capacity in tokens, default `200000`. |
| `--experts N` | VRAM expert cache slots; `0` = auto. |
| `--ram-experts N` | Pinned RAM expert cache slots; `0` = auto. |
| `--kv-file PATH` | KV file for disk/mmap backends, default `~/.cache/xxq/kv.bin`. |
| `--gpu-kv-tokens N` | GPU KV mirror tokens, default auto (max 8192); `0` disables. |
| `--mtp [W]` | Greedy MTP speculative draft width; off by default, `1` recommended. |
| `--vision` / `--no-vision` | Enable (default) or disable the built-in Qwen4 vision tower. |
| `--vision-max-pixels N` | Image pixel cap for vision, default `4194304` (4 MP), max `16777216`. |
| `--warmup` / `--no-warmup` | Warm expert caches with calibration tokens at startup, default on. |
| `--log-level LEVEL` | `error`, `warn`, `info` or `debug`; default `info`. |
| `--log-file PATH` | Append timestamped engine logs to this file; default `~/.cache/xxq/engine.log`. |
| `--api-key KEY` | Require this key on `/v1/*` (also `XXQ_API_KEY`). |
| `--engine PATH` | Override the engine binary path. |

The launcher and server need Python 3.10+ and its standard library only; no pip packages are required (Jinja2 and MarkupSafe are vendored). Set `XXQ_PYTHON` to select an interpreter.

## API

OpenAI-compatible example:

```bash
curl -s http://127.0.0.1:8097/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b-xxq",
    "messages": [{"role": "user", "content": "Say hello."}],
    "max_tokens": 64,
    "temperature": 0
  }'
```

Add `"stream": true` for server-sent events. Supported routes:

- `POST /v1/chat/completions` — OpenAI chat completions
- `POST /v1/responses` — OpenAI responses
- `POST /v1/messages` — Anthropic messages
- `GET /v1/models`, `GET /health`, `GET /slots`

Point OpenAI-compatible clients at `http://127.0.0.1:8097/v1`; Anthropic clients use `http://127.0.0.1:8097` as the base URL. The server handles one generation at a time; later requests wait in a queue.

For remote access, bind explicitly with `--host 0.0.0.0 --api-key YOUR_KEY` behind a firewall or TLS reverse proxy. Without an API key, non-loopback requests are refused unless the host is listed in `XXQ_ALLOWED_HOSTS`.

## Memory and context

The checkpoint is about 29 GiB, so experts are tiered across VRAM, pinned host RAM and the checkpoint files.

- **Auto sizing:** with `--experts 0 --ram-experts 0`, VRAM expert slots are sized from free VRAM after static allocations. The pinned RAM cache uses up to 60% of total RAM, capped at `MemAvailable − 1 GiB`, and shares that budget with a RAM KV store. An explicit positive `--ram-experts N` pins N expert records; `XXQ_RAM_EXPERTS=0` or `XXQ_RAM_CACHE_DISABLE=1` disables the RAM cache.
- **Startup warmup:** the default warmup reads 512 calibration tokens of experts at startup (`--warmup`, default on). Use `--no-warmup` or `XXQ_WARMUP=0` to skip it and warm lazily; `XXQ_WARMUP_TOKENS=N` changes the token count.
- **KV budget:**

| Context | Default INT8 KV | Opt-in FP16 KV |
|---|---|---|
| 200K | ~2.1 GiB | ~3.8 GiB |
| 512K | ~5.4 GiB | ~10 GiB |
| 1M | ~11 GiB | ~20 GiB |

- **KV backend:** `auto` (default) uses a RAM KV store when it fits and falls back to a disk/mmap KV file otherwise. Force it with `XXQ_KV_MODE=ram|disk|mmap` and `XXQ_KV_FILE=...`.
- **KV precision:** default KV is INT8, symmetric per token, per KV head and per 32-dim block, with FP16 scales. It roughly halves KV memory and bandwidth and is near-lossless, but not bit-exact. Set `XXQ_KV_Q8=0` or `XXQ_KV_FP16=1` for FP16 KV with the exact greedy parity reference path.
- **Long context:** up to 1M tokens fit with a disk/mmap KV store. On an RTX 4050 Laptop GPU (6 GB), 512K prefill takes 321.3 s and 512K-context decode averages 0.059 s/token over 30 tokens (see the [README performance table](../README.md#performance)).

## Vision

Vision is enabled by default and runs the Qwen4 BF16 vision tower found in the checkpoint; no `mmproj` or external encoder is needed. `--no-vision` disables image input for a text-only server.

Images are accepted by chat endpoints as OpenAI `image_url` parts (base64 data URL, `http(s)` URL or local path) or Anthropic `image` blocks.

- `--vision-max-pixels N` (or `XXQ_VISION_MAX_PIXELS=N`) caps image pixels; default `4194304` (at most 4096 image tokens).
- On the first image with vision enabled, the engine allocates roughly 900 MiB of persistent device cache for vision weights and workspace, reducing auto VRAM expert slots if needed. Later images reuse the cache.
- Warm encoding on an RTX 4050 Laptop GPU: 512×512 about 0.02–0.04 s; 4 MP about 2.74–2.78 s.
- `XXQ_VISION_CACHE=0` disables the persistent weight cache and streams weights per image; `XXQ_VISION_CACHE=1` pre-reserves the cache at startup.
- Encoded image embeddings and repeated prompt/image prefixes are cached by the server.

## MTP speculative decoding

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB --mtp 1
```

For greedy requests, the built-in MTP layer drafts tokens that are verified against the target model, so accepted output is identical to non-speculative greedy decoding. Non-greedy requests use normal decoding, and the server pauses speculation automatically when acceptance is low. Off by default.

## Direct engine mode

The engine binary accepts a small line protocol for scripts and tests:

```bash
xxq engine --serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB --max-context 200000
```

It prints `READY <max_context> stop`, reads `GEN <max_new> [key=value ...] <ids,...>`, `STOP` or `QUIT`, and replies with `T <token>` lines followed by `DONE ...`. Most users should use `xxq serve`.

## Inspect a checkpoint

```bash
xxq info --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

Prints the source size, sections, expert layout, PLE table, embedding shape and config read from the original safetensors directory.

## Environment variables

| Variable | Effect |
|---|---|
| `XXQ_MODEL` | Default model directory. |
| `XXQ_PYTHON`, `XXQ_ENGINE` | Python interpreter for the server; engine binary path. |
| `XXQ_KV_MODE=auto\|ram\|disk\|mmap` | KV backend. |
| `XXQ_KV_FILE` | KV file path for disk/mmap backends. |
| `XXQ_KV_Q8=0`, `XXQ_KV_FP16=1` | Use FP16 KV instead of default INT8 KV. |
| `XXQ_GPU_KV_TOKENS=N` | GPU KV mirror size. |
| `XXQ_RAM_RESERVE_MB=N` | Fixed host-RAM reserve used instead of the default budget formula. |
| `XXQ_RAM_EXPERTS=0`, `XXQ_RAM_CACHE_DISABLE=1` | Disable the pinned host RAM expert cache. |
| `XXQ_WARMUP=0`, `XXQ_WARMUP_TOKENS=N` | Disable startup warmup; set calibration token count. |
| `XXQ_API_KEY`, `XXQ_ALLOWED_HOSTS` | Server API key and non-loopback host allowlist. |
| `XXQ_LOG_LEVEL`, `XXQ_LOG_FILE`, `XXQ_METRICS_FILE` | Logging and per-request JSONL metrics. |
| `XXQ_VISION_MAX_PIXELS=N`, `XXQ_VISION_CACHE=0\|1` | Vision pixel cap; disable or pre-reserve the weight cache. |
| `XXQ_DECODE_ZEROCOPY=0`, `XXQ_DECODE_DEMOTE=0`, `XXQ_ZC_ADMIT_K=N`, `XXQ_FREQ_DECAY_SHIFT=N` | Decode cache admission and promotion tuning. |
| `XXQ_EXPERT_NO_ODIRECT=1`, `XXQ_EXPERT_ODIRECT_ALWAYS=1`, `XXQ_RAM_EXCLUSIVE=1` | Expert I/O and RAM-copy policy. |
| `XXQ_PREFILL_BATCH=4096\|8192\|12288` | Prefill MoE/attention batch size; default auto (8192, or 12288 when the VRAM arena allows). |
| `XXQ_PLE_RAW_PREFETCH=0`, `XXQ_QSA_INDEXER_OLD=1`, `XXQ_HC_TC=0`, `XXQ_HC_FP16_ACC=1` | Prefill fast-path toggles. |
| `XXQ_QSA_SUB=1024`, `XXQ_GDN_WY=0`, `XXQ_GDN_FUSE_OUT=0`, `XXQ_MOE_GROUPED=0` | Prefill chunk/kernel toggles. |
| `XXQ_EXL3_FP16_ACC=1` | FP16 accumulation in dense/MoE EXL3 GEMMs; faster, lossy, can change greedy tokens. Off by default. |
| `XXQ_PREFILL_PROFILE`, `XXQ_PREFILL_PROFILE_DETAIL`, `XXQ_PREFILL_QSA_DETAIL`, `XXQ_PREFILL_GDN_DETAIL`, `XXQ_HC_PROFILE`, `XXQ_QSA_ATTN_PROFILE`, `XXQ_VISION_PROFILE` | Set to `1` to print stage timing profiles. |

The launcher forwards other `XXQ_*` engine settings.

## Troubleshooting

- **`engine binary not found`** — build with `make`, or set `XXQ_ENGINE=/path/to/xxq-engine`.
- **`Python 3.10+ is required`** — install Python 3.10+ or set `XXQ_PYTHON=/path/to/python3`.
- **Not a complete EXL3 model directory** — point `--model` at the full `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` download, including `ngram_embedding.safetensors`.
- **Out of memory at startup** — lower `--max-context`, use `--experts 0 --ram-experts 0`, or close other GPU programs. A 6 GiB card needs roughly 3 GiB free for the engine's static allocations.
- **Slow long prefills** — expected on small GPUs when experts do not fit in VRAM/RAM caches. Keep the checkpoint on a fast local SSD, not a network mount.
- **HTTP 401/403** — check `XXQ_API_KEY` / `--api-key` and `XXQ_ALLOWED_HOSTS`; loopback needs no key unless one is set.
