# Using xxq

## Serve a model

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

From a source checkout, use `./xxq`. The server listens on `http://127.0.0.1:8097`; the API base is `http://127.0.0.1:8097/v1` and the built-in chat page is at `/`.

The model directory must be a complete original checkpoint: `config.json`, `model-*.safetensors`, its index, `tokenizer.json` and `ngram_embedding.safetensors`. `--model` is optional when `XXQ_MODEL` is set or the checkpoint is found in the current directory, `./Qwen4-35B-A3B-EXL3-v3-24GB`, `~/models/Qwen4-35B-A3B-EXL3-v3-24GB` or `~/Qwen4-35B-A3B-EXL3-v3-24GB`. The tokenizer cache is built on first launch under `~/.cache/xxq/tokenizer` (or `$XDG_CACHE_HOME/xxq/tokenizer`).

### Server options

| Option | Default | Meaning |
|---|---|---|
| `--model DIR` | auto-detected (`XXQ_MODEL`, current dir, known paths) | Model directory. |
| `--host HOST` | `127.0.0.1` | Bind address. |
| `--port PORT` | `8097` | HTTP port. |
| `--max-context N` | `200000` | Context capacity in tokens. |
| `--experts N` | `0` (auto) | VRAM expert cache slots. |
| `--ram-experts N` | `0` (auto) | Pinned RAM expert cache slots. |
| `--kv-file PATH` | *(deprecated)* | Ignored; xxq uses RAM KV only (no disk/mmap KV backend). |
| `--gpu-kv-tokens N` | auto (max `8192`) | GPU KV mirror tokens; `0` disables. |
| `--mtp [W]` | on (`1`) | Greedy MTP speculative draft width (`--mtp 0` disables). |
| `--vision` / `--no-vision` | `--vision` (on) | Enable or disable the built-in Qwen4 vision tower. |
| `--vision-max-pixels N` | `4194304` | Image pixel cap, max `16777216`. |
| `--warmup` / `--no-warmup` | `--warmup` (on) | Warm expert caches with calibration tokens at startup. |
| `--log-level LEVEL` | `info` | `error`, `warn`, `info` or `debug`. |
| `--log-file PATH` | `~/.cache/xxq/engine.log` | Append timestamped engine logs to this file. |
| `--api-key KEY` | unset (no auth) | Require this key on `/v1/*` (also `XXQ_API_KEY`). |
| `--engine PATH` | auto-detected (`XXQ_ENGINE`, build/bin paths) | Override the engine binary path. |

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

- **KV backend:** RAM only (no disk/mmap KV backend and no silent disk fallback, avoiding SSD wear). Startup fails cleanly if `MemAvailable` cannot hold the KV cache plus a 1 GiB margin; runtime requests check `MemAvailable` before growing the KV high-water mark and return an API error (`ERR low memory: ...`) instead of forcing heavy swapping.
- **KV precision:** default KV is INT8, symmetric per token, per KV head and per 32-dim block, with FP16 scales. It roughly halves KV memory and bandwidth and is near-lossless, but not bit-exact. Set `XXQ_KV_Q8=0` or `XXQ_KV_FP16=1` for FP16 KV with the exact greedy parity reference path.
- **Long context:** See [BENCHMARK.md](../BENCHMARK.md) for measured 200K / 300K / 512K prefill and decode results from isolated OpenCode runs.

## Vision

Vision is enabled by default and runs the Qwen4 BF16 vision tower found in the checkpoint; no `mmproj` or external encoder is needed. `--no-vision` disables image input for a text-only server.

Images are accepted by chat endpoints as OpenAI `image_url` parts (base64 data URL, `http(s)` URL or local path) or Anthropic `image` blocks.

- `--vision-max-pixels N` (or `XXQ_VISION_MAX_PIXELS=N`) caps image pixels; default `4194304` (at most 4096 image tokens).
- On the first image with vision enabled, the engine allocates roughly 900 MiB of persistent device cache for vision weights and workspace, reducing auto VRAM expert slots if needed. Later images reuse the cache.
- Warm encoding on an RTX 4050 Laptop GPU: 512×512 about ~0.07 s; 4 MP about ~2.6–2.7 s.
- `XXQ_VISION_CACHE=0` disables the persistent weight cache and streams weights per image; `XXQ_VISION_CACHE=1` pre-reserves the cache at startup.
- Encoded image embeddings and repeated prompt/image prefixes are cached by the server.

## MTP speculative decoding

Enabled by default (`--mtp 1`). To disable it:

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB --mtp 0
```

For greedy requests, the built-in MTP layer drafts tokens that are verified against the target model, so accepted output is identical to non-speculative greedy decoding. Non-greedy requests use normal decoding, and the server pauses speculation automatically when acceptance is low.

## Upgrade

```bash
xxq upgrade --check   # check only
xxq upgrade           # check and prompt to install
xxq upgrade --yes     # install without prompting
```

Downloads `install-manifest.txt` and the release archive, verifies SHA-256, unpacks under `${XDG_DATA_HOME:-~/.local/share}/xxq/<version>`, and atomically updates `current` and `~/.local/bin/xxq` (override with `XXQ_FEED`, `XXQ_REPO`, `XXQ_DATA_DIR`, `XXQ_BIN_DIR`).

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

| Variable | Default | Effect |
|---|---|---|
| `XXQ_MODEL` | unset | Default model directory. |
| `XXQ_PYTHON`, `XXQ_ENGINE` | auto-detected | Python interpreter for the server; engine binary path. |
| `XXQ_KV_MODE` | `auto` | KV backend: `auto`, `ram`, `disk` or `mmap`. |
| `XXQ_KV_FILE` | `~/.cache/xxq/kv.bin` | KV file path for disk/mmap backends. |
| `XXQ_KV_Q8`, `XXQ_KV_FP16` | `XXQ_KV_Q8=1`, `XXQ_KV_FP16=0` | Set `XXQ_KV_Q8=0` or `XXQ_KV_FP16=1` to use FP16 KV. |
| `XXQ_GPU_KV_TOKENS` | auto (max `8192`) | GPU KV mirror size; `0` disables. |
| `XXQ_RAM_RESERVE_MB` | unset | Fixed host-RAM reserve instead of the default budget formula. |
| `XXQ_RAM_EXPERTS`, `XXQ_RAM_CACHE_DISABLE` | unset (auto cache) | Set `XXQ_RAM_EXPERTS=0` or `XXQ_RAM_CACHE_DISABLE=1` to disable the RAM expert cache. |
| `XXQ_WARMUP`, `XXQ_WARMUP_TOKENS` | on, `512` | Set `XXQ_WARMUP=0` to skip startup warmup; calibration token count. |
| `XXQ_API_KEY`, `XXQ_ALLOWED_HOSTS` | unset | Server API key and non-loopback host allowlist. |
| `XXQ_LOG_LEVEL`, `XXQ_LOG_FILE`, `XXQ_METRICS_FILE` | `info`, empty, unset | Log level, log file and per-request JSONL metrics. The `xxq serve` launcher defaults the log file to `~/.cache/xxq/engine.log`. |
| `XXQ_PROGRESS_S` | `10` | Minimum seconds between progress log lines during long prefills/generations. |
| `XXQ_VISION_MAX_PIXELS`, `XXQ_VISION_CACHE` | `4194304`, unset | Vision pixel cap; `XXQ_VISION_CACHE=0` disables the persistent weight cache, `1` pre-reserves it at startup. |
| `XXQ_DECODE_ZEROCOPY`, `XXQ_DECODE_DEMOTE` | both on (`1`) | Set to `0` to disable zero-copy admission or demotion. |
| `XXQ_ZC_ADMIT_K`, `XXQ_FREQ_DECAY_SHIFT` | `0`, `24` | TinyLFU admission threshold (`0` = always admit); frequency decay interval. |
| `XXQ_EXPERT_NO_ODIRECT`, `XXQ_EXPERT_ODIRECT_ALWAYS`, `XXQ_RAM_EXCLUSIVE` | all off | Expert I/O and RAM-copy policy. |
| `XXQ_PREFILL_BATCH` | auto (`8192`, or `12288`) | Prefill MoE/attention batch size; `4096`, `8192` or `12288`. |
| `XXQ_PLE_RAW_PREFETCH`, `XXQ_QSA_INDEXER_OLD`, `XXQ_HC_TC`, `XXQ_HC_FP16_ACC` | on, off, on with INT8 KV, off | Prefill fast-path toggles. |
| `XXQ_QSA_SUB`, `XXQ_GDN_WY`, `XXQ_GDN_FUSE_OUT`, `XXQ_MOE_GROUPED` | `1024`, on, on, on | Prefill chunk and kernel toggles. |
| `XXQ_EXL3_FP16_ACC` | off | FP16 accumulation in dense/MoE EXL3 GEMMs; faster, lossy, can change greedy tokens. |
| `XXQ_PREFILL_PROFILE`, `XXQ_PREFILL_PROFILE_DETAIL`, `XXQ_PREFILL_QSA_DETAIL`, `XXQ_PREFILL_GDN_DETAIL`, `XXQ_HC_PROFILE`, `XXQ_QSA_ATTN_PROFILE`, `XXQ_VISION_PROFILE` | all off | Set to `1` to print stage timing profiles. |

The launcher forwards other `XXQ_*` engine settings.

## Troubleshooting

- **`engine binary not found`** — build with `make`, or set `XXQ_ENGINE=/path/to/xxq-engine`.
- **`Python 3.10+ is required`** — install Python 3.10+ or set `XXQ_PYTHON=/path/to/python3`.
- **Not a complete EXL3 model directory** — point `--model` at the full `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` download, including `ngram_embedding.safetensors`.
- **Out of memory at startup** — lower `--max-context`, use `--experts 0 --ram-experts 0`, or close other GPU programs. A 6 GiB card needs roughly 3 GiB free for the engine's static allocations.
- **Slow long prefills** — expected on small GPUs when experts do not fit in VRAM/RAM caches. Keep the checkpoint on a fast local SSD, not a network mount.
- **HTTP 401/403** — check `XXQ_API_KEY` / `--api-key` and `XXQ_ALLOWED_HOSTS`; loopback needs no key unless one is set.
