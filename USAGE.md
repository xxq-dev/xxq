# Using xxq

## 1. Serve the model

From the release install:

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

From a source checkout, use `./xxq` in place of `xxq`. The server listens on `http://127.0.0.1:8097`; API base URL is `http://127.0.0.1:8097/v1`, and opening `http://127.0.0.1:8097/` in a browser gives a minimal chat page.

No paths are baked into the build. `--model DIR` is optional when the current directory is the model directory, when the model is at `./Qwen4-35B-A3B-EXL3-v3-24GB` or `~/models/Qwen4-35B-A3B-EXL3-v3-24GB`, or when `XXQ_MODEL=/path/to/model` is set. The model must be the full original `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` directory (`config.json`, `model-*.safetensors`, index, `tokenizer.json`, `ngram_embedding.safetensors`).

### Server options

| Option | Meaning |
|---|---|
| `--model DIR` | Model directory (required unless `XXQ_MODEL` is set). |
| `--host HOST` | Bind address, default `127.0.0.1`. Keep loopback unless you add a tunnel/firewall and API key. |
| `--port PORT` | HTTP port, default `8097`. |
| `--max-context N` | Context capacity in tokens, default `200000`. |
| `--experts N` | VRAM expert cache slots; `0` = auto-size from free VRAM (minimum 256 = one full expert layer). |
| `--ram-experts N` | Pinned RAM expert cache slots; `0` = auto-size from available RAM. |
| `--kv-file PATH` | KV file for disk/mmap KV modes. Default is `~/.cache/xxq/kv.bin`. RAM KV needs no file. |
| `--gpu-kv-tokens N` | GPU KV mirror size, default auto (capped at 8192). `0` disables the mirror. |
| `--mtp [W]` | Greedy MTP speculative draft width; omitted/`0` = off, `1` = recommended. |
| `--vision` / `--no-vision` | Enable (default) or disable the built-in Qwen4 vision tower. |
| `--vision-max-pixels N` | Upper bound on image pixels processed by the vision tower, default `4194304` (4 MP); max `16777216`. |
| `--api-key KEY` | Require this key on `/v1/*` (also `XXQ_API_KEY`). |
| `--engine PATH` | Override the engine binary path. |

The server needs only Python 3.10+ and its standard library (Jinja2/MarkupSafe are vendored under `server/vendor/`). There is no pip install step. Set `XXQ_PYTHON=/path/to/python` to choose an interpreter. The tokenizer is rebuilt automatically into `~/.cache/xxq/tokenizer` (or `$XDG_CACHE_HOME/xxq/tokenizer`) when the model tokenizer changes.

## 2. Test the API

OpenAI-compatible:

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

Add `"stream": true` for server-sent events. Other endpoints: `POST /v1/messages` (Anthropic), `POST /v1/responses`, `GET /v1/models`, `GET /health`, `GET /slots`. Point OpenAI-compatible clients at `http://127.0.0.1:8097/v1`; Anthropic clients use `http://127.0.0.1:8097` as their base URL.

The server handles one generation at a time (later requests wait in a queue). For remote/LAN access use `--host 0.0.0.0 --api-key YOUR_KEY` behind a firewall or reverse proxy with TLS; without an API key, non-loopback requests are refused by default (`XXQ_ALLOWED_HOSTS` can override this, but do so only on a trusted network).

## 3. Memory and context

The checkpoint is about 29 GiB, so experts are cached/streamed across VRAM, pinned host RAM and the checkpoint files:

- **Chat / short context**: `--experts 0 --ram-experts 0` auto-sizes both caches from free VRAM and available RAM. The default pinned-RAM budget is stable across page-cache fluctuations: 60% of MemTotal (also capped at MemAvailable − 1 GiB), shared with the RAM KV store. At engine start the expert caches are warmed with 512 built-in calibration tokens (`--warmup`, default on; `--no-warmup` skips the ~11 s one-time read and warms lazily).
- **200K context**: default INT8 KV uses roughly 2.1 GiB; opt-in FP16 KV uses roughly 3.8 GiB. On a 15–16 GiB RAM machine auto caches reserve the KV store from the same RAM budget, so the pinned expert cache shrinks automatically.
- **Longer context**: up to 1M tokens fits a disk/mmap KV file (roughly 11 GiB at 1M with default INT8 KV, ~20 GiB with FP16 KV). `XXQ_KV_MODE=disk` forces a disk KV file; the default `auto` picks RAM when it fits. 512K uses ~5.4 GiB of INT8 KV and was verified end-to-end in RAM KV mode on a 6 GiB RTX 4050 Laptop: 512K-token prefill completed in 321.3 s (~1.63K tok/s, 11 superchunks; MoE layers 99.2 s, QSA 84.5 s, GDN 83.5 s, HC 37.0 s; embeddings 3.0 s, PLE 8.1 s), the final prefill token forward took 0.39 s; over 30 generated tokens 512K-context decode warmed from 0.095–0.131 s/token (first three tokens) to ~0.04–0.09 s/token, averaging 0.059 s/token (~17 tok/s) with a 91% VRAM expert hit rate; 16K prefill is ~15–18 s depending on page-cache warmth and 16K-context decode is ~0.04–0.07 s/token (~15–25 tok/s). Long prefills on a 6 GiB GPU remain compute/IO heavy; 200K–512K are practical targets.

KV is INT8 (symmetric per-token, per-KV-head, per-32-dim block with FP16 scales) by default: it halves KV memory/bandwidth and is statistically near-lossless, but it is not bit-exact. Sparse long-context Q8 prefill attention writes FP16 attention scores directly into the probability buffer, runs a register-buffered in-place softmax, and uses tensor-core PV with FP16 probabilities; short/dense contexts keep the scalar path. Q8 prefill also runs GDN layers with a chunkwise WY recurrence (64-token chunks, blocked triangular inversion, tensor-core state/output products; ~2x faster recurrence than the exact per-token kernel, near-lossless and token-identical in validation), stores the convolution output and WY core output packed as BF16 words (applying Q/K inverse RMS during WY loads and reading packed core directly in the out-projection precompute), fuses gated RMSNorm into the GDN out-projection EXL3 precompute, uses token-grouped MoE gate/up precompute with a full-batch single expert wave and arena buffer reuse, fuses the exact half silu(gate)*up activation into the MoE down-projection precompute, stores per-expert MoE down outputs in FP16, and fuses expert weighting plus residual-stream application into the finalize epilogue; long prefills stage prior QSA KV through pinned host buffers on a dedicated priority stream with a background unpack thread overlapped against QSA projections and indexer selection, use a larger adaptive certified-indexer score budget, and prefetch next-superchunk token embeddings asynchronously (FP16 KV keeps the exact float/per-token GDN path and exact greedy parity reference tokens). `XXQ_KV_Q8=0` or `XXQ_KV_FP16=1` restores the original FP16 KV path with exact greedy parity reference tokens. Decode uses a two-tier expert cache: VRAM slots (auto-sized from free VRAM) plus an auto-sized pinned host RAM cache (explicit positive `--ram-experts N` sets the slot count; `XXQ_RAM_EXPERTS=0` or `XXQ_RAM_CACHE_DISABLE=1` disables it). Missing experts are prefetched with io_uring directly into canonical record layout and promoted/demoted with direct pinned DMA on an auxiliary stream (no host staging copies or blocking waits); the pinned RAM copy of a promoted expert is kept as a mirror while spare RAM slots exist, and duplicate entries (keys also resident in VRAM) are evicted first when space is tight, so VRAM eviction usually needs no D2H copy (`XXQ_RAM_EXCLUSIVE=1` releases the RAM copy immediately instead). By default all decoded misses are admitted to VRAM (`XXQ_ZC_ADMIT_K=0`); `XXQ_ZC_ADMIT_K=N` requests TinyLFU frequency admission with threshold N, leaving rejected misses on zero-copy host access (`XXQ_DECODE_ZEROCOPY=0` / `XXQ_DECODE_DEMOTE=0` restore the copy-to-VRAM path).

Other useful environment overrides:
- `XXQ_KV_MODE=ram|disk|mmap|auto`, `XXQ_KV_FILE=/path/kv.bin`, `XXQ_RAM_RESERVE_MB=N` (fixed headroom formula instead of the default MemTotal-ratio budget)
- `XXQ_WARMUP=0`, `XXQ_WARMUP_TOKENS=N` — startup expert-cache warmup (engine `--warmup` / `--no-warmup` / `--warmup-tokens N`)
- `XXQ_DECODE_ZEROCOPY=0`, `XXQ_DECODE_DEMOTE=0`, `XXQ_ZC_ADMIT_K=N`, `XXQ_FREQ_DECAY_SHIFT=N` — decode cache policy tuning
- Logging: `--log-level error|warn|info|debug` (or `XXQ_LOG_LEVEL`), `--log-file PATH` / `XXQ_LOG_FILE=...` for timestamped engine logs, `XXQ_METRICS_FILE=/path/requests.jsonl` for per-request JSON metrics. `xxq serve` writes engine stderr to `~/.cache/xxq/engine.log` by default (or `--log-file`) and prints prefill and decode tok/s in its `done:` line.
- `XXQ_PREFILL_BATCH=4096|8192|12288` — prefill MoE/attention batch size override (default auto: 8192, or 12288 when the temporary VRAM arena fits; larger batches are faster and bit-exact)
- `XXQ_EXPERT_NO_ODIRECT=1` (buffered reads everywhere), `XXQ_EXPERT_ODIRECT_ALWAYS=1` (O_DIRECT also for short prefills)
- `XXQ_RAM_EXCLUSIVE=1` — release the pinned RAM copy of an expert immediately after promoting it to VRAM (default keeps the mirror while spare RAM slots exist; duplicates are evicted first)
- `XXQ_PLE_RAW_PREFETCH=0` — disable asynchronous prefetch of PLE embedding rows
- `XXQ_QSA_INDEXER_OLD=1` — fall back to the scalar QSA block indexer instead of the tensor-core indexer (bit-identical selection, slower)
- `XXQ_HC_TC=0` (disable tensor-core HC fast path in INT8 KV mode), `XXQ_HC_FP16_ACC=1` (K-blocked FP16 accumulation in HC)
- `XXQ_EXL3_FP16_ACC=1` — optional FP16 accumulation inside dense/MoE EXL3 GEMMs (faster, but lossy: it can change greedy tokens; not enabled by default)
- `XXQ_VISION_MAX_PIXELS=N` — same cap as `--vision-max-pixels` for direct engine runs
- `XXQ_VISION_CACHE=0` — disable the persistent VRAM vision weight cache (and its automatic expert-VRAM reservation); weights then stream from disk per image as before
- `XXQ_QSA_SUB=1024` — QSA prefill subchunk size in tokens (default 1024)
- `XXQ_GDN_WY=0` — disable the chunkwise WY GDN recurrence in INT8 KV prefill (uses the exact per-token recurrence instead)
- `XXQ_GDN_FUSE_OUT=0` — disable the fused gated-RMSNorm + out-projection precompute in INT8 KV GDN prefill
- `XXQ_MOE_GROUPED=0` — disable token-grouped MoE gate/up precompute and full-batch single-wave expert tasks (falls back to per-wave row-blocked precompute)
- Profiling: `XXQ_PREFILL_PROFILE=1`, `XXQ_PREFILL_PROFILE_DETAIL=1`, `XXQ_PREFILL_QSA_DETAIL=1`, `XXQ_PREFILL_GDN_DETAIL=1`, `XXQ_HC_PROFILE=1`, `XXQ_QSA_ATTN_PROFILE=1`, `XXQ_VISION_PROFILE=1`

The launcher also preserves other `XXQ_*` engine/server settings.

## 4. Vision (images)

The checkpoint contains the Qwen4 BF16 vision tower (`model.visual.*`); xxq loads and runs it
directly on the GPU, without a separate mmproj or Python vision encoder. Vision is enabled by
default (`--vision`); use `--no-vision` for a text-only server that does not advertise image
support. Images are accepted by every chat endpoint as OpenAI `image_url` parts (base64 data URL,
http(s) URL or local path) or Anthropic `image` blocks.

Set `--vision-max-pixels N` (or `XXQ_VISION_MAX_PIXELS=N`) to cap the pixels fed to the vision
tower. The default 4,194,304 pixels gives at most 4096 image tokens per picture.

With vision enabled (the default), auto VRAM sizing does not pre-reserve space for the vision
tower, so text-only sessions keep the full auto VRAM expert slot count. On the first image, about
900 MiB is allocated for a persistent device-side cache of the 27 BF16 vision blocks plus
merger/position weights and a compact activation workspace (around 900 MiB total at 512×512,
slightly more for larger images), shrinking the expert slot count at that point while leaving the
pinned RAM expert cache unchanged; the first image populates the cache once and later images
reuse it with no weight uploads (512×512 encoding is about 0.02–0.04 s on a warmed RTX 4050 Laptop,
4 MP 512×512-tiled images about 2.74–2.78 s, vs ~0.19 s / ~3.0 s streaming). `XXQ_VISION_CACHE=1` pre-reserves the cache at startup instead.
Larger images grow the persistent workspace (and may lower the VRAM expert slot count to fit it)
and run the attention/PV kernels at tensor-core speed (4 MP is attention-quadratic; after the
4-CTA occupancy tuning, its attention stage takes ~1.67 s of ~2.75 s total). Use `XXQ_VISION_CACHE=0` or `--no-vision` to avoid the cache and stream weights
per image. Encoded image embeddings are cached by image content
by the server, and repeated turns over the same image reuse the engine's cached prompt prefix.

## 5. MTP speculative decoding

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB --mtp 1
```

For greedy requests (`temperature: 0`), the built-in MTP layer drafts tokens that are verified exactly against the target model (bit-identical greedy tokens in tests with split-K order matched between verify and decode), so accepted text is identical to non-speculative decoding. It helps most on high-acceptance workloads and can be slower when acceptance is low; the server pauses speculation automatically after low-acceptance batches. Non-greedy requests use ordinary decoding. Off by default because the benefit is prompt-dependent.

## 6. Direct engine mode

The engine also speaks a small line protocol, useful for scripts and tests:

```bash
xxq engine --serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB --max-context 200000
```

It prints `READY <max_context> stop`, reads `GEN <max_new> [key=value ...] <ids,...>` / `STOP` / `QUIT`, and replies with `T <token>` lines followed by `DONE ...`. Most users should use `xxq serve`.

## 7. Inspect the checkpoint

```bash
xxq info --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

Prints the detected sections, expert layout, PLE table and model config read from the original safetensors directory.

## 8. Troubleshooting

- **"engine binary not found"**: build with `make` first, or set `XXQ_ENGINE=/path/to/xxq-engine`.
- **Out of memory at startup**: lower `--max-context`, pass `--experts 0 --ram-experts 0`, or close other GPU programs. A 6 GiB card needs roughly 3 GiB free for the engine's static allocations.
- **Slow long prefills**: expected on small GPUs; the engine reads expert blocks from disk when they do not fit in VRAM/RAM caches. Keep the model directory on a fast local SSD, not a network mount.
- **HTTP 401/403**: check `XXQ_API_KEY`/`--api-key` and `XXQ_ALLOWED_HOSTS`; loopback needs no key unless one was set.
