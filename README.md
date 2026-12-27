<p align="left">
  <img src="assets/xxq-logo-thin.svg" alt="xxq" width="320">
</p>

Native C++/CUDA inference engine for Poor people.

## Supported models

| Model | Architecture | Modalities | Quantization | Checkpoint |
|---|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB) | 35B total / 3B active MoE, 40 layers | Text + image | EXL3 v3 | `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` (~29 GiB) |

<sub>Many more to come.</sub>

## Performance

| Workload | MTP off (`--mtp 0`) | MTP on (`--mtp 1`, default) |
|---|---|---|
| 200K prefill | ~115 s (~1,700 tok/s) | ~116 s (~1,700 tok/s) |
| 200K decode | ~38 tok/s (~0.026 s/tok) | ~34 tok/s (5/8 drafts)* |
| 300K prefill | ~175 s (~1,700 tok/s) | ~178 s (~1,700 tok/s) |
| 300K decode | ~34 tok/s (~0.029 s/tok) | ~31 tok/s (3/8 drafts)* |
| 512K prefill | ~316 s (~1,700 tok/s) | ~325 s (~1,600 tok/s) |
| 512K decode | ~26 tok/s (~0.039 s/tok) | ~31 tok/s (15/15 drafts)* |
| Short chat / code (160 tok, greedy) | ~25–28 tok/s | ~25–29 tok/s (~82% draft accept) |
| Vision, 512×512 image | ~0.07 s (warm cache) | ~0.07 s (warm cache) |
| Vision, 4 MP image | ~2.6–2.7 s (warm cache) | ~2.6–2.7 s (warm cache) |

<sub>Tested on Linux with an NVIDIA RTX 4050 Laptop GPU (6 GB VRAM) and 16 GB RAM, Qwen4-35B-A3B-EXL3-v3-24GB, default INT8 RAM KV. *Long-context rows are synthetic 30-token decode after prefill (high cache hit rates: ~93–95%); real-world chat/code with MTP off in v0.1.0 averaged ~17–22 tok/s at 10K–118K context. Vision and short-chat rows are carried from v0.1.0 measurements (vision kernels were further optimized in v0.1.1).</sub>

## Features

- **A 29 GiB model on a 6 GB GPU.** Experts live in VRAM when hot, spill to pinned RAM, and stream from disk when needed—so Qwen4-35B-A3B runs on a laptop RTX 4050 without converting or re-quantizing the checkpoint.
- **Long context that fits your machine.** 200K context is the default and 512K runs in RAM KV on a 16 GB laptop. INT8 KV uses roughly half the memory of FP16; opt into FP16 when you need exact greedy parity.
- **Use your existing clients.** OpenAI-compatible `/v1/chat/completions` and `/v1/responses`, Anthropic-compatible `/v1/messages`, streaming, tool calls and prompt-prefix reuse. A minimal chat page is served at `/`.
- **Images without extra downloads.** Send URLs, local paths, base64 data URLs or Anthropic image blocks; xxq runs the checkpoint's built-in BF16 vision tower—no mmproj or separate encoder. Repeated images and prompt prefixes are cached.
- **Faster greedy decoding, exact output.** Enabled by default (`--mtp 1`; disable with `--mtp 0`): speculative decoding uses the checkpoint's MTP layer, so accepted tokens are identical to normal greedy decoding and speculation pauses automatically when acceptance is low.
- **Original safetensors, untouched.** Loads EXL3 v3 shards in place with no repacking, conversion, or extra weight quantization.

## Requirements

- Linux x86_64 with AVX2.
- NVIDIA GPU, Ampere or newer (compute capability 8.0+; RTX 30/40/50 series laptop and desktop GPUs). Release builds target `sm_86`, `sm_89`, `sm_120` with a `compute_120` PTX fallback; NVIDIA driver 575+.
- 16 GB system RAM recommended.
- Python 3.10+ for the `xxq` launcher and HTTP server (no pip packages required; Jinja2/MarkupSafe are vendored, and release archives also bundle optional `Pillow`, `psutil`, `jsonschema`, and `referencing` for Python 3.10–3.14).
- Building from source: CUDA toolkit 12.9+ or 13.x, `g++` with C++20, GNU make, `liburing` development files.

## Quick start

Install the latest release binary (Linux x86_64; verifies Python 3.10+ and adds `~/.local/bin` to your shell `PATH`):

```bash
curl -fsSL --connect-timeout 15 --max-time 120 \
  https://github.com/xxq-dev/xxq/releases/latest/download/install.sh -o install.sh && sh install.sh
```

To check for or install updates later, run `xxq upgrade --check` or `xxq upgrade` (`--yes` skips the prompt).

Download the supported checkpoint:

```bash
pip install -U "huggingface_hub[cli]"
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB --local-dir ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

Start the server with 200K context (default):

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB --max-context 200000
```

Or with 512K context:

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB --max-context 524288
```

From a source checkout, use `./xxq` in place of `xxq`. The server listens on `http://127.0.0.1:8097` (API base `http://127.0.0.1:8097/v1`, chat page at `/`). If the checkpoint is in `~/models/Qwen4-35B-A3B-EXL3-v3-24GB`, the current directory, or one of the default locations, `--model` can be omitted.

```bash
curl -s http://127.0.0.1:8097/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-xxq","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64,"temperature":0}'
```

## Build from source

```bash
sudo apt install build-essential liburing-dev   # Debian/Ubuntu; see docs/BUILD.md for other distros
export CUDA_HOME=/usr/local/cuda                # /opt/cuda on Arch/CachyOS; auto-detected from nvcc otherwise
make -j"$(nproc)"
```

`CUDA_ARCH` defaults to `native` (the build machine's GPU); for a portable build covering RTX 30/40/50 series laptop and desktop GPUs, pass `make CUDA_ARCH="86 89 120" CUDA_PTX=1`. See [docs/BUILD.md](docs/BUILD.md) for requirements, tests and packaging.

## Documentation

- [docs/USAGE.md](docs/USAGE.md) — server options, API, memory and context sizing, vision, MTP, environment variables and troubleshooting.
- [docs/BUILD.md](docs/BUILD.md) — build requirements, tests, packaging and release publishing.

## Acknowledgements

xxq builds on the work of these projects; they are not affiliated with xxq.

- **Qwen / Qwen4-35B-A3B** by the Qwen team — base model.
- **Mia-AiLab** — EXL3 v3 quantization (`Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB`).
- **ExLlamaV3** by turboderp and contributors (MIT) — EXL3 format and math reference.
- **llama.cpp** (MIT) — QSA sparse KV semantics and tokenizer pre-tokenizer rules reference.
- **basalt** (MIT) — disk KV and ring/doorbell design ideas; Qwen4 vision preprocessing and tower layout reference.
- **stb_image** (public domain) — image decoding in `src/vision/stb_image.h`.
- **Strata** by Niko1221 and contributors (MIT) — the Python HTTP/API server layer, tokenizer helper and chat template, adapted and vendored under `server/` (`server/LICENSE.strata` and `server/NOTICE`).
- **Jinja2** and **MarkupSafe** (BSD-3-Clause) — vendored under `server/vendor/` (`server/vendor/LICENSES/`).
- **NVIDIA CUDA Toolkit** and **liburing**.

## License

MIT — see [LICENSE](LICENSE). Vendored Strata server files remain under the MIT license in `server/LICENSE.strata`; vendored Jinja2 and MarkupSafe retain their BSD-3-Clause licenses under `server/vendor/LICENSES/`.
