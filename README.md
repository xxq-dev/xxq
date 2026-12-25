# xxq

<p align="center">
  <img src="assets/xxq-logo.svg" alt="xxq logo" width="360">
</p>

A native C++/CUDA inference engine for **Qwen4-35B-A3B-EXL3** (Mia-AiLab `Qwen4-35B-A3B-EXL3-v3-24GB`), built for low-VRAM NVIDIA GPUs and long context. It reads the original EXL3 safetensors checkpoint directly — no repacking or conversion step.

## Features

- **Original checkpoint, exact EXL3 math**: reads the Hugging Face `model-*.safetensors` shards and `ngram_embedding.safetensors` in place; no extra weight quantization.
- **8-bit KV cache by default (opt-in FP16 exact)**: per-(token, KV-head, 32-dim block) symmetric INT8 K/V with FP16 scales (Q8_0-style), roughly half the KV footprint/bandwidth with near-lossless quality. Set `XXQ_KV_Q8=0` (or `XXQ_KV_FP16=1`) for the original FP16 KV exact-parity path.
- **Low-VRAM operation**: experts are tiered across VRAM, pinned host RAM and the checkpoint files, so a ~29 GiB model runs on a 6 GiB GPU (tested on RTX 4050 Laptop 6 GB).
- **Long context**: QSA sparse attention with RAM or disk KV, up to 1M context capacity (200K is the practical default); default Q8 KV needs ~2.0 GiB at 200K.
- **Exact greedy MTP speculative decoding**: opt-in with `--mtp 1`; byte-identical output to normal greedy decoding, with adaptive pause when acceptance is low.
- **Built-in Qwen4 vision**: reads images directly into the original BF16 vision tower from the checkpoint (no mmproj or external encoder), with tensor-core BF16 GEMMs, a persistent VRAM weight cache, pipelined fusions and cached prompt/image reuse. Enable/disable with `--vision` / `--no-vision`; `--vision-max-pixels` caps input size.
- **OpenAI / Anthropic compatible HTTP server**: `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, streaming, tools, prefix reuse, and a small built-in chat page at `/`.

## Requirements

- Linux x86_64, NVIDIA GPU (Ampere or newer, compute capability 8.0+), NVIDIA driver 575+ for the CUDA 12.9 runtime.
- Python 3.10+ for the HTTP server (standard library only; Jinja2 and MarkupSafe are vendored).
- To build from source: CUDA toolkit 12.9+ or 13.x, `g++` with C++20, GNU make, and `liburing` development files.
- 16 GiB system RAM recommended.

## Install a release

Linux binaries are published on GitHub Releases. The installer downloads the archive, checks its SHA-256, installs under `~/.local/share/xxq/<version>`, and links `~/.local/bin/xxq`:

```bash
curl -fsSL --connect-timeout 15 --max-time 120 \
  https://github.com/xxq-dev/xxq/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Then download the original model from Hugging Face (about 30 GiB):

```bash
pip install -U "huggingface_hub[cli]"
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB --local-dir ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

## Build from source

```bash
sudo apt install build-essential liburing-dev    # Debian/Ubuntu; use your distro equivalents
export CUDA_HOME=/usr/local/cuda                 # /opt/cuda on Arch/CachyOS; auto-detected from nvcc otherwise
make -j"$(nproc)"
```

This produces `build/xxq-engine` and `build/xxq-info`. `CUDA_ARCH` defaults to `native`; for a portable build pass e.g. `make CUDA_ARCH="80 86 89 90 100 120"`. See [docs/BUILD.md](docs/BUILD.md) for details, tests and release packaging.

## Run

From a source checkout, `./xxq`; from the installer, `xxq`:

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

If the model was downloaded to `~/models/Qwen4-35B-A3B-EXL3-v3-24GB` (or the current directory is the model directory / contains it), `xxq serve` finds it automatically. The server listens on `http://127.0.0.1:8097` (API base `http://127.0.0.1:8097/v1`, chat page at `/`). First start builds a tokenizer cache under `~/.cache/xxq`.

```bash
curl -s http://127.0.0.1:8097/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-xxq","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64,"temperature":0}'
```

The server warms the expert caches with 512 calibration tokens at startup (`--warmup`, on by default; `--no-warmup` skips it), logs per-request prefill and decode throughput (`done: ... prefill ... tok/s`), and writes timestamped engine logs to `~/.cache/xxq/engine.log` (or `--log-file PATH`). See [USAGE.md](USAGE.md) for options, context and memory sizing, caching, logging, vision, MTP, direct engine mode and API details.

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
