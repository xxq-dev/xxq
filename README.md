# xxq

A native C++/CUDA inference engine for **Qwen4-35B-A3B-EXL3** (Mia-AiLab `Qwen4-35B-A3B-EXL3-v3-24GB`), built for low-VRAM NVIDIA GPUs and long context. It reads the original EXL3 safetensors checkpoint directly — no repacking or conversion step.

## Features

- **Original checkpoint, exact EXL3 math**: reads the Hugging Face `model-*.safetensors` shards and `ngram_embedding.safetensors` in place; fp16 KV cache, no extra weight/KV quantization.
- **Low-VRAM operation**: experts are tiered across VRAM, pinned host RAM and the checkpoint files, so a ~29 GiB model runs on a 6 GiB GPU (tested on RTX 4050 Laptop 6 GB).
- **Long context**: QSA sparse attention with RAM or disk KV, up to 1M context capacity (200K is the practical default).
- **Exact greedy MTP speculative decoding**: opt-in with `--mtp 1`; byte-identical output to normal greedy decoding, with adaptive pause when acceptance is low.
- **OpenAI / Anthropic compatible HTTP server**: `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, streaming, tools, prefix reuse, and a small built-in chat page at `/`. Text only; the vision tower in the checkpoint is not used.

## Requirements

- Linux x86_64, NVIDIA GPU (Ampere or newer, compute capability 8.0+), NVIDIA driver 575+ for the CUDA 12.9 runtime.
- Python 3.10+ for the HTTP server (standard library only; Jinja2 and MarkupSafe are vendored).
- To build from source: CUDA toolkit 12.9+ or 13.x, `g++` with C++20, GNU make, and `liburing` development files.
- 16 GiB system RAM recommended.

## Install a release

Linux binaries are published on GitHub Releases. The installer downloads the archive, checks its SHA-256, installs under `~/.local/share/xxq/<version>`, and links `~/.local/bin/xxq`:

```bash
curl -fsSL --connect-timeout 15 --max-time 120 \
  https://github.com/shashankx86/xxq/releases/latest/download/install.sh -o install.sh && sh install.sh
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

See [USAGE.md](USAGE.md) for options, context and memory sizing, MTP, direct engine mode and API details.

## Acknowledgements

xxq builds on the work of these projects; they are not affiliated with xxq.

- **Qwen / Qwen4-35B-A3B** by the Qwen team — base model.
- **Mia-AiLab** — EXL3 v3 quantization (`Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB`).
- **ExLlamaV3** by turboderp and contributors (MIT) — EXL3 format and math reference.
- **llama.cpp** (MIT) — QSA sparse KV semantics and tokenizer pre-tokenizer rules reference.
- **basalt** (MIT) — disk KV and ring/doorbell design ideas.
- **Strata** by Niko1221 and contributors (MIT) — the Python HTTP/API server layer, tokenizer helper and chat template, adapted and vendored under `server/` (`server/LICENSE.strata` and `server/NOTICE`).
- **Jinja2** and **MarkupSafe** (BSD-3-Clause) — vendored under `server/vendor/` (`server/vendor/LICENSES/`).
- **NVIDIA CUDA Toolkit** and **liburing**.

## License

MIT — see [LICENSE](LICENSE). Vendored Strata server files remain under the MIT license in `server/LICENSE.strata`; vendored Jinja2 and MarkupSafe retain their BSD-3-Clause licenses under `server/vendor/LICENSES/`.
