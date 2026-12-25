<p align="left">
  <img src="assets/xxq-logo-thin.svg" alt="xxq" width="320">
</p>

Native C++/CUDA inference engine for EXL3-quantized models on consumer NVIDIA GPUs. It runs large MoE checkpoints directly from their original safetensors files with long context, built-in vision and speculative decoding.

## Supported models

| Model | Architecture | Modalities | Quantization | Checkpoint |
|---|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB) | 35B total / 3B active MoE, 40 layers | Text + image | EXL3 v3 | `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` (~29 GiB) |

Only the checkpoint above is supported in v0.1.0. Support for more models is planned; each supported checkpoint will be listed here with its link.

## Performance

| Workload | Result |
|---|---|
| 512K prefill | 321.3 s (~1,630 tok/s) |
| 512K decode (30 output tokens) | first 3 tokens 0.095–0.131 s/token; steady average 0.059 s/token (~17 tok/s), 91% VRAM expert hit rate |
| 16K prefill / decode | ~15–18 s / ~0.04–0.07 s per token (~15–25 tok/s) |
| Vision, 512×512 image | ~0.02–0.04 s (warm cache) |
| Vision, 4 MP image | 2.74–2.78 s (warm cache) |

<sub>Tested on Linux with an NVIDIA RTX 4050 Laptop GPU (6 GB VRAM) and 16 GB RAM, Qwen4-35B-A3B-EXL3-v3-24GB, default INT8 KV. Long-context runs use RAM KV; vision timings use the persistent weight cache.</sub>

## Features

- **Direct EXL3 loading** — reads original safetensors shards in place; no repacking, conversion, or extra weight quantization.
- **Low-VRAM MoE tiering** — experts are cached across VRAM, pinned host RAM and the checkpoint files, so a ~29 GiB checkpoint runs on a 6 GB GPU.
- **Long context** — QSA sparse attention with RAM or disk KV, up to 1M tokens of capacity. Default INT8 KV uses ~2.1 GiB at 200K tokens; FP16 KV is opt-in for exact greedy parity.
- **Built-in Qwen4 vision** — runs the checkpoint's BF16 vision tower directly, with no mmproj or external encoder; persistent weight cache and image/prompt reuse.
- **Exact greedy MTP** — optional `--mtp 1` speculative decoding using the built-in MTP layer; accepted output is identical to normal greedy decoding.
- **OpenAI / Anthropic compatible server** — `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, streaming, tools, prefix reuse and a built-in chat page at `/`.

## Requirements

- Linux x86_64 with AVX2.
- NVIDIA GPU, Ampere or newer (compute capability 8.0+). Release builds target `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120`; NVIDIA driver 575+.
- 16 GB system RAM recommended.
- Python 3.10+ for the `xxq` launcher and HTTP server (standard library only; Jinja2 and MarkupSafe are vendored).
- Building from source: CUDA toolkit 12.9+ or 13.x, `g++` with C++20, GNU make, `liburing` development files.

## Quick start

Install the latest release binary (Linux x86_64):

```bash
curl -fsSL --connect-timeout 15 --max-time 120 \
  https://github.com/xxq-dev/xxq/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Download the supported checkpoint:

```bash
pip install -U "huggingface_hub[cli]"
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB --local-dir ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

Serve it:

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

The server listens on `http://127.0.0.1:8097` (API base `http://127.0.0.1:8097/v1`, chat page at `/`). If the checkpoint is in `~/models/Qwen4-35B-A3B-EXL3-v3-24GB`, the current directory, or one of the default locations, `--model` can be omitted.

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
./xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

`CUDA_ARCH` defaults to `native` (the build machine's GPU). For a portable build, pass `make CUDA_ARCH="80 86 89 90 100 120"`.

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
