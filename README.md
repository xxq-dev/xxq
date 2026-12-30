<p align="left">
  <img src="assets/xxq-logo-thin.svg" alt="xxq" width="320">
</p>

Native C++/CUDA inference engine for running Qwen4-35B-A3B on a 6 GB laptop GPU and 16 GB RAM.

## Models

<details>
<summary><img src="assets/qwen-small.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

### GSQ-RCO IQ3_XXS

| Need | Link |
|---|---|
| **Weights** | [Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) |
| **Vision** | [mmproj BF16](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/mmproj-Qwen4-35B-A3B-BF16.gguf) |
| **PLE table** | [ngram Q8_0](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) |
| **MTP** | built in |
| **DFlash2** | [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |
| **Forecaster** | [GSQ-RCO forecaster](https://huggingface.co/shashankx86/Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER) |
| **Tokenizer** | [tokenizer-compat](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main/tokenizer-compat) |

### EXL3 v3 24GB

| Need | Link |
|---|---|
| **Weights** | [Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB) |
| **Vision** | built in |
| **MTP** | built in |
| **DFlash2** | [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |
| **Forecaster** | [EXL3 forecaster](https://huggingface.co/shashankx86/Qwen4-35B-A3B-EXL3-v3-24GB-FORECASTER) |

</details>

## Features

- **Runs Qwen4-35B-A3B on 6 GB VRAM + 16 GB RAM** with tiered VRAM/RAM/disk expert caches.
- **Native GGUF and EXL3 v3 backends**; checkpoints load in place, no repacking or re-quantization.
- **Optional vision, MTP, DFlash2, and expert forecaster**; forecaster/MTP placement and speculation never change accepted output tokens.
- **OpenAI and Anthropic compatible server** with streaming, tool calls, prompt-prefix reuse, and a built-in chat UI.

## Requirements

- Linux x86_64 with AVX2; NVIDIA GPU, Ampere or newer (driver 575+).
- 16 GB RAM recommended.
- Python 3.10+ for the launcher/server (no pip packages needed).
- Source build: CUDA toolkit 12.9+ or 13.x, C++20 compiler, GNU make, `liburing`.

## Quick start

```bash
curl -fsSL --connect-timeout 15 --max-time 120 \
  https://github.com/xxq-dev/xxq/releases/latest/download/install.sh -o install.sh && sh install.sh

xxq serve --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF --max-context 200000
```

From a source checkout use `./xxq`. Server default: `http://127.0.0.1:8097`. See [docs/USAGE.md](docs/USAGE.md) for model layout, forecaster, vision, MTP/DFlash2 and all options.

## Build from source

```bash
sudo apt install build-essential liburing-dev
export CUDA_HOME=/usr/local/cuda   # /opt/cuda on Arch/CachyOS; auto-detected from nvcc otherwise
make -j"$(nproc)"
```

For portable builds pass `CUDA_ARCH="86 89 120" CUDA_PTX=1`. See [docs/BUILD.md](docs/BUILD.md).

## Documentation

- [BENCHMARK.md](BENCHMARK.md) — 256k/512k speed on the test laptop and how to reproduce it.
- [docs/USAGE.md](docs/USAGE.md) — options, API, memory, forecaster, vision and direct engine mode.
- [docs/BUILD.md](docs/BUILD.md) — build, tests and packaging.

## Acknowledgements

- **Qwen / Qwen4-35B-A3B** by the Qwen team — base model.
- **ISTA-DASLab** — [GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).
- **Mia-AiLab** — [EXL3 v3](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB).
- **ExLlamaV3** — EXL3 format and math reference.
- **llama.cpp** — GGUF/GGML formats and QSA semantics reference.
- **basalt** — Qwen4 vision preprocessing and tower layout reference.
- **stb_image** — image decoding in `src/vision/stb_image.h`.
- **Strata** — vendored HTTP server layer, tokenizer helper and chat template (`server/LICENSE.strata`, `server/NOTICE`).
- **Jinja2** and **MarkupSafe** — vendored under `server/vendor/` (`server/vendor/LICENSES/`).
- **NVIDIA CUDA Toolkit** and **liburing**.

## License

MIT — see [LICENSE](LICENSE). Vendored Strata server files remain MIT (`server/LICENSE.strata`); Jinja2/MarkupSafe retain BSD-3-Clause terms (`server/vendor/LICENSES/`).
