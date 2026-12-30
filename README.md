<p align="left">
  <img src="assets/xxq-logo-thin.svg" alt="xxq" width="320">
</p>

Native C++/CUDA inference engine for running Qwen4-35B-A3B on a 6 GB laptop GPU and 16 GB RAM.

## Models

<details open>
<summary><img src="assets/qwen-small.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B · GGUF (recommended)</b></summary>

| Component | Size | Link / notes |
|---|---:|---|
| **Main weights** | ~15 GB | [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · recommended and benchmarked: `IQ3_XXS` (other quants in the same repo: IQ2_S, IQ3_S, Q2_K_XL, Q3_K, Q3_K_XXS, Q3_K_XL, Q4_K_S) |
| **Vision projector** | 0.6–0.9 GB | [Qwen4 mmproj BF16](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/mmproj-Qwen4-35B-A3B-BF16.gguf) · [Q8_0](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF/blob/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf). Optional; `--vision` auto-detects it beside the main GGUF, or pass `--vision PATH` |
| **PLE n-gram table** | ~21 GB | [ngram Q8_0](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) · required |
| **MTP head** | built in | final `blk.40` in the main GGUF; enable with `--mtp 1`. [Standalone MTP files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP) exist but are not needed |
| **DFlash2 drafter** | 0.8 GB | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · optional `--dflash2 PATH` (directory with `config.json` + `model.safetensors`); slower than plain decode on small-VRAM GGUF |
| **Forecaster** | 7.75 MiB | [GSQ-RCO forecaster](https://huggingface.co/shashankx86/Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER) · `qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1`; placement only, outputs unchanged |
| **Trace dataset** | 8.6 GB | [Qwen4 forecaster trace dataset](https://huggingface.co/datasets/shashankx86/Qwen4-35B-A3B-GSQ-RCO-FORECASTER-DATASET) · training/eval traces, tools and metadata |
| **Other GGUF providers** | | [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [QUASAR QAT GGUF](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) · [base model](https://huggingface.co/Qwen/Qwen4-35B-A3B) |

Required layout:

```text
Qwen4-35B-A3B-GSQ-RCO-GGUF/
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf   # main weights (qwen4exp)
  mmproj-Qwen4-35B-A3B-BF16.gguf                     # optional vision projector
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf                # required PLE table
  tokenizer/                                          # tokenizer.json, vocab.json, merges.txt, chat_template.jinja
```

`tokenizer/` comes from Qwen's [tokenizer-compat files](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main/tokenizer-compat). Main weights, projector and PLE are loaded in place; no conversion or re-quantization.

</details>

<details>
<summary><img src="assets/qwen-small.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B · EXL3 v3 24GB</b></summary>

| Component | Size | Link / notes |
|---|---:|---|
| **Model** | ~29 GiB | [Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB) · safetensors + `ngram_embedding.safetensors` + `tokenizer.json` |
| **Vision** | built in | BF16 vision tower is inside the checkpoint; no mmproj needed |
| **MTP head** | built in | enable with `--mtp 1` |
| **DFlash2 drafter** | 0.8 GB | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · optional |
| **Forecaster** | 7.75 MiB | [EXL3 forecaster](https://huggingface.co/shashankx86/Qwen4-35B-A3B-EXL3-v3-24GB-FORECASTER) · `qwen4-35b-a3b-exl3-v3-24gb-forecaster-v1.xxqf1` |
| **Trace dataset** | 8.6 GB | [Qwen4 forecaster trace dataset](https://huggingface.co/datasets/shashankx86/Qwen4-35B-A3B-GSQ-RCO-FORECASTER-DATASET) |

```bash
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB --local-dir ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

</details>

Both forecaster checkpoints share the Qwen4-35B-A3B geometry and load on any supported Qwen4-35B-A3B quant (GGUF or EXL3 v3), but each is validated and recommended for the quant whose traces trained it. Training/eval code is in [`xxq-forecast`](https://github.com/xxq-dev/xxq-forecast).

## Features

- **Runs a 35B MoE model on 6 GB VRAM + 16 GB RAM.** Experts are tiered across VRAM and pinned host RAM with per-layer packed caches; EXL3 safetensors and GGUF files are read in place without conversion or re-quantization.
- **Two native backends.** GGUF direct GGML quantized GEMV for decode, grouped tensor-core prefill, and EXL3 v3 GEMV/trellis prefill share one engine; models are described by a loader/config layer instead of architecture-specific switches in the kernel code.
- **Adaptive prefill planner.** Prefill tile/superchunk sizes are derived from actual VRAM after KV/arena reservations; smaller contexts naturally get larger chunks and higher throughput.
- **Learned expert forecaster.** Optional XXQF1 model predicts future MoE expert use to guide cache admission and proactive VRAM/RAM placement. It only changes placement: outputs are identical with or without it.
- **Exact optional speculation.** Checkpoint MTP drafting (`--mtp 1`, off by default) is verified against the target model, so accepted greedy output is identical to normal greedy decoding.
- **Text and image input.** EXL3 has built-in vision; GGUF uses a separate mmproj file (`--vision` auto-detects it next to the main model, or pass `--vision PATH`).
- **OpenAI and Anthropic compatible server.** `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, streaming, tool calls and prompt-prefix reuse, plus a built-in chat page at `/`.

## Requirements

- Linux x86_64 with AVX2.
- NVIDIA GPU, Ampere or newer (compute capability 8.0+; RTX 30/40/50 series laptop and desktop GPUs). Release builds target `sm_86`, `sm_89`, `sm_120` with a `compute_120` PTX fallback; NVIDIA driver 575+.
- 16 GB system RAM recommended.
- Python 3.10+ for the `xxq` launcher and HTTP server (no pip packages required; Jinja2/MarkupSafe are vendored).
- Building from source: CUDA toolkit 12.9+ or 13.x, `g++` with C++20, GNU make, `liburing` development files.

## Quick start

Install the latest release binary (Linux x86_64):

```bash
curl -fsSL --connect-timeout 15 --max-time 120 \
  https://github.com/xxq-dev/xxq/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Download a supported checkpoint (see the [Models](#models) tables for every file), then start the server:

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF --max-context 200000
# or
xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB --max-context 200000
```

Recommended for GSQ-RCO IQ3_XXS:

```bash
xxq serve --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --forecaster ~/models/Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER/qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1
```

From a source checkout, use `./xxq` in place of `xxq`. The server listens on `http://127.0.0.1:8097` (API base `http://127.0.0.1:8097/v1`, chat page at `/`). `--model` can be omitted when `XXQ_MODEL` is set or a known model directory is found; see [docs/USAGE.md](docs/USAGE.md).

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
make tests -j"$(nproc)"
```

`CUDA_ARCH` defaults to `native` (the build machine's GPU); for a portable build covering RTX 30/40/50 series laptop and desktop GPUs, pass `make CUDA_ARCH="86 89 120" CUDA_PTX=1`. See [docs/BUILD.md](docs/BUILD.md) for requirements, tests and packaging.

## Documentation

- [BENCHMARK.md](BENCHMARK.md) — measured speed on the test laptop and how to reproduce it.
- [docs/USAGE.md](docs/USAGE.md) — options, API, memory, forecaster, vision and direct engine mode.
- [docs/BUILD.md](docs/BUILD.md) — build, tests and packaging.

## Acknowledgements

xxq builds on the work of these projects; they are not affiliated with xxq.

- **Qwen / Qwen4-35B-A3B** by the Qwen team — base model.
- **ISTA-DASLab** — GSQ-RCO GGUF quantization (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`).
- **Mia-AiLab** — EXL3 v3 quantization (`Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB`).
- **ExLlamaV3** by turboderp and contributors (MIT) — EXL3 format and math reference.
- **llama.cpp** (MIT) — GGUF/GGML quantization formats and QSA sparse KV semantics reference.
- **basalt** (MIT) — disk KV and ring/doorbell design ideas; Qwen4 vision preprocessing and tower layout reference.
- **stb_image** (public domain) — image decoding in `src/vision/stb_image.h`.
- **Strata** by Niko1221 and contributors (MIT) — the Python HTTP/API server layer, tokenizer helper and chat template, adapted and vendored under `server/` (`server/LICENSE.strata` and `server/NOTICE`).
- **Jinja2** and **MarkupSafe** (BSD-3-Clause) — vendored under `server/vendor/` (`server/vendor/LICENSES/`).
- **NVIDIA CUDA Toolkit** and **liburing**.

## License

MIT — see [LICENSE](LICENSE). Vendored Strata server files remain under the MIT license in `server/LICENSE.strata`; vendored Jinja2 and MarkupSafe retain their BSD-3-Clause licenses under `server/vendor/LICENSES/`.
