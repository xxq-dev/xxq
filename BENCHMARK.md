# Benchmarks

Real long-context numbers from the current build on the 6 GB test laptop. Everything comes from one harness, [`benchmark/bench.py`](benchmark/bench.py): it starts the real `xxq serve` server, sends real HTTP chat requests, decodes greedily (`temperature=0`), and reports engine timings.

## Test setup

- **Laptop:** NVIDIA GeForce RTX 4050 Laptop (6 GB VRAM), AMD Ryzen 7 7735HS (16 threads), 16 GB RAM, CUDA 13.5, CachyOS.
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` GGUF (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`).
- **Runtime:** default INT8 RAM KV, auto VRAM/RAM expert caches, startup warmup, greedy decoding, `--mtp 0`, max 192 output tokens.
- **Forecaster:** `qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1` (recommended for this quant; changes cache placement only, never output tokens).
- **Contexts:** `256k` and `512k`, coding prompts. The coding corpus is unique real source text at every length; prose repeats after ~119k tokens, so it is not used for long-context numbers.

## Long-context speed (text prompts)

| Context | Prompt tokens | Vision | Prefill tok/s | Decode tok/s | First token | Full request | VRAM hit |
|---|---:|---|---:|---:|---:|---:|---:|
| 256k | 248,241 | off | **1,590** | **38.1** | 156.1 s | 162.0 s | 88.0% |
| 256k | 248,241 | on (text only) | **1,524** | **35.3** | 162.9 s | 169.2 s | 87.9% |
| 512k | 503,859 | off | **1,561** | **28.6** | 322.7 s | 331.2 s | 87.7% |
| 512k | 503,859 | on (text only) | **1,552** | **28.7** | 324.7 s | 333.2 s | 87.7% |

These rows are **text-only requests** even when vision is on: no image is sent, so the projector is not read. The vision-on and vision-off rows run the same text path on the same model weights; the small differences are single-run variation. Vision cost is measured in the image table below.

What the numbers mean:

- **Prefill** is how fast xxq reads the prompt before it starts answering: about 2.6 minutes for 256k tokens and 5.4 minutes for 512k tokens.
- **Decode** is how fast it writes the answer: a 192-token reply takes about 5–7 seconds after prefill at 256k, and about 7 seconds at 512k.
- **Full request** is the complete wall time including tokenization and HTTP.
- **Vision on vs off** is nearly identical for text prompts. Vision support adds no text slowdown; the projector is read only when an image is sent. Differences above are single-run variation.

## Image input

One 256×256 test image (`benchmark/assets/vision-test.png`, 64 image tokens), vision on, same model and forecaster. Prompt is short on purpose to measure image overhead.

| Context | Prompt tokens | Time to first token | Decode tok/s | Full request | Output tokens |
|---|---:|---:|---:|---:|---:|
| 256k | 96 | **3.1 s** | **36.5** | 8.3 s | 149 |
| 512k | 96 | **5.1 s** | **30.4** | 11.6 s | 149 |

On this 6 GB laptop the vision weight cache does not fit beside the expert cache, so the projector streams from the mmproj file per image; on larger VRAM it is cached after the first image.

## Defaults and options

- The numbers above use the recommended default: **forecaster on, MTP off**.
- Earlier option runs on the same laptop (200k–512k coding) showed the forecaster is the big decode win — for example 512k decode `19.6 → 29.1 tok/s` and VRAM hit `63% → 87%`, with prefill unchanged.
- MTP 1 and DFlash2 are exact/optional speculation modes, but on this 6 GB GGUF setup they were slower than plain forecaster decode: verification costs more expert work and shrinks caches. Leave them off unless you have VRAM headroom.

## Reproduce

Text benchmark (vision off and on):

```bash
# vision off
python3 benchmark/bench.py \
  --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --contexts 256k,512k --domains coding --decode-tokens 192 --mtp 0 \
  --forecaster ~/models/Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER/qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1

# vision on (auto-detects colocated mmproj) + one image request per context
python3 benchmark/bench.py \
  --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --contexts 256k,512k --domains coding --decode-tokens 192 --mtp 0 \
  --forecaster ~/models/Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER/qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1 \
  --vision --image benchmark/assets/vision-test.png
```

For a different projector path add `--vision-path PATH`. Results and server logs are written under `/tmp/xxq-bench/results/<timestamp>-<label>/` (`summary.md`, `summary.json`, metrics and logs).

## Method

- Each context row starts a fresh server with exactly that `--max-context`, so KV and expert-cache sizing reflect that context. One unmeasured warm request runs before each measured request.
- Prefill/decode tok/s are the engine's own timings; First token (TTFT) and Full request include tokenization and HTTP.
- These are single-run numbers: expect a few percent variation from GPU clocks and RAM/page-cache state, especially at 512k. The test laptop has 6 GB VRAM and 16 GB RAM, so expert caches spill to RAM and disk by design.
- Output quality is unchanged by the forecaster: it only guides cache admission/eviction/placement. Quality and parity checks are in [`docs/BUILD.md`](docs/BUILD.md) and [`CHANGELOG.md`](CHANGELOG.md).
