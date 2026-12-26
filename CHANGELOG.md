# Changelog

All notable changes to **xxq** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-26

Initial public release of **xxq**, a native C++/CUDA inference engine for EXL3 v3 MoE models on low-VRAM consumer NVIDIA GPUs.

### Added
- **Direct EXL3 v3 safetensors loading** for `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` (~29 GiB) with no repacking, conversion, or extra weight quantization.
- **Tiered MoE expert caching** across VRAM, pinned host RAM, and SSD (`io_uring` prefetch with async direct-DMA promotion/demotion, RAM mirroring, and buffered page-cache fallback on decode).
- **Long-context sparse attention (QSA)** with default INT8 KV quantization (per-32-dim block FP16 scales) and opt-in FP16 KV (`XXQ_KV_Q8=0` / `XXQ_KV_FP16=1`), auto-selecting RAM KV when it fits or disk/mmap otherwise (200K default, 512K verified on 16 GB RAM).
- **Optimized Q8 prefill & decode kernels**: chunkwise WY GDN recurrence, packed BF16 GDN conv/core intermediates, fused gated RMSNorm out-proj precompute, token-grouped MoE gate/up wave, fused `silu(gate)*up` down-proj precompute, FP16 QSA score in-place softmax with tensor-core PV, and overlapped async prior-KV H2D staging.
- **Built-in Qwen4 BF16 vision tower** (enabled by default; `--no-vision` to disable) with tensor-core BF16 GEMMs, overlapped flash-attention tiling, persistent device weight cache (~858 MiB), and server-side image/prefix reuse. No `mmproj` or separate encoder required.
- **Exact greedy MTP speculative decoding** enabled by default (`--mtp 1`; disable with `--mtp 0`), with adaptive pausing when draft acceptance is low.
- **OpenAI & Anthropic compatible HTTP server** (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, streaming, tool calls, prompt-prefix reuse, and built-in chat UI at `/`).
- **`xxq` CLI launcher & `xxq upgrade`** (`--check`, `--yes`, or interactive prompt) with semver comparison, SHA-256 verification, path-traversal guards, and atomic symlink updates.
- **Installer (`scripts/install.sh`)** verifying Python 3.10+, checking SHA-256 checksums, installing under `~/.local/share/xxq/<version>`, linking `~/.local/bin/xxq`, and automatically adding `~/.local/bin` to detected shell configs (`bash`, `zsh`, `fish`, `.profile`).
- **Self-contained release packaging (`scripts/package-release.sh`)** targeting consumer/laptop NVIDIA architectures (`sm_86`, `sm_89`, `sm_120` + `compute_120` PTX fallback), bundling `liburing.so.2`, and using `uv` to vendor optional Python packages (`Pillow`, `psutil`, `jsonschema`, `referencing`, `attrs`, `jsonschema-specifications`, `rpds-py`, `typing-extensions`) for Python 3.10–3.14 alongside checked-in `Jinja2`/`MarkupSafe`.
- **Clean startup banner & structured logging** displaying the `xxq` logo, resolved runtime settings (VRAM/RAM expert slots, KV precision/mode, MTP/vision toggle hints), accurate new-vs-cached prefill reporting, and configurable progress intervals (`XXQ_PROGRESS_S`, default `10` s).
- **Engine & checkpoint tools**: `xxq-info`, `xxq engine` direct line protocol, and validation tests (`xxq-test-gpu-ops`, `xxq-test-gpu-parity`, `xxq-test-prefill`, `xxq-test-mtp-spec`).

### Fixed
- **Long-context `lm_head` reload OOM**: reordered `forward_prefill()` teardown (`cleanup_prefetch()` → `reload_lmhead_vram()` → clamped `resize_expert_cache()`) and added fallback expert-cache shrinking inside `reload_lmhead_vram()` to prevent out-of-memory crashes at ~116K–118K+ prefill.
- **Server error URLs & messages**: replaced leftover upstream issue tracker URLs and guidance strings in the vendored server with `github.com/xxq-dev/xxq/issues` and accurate `xxq` options.
- **Prefill progress accuracy**: fixed `done` summary lines to use the engine's true `prompt_read` count and suppress bogus throughput rates on tiny cached tails.
- **Compiler warnings**: resolved all warnings across clean native and portable CUDA builds.
- **Release script convenience**: `scripts/package-release.sh` now builds missing binaries automatically with the release CUDA arch flags.
