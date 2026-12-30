# Changelog

All notable changes to **xxq** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-31

New XXQF1 expert forecaster, in-place GSQ-RCO IQ3_XXS GGUF support, GGUF vision projector support, and a 256K default context.

### Added
- **GGUF vision projector support**: `--vision` now auto-detects a colocated Qwen4 `mmproj-*.gguf` next to the main GGUF, and `--vision PATH` selects an explicit projector file or directory. Q8_0/F16/F32/BF16 projector tensors are converted on read to the canonical BF16 vision layout, so RCO/GSQ GGUF checkpoints support image input without changing the main quantized weights; EXL3's built-in vision tower is unchanged.
- **200k–512k settings matrix (`1665760`)**: real-server coding runs (192 greedy decode tokens) across no-forecaster, forecaster, MTP1, MTP1+forecaster, DFlash2, and DFlash2+forecaster. Forecaster placement is the only large decode win (**24.9→39.6**, **23.3→35.7**, **19.6→29.1** tok/s at 200k/300k/512k; VRAM hit 66→87%); MTP1 and DFlash2 both lose decode throughput at every context due to multi-row verify expert cost and reduced cache slots (MTP1: 21.6/19.7/13.2; MTP1+forecaster: 29.5/23.9/20.7; DFlash2: 11.0/9.8/9.9; DFlash2+forecaster: 15.4/14.6/12.3 tok/s). Prefill stays 1477–1590 tok/s in all combinations.
- **Temporal prediction applied to QSA KV decode (`150be43`, `1f6e9aa`)**: the QSA selected-row VRAM cache now predicts reuse from the previous two token selections (two history slabs per QSA layer) and the bit-exact cached gather kernel searches both before fetching host rows. Profiled QSA decode gather falls **0.9 → 0.5 ms per 10 layers** (QSA phase 3.9 → 3.5 ms) and the 64k/maxctx512 testbed decode rises **31.5 → 32.3 tok/s** after the follow-up post-prefill VRAM reserve tweak (expert cache 2779 → 2834 slots); two-history parity is covered in `xxq-test-gpu-ops`. Full 512k coding runs remain 29.9–30.9 tok/s depending on OS RAM/page-cache variance (4,326–4,403 RAM slots).
- **512k long-context prefill and decode (`5a58ca7`)**: single-sweep streaming prefill shrinks the packed expert cache to make larger activation superchunks, restores the full VRAM budget afterwards, enables async GGUF layer prefetch that skips resident experts, tiles PLE batches over 12k tokens into 4k prefetched tiles, and frees prefill-only pinned buffers. Decode rebuilds both expert tiers from prompt routing counts, applies forecaster-aware RAM admission/eviction, drops hot GGUF expert page cache after refresh, stages resident/pending experts in a small VRAM arena, reuses per-layer selected QSA KV rows in a VRAM slab cache, and uses a greedy argmax-only path that avoids the vocab logits D2H copy. Measured 512k coding benchmark (`benchmark/bench.py`, EXL3 forecaster, `--mtp 0`): **prefill 1564 tok/s, decode 30.9 tok/s, VRAM hit 89.6%** (TTFT 322.3 s, wall 330.3 s). Also bit-exact codec load speedups: hardware half→float in quant codecs (finite/Inf bit-exact), single 8-byte IQ4_XS nibble loads, 8-block Q8_0 row-dot lookahead.
- **Prefill kernel work (GGUF, bit-exact)**: `BN=64` fused quantized expert GEMM with warp-private `cp.async` A tiles (microbench 16.3 → 19.3 TFLOPS, bit-exact for all 7 IQ types) unified into one mixed-BM128/256 dynamic-height launch per group (LPT order, BM256 first; synthetic MoE distribution 31.0 → 29.1 ms/layer, bit-exact for all 7 IQ codecs), batched vectorized grouped row gather, 10-expert MoE group packing in the existing workspace, F16 GDN/QSA output-projection inputs (no FP32→F16 pass), vectorized float32→float16 activation conversion, a token-tiled GDN causal conv (64-token segments, bit-exact), and a pinned host `lm_head` mirror prefetched during prefill (restore 0.49s → 0.04s, freed before HTTP/KV admission).
- **Prefill scheduling/data reuse**: shared F16 activations across sibling GDN/QSA projections, cached GDN `in_qkv` and shared-expert F16 weights per layer-chunk, MoE residual folded into the next layer's HC RMSNorm, HC intermediates moved to arena with 1280-token sub-tiles, planner GGUF margin 24 MiB.
- **GSQ-RCO IQ3_XXS GGUF support**: in-place GGUF reader/source, exact GGML quant codecs (all 11 expert/dense types plus Q8_0 PLE rows), direct GGML GEMV decode, grouped tensor-core prefill with batched dequantization, folded-norm/GDN/MTP handling, and packed per-layer VRAM+RAM expert caches.
- **Adaptive top-down prefill planner**: activation target and streaming chunk size derived from actual free VRAM after KV/workspace reservations; short prompts also split into mirror-resident chunks when the largest chunk does not fit.
- **GGUF fused prefill pipeline**: fused quantized expert GEMM dequantizes IQ1/IQ2/IQ3/IQ4 blocks directly into shared memory per tile (bit-exact vs dequantize+F16 TC), streaming MoE finalize accumulates routed outputs per expert group so no `[m*K][H]` arena buffer is materialized, and D-sized activation buffers are reused across attention/HC/MoE phases on stream order.
- **XXQF1 v3 route forecaster**: route co-occurrence features, tuned placement policy (margin 0.05, 24 swaps/token, threshold 0.015), and published model cards. The EXL3 forecaster reaches held-out validation weighted BCE `0.101067`, R1 top-8 recall `0.499812`, future-capture@512/1024 `0.523584/0.697349` (~3.5 ms/window CPU); placement only, output tokens unchanged. `xxq-forecast` adds shape-widening `--init` and `eval_accuracy.py`; capacity/data variants (D=512/W=128, router weights, per-layer MLPs, per-pair heads) did not improve held-out accuracy beyond future-routing uncertainty.
- **Quality gates**: `xxq-test-ggml` (118 quant-codec/GGUF checks), `xxq-test-ggml-gpu` (116 checks incl. bit-exact fused quantized GEMM for all IQ block types and mixed-BM dynamic launch, batched dequant, grouped MoE, fused HC parity), `xxq-test-gpu-ops`, `xxq-test-prefill` (prefill vs token-loop top-1/relative-L2 parity; `--greedy` reports token agreement), `xxq-test-mtp-spec` token equality at the default draft width (`--mtp 1`).
- **Independent reference check**: against a llama.cpp CPU build (`llama-completion`/`llama-perplexity`) on the same GGUF and 256-token real text, the GGUF token-loop path gives PPL 14.46 vs 14.95, top-1 123/124 (99.2%), mean KL 0.0259; the F16 tensor-core prefill path matches 4/4 chunk-final top-1 positions (mean KL 0.021).
- **256k/512k long-context benchmark**: `benchmark/bench.py` adds the `256k` context target plus `--vision`, `--vision-path` and `--image` for vision-on/image runs. Current GSQ-RCO IQ3_XXS + forecaster results (coding, greedy, `--mtp 0`, 192 output tokens): 256k **1,590 tok/s prefill / 38.1 tok/s decode**, 512k **1,561 / 28.6**; text speed is unchanged with vision enabled, and 256×256 image requests take **3.1 s / 5.1 s** to first token at 256k/512k. `BENCHMARK.md` rewritten for these results; old 4k–200k table retired.

### Changed
- **Engine refactor**: monolithic `gpu_model.cpp` split into core/decode/prefill/dense/experts/spec/vision modules with a typed `EngineOptions` surface and generic `ModelSource`/`ModelWeights` views for EXL3 v3 and GGUF.
- **Runtime defaults**: default context raised from 200K to 256K tokens; MTP speculation is opt-in (`--mtp 0` default); optional `--kv-fp16` exposed by launcher; EXL3 auto cache reserve raised for workspace safety.
- **Docs**: README simplified to one Qwen4-35B-A3B model section with separate GSQ-RCO IQ3_XXS and EXL3 v3 24GB tables (MODELS.md removed); USAGE and BUILD updated; BENCHMARK rewritten for 256k/512k with vision on/off.

### Fixed
- **DFlash2 greedy verify argmax buffer overrun (`1665760`)**: single-token greedy decode allocated a 1-row argmax output/scratch pair, and lazy verify-buffer setup only checked the scratch pointer, so DFlash2 verify batches (`draft_w+1` rows) overran it and failed with `fatal: verify argmax d2h: invalid argument`. Added a capacity-aware shared argmax buffer helper used by decode/MTP/verify, and allocate/account DFlash2 verify buffers at startup; 4k DFlash2 greedy content + reasoning match non-spec exactly. Other tests remain `tokens_same=1`, ggml 118/118, ggml-gpu 116/116, gpu-ops Pass, prefill150 Pass.
- **Fresh-prefill expert cache overfill**: when caching a layer's routed experts during prefill, the candidate list could exceed the free slots of its tier and evict experts staged earlier for that same layer, leaving stale pointers and wrong expert weights. Now counts exact per-tier free room before prefetch/caching; fixes MTP greedy parity (`xxq-test-mtp-spec` tokens_same=1) and restores prompt-cache-independent prefill logits.
- **Short-prompt prefill arena overlap**: HC apply scratch could overwrite attention-phase inputs for prompts under 9 tokens (corrupting PLE/GDN state); attention buffers now stay alive through HC apply.
- **Packed RAM eviction at long context**: per-layer RAM victim selection sampled the global LRU tail and could miss the target layer, failing with "no eligible slot"; now scans the layer pool directly.
- **EXL3 prefill/verify sizing**: prefill bump-arena headroom prevents underestimation; legacy auto cache leaves workspace headroom for lazy EXL3 GEMM workspaces.
- **Lazy CUDA kernel-load OOM**: auto-sized expert caches fill nearly all VRAM, so a first launch of a rarely used GGML GEMV kernel variant could fail with `out of memory`; CUDA kernel modules now load eagerly at process start before cache allocation.

## [0.1.1] - 2026-12-27

Bit-exact decode and long-context QSA optimizations, vision kernel optimizations, and a critical MTP verify race fix.

### Changed
- **Bit-exact decode & long-context QSA optimizations** (zero quality loss, `0.0` diff vs `v0.1.0` dense logits):
  - Fused hyper-connection decode/verify, direct K=5/6 EXL3 GEMV, register-resident `m=2` EXL3 verify, and single-pass GDN recurrence.
  - Exact fused K=5 pair/single decode (`shared.gate`/`up` + `silu_mul_half`, `shared.down`, QSA `k`/`v`), fused `moe.gate` + `shared_gate` decode, and warp-parallel exact `moe_route`.
  - Long-context QSA (INT8 KV): zero-SMEM `KPB=256` `qsa_block_scores` with software prefetch, shared-pooled `qsa_block_scores_m2`, 2-stage exact `M=16` radix `qsa_topk_blocks`, `TPB=16` GQA `attn_scores_q8`, GQA-shared tiled `attn_pv_q8`, and deduplicated `m=2` PCIe KV gather (`qsa_plan_gather_m2` + indirect gather).
  - Measured on RTX 4050 Laptop (6 GB VRAM), 16 GB RAM, `XXQ_KV_MODE=ram`, INT8 KV, `n_decode=30` vs `v0.1.0`:
    - **200K**: `mtp=0` `31.2 → 37.8 tok/s` (+21.2%); `mtp=1` `30.2 → 34.3 tok/s` (+13.5%, 5/8 drafts)
    - **300K**: `mtp=0` `30.4 → 34.1 tok/s` (+12.1%); `mtp=1` `27.0 → 31.1 tok/s` (+15.4%, 3/8 drafts)
    - **512K**: `mtp=0` `23.9 → 25.7 tok/s` (+7.7%, min `31.2 → 27.6 ms`); `mtp=1` `19.6* → 30.9 tok/s` (15/15 drafts; `*v0.1.0` had a 405 ms spike and diverged at token 8 due to the race fixed below)
- **Vision tower kernel optimizations**: `cp.async` double-buffered attention, `ldmatrix` GEMMs, and fused epilogues.

### Fixed
- **`moe_layer_verify` async-copy race (silent `mtp=1` greedy corruption)**: row 1 routing to the same expert promoted by row 0 saw `exp_map_[midx] >= 0` and ran in `hit_e` before `finish_expert_copies`. Fixed by keeping promoted duplicates in `miss_e` behind `finish_expert_copies`, and guarded `release_promoted` in `expert_slot_base` with `!ram_protected_`. Fixes `v0.1.0` `mtp=1` nondeterminism and `512K` token-8 divergence (`31/31` exact match with `mtp=0` across 200K, 300K, and 512K).
- **Shared-memory WAR hazards**: fixed `attn_softmax_kernel` (`sh_mx`, `sh_inv`) and `qsa_topk_blocks` (`sh_exact_key`, `sh_gt_cnt`, `sh_eq_cnt` + `__shfl_sync`). Verified `0 errors, 0 warnings` across `compute-sanitizer` `memcheck`, `racecheck`, `initcheck`, and `synccheck` on `xxq-test-gpu-ops`.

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
