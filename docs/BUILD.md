# Building xxq

## Requirements

- Linux x86_64 with AVX2.
- NVIDIA GPU, Ampere or newer (compute capability 8.0+; RTX 30/40/50 series laptop and desktop GPUs). Release builds target `sm_86`, `sm_89`, `sm_120` with a `compute_120` PTX fallback; NVIDIA driver 575+ for the CUDA 12.9 runtime.
- CUDA toolkit 12.9+ or 13.x (`nvcc`). CUDA 12.9+ is required for `sm_120`.
- `g++` with C++20, GNU make, and `liburing` development files.
- Python 3.10+ for the `xxq` launcher and HTTP server (standard library only; Jinja2 and MarkupSafe are vendored). The engine binary itself does not need Python.

Install build packages:

```bash
# Debian / Ubuntu
sudo apt install build-essential liburing-dev

# Fedora
sudo dnf install gcc-c++ make liburing-devel

# Arch / CachyOS
sudo pacman -S base-devel liburing
```

Install the CUDA toolkit with NVIDIA's instructions if `nvcc` is not already available.

## Build

From the repository root:

```bash
make -j"$(nproc)"
```

`CUDA_HOME` is auto-detected from `nvcc` (falling back to `/opt/cuda`). If `nvcc` is elsewhere, set `CUDA_HOME=/usr/local/cuda` (or your toolkit path).

Outputs:

- `build/xxq-engine` — native engine daemon
- `build/xxq-info` — checkpoint inspector
- `make tests` additionally builds test binaries under `build/xxq-test-*`

The engine links the CUDA runtime statically and has a `$ORIGIN/../lib` runpath so release archives can bundle `liburing.so.2`; that is the only extra shared library beyond glibc/libstdc++.

### GPU architectures

By default `CUDA_ARCH ?= native`, which builds for the GPU on the build machine (`-arch=native`). For a portable build covering RTX 30/40/50 series laptop and desktop GPUs:

```bash
make CUDA_ARCH="86 89 120" CUDA_PTX=1
```

Each number expands to `-gencode arch=compute_N,code=sm_N` (Ampere `86` for RTX 30xx, Ada `89` for RTX 40xx, Blackwell `120` for RTX 50xx); `CUDA_PTX=1` adds a `compute_120` PTX fallback for newer GPUs. Older toolkits can use `make CUDA_ARCH="86 89"`. For datacenter GPUs (A100/H100/B200), add `80 90 100`.

## Tests

```bash
make tests
./build/xxq-test-gpu-ops
```

`xxq-test-gpu-ops` is a self-contained GPU kernel test and needs a GPU. Model-backed validation tools are development binaries:

```bash
./build/xxq-test-ggml                 # GGUF quant codecs + dequant round-trip (CPU)
./build/xxq-test-ggml-gpu             # GGML GEMV, grouped MoE, fused HC, multi-dequant parity
./build/xxq-test-gpu-ops              # EXL3 / attention / GDN / QSA kernel tests
./build/xxq-test-prefill <model_dir> 64 --ids-file ids.txt --experts 0 --ram-experts 0 --greedy 16
./build/xxq-test-mtp-spec <model_dir> <ids_file> <n_gen> <draft_w> <max_ctx> [experts] [ram_experts]
```

`xxq-test-prefill` compares chunked prefill against the token-loop reference (final-logit top-1 and relative-L2 bound). `--greedy N` reports greedy token agreement; short prompts match, while long prompts may diverge at near-ties because the token-loop path carries quantized-GEMV activation rounding that the F16 tensor-core prefill path does not. Independent reference validation is summarized in `CHANGELOG.md`.

See the header comments in `tools/xxq_test_*.cpp` for arguments and output. KV cache is RAM-only (zero disk I/O).

## Launcher and HTTP server

`xxq` is a Python 3 launcher that starts the engine and the vendored Strata HTTP server in `server/`. It needs Python 3.10+ and no extra packages. It uses `python3` (or `$XXQ_PYTHON`), builds the tokenizer cache under `~/.cache/xxq/tokenizer` (or `$XDG_CACHE_HOME/xxq/tokenizer`), and writes engine logs to `~/.cache/xxq/engine.log` by default.

From a checkout:

```bash
./xxq serve --model /path/to/Qwen4-35B-A3B-GSQ-RCO-GGUF
# or
./xxq serve --model /path/to/Qwen4-35B-A3B-EXL3-v3-24GB
```

Jinja2 and MarkupSafe are vendored in `server/vendor/` under BSD-3-Clause licenses.

## Model data

xxq reads original EXL3 safetensors checkpoints and GSQ-RCO GGUF directories directly; there is no conversion or repacking step. Download links are in the [Models table](../README.md#models); required files are listed in [docs/USAGE.md](USAGE.md).

## Release packaging

Releases are built and published by `.github/workflows/release.yml` on `v*` tags matching `VERSION`. CI (`.github/workflows/ci.yml`) builds the engine and tests, checks the server import, and verifies packaged checksums.

Build and assemble a release locally:

```bash
make clean
make -j"$(nproc)" CUDA_ARCH="86 89 120" CUDA_PTX=1
make tests
XXQ_REPO=xxq-dev/xxq scripts/package-release.sh
```

`XXQ_REPO` sets the default release feed baked into `install.sh` (default `xxq-dev/xxq`).

`scripts/package-release.sh` uses `uv` to bundle optional Python packages (`pillow`, `psutil`, `jsonschema`, `referencing`, and their dependencies) into `server/vendor/` (pure Python) and `server/vendor-py3XX/` (native wheels for Python 3.10–3.14; override with `XXQ_BUNDLE_PY_VERSIONS`, skip with `XXQ_BUNDLE_OPTIONAL=0`). It writes to `dist/`:

- `xxq-<version>-linux-x64-cuda.tar.gz` — `bin/xxq`, `bin/xxq-engine`, `bin/xxq-info`, `lib/liburing.so.2`, `server/`, `assets/`, `docs/`, README, license files and `VERSION`
- `install.sh` — installer with the release feed baked in
- `install-manifest.txt` — `platform version archive sha256 size`
- `SHA256SUMS.txt` — checksums for the three files above

The installer downloads `install-manifest.txt`, verifies the archive SHA-256, unpacks to `${XDG_DATA_HOME:-~/.local/share}/xxq/<version>`, updates `current`, links `~/.local/bin/xxq`, adds `~/.local/bin` to detected shell configs (`~/.bashrc`, `~/.zshrc`, `~/.config/fish/config.fish`) when missing from `PATH`, and verifies Python 3.10+. Test it against the local `dist/` folder:

```bash
(cd dist && python3 -m http.server 8098) &
XXQ_FEED=http://127.0.0.1:8098 XXQ_DATA_DIR=/tmp/xxq-data XXQ_BIN_DIR=/tmp/xxq-bin sh dist/install.sh
```

Publishing: push the tag matching `VERSION`, for example:

```bash
git tag v0.1.0
git push origin v0.1.0
```

The release workflow builds the portable engine (`sm_86`, `sm_89`, `sm_120` + `compute_120` PTX), runs `--version` and `import serve.server` smoke checks, runs `package-release.sh` with `uv`, verifies `SHA256SUMS.txt`, and creates or updates the GitHub release with the archive, installer, manifest and checksums.
