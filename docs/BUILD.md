# Building xxq

## Requirements

- Linux x86_64 CPU with AVX2. The engine uses Linux `io_uring`, O_DIRECT and POSIX memory APIs.
- NVIDIA GPU, Ampere or newer (compute capability 8.0+; tested on RTX 4050 Laptop 6 GB). The release builds target `sm_80 sm_86 sm_89 sm_90 sm_100 sm_120` and need NVIDIA driver 575+ (CUDA 12.9 runtime).
- CUDA toolkit 12.9+ or 13.x (`nvcc`).
- `g++` with C++20, GNU make, and `liburing` headers/library.
- Python 3.10+ only for the HTTP server (standard library only; Jinja2 and MarkupSafe are vendored under `server/vendor/`).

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

`CUDA_HOME` is auto-detected from `nvcc` (falling back to `/opt/cuda`). If `nvcc` is somewhere else, set `CUDA_HOME=/usr/local/cuda` (or your toolkit path).

Outputs:

- `build/xxq-engine` — native engine daemon
- `build/xxq-info` — model directory inspector
- `build/xxq-test-*` — optional test binaries when running `make tests`

The engine links CUDA runtime statically and has a `$ORIGIN/../lib` runpath so a packaged release can ship `liburing.so.2` beside the binaries. The only runtime library needed beyond glibc/libstdc++ is `liburing` (bundled in release archives).

### Architecture selection

By default the build targets the GPU on the build machine (`-arch=native`). For a portable release build target specific architectures:

```bash
make CUDA_ARCH="80 86 89 90 100 120"
```

Each number expands to `-gencode arch=compute_N,code=sm_N` (Ampere `80`/`86`, Ada `89`, Hopper `90`, Blackwell `100`/`120`). CUDA 12.9 is required for `100`/`120`; older toolkits can use `make CUDA_ARCH="80 86 89"`.

### Tests

```bash
make tests
./build/xxq-test-gpu-ops
```

`xxq-test-gpu-ops` is a self-contained GPU kernel sanity test and needs a GPU. The model-backed validation binaries are development tools:

```bash
./build/xxq-test-gpu-parity <model_dir> <cpu_trace.bin> --experts 300
./build/xxq-test-prefill <model_dir> 4 --seed 7
./build/xxq-test-mtp-spec <model_dir> <ids_file> <n_gen> <draft_w> <max_ctx>
```

See each binary's usage message and source in `tools/` for arguments. Keep `XXQ_KV_MODE=ram` for short tests if you do not want a KV file on disk.

## Python HTTP server

The HTTP/API layer is in `server/` and requires only Python 3.10+ (no pip packages). `xxq serve` uses the system `python3` (or `$XXQ_PYTHON`) and caches the generated tokenizer in the user cache:

```bash
./xxq serve --model /path/to/Qwen4-35B-A3B-EXL3-v3-24GB
```

Jinja2 and MarkupSafe are vendored in `server/vendor/` under their BSD-3-Clause licenses. The tokenizer uses the optional `regex` package when present and falls back to a built-in pure-Python implementation of the Qwen35/qwen4 pre-tokenizer otherwise.

## Model data

`xxq` reads the original EXL3 safetensors checkpoint directly; there is no conversion or repacking step. Download `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` from Hugging Face with `hf download` (see README).

## Release packaging

Releases are built and published by `.github/workflows/release.yml` on `v*` tags (the tag must match the `VERSION` file). CI (`.github/workflows/ci.yml`) builds the engine and checks the server import on every push/PR.

Local release assembly:

```bash
make -j"$(nproc)" CUDA_ARCH="80 86 89 90 100 120"
XXQ_REPO=shashankx86/xxq scripts/package-release.sh
```

The workflow bakes the real `$GITHUB_REPOSITORY` into `install.sh` as the default release feed. For local packaging, `scripts/install.sh` defaults to `shashankx86/xxq`; pass `XXQ_REPO=owner/repo` to `scripts/package-release.sh` if you publish elsewhere.

`scripts/package-release.sh` writes to `dist/`:

- `xxq-<version>-linux-x64-cuda.tar.gz` — `bin/xxq`, `bin/xxq-engine`, `bin/xxq-info`, `lib/liburing.so.2`, `server/`, docs and licenses
- `install.sh` — one-line installer with the repository feed baked in
- `install-manifest.txt` — `platform version archive sha256 size`
- `SHA256SUMS.txt` — checksums for all three files above

`scripts/install.sh` (also in the release) downloads `install-manifest.txt`, verifies the archive against its SHA-256, unpacks to `${XDG_DATA_HOME:-~/.local/share}/xxq/<version>`, updates `~/.local/share/xxq/current`, and links `~/.local/bin/xxq`. Test a local build with any static file server:

```bash
(cd dist && python3 -m http.server 8098) &
XXQ_FEED=http://127.0.0.1:8098 XXQ_DATA_DIR=/tmp/xxq-data XXQ_BIN_DIR=/tmp/xxq-bin sh dist/install.sh
```

Publishing: push a matching tag, e.g. `git tag v0.1.0 && git push origin v0.1.0`. The workflow builds the portable engine, runs `package-release.sh`, verifies checksums, and creates or updates the GitHub release with the archive, installer, manifest and `SHA256SUMS.txt`.
