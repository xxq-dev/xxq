# xxq experiments — PLAN log

Timestamped log of every experiment, numbers, verdict, reason.

## Targets & constraints (2026-12-22)
- Model: `/home/e0u/Projects/models/Qwen4-35B-A3B-EXL3-v3-24GB` (4.04 bpw / 24 GB tier, measured 29.11 GiB).
- Hardware: RTX 4050 Laptop 6 GB (sm_89, 60 W), Ryzen 7 7735HS AVX2-only, 16 GB DDR5, NVMe0 root XFS/LUKS2 + NVMe1 ext4 unmounted.
- Lossless only: no additional weight/KV/activation quantization; exact speculative verification.
- Hard requirement: entire KV authoritative on disk; target native 1M context (min gate 200K, target 1M).
- Serving: Strata HTTP layer; engine native C++/CUDA daemon.
- Metrics: c1 decode, prefill at several lengths, TTFT, startup, memory cap (VRAM 6,141 MiB, daemon RSS 9.0 GiB), long-context stability.
- Measurement hygiene: AC power, fixed performance profile if possible, idle host, one GPU job at a time, >=6 decode samples median, control-candidate-control ABBA, watchdog on RSS/VRAM/pswpout.

## Environment (fresh inventory 2026-12-22)
- GPU idle: 101 MiB used, 5,722 MiB free; `hex` Electron app closed. 36 C, 3 W idle.
- CUDA toolkit found at `/opt/cuda` (release 13.5, V13.5.79) incl. nvcc, cuBLAS; cmake/ninja/fio/nvme-cli absent; make, g++, Python 3.14, uv present.
- Host RAM: 14 GiB total, 2.9 GiB used, 12 GiB available, swap 1.2 MiB used. Power profile: balanced; AC online=1, battery not charging.
- Root XFS-on-LUKS2 398.8 GB free; NVMe1 unmounted (mount permission pending).

## Entries

### E0 — P0 hardware microbenchmarks (2026-12-22 19:17–19:25)
- Commands: `make tools`; `powerprofilesctl set performance; ./build/bench_gpu`; `./build/bench_cpu`; `./build/bench_io ...` (root XFS/LUKS2).
- **GPU (RTX 4050 Laptop, CUDA 13.5, sm_89, 20 SMs):**
  - HBM read-only 163.3 GB/s (best grid 2048, 512 MiB); write-only 158.1 GB/s; D2D copy 150.5 GB/s (r+w).
  - Pinned H2D 13.40 GB/s (128 MiB).
  - cuBLAS FP16→FP32 GEMM: 2048³ 25.5 TFLOPS, 4096³ 26.0 TFLOPS, 8192³ 26.2 TFLOPS (post-bench 40.5 W, 42 C, 2610 MHz SM, 8001 MHz mem).
  - CUDA reported 5,821.8 MiB total / 5,633.4 MiB free (vs nvidia-smi 6,141 MiB; context/overhead ~188–319 MiB).
  - Note: `powerprofilesctl set performance` succeeded without sudo; restored balanced afterwards.
- **CPU (Ryzen 7 7735HS):** DRAM read 23.9 GB/s (1T) → 29.8–30.4 GB/s (2–4T); copy r+w 18.2 GB/s (4T). More threads (12–16T) slightly lower (~27.5 GB/s read). No AVX-512.
- **IO (root XFS/LUKS2, 1 GiB random file, O_DIRECT + io_uring):**
  - 4 KiB: 13,068 IOPS @QD1 (53.5 MB/s) → 268,193 IOPS @QD64 (1.10 GB/s).
  - 8 KiB: 13,029 @QD1 (106.7 MB/s) → 191,479 @QD64 (1.57 GB/s).
  - 1.6 MiB: 1,493 IOPS @QD1 (2.45 GB/s) → 1,849 @QD8 (3.03 GB/s).
  - A first run on a `posix_fallocate`-only file returned impossible 88 TB/s (unwritten extents/zeros); discarded and replaced with `/dev/urandom` + fsync file.
- **Verdict:** baseline recorded; **CPU is not the bottleneck for DRAM (~30 GB/s), GPU read bandwidth 163 GB/s ≈ 85% of 192 GB/s spec**, H2D 13.4 GB/s, FP16 GEMM 26.2 TFLOPS (practical prefill ceiling ~13.1 TFLOPS at 50% MFU). Exit P0 hardware measurements green. Root drive random 8 KiB performance is workable even through LUKS; NVMe1 unencrypted still preferred once mounted.

### Decision — from-scratch implementation, no vendoring (2026-12-22 ~20:40)
- User clarified: engine must be written from scratch; borrowing ideas/algorithms/reference implementations is allowed, but do NOT vendor third-party code. Removed the experimental `third_party/exllamav3` copy (EXL3 GEMV kernel extraction) and its test harness before committing.
- ExLlamaV3 remains the numerical oracle/baseline only (installed in `.venv`, never linked into xxq). All kernels/model ops in `xxq/src` will be original implementations based on the documented EXL3/Qwen4 math.
