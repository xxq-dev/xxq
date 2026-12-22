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
