# Benchmarks

Measured with [benchmark/run_release.py](benchmark/run_release.py) (pinned OpenCode via `bwrap`, isolated `XDG_*`, `--standalone --archived`). Numbers from `XXQ_METRICS_FILE` JSONL. Dev runs ([benchmark/run_dev.py](benchmark/run_dev.py)) excluded.

---

## v0.1.1 (2026-12-27)

### Setup

| Field | Value |
|---|---|
| Commit | `b120d91` (`xxq 0.1.1`) |
| Model | `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` |
| GPU | RTX 4050 Laptop (`6141 MiB`, driver `620.85.02`) |
| CPU / RAM / OS | Ryzen 7 7735HS (16t) / `15,281 MiB` / CachyOS |
| Client | OpenCode `v2.6.7`, `--title` set |
| Flags | `variant=xhigh`, `temperature=default`, `mtp=1`, `vision=0`, `warmup=0` |
| KV | `int8`, `ram` |
| Runs | `repeats=3` cold/bucket, `max_output=768`, `reused=0`, `excluded=0` |
| Plateau stop | `warmup=32`, `window=64`, `min_decode=192`, `stable_windows=3`, `spread=0.15` |

### Memory

| Context | KV (`int8`, `ram`) | VRAM slots | RAM slots (pinned) | `MemAvailable` |
|---|---:|---:|---:|---:|
| `200K` (`200,000`) | `2,077 MiB` | `1,816` | `3,843` (`5,825 MiB`) | `8,926 MiB` |
| `300K` (`300,000`) | `3,113 MiB` | `1,773` | `3,995` (`6,055 MiB`) | `10,907 / 10,473 MiB` |
| `512K` (`524,288`) | `5,443 MiB` | `1,671` | `2,458` (`3,725 MiB`) | `11,139 MiB` |

### Summary

| Context | Domain | Unique | Reqs | Prefill tok/s (med [p10–p90]) | Steady tok/s (med [p10–p90]) | Overall tok/s | Stable | VRAM hit | Draft accept |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `200k` | `coding` | `1.00` | `3` | `1,697.8 [1,672.7–1,712.8]` | **`23.5 [21.5–24.5]`** | `22.4` | `3/3` | `82.3%` | `441/549 (80.3%)` |
| `200k` | `prose` | `0.80` | `3` | `1,720.4 [1,696.6–1,734.7]` | **`25.1 [23.4–25.7]`** | `23.5` | `3/3` | `81.0%` | `458/539 (85.0%)` |
| `300k` | `coding` | `1.00` | `3` | `1,681.4 [1,623.9–1,692.1]` | **`24.0 [21.6–24.5]`** | `22.3` | `2/3` | `78.5%` | `562/666 (84.4%)` |
| `300k` | `prose` | `0.49` | `3` | `1,686.0 [1,671.9–1,696.6]` | **`23.0 [22.2–24.2]`** | `20.6` | `3/3` | `79.5%` | `340/378 (90.0%)` |
| `512k` | `coding` | `1.00` | `3` | `1,622.5 [1,618.5–1,625.9]` | **`17.2 [17.1–20.5]`** | `17.6` | `3/3` | `78.9%` | `305/345 (88.4%)` |
| `512k` | `prose` | `0.28` | `3` | `1,614.1 [1,608.9–1,614.3]` | **`17.4 [16.6–18.1]`** | `16.7` | `2/3` | `77.8%` | `620/719 (86.2%)` |

### Per-run

| Run | Prompt tok | Prefill ms | Prefill tok/s | Decode tok | Decode ms | Overall | Steady | State | Finish | VRAM hits | Drafts | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `200k_coding_r0_arch_audit` | `192,926` | `115,774.4` | `1,666.4` | `388` | `17,294.0` | `22.4` | `24.8` | `STABLE` | `stopped` | `108,526 / 133,120 (81.5%)` | `147/176` | `134.9` |
| `200k_coding_r1_perf_review` | `192,921` | `112,394.0` | `1,716.5` | `735` | `31,226.6` | `23.5` | `21.1` | `STABLE` | `stopped` | `211,125 / 254,080 (83.1%)` | `209/269` | `145.1` |
| `200k_coding_r2_bug_hunt` | `192,923` | `113,629.0` | `1,697.8` | `254` | `12,207.8` | `20.8` | `23.5` | `STABLE` | `stopped` | `70,723 / 87,040 (81.3%)` | `85/104` | `127.3` |
| `200k_prose_r0_exec_summary` | `190,815` | `112,864.7` | `1,690.7` | `373` | `15,878.8` | `23.5` | `25.8` | `STABLE` | `stopped` | `100,332 / 124,800 (80.4%)` | `145/163` | `130.5` |
| `200k_prose_r1_compare_tradeoffs` | `190,814` | `109,771.3` | `1,738.3` | `446` | `19,802.0` | `22.5` | `23.0` | `STABLE` | `stopped` | `121,002 / 151,360 (79.9%)` | `132/160` | `130.9` |
| `200k_prose_r2_onboarding_guide` | `190,816` | `110,916.7` | `1,720.4` | `508` | `20,583.0` | `24.7` | `25.1` | `STABLE` | `stopped` | `142,697 / 173,440 (82.3%)` | `181/216` | `132.9` |
| `300k_coding_r0_arch_audit` | `292,445` | `181,695.9` | `1,609.5` | `522` | `25,644.8` | `20.4` | `21.0` | `STABLE` | `stopped` | `126,590 / 174,080 (72.7%)` | `217/240` | `209.1` |
| `300k_coding_r1_perf_review` | `292,440` | `173,928.9` | `1,681.4` | `768` | `33,709.6` | `22.8` | `24.0` | `CAP` | `length` | `212,194 / 262,400 (80.9%)` | `261/314` | `209.9` |
| `300k_coding_r2_bug_hunt` | `292,442` | `172,556.2` | `1,694.8` | `325` | `14,589.4` | `22.3` | `24.6` | `STABLE` | `stopped` | `92,469 / 112,640 (82.1%)` | `84/112` | `188.9` |
| `300k_prose_r0_exec_summary` | `287,420` | `170,477.7` | `1,686.0` | `324` | `14,502.8` | `22.3` | `24.5` | `STABLE` | `stopped` | `87,630 / 108,800 (80.5%)` | `137/154` | `186.7` |
| `300k_prose_r1_compare_tradeoffs` | `287,419` | `172,268.1` | `1,668.4` | `247` | `12,108.2` | `20.4` | `22.0` | `STABLE` | `stopped` | `63,920 / 82,240 (77.7%)` | `101/112` | `186.1` |
| `300k_prose_r2_onboarding_guide` | `287,421` | `169,139.2` | `1,699.3` | `247` | `11,978.6` | `20.6` | `23.0` | `STABLE` | `stopped` | `65,515 / 81,920 (80.0%)` | `102/112` | `182.9` |
| `512k_coding_r0_arch_audit` | `510,760` | `314,804.5` | `1,622.5` | `311` | `18,678.2` | `16.7` | `17.2` | `STABLE` | `stopped` | `79,439 / 103,040 (77.1%)` | `101/113` | `336.2` |
| `512k_coding_r1_perf_review` | `510,755` | `315,776.9` | `1,617.5` | `311` | `17,629.2` | `17.6` | `17.1` | `STABLE` | `stopped` | `86,557 / 106,880 (81.0%)` | `63/87` | `336.0` |
| `512k_coding_r2_bug_hunt` | `510,757` | `313,978.3` | `1,626.7` | `319` | `17,106.6` | `18.6` | `21.4` | `STABLE` | `stopped` | `80,940 / 103,040 (78.6%)` | `141/145` | `333.8` |
| `512k_prose_r0_exec_summary` | `504,974` | `312,793.9` | `1,614.4` | `255` | `15,533.9` | `16.4` | `18.3` | `STABLE` | `stopped` | `68,860 / 87,040 (79.1%)` | `86/104` | `331.0` |
| `512k_prose_r1_compare_tradeoffs` | `504,973` | `312,850.8` | `1,614.1` | `575` | `34,358.2` | `16.7` | `16.3` | `STABLE` | `stopped` | `152,963 / 197,120 (77.6%)` | `218/260` | `349.6` |
| `512k_prose_r2_onboarding_guide` | `504,975` | `314,116.8` | `1,607.6` | `768` | `45,121.5` | `17.0` | `17.4` | `CAP` | `length` | `199,709 / 257,920 (77.4%)` | `316/355` | `362.2` |

### Ramp curves (`64`-tok windows post-warmup, `tok/s`)

- `200k_coding_r0`: `20.2 -> 28.6 -> 23.0 -> 25.2 -> 26.6`
- `200k_coding_r1`: `26.3 -> 22.4 -> 28.2 -> 28.6 -> 23.1 -> 21.5 -> 31.9 -> 19.6 -> 22.8 -> 21.1`
- `200k_coding_r2`: `22.4 -> 24.2 -> 24.2`
- `200k_prose_r0`: `20.5 -> 22.1 -> 27.0 -> 24.2 -> 26.5`
- `200k_prose_r1`: `20.8 -> 21.8 -> 27.4 -> 23.5 -> 24.5 -> 21.1`
- `200k_prose_r2`: `22.8 -> 28.6 -> 27.4 -> 22.7 -> 23.8 -> 27.4 -> 24.5`
- `300k_coding_r0`: `17.2 -> 26.6 -> 23.1 -> 19.1 -> 19.6 -> 22.4 -> 21.1`
- `300k_coding_r1`: `21.1 -> 26.5 -> 27.4 -> 19.9 -> 24.2 -> 22.7 -> 27.4 -> 24.5 -> 20.5 -> 23.8`
- `300k_coding_r2`: `21.5 -> 25.6 -> 24.2 -> 24.2`
- `300k_prose_r0`: `19.9 -> 23.8 -> 24.2 -> 25.6`
- `300k_prose_r1`: `20.9 -> 23.5 -> 21.8`
- `300k_prose_r2`: `21.5 -> 24.2 -> 23.5`
- `512k_coding_r0`: `19.9 -> 16.4 -> 18.2 -> 17.2`
- `512k_coding_r1`: `21.2 -> 16.2 -> 17.7 -> 17.4`
- `512k_coding_r2`: `16.2 -> 20.5 -> 23.0 -> 20.5`
- `512k_prose_r0`: `19.6 -> 18.2 -> 17.2`
- `512k_prose_r1`: `16.4 -> 21.5 -> 16.2 -> 18.8 -> 19.1 -> 16.2 -> 16.9 -> 15.9`
- `512k_prose_r2`: `15.9 -> 15.9 -> 19.6 -> 22.4 -> 17.2 -> 19.6 -> 15.2 -> 17.7 -> 19.1 -> 15.4`

### Caveats

- `prose` wraps (`~119K` unique tokens in repo docs/comments); use `--prose-file` for `1.00`. `coding` is `1.00` throughout.
- `512K` decode drops due to `5,443 MiB` RAM KV leaving `2,458` pinned RAM expert slots (vs `3,995` at `300K`).
- `300k_coding_r1` and `512k_prose_r2` hit `max_output=768` (`finish=length`, `opencode_rc=1`).
- Split run: `200k/*`, `300k/coding/*`, `300k/prose_r0` ran before interruption; remaining 8 ran on identical `b120d91` binary.
- `ram_hits`/`ram_misses` report `0/0` in `v0.1.1` metrics JSONL (buffered page-cache expert tier active).
- Totals: `5.94M` prefill tok, `7,676` decode tok, `~66 min` (`~60 min` prefill, `~6 min` decode).

### Reproduce

```bash
python3 benchmark/run_release.py \
  --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB \
  --contexts 200k,300k,512k \
  --domains coding,prose \
  --repeats 3 \
  --variant xhigh \
  --mtp 1 \
  --kv-mode ram \
  --label v0.1.1
```
