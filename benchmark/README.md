# xxq Benchmark Suite

Two-tier benchmarking built strictly on Python 3.10+ stdlib (no Docker, no pip dependencies).
Focuses exclusively on **200K**, **300K**, and **512K** context with real coding and prose text.

## Tiers

| Tier | Script | Purpose | Publish in README / Releases? |
|---|---|---|---|
| **Tier 2 — Release** | `benchmark/run_release.py` | Runs a **pinned, SHA-256-verified OpenCode release binary** inside low-overhead `bwrap` + private `XDG_*` isolation (`--standalone --archived`) against `xxq serve`. Reads exact engine timings from `XXQ_METRICS_FILE`. | **Yes** (only source of truth) |
| **Tier 1 — Dev Estimate** | `benchmark/run_dev.py` | Fast, deterministic direct-engine (`xxq-engine --serve`) replay of real tokenized coding/prose slices (`128` decoded tokens by default, never random repeating loops). | **No** (estimate only) |

## Layout

```text
benchmark/
  opencode_pin.json    # Pinned OpenCode release version, URL, exact size & SHA-256
  prompts/
    coding.json        # Fixed coding / perf / bug-audit prompts
    prose.json         # Fixed technical prose prompts
  lib/
    corpus.py          # Real coding + prose corpus builder (uses xxq's own tokenizer)
    opencode.py        # Safe downloader/verifier + bwrap/XDG isolated OpenCode runner
    metrics.py         # XXQ_METRICS_FILE JSONL reader, median/p10/p90 stats, Markdown report
    server.py          # xxq HTTP server & direct engine lifecycle helpers
  run_release.py       # Official release benchmark (default --max-output 768)
  run_dev.py           # Fast dev estimate
```
All runtime state (pinned OpenCode binary, generated corpora, throwaway sandboxes, server logs, and results) lives under **`/tmp/xxq-bench/`** by default (`--cache-dir` / `--out-dir` to override) — nothing is written into the repo.

## Isolation (no Docker overhead)

When `bubblewrap` (`bwrap`) is installed (`--isolation auto`, default), `run_release.py` runs OpenCode with:
- `--unshare-pid --unshare-ipc --unshare-uts --die-with-parent --new-session`
- `--clearenv` (no leaked API keys or host environment variables)
- read-only system dirs (`/usr`, `/bin`, `/sbin`, `/lib`, `/lib64`, `/etc`)
- fresh tmpfs `/tmp` and `/home` with only the sandbox `home/`, pinned `opencode` binary, and throwaway `/work` bind-mounted (your real `~/.config/opencode`, `~/.local/share/opencode`, and repos are completely invisible)
- `--standalone --archived --title xxq-bench-<run_id>` so it never attaches to or pollutes your background OpenCode service/session list and skips OpenCode's automatic session-title request (which would otherwise double-prefill the full attached file)
- `permissions` allowing read-only inspection (`read`, `glob`, `grep`) and denying `shell`, `edit`, `webfetch`, `websearch`, and `subagent`
- `--max-output 768` (sets both `limit.output` and `body.max_tokens`) plus **adaptive plateau early-stop** (`lib/stability.py`): ignores the initial cold ramp-up (`--warmup-tokens 32`), tracks live `tok/s` windows (`--window-tokens 64`) via `GET /metrics` (or exact `T <id>` timestamps in `run_dev.py`), and stops cleanly once `3` consecutive windows past `--min-decode 192` agree within `--spread 0.15` (15%). Any unexpected follow-up/continuation turn (e.g. OpenCode retrying after `finish=length`) is stopped immediately and excluded from all `summary.json` / `report.md` aggregates (still logged in `requests.jsonl` with `role: "extra"`). Reports both **`Steady tok/s`** (stabilized plateau) and **`Overall tok/s`** (full turn incl. ramp-up, filtering short `<128`-tok side requests), plus the ramp curve; cold prefill stats filter `prefill_tokens >= 50000` so cached-prefix follow-ups don't skew prefill throughput. Pass `--no-early-stop` to always decode to `--max-output`.

Only loopback networking remains shared so OpenCode can reach `http://127.0.0.1:<port>/v1` (default `--port 18097` to avoid colliding with a running server on `8097`).

If `bwrap` is unavailable (or `--isolation env` is passed), it falls back to private `HOME` / `XDG_*` / `OPENCODE_CONFIG` / `OPENCODE_DB` directories.

## Usage

### Verify isolation & corpora (no GPU needed)
```bash
python3 benchmark/run_release.py --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB --dry-run
python3 benchmark/run_dev.py --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB --dry-run
```

### Run official release benchmark
```bash
python3 benchmark/run_release.py \
  --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB \
  --contexts 200k,300k,512k \
  --domains coding,prose \
  --repeats 3 \
  --variant xhigh \
  --label v0.1.2
```
Pass `--temperature 0` if you also want a greedy/MTP comparison alongside OpenCode's default `temp=1.0` thinking mode.

### Run fast dev estimate
```bash
python3 benchmark/run_dev.py \
  --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB \
  --contexts 200k \
  --domains coding,prose \
  --decode-tokens 128 \
  --label my-change
```

## Notes on prose corpus uniqueness

- **Coding corpora** are packed from unique repo source files (~1.7M tokens available, `unique_ratio = 1.00` even at 512K).
- **Prose corpora** extracted from repo docs/comments/docstrings total ~119K unique tokens, so at 200K–512K the builder wraps and prints a warning (`unique_ratio < 1.0`). Pass `--prose-file /path/to/large-prose.txt` (e.g., public-domain books or long technical docs) for 100% unique 512K prose.

## Updating the OpenCode pin

Update `benchmark/opencode_pin.json` (`version`, `url`, `size_bytes`, `sha256` from `anomalyco/opencode` GitHub releases). Only bump the pin intentionally between release benchmarks so cross-version comparisons stay apples-to-apples.
