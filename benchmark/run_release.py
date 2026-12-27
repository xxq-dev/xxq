#!/usr/bin/env python3
"""Tier 2 (OFFICIAL RELEASE) benchmark runner using pinned, isolated OpenCode.

Runs fixed coding and prose prompts through a SHA-256-verified OpenCode release binary
isolated via bubblewrap (bwrap) + private XDG_* dirs + --standalone --archived (zero
Docker overhead, zero pollution of your personal OpenCode config/sessions).

All throughput and cache metrics are read directly from xxq's XXQ_METRICS_FILE JSONL
(never OpenCode's wall-clock time).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib.corpus import (
    CONTEXT_SPECS,
    DEFAULT_CACHE_DIR,
    DEFAULT_RESULTS_DIR,
    REPO_ROOT,
    build_corpus_file,
    load_xxq_tokenizer,
    parse_contexts,
)
from lib.metrics import count_lines, read_metrics_jsonl, render_markdown, summarize_bucket
from lib.opencode import ensure_opencode, probe_opencode_version, run_opencode_isolated
from lib.server import XxqHttpServer, poll_live_metrics
from lib.stability import SteadyTracker


def _load_prompts(domain: str) -> list[dict[str, str]]:
    p = HERE / "prompts" / f"{domain}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Run isolated OpenCode release benchmarks against xxq.")
    ap.add_argument("--model", required=True, help="path to model directory (e.g. ~/models/Qwen4-35B-A3B-EXL3-v3-24GB)")
    ap.add_argument("--contexts", default="200k,300k,512k", help="comma-separated list from: 200k,300k,512k")
    ap.add_argument("--domains", default="coding,prose", help="comma-separated list from: coding,prose")
    ap.add_argument("--repeats", type=int, default=3, help="prompts run per (context, domain) bucket")
    ap.add_argument("--variant", default="xhigh", choices=("default", "none", "low", "high", "xhigh"))
    ap.add_argument("--temperature", default="default", help="float override (e.g. 0) or 'default' (model card)")
    ap.add_argument("--mtp", type=int, default=1, choices=(0, 1))
    ap.add_argument("--kv-mode", default="ram", choices=("auto", "ram", "mmap", "disk"))
    ap.add_argument("--experts", type=int, default=0)
    ap.add_argument("--ram-experts", type=int, default=0)
    ap.add_argument("--vision", action="store_true", default=False)
    ap.add_argument("--max-output", type=int, default=768, help="hard token cap per prompt (gives room for ramp-up + plateau; default 768)")
    ap.add_argument("--min-decode", type=int, default=192, help="minimum decoded tokens before plateau early-stop (default 192)")
    ap.add_argument("--warmup-tokens", type=int, default=32, help="initial decode tokens ignored as cold ramp-up (default 32)")
    ap.add_argument("--window-tokens", type=int, default=64, help="tokens per stabilization window (default 64)")
    ap.add_argument("--stable-windows", type=int, default=3, help="consecutive agreeing windows required for plateau (default 3)")
    ap.add_argument("--spread", type=float, default=0.15, help="max (max-min)/mean spread across stable windows (default 0.15)")
    ap.add_argument("--no-early-stop", action="store_true", help="wait for full --max-output instead of stopping at plateau")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="temp cache dir (default /tmp/xxq-bench/cache)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="results output dir (default /tmp/xxq-bench/results)")
    ap.add_argument("--port", type=int, default=18097, help="isolated port (avoids default 8097)")
    ap.add_argument("--prose-file", type=Path, default=None, help="optional local .txt/.md prose corpus for 100%% unique 512K prose")
    ap.add_argument("--isolation", default="auto", choices=("auto", "bwrap", "env"))
    ap.add_argument("--timeout", type=int, default=1800, help="per-prompt timeout in seconds")
    ap.add_argument("--label", default="release", help="label appended to result folder name")
    ap.add_argument("--keep-sandbox", action="store_true", help="keep temporary sandbox dirs for debugging")
    ap.add_argument("--dry-run", action="store_true", help="verify OpenCode pin/isolation and build corpora without starting xxq")
    args = ap.parse_args()

    model_dir = Path(args.model).expanduser().resolve()
    if not model_dir.is_dir():
        raise SystemExit(f"model directory not found: {model_dir}")

    contexts = parse_contexts(args.contexts)
    domains = [d.strip().lower() for d in args.domains.split(",") if d.strip()]
    for d in domains:
        if d not in ("coding", "prose"):
            raise SystemExit(f"unknown domain {d!r}; expected coding or prose")
    temp_val: float | None = None if args.temperature == "default" else float(args.temperature)

    cache_dir = args.cache_dir.expanduser().resolve()
    pin_path = HERE / "opencode_pin.json"
    opencode_bin, pin = ensure_opencode(pin_path, cache_dir)
    iso_mode, oc_ver = probe_opencode_version(opencode_bin, cache_dir / "probe_sandbox", args.isolation)
    print(f"[bench] opencode={oc_ver} (pin {pin['version']}) isolation={iso_mode}", flush=True)

    tok = load_xxq_tokenizer(model_dir)
    if tok is None:
        print("[bench] warn: xxq tokenizer cache not found; using char-based token estimates for corpus sizing", flush=True)

    # Pre-build deterministic real corpora once per (context, domain).
    corpora: dict[tuple[str, str], dict[str, Any]] = {}
    for ctx_key in contexts:
        spec = CONTEXT_SPECS[ctx_key]
        for dom in domains:
            cpath = cache_dir / "corpora" / f"{dom}_{ctx_key}.txt"
            meta = build_corpus_file(
                dom,
                spec["target_tokens"],
                cpath,
                tok=tok,
                prose_file=args.prose_file.expanduser().resolve() if args.prose_file else None,
            )
            corpora[(ctx_key, dom)] = meta
            warn = "  [WARN: wraps repo prose — pass --prose-file for 100% unique]" if meta["unique_ratio"] < 0.99 else ""
            print(
                f"[bench] corpus {ctx_key}/{dom}: ~{meta['tokens']} tok, {meta['bytes']/1e6:.2f} MB, "
                f"unique_ratio={meta['unique_ratio']:.2f}{warn}",
                flush=True,
            )

    if args.dry_run:
        print("[bench] dry-run complete (no GPU/server started)")
        return 0

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out_dir.expanduser().resolve() / f"{ts}-release-{args.label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = out_dir / "xxq_metrics.jsonl"
    requests_file = out_dir / "requests.jsonl"
    server_log = out_dir / "server.log"

    all_rows: list[dict[str, Any]] = []
    buckets_summary: list[dict[str, Any]] = []

    for ctx_key in contexts:
        max_ctx = CONTEXT_SPECS[ctx_key]["max_context"]
        print(f"\n=== Context {ctx_key} (max_context={max_ctx}, mtp={args.mtp}, kv={args.kv_mode}) ===", flush=True)
        with XxqHttpServer(
            model_dir=model_dir,
            max_context=max_ctx,
            port=args.port,
            mtp=args.mtp,
            metrics_file=metrics_file,
            log_file=server_log,
            kv_mode=args.kv_mode,
            experts=args.experts,
            ram_experts=args.ram_experts,
            vision=args.vision,
            warmup=False,
        ):
            for dom in domains:
                prompts = _load_prompts(dom)
                cmeta = corpora[(ctx_key, dom)]
                cpath = Path(cmeta["path"])
                dom_rows: list[dict[str, Any]] = []
                for r in range(args.repeats):
                    pitem = prompts[r % len(prompts)]
                    run_id = f"{ctx_key}_{dom}_r{r}_{pitem['id']}"
                    sandbox_root = cache_dir / "sandboxes" / f"{ts}_{run_id}"
                    before = count_lines(metrics_file)
                    print(f"  -> [{run_id}] running isolated opencode ...", flush=True)
                    stop_ev = threading.Event()
                    done_ev = threading.Event()
                    def _new_tracker() -> SteadyTracker:
                        return SteadyTracker(
                            window_tokens=args.window_tokens,
                            warmup_tokens=args.warmup_tokens,
                            min_tokens=args.min_decode,
                            stable_windows=args.stable_windows,
                            max_rel_spread=args.spread,
                        )

                    tracker_box: list[SteadyTracker] = [_new_tracker()]
                    primary_snap: list[dict[str, Any] | None] = [None]
                    stopped_extra: list[bool] = [False]

                    def _poll_live() -> None:
                        last_gen = 0
                        was_gen = False
                        while not done_ev.is_set():
                            live = poll_live_metrics(args.port)
                            if live is not None:
                                st = str(live.get("state") or "")
                                gen = int(live.get("generated") or 0)
                                if st == "generating" and gen > 0:
                                    if gen < last_gen:
                                        if primary_snap[0] is None:
                                            primary_snap[0] = tracker_box[0].finalize()
                                        tracker_box[0] = _new_tracker()
                                    was_gen = True
                                    last_gen = gen
                                    if tracker_box[0].update(gen, time.monotonic()) and not args.no_early_stop:
                                        primary_snap[0] = tracker_box[0].finalize()
                                        stop_ev.set()
                                elif was_gen and st == "reading":
                                    # Stop OpenCode if it launches a follow-up / continuation turn
                                    # (e.g. after finish=length) once the primary request finished.
                                    if primary_snap[0] is None:
                                        primary_snap[0] = tracker_box[0].finalize()
                                    if count_lines(metrics_file) > before:
                                        stopped_extra[0] = True
                                        stop_ev.set()
                                        return
                                    tracker_box[0] = _new_tracker()
                                    was_gen = False
                                    last_gen = 0
                            done_ev.wait(0.4)

                    poller = threading.Thread(target=_poll_live, daemon=True)
                    poller.start()
                    try:
                        res = run_opencode_isolated(
                            opencode_bin=opencode_bin,
                            sandbox_root=sandbox_root,
                            port=args.port,
                            max_context=max_ctx,
                            max_output=args.max_output,
                            variant=args.variant,
                            corpus_file=cpath,
                            prompt=pitem["prompt"],
                            title=f"xxq-bench-{run_id}",
                            temperature=temp_val,
                            isolation=args.isolation,
                            timeout_s=args.timeout,
                            keep_sandbox=args.keep_sandbox,
                            stop_event=stop_ev,
                        )
                    finally:
                        done_ev.set()
                        poller.join(timeout=2)
                    st_res = primary_snap[0] if primary_snap[0] is not None else tracker_box[0].finalize()
                    # Allow xxq a moment to flush the primary metrics row after early cancel.
                    if res["stopped_early"] and count_lines(metrics_file) == before:
                        for _ in range(15):
                            if count_lines(metrics_file) > before:
                                break
                            time.sleep(0.2)
                    new_rows = read_metrics_jsonl(metrics_file, start_line=before)
                    primary_idx: int | None = None
                    if new_rows:
                        # Prefer a full-context primary turn (never a tiny side/continuation call).
                        candidates = [
                            i for i, row in enumerate(new_rows)
                            if int(row.get("prefill_tokens", 0)) >= 50_000 and int(row.get("decode_tokens", 0)) >= 128
                        ]
                        if candidates:
                            primary_idx = candidates[0]
                        else:
                            primary_idx = max(
                                range(len(new_rows)),
                                key=lambda i: (int(new_rows[i].get("prefill_tokens", 0)), int(new_rows[i].get("decode_tokens", 0))),
                            )
                    if len(new_rows) > 1:
                        print(
                            f"     [WARN] expected 1 request, got {len(new_rows)}; "
                            f"keeping req[{primary_idx}] as primary and excluding {len(new_rows) - 1} extra row(s)",
                            flush=True,
                        )
                    primary_row: dict[str, Any] | None = None
                    for idx, row in enumerate(new_rows):
                        is_primary = (idx == primary_idx)
                        row.update({
                            "context": ctx_key,
                            "domain": dom,
                            "prompt_id": pitem["id"],
                            "repeat": r,
                            "req_in_session": idx,
                            "role": "primary" if is_primary else "extra",
                            "excluded": not is_primary,
                            "excluded_reason": "" if is_primary else "unexpected_extra_request",
                            "opencode_rc": res["returncode"],
                            "stopped_early": res["stopped_early"],
                            "stopped_extra_turn": stopped_extra[0],
                            "opencode_wall_s": res["wall_s"],
                            "unique_ratio": cmeta["unique_ratio"],
                        })
                        if is_primary and st_res["window_count"] > 0:
                            row["steady_tok_s"] = st_res["steady_tok_s"]
                            row["stabilized"] = st_res["stabilized"]
                            row["ramp_curve"] = st_res["curve_str"]
                        if is_primary:
                            primary_row = row
                        dom_rows.append(row)
                        all_rows.append(row)
                        with requests_file.open("a", encoding="utf-8") as rf:
                            rf.write(json.dumps(row) + "\n")
                    if res["returncode"] != 0 and not res["stopped_early"] and res["stderr"].strip():
                        (out_dir / f"{run_id}.stderr.log").write_text(res["stderr"], encoding="utf-8")
                    tag = "STABLE" if st_res["stabilized"] else "CAP"
                    print(
                        f"     rc={res['returncode']} early={res['stopped_early']} extra_stopped={stopped_extra[0]} "
                        f"wall={res['wall_s']:.1f}s reqs={len(new_rows)} "
                        + (
                            f"finish={primary_row.get('finish', '?')} "
                            f"steady={st_res['steady_tok_s']:.1f} [{tag}] "
                            f"overall={primary_row.get('decode_tok_s', 0):.1f} "
                            f"pf={primary_row.get('prefill_tok_s', 0):.1f} tok/s "
                            f"curve=({st_res['curve_str']})"
                            if primary_row is not None else "NO METRICS"
                        ),
                        flush=True,
                    )
                bs = summarize_bucket(dom_rows)
                bs["context"] = ctx_key
                bs["domain"] = dom
                bs["unique_ratio"] = cmeta["unique_ratio"]
                buckets_summary.append(bs)

    xxq_ver = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    total_excluded = sum(int(b.get("excluded_requests", 0)) for b in buckets_summary)
    metadata = {
        "tier": "RELEASE (isolated pinned OpenCode)",
        "xxq_version": xxq_ver,
        "opencode_pin": f"{pin['version']} ({oc_ver})",
        "isolation": iso_mode,
        "model": model_dir.name,
        "variant": args.variant,
        "temperature": args.temperature,
        "mtp": args.mtp,
        "kv_mode": args.kv_mode,
        "repeats": args.repeats,
        "max_output": args.max_output,
        "excluded_requests": total_excluded,
    }
    md = render_markdown(f"xxq Release Benchmark — {args.label}", metadata, buckets_summary)
    (out_dir / "summary.json").write_text(
        json.dumps({"metadata": metadata, "buckets": buckets_summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"[bench] saved results in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
