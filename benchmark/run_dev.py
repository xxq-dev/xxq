#!/usr/bin/env python3
"""Tier 1 (DEV ESTIMATE — NOT FOR RELEASE CLAIMS) fast deterministic benchmark.

Uses real tokenized coding and prose slices from the repo (not random repeating loops)
directly against ``xxq-engine --serve`` so hit rates track real-world usage much more
closely than synthetic loops while staying fast and deterministic during development.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib.corpus import (
    CONTEXT_SPECS,
    DEFAULT_RESULTS_DIR,
    REPO_ROOT,
    build_token_ids,
    load_xxq_tokenizer,
    parse_contexts,
)
from lib.metrics import count_lines, read_metrics_jsonl, render_markdown, summarize_bucket
from lib.server import XxqDirectEngine
from lib.stability import SteadyTracker


def main() -> int:
    ap = argparse.ArgumentParser(description="Fast real-corpus DEV ESTIMATE benchmark (not for release claims).")
    ap.add_argument("--model", required=True, help="path to model directory")
    ap.add_argument("--engine", default=str(REPO_ROOT / "build" / "xxq-engine"))
    ap.add_argument("--contexts", default="200k,300k,512k", help="comma-separated list from: 200k,300k,512k")
    ap.add_argument("--domains", default="coding,prose", help="comma-separated list from: coding,prose")
    ap.add_argument("--decode-tokens", type=int, default=512, help="hard max decoded tokens per slice (default 512)")
    ap.add_argument("--min-decode", type=int, default=192, help="minimum decoded tokens before plateau early-stop (default 192)")
    ap.add_argument("--warmup-tokens", type=int, default=32, help="initial decode tokens ignored as ramp-up (default 32)")
    ap.add_argument("--window-tokens", type=int, default=64, help="tokens per stabilization window (default 64)")
    ap.add_argument("--stable-windows", type=int, default=3, help="consecutive agreeing windows required (default 3)")
    ap.add_argument("--spread", type=float, default=0.15, help="max (max-min)/mean spread across stable windows (default 0.15)")
    ap.add_argument("--no-early-stop", action="store_true", help="always decode full --decode-tokens")
    ap.add_argument("--repeats", type=int, default=2, help="distinct offsets per (context, domain)")
    ap.add_argument("--mtp", type=int, default=1, choices=(0, 1))
    ap.add_argument("--kv-mode", default="ram", choices=("auto", "ram", "mmap", "disk"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--experts", type=int, default=0)
    ap.add_argument("--ram-experts", type=int, default=0)
    ap.add_argument("--prose-file", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="results output dir (default /tmp/xxq-bench/results)")
    ap.add_argument("--label", default="dev")
    ap.add_argument("--dry-run", action="store_true", help="tokenize corpora without starting the GPU engine")
    args = ap.parse_args()

    print("=" * 72)
    print("DEV ESTIMATE ONLY — NOT FOR RELEASE CLAIMS (use run_release.py)")
    print("=" * 72, flush=True)

    model_dir = Path(args.model).expanduser().resolve()
    engine_bin = Path(args.engine).expanduser().resolve()
    if not args.dry_run and not engine_bin.is_file():
        raise SystemExit(f"engine binary not found: {engine_bin}")

    contexts = parse_contexts(args.contexts)
    domains = [d.strip().lower() for d in args.domains.split(",") if d.strip()]
    for d in domains:
        if d not in ("coding", "prose"):
            raise SystemExit(f"unknown domain {d!r}; expected coding or prose")

    tok = load_xxq_tokenizer(model_dir)
    if tok is None:
        raise SystemExit("could not load xxq tokenizer (ensure tokenizer.json exists in --model)")

    prose_p = args.prose_file.expanduser().resolve() if args.prose_file else None
    slices: dict[tuple[str, str, int], tuple[list[int], float]] = {}
    for ctx_key in contexts:
        target = CONTEXT_SPECS[ctx_key]["target_tokens"]
        for dom in domains:
            for r in range(args.repeats):
                ids, ur = build_token_ids(dom, target, tok, prose_file=prose_p, offset=r * 17)
                slices[(ctx_key, dom, r)] = (ids, ur)
                warn = " [WARN: wrapped prose]" if ur < 0.99 else ""
                print(f"[dev] slice {ctx_key}/{dom}/r{r}: {len(ids)} tok, unique_ratio={ur:.2f}{warn}", flush=True)

    if args.dry_run:
        print("[dev] dry-run complete (no GPU/engine started)")
        return 0

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out_dir.expanduser().resolve() / f"{ts}-dev-{args.label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = out_dir / "xxq_metrics.jsonl"
    requests_file = out_dir / "requests.jsonl"

    buckets_summary: list[dict[str, Any]] = []
    for ctx_key in contexts:
        max_ctx = CONTEXT_SPECS[ctx_key]["max_context"]
        with XxqDirectEngine(
            engine_bin=engine_bin,
            model_dir=model_dir,
            max_context=max_ctx,
            mtp=args.mtp,
            metrics_file=metrics_file,
            kv_mode=args.kv_mode,
            experts=args.experts,
            ram_experts=args.ram_experts,
        ) as eng:
            for dom in domains:
                dom_rows: list[dict[str, Any]] = []
                for r in range(args.repeats):
                    ids, ur = slices[(ctx_key, dom, r)]
                    before = count_lines(metrics_file)
                    print(f"  -> [{ctx_key}/{dom}/r{r}] decoding (min={args.min_decode}, max={args.decode_tokens}) ...", flush=True)
                    tracker = SteadyTracker(
                        window_tokens=args.window_tokens,
                        warmup_tokens=args.warmup_tokens,
                        min_tokens=args.min_decode,
                        stable_windows=args.stable_windows,
                        max_rel_spread=args.spread,
                    )
                    eng.generate(
                        ids,
                        args.decode_tokens,
                        temperature=args.temperature,
                        cache_prompt=0,
                        tracker=tracker,
                        stop_on_stable=not args.no_early_stop,
                    )
                    st_res = tracker.finalize()
                    new_rows = read_metrics_jsonl(metrics_file, start_line=before)
                    for row in new_rows:
                        row.update({
                            "context": ctx_key,
                            "domain": dom,
                            "repeat": r,
                            "unique_ratio": ur,
                            "steady_tok_s": st_res["steady_tok_s"],
                            "stabilized": st_res["stabilized"],
                            "ramp_curve": st_res["curve_str"],
                        })
                        dom_rows.append(row)
                        with requests_file.open("a", encoding="utf-8") as rf:
                            rf.write(json.dumps(row) + "\n")
                        tag = "STABLE" if st_res["stabilized"] else "CAP"
                        print(
                            f"     pf={row.get('prefill_tok_s', 0):.1f} "
                            f"steady={st_res['steady_tok_s']:.1f} [{tag}] "
                            f"overall={row.get('decode_tok_s', 0):.1f} tok/s "
                            f"hits={row.get('expert_hits', 0)}/{row.get('expert_hits', 0)+row.get('expert_misses', 0)} "
                            f"drafts={row.get('drafts_accepted', 0)}/{row.get('drafts_offered', 0)} "
                            f"curve=({st_res['curve_str']})",
                            flush=True,
                        )
                bs = summarize_bucket(dom_rows)
                bs["context"] = ctx_key
                bs["domain"] = dom
                buckets_summary.append(bs)

    metadata = {
        "tier": "DEV ESTIMATE — NOT FOR RELEASE CLAIMS",
        "engine": str(engine_bin),
        "model": model_dir.name,
        "temperature": args.temperature,
        "decode_tokens": args.decode_tokens,
        "mtp": args.mtp,
        "kv_mode": args.kv_mode,
        "repeats": args.repeats,
    }
    md = render_markdown(f"[DEV ESTIMATE] xxq Benchmark — {args.label}", metadata, buckets_summary)
    (out_dir / "summary.json").write_text(
        json.dumps({"metadata": metadata, "buckets": buckets_summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"[dev] saved results in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
