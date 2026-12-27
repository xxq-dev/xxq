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
from lib.server import XxqHttpServer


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
    ap.add_argument("--max-output", type=int, default=512, help="cap decoded tokens per prompt so runs finish fast and cleanly (default 512)")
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
                    res = run_opencode_isolated(
                        opencode_bin=opencode_bin,
                        sandbox_root=sandbox_root,
                        port=args.port,
                        max_context=max_ctx,
                        max_output=args.max_output,
                        variant=args.variant,
                        corpus_file=cpath,
                        prompt=pitem["prompt"],
                        temperature=temp_val,
                        isolation=args.isolation,
                        timeout_s=args.timeout,
                        keep_sandbox=args.keep_sandbox,
                    )
                    new_rows = read_metrics_jsonl(metrics_file, start_line=before)
                    for idx, row in enumerate(new_rows):
                        row.update({
                            "context": ctx_key,
                            "domain": dom,
                            "prompt_id": pitem["id"],
                            "repeat": r,
                            "req_in_session": idx,
                            "opencode_rc": res["returncode"],
                            "opencode_wall_s": res["wall_s"],
                            "unique_ratio": cmeta["unique_ratio"],
                        })
                        dom_rows.append(row)
                        all_rows.append(row)
                        with requests_file.open("a", encoding="utf-8") as rf:
                            rf.write(json.dumps(row) + "\n")
                    if res["returncode"] != 0:
                        (out_dir / f"{run_id}.stderr.log").write_text(res["stderr"], encoding="utf-8")
                    print(
                        f"     rc={res['returncode']} wall={res['wall_s']:.1f}s "
                        f"engine_reqs={len(new_rows)} "
                        + (
                            f"last_dec={new_rows[-1].get('decode_tok_s', 0):.1f} tok/s "
                            f"last_pf={new_rows[-1].get('prefill_tok_s', 0):.1f} tok/s"
                            if new_rows else "NO METRICS"
                        ),
                        flush=True,
                    )
                bs = summarize_bucket(dom_rows)
                bs["context"] = ctx_key
                bs["domain"] = dom
                bs["unique_ratio"] = cmeta["unique_ratio"]
                buckets_summary.append(bs)

    xxq_ver = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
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
