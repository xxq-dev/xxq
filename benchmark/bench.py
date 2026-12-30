#!/usr/bin/env python3
"""xxq benchmark: real HTTP server, real prompts, simple table out.

Examples:
  python3 benchmark/bench.py --model ~/Projects/models/Qwen4-35B-A3B-EXL3-v3-24GB
  python3 benchmark/bench.py --model DIR --profile quick          # ~2 min smoke
  python3 benchmark/bench.py --model DIR --contexts 32k,100k,200k --domains coding
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import mimetypes
import sys
import time
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib.corpus import DEFAULT_TMP_ROOT, REPO_ROOT, build_corpus, load_tokenizer, parse_contexts
from lib.server import (XxqServer, collect_hardware, get_json, metric_lines, post_json,
                        read_metrics, summarize)

PROFILES = {
    "quick": {"contexts": "4k,32k", "domains": "coding,prose", "repeats": 1},
    "standard": {"contexts": "4k,32k,128k,200k", "domains": "coding,prose", "repeats": 1},
    "full": {"contexts": "4k,32k,128k,200k,300k,512k", "domains": "coding,prose", "repeats": 1},
}


def parse_context_tokens(spec: str) -> list[int]:
    out = []
    for raw in parse_contexts(spec):
        out.append(int(raw[:-1]) * 1000 if raw.endswith("k") else int(raw))
    return out


def load_prompts(domain: str) -> list[dict]:
    data = json.loads((HERE / "prompts" / f"{domain}.json").read_text(encoding="utf-8"))
    return data


def engine_log_info(log_file: Path) -> dict:
    info = {}
    try:
        text = log_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return info
    for line in text.splitlines():
        if "auto expert cache slots=" in line:
            try:
                info["vram_expert_slots"] = int(line.split("auto expert cache slots=")[1].split()[0])
            except Exception:
                pass
        if "auto RAM expert cache slots=" in line:
            try:
                info["ram_expert_slots"] = int(line.split("auto RAM expert cache slots=")[1].split()[0])
            except Exception:
                pass
        if "engine ready:" in line:
            info["engine_ready"] = line.strip()
    return info


def hardware_md(hw: dict) -> list[str]:
    gpu = hw.get("gpu", "unknown")
    vram = f"{hw.get('vram_mib', 0)} MiB" if hw.get("vram_mib") else "?"
    ram = f"{hw.get('ram_mib', 0)} MiB" if hw.get("ram_mib") else "?"
    return [
        f"- **GPU:** {gpu} ({vram} VRAM, driver {hw.get('driver', '?')}, "
        f"max SM {hw.get('gpu_max_sm_mhz', '?')} MHz, power limit {hw.get('gpu_power_limit_w', '?')} W)",
        f"- **CPU:** {hw.get('cpu', '?')} ({hw.get('cpu_threads', '?')} threads)",
        f"- **RAM:** {ram}",
        f"- **OS / CUDA:** {hw.get('os', '?')} / {hw.get('cuda', '?') or '?'}",
    ]


def render_md(title: str, meta: dict, hw: dict, buckets: list[dict]) -> str:
    lines = [f"# {title}", ""]
    lines += hardware_md(hw)
    lines.append(f"- **xxq:** {hw.get('xxq_version', '?')} ({hw.get('commit', '?')}"
                 f"{' dirty' if hw.get('dirty') else ''})")
    vision = "on" if meta.get("vision") else "off"
    lines.append(f"- **Model:** `{meta['model']}` · forecaster `{Path(meta['forecaster']).name if meta.get('forecaster') else 'off'}` · "
                 f"MTP `{meta['mtp']}` · decode cap `{meta['decode_tokens']}` tok · greedy · vision `{vision}`")
    lines.append("")
    lines.append("| Max ctx | Domain | Prompt tok | Prefill tok/s | Decode tok/s | TTFT s | Wall s | VRAM hit | Draft accept |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for b in buckets:
        s = b["summary"]
        lines.append(
            f"| {b['context']} | {b['domain']} | {s['prompt_tokens'] // max(1, s['requests']):,} | "
            f"**{s['prefill_med']:.0f}** | **{s['decode_med']:.1f}** | {s['ttft_med']:.1f} | "
            f"{s['wall_med']:.1f} | {s['vram_hit_pct']:.1f}% | {s['draft_accept_pct']:.0f}% |")
    lines += [
        "",
        "Every row is one real `/v1/chat/completions` request through `xxq serve` with temperature 0. "
        "Prefill and decode tok/s are the engine's own timings (`XXQ_METRICS_FILE`); TTFT and Wall include "
        "tokenization/HTTP. Each `Max ctx` row restarts the server with that `--max-context`, so KV and "
        "expert-cache sizing reflect that context exactly.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Accurate, simple xxq benchmark through the real HTTP server.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--profile", default="standard", choices=tuple(PROFILES))
    ap.add_argument("--contexts", default="", help="override: comma list e.g. 4k,32k,100k,200k")
    ap.add_argument("--domains", default="")
    ap.add_argument("--repeats", type=int, default=0)
    ap.add_argument("--decode-tokens", type=int, default=192, help="max_tokens per measured request")
    ap.add_argument("--mtp", type=int, default=0, help="greedy MTP draft width (default 0 = off)")
    ap.add_argument("--forecaster", default="")
    ap.add_argument("--vision", action="store_true",
                    help="enable vision (auto-detects colocated mmproj next to a GGUF model)")
    ap.add_argument("--vision-path", default="",
                    help="explicit mmproj GGUF path; implies --vision")
    ap.add_argument("--image", type=Path, default=None,
                    help="also run one image request per context using this image (implies --vision)")
    ap.add_argument("--dflash2", default="")
    ap.add_argument("--draft-w", type=int, default=0)
    ap.add_argument("--experts", type=int, default=0)
    ap.add_argument("--ram-experts", type=int, default=0)
    ap.add_argument("--kv-fp16", action="store_true")
    ap.add_argument("--prose-file", type=Path, default=None)
    ap.add_argument("--port", type=int, default=18097)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TMP_ROOT / "results")
    ap.add_argument("--label", default="bench")
    ap.add_argument("--dry-run", action="store_true", help="build corpora/tokenizer only; no GPU")
    ap.add_argument("--json", action="store_true", help="also print JSON summary to stdout")
    args = ap.parse_args()

    prof = PROFILES[args.profile]
    contexts = parse_context_tokens(args.contexts or prof["contexts"])
    domains = [d.strip().lower() for d in (args.domains or prof["domains"]).split(",") if d.strip()]
    repeats = args.repeats or prof["repeats"]
    for d in domains:
        if d not in ("coding", "prose"):
            raise SystemExit(f"unknown domain {d!r}; expected coding or prose")
    model_dir = Path(args.model).expanduser().resolve()
    if not model_dir.is_dir():
        raise SystemExit(f"model directory not found: {model_dir}")
    vision_on = bool(args.vision or args.vision_path or args.image)
    vision_path = str(Path(args.vision_path).expanduser().resolve()) if args.vision_path else ""
    image_path = args.image.expanduser().resolve() if args.image else None
    if image_path is not None and not image_path.is_file():
        raise SystemExit(f"image not found: {image_path}")
    image_b64 = ""
    image_mime = ""
    if image_path is not None:
        image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        image_mime = mimetypes.guess_type(image_path.name)[0] or "image/png"
    hw = collect_hardware()
    tok = load_tokenizer(model_dir)
    if tok is None:
        print("warn: tokenizer not found; corpora sized by character estimate", file=sys.stderr)

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out_dir.expanduser().resolve() / f"{ts}-{args.label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_rows: list[dict] = []
    buckets: list[dict] = []
    seen_corpora: dict[tuple[int, str, int], dict] = {}

    print("=" * 78)
    print(f"xxq benchmark · {hw.get('gpu', '?')} {hw.get('vram_mib', '?')} MiB · {hw.get('ram_mib', '?')} MiB RAM")
    print(f"profile={args.profile} contexts={contexts} domains={domains} repeats={repeats} "
          f"decode={args.decode_tokens} mtp={args.mtp} vision={int(vision_on)}")
    print("=" * 78, flush=True)

    if args.dry_run:
        for max_ctx in contexts:
            ctx_label = f"{max_ctx // 1000}k" if max_ctx % 1000 == 0 and max_ctx >= 4000 else str(max_ctx)
            margin = max(args.decode_tokens + 1024, min(8192, max_ctx // 20))
            target = max_ctx - margin
            for dom in domains:
                c = build_corpus(dom, target, tok, prose_file=args.prose_file, offset=0)
                print(f"[dry-run] {ctx_label}/{dom}: ~{c['tokens']} tok, unique={c['unique_ratio']:.2f}, "
                      f"max_context={max_ctx}")
        return 0

    for max_ctx in contexts:
        ctx_label = f"{max_ctx // 1000}k" if max_ctx % 1000 == 0 and max_ctx >= 4000 else str(max_ctx)
        metrics_file = out_dir / f"metrics-{ctx_label}.jsonl"
        log_file = out_dir / f"server-{ctx_label}.log"
        if metrics_file.exists():
            metrics_file.unlink()
        margin = max(args.decode_tokens + 1024, min(8192, max_ctx // 20))
        target = max_ctx - margin
        with XxqServer(model_dir=model_dir, max_context=max_ctx, port=args.port, mtp=args.mtp,
                       kv_fp16=args.kv_fp16, forecaster=args.forecaster, dflash2=args.dflash2,
                       draft_w=args.draft_w, experts=args.experts, ram_experts=args.ram_experts,
                       vision=vision_on, vision_path=vision_path,
                       warmup=True, log_file=log_file, metrics_file=metrics_file) as srv:
            info = engine_log_info(log_file)
            print(f"\n[{ctx_label}] server ready in {srv.startup_s:.1f}s "
                  f"(VRAM slots {info.get('vram_expert_slots', '?')}, RAM slots {info.get('ram_expert_slots', '?')})",
                  flush=True)
            # Unmeasured warm API request (settles page cache / tokenizer / chat template).
            try:
                warm_text = build_corpus("coding", min(512, max(64, target // 8)), tok, offset=3)["text"]
                post_json(args.port, "/v1/chat/completions", {
                    "model": "qwen4-35b-a3b-xxq",
                    "messages": [{"role": "user", "content": warm_text}],
                    "max_tokens": 8, "temperature": 0,
                }, timeout=args.timeout)
            except Exception as exc:
                print(f"  warn: warm request failed: {exc}", file=sys.stderr)
            for dom in domains:
                prompts = load_prompts(dom)
                for r in range(repeats):
                    key = (max_ctx, dom, r)
                    if key not in seen_corpora:
                        meta = build_corpus(dom, target, tok, prose_file=args.prose_file, offset=r * 37)
                        seen_corpora[key] = meta
                        if meta["unique_ratio"] < 0.99:
                            print(f"  note: {ctx_label}/{dom} prose unique_ratio={meta['unique_ratio']:.2f} "
                                  f"(pass --prose-file for fully unique text)", flush=True)
                    corpus = seen_corpora[key]
                    pitem = prompts[r % len(prompts)]
                    nonce = f"[xxq-bench {ctx_label}/{dom}/r{r} {dt.datetime.now().strftime('%H%M%S%f')}]\n"
                    user_text = f"{nonce}{corpus['text']}\n\nTask:\n{pitem['prompt']}"
                    before = metric_lines(metrics_file)
                    t0 = time.monotonic()
                    print(f"  -> {ctx_label}/{dom} r{r} ({pitem['id']}, ~{corpus['tokens']} tok) ...",
                          flush=True)
                    try:
                        resp = post_json(args.port, "/v1/chat/completions", {
                            "model": "qwen4-35b-a3b-xxq",
                            "messages": [{"role": "user", "content": user_text}],
                            "max_tokens": args.decode_tokens,
                            "temperature": 0,
                        }, timeout=args.timeout)
                    except urllib.error.HTTPError as exc:
                        body = exc.read().decode("utf-8", "replace")[:500]
                        raise SystemExit(f"request failed HTTP {exc.code}: {body}")
                    wall_ms = (time.monotonic() - t0) * 1000.0
                    new_rows = read_metrics(metrics_file, before)
                    if not new_rows:
                        raise SystemExit("engine metrics row missing (check server log)")
                    row = new_rows[-1]
                    row.update({"context": ctx_label, "max_context": max_ctx, "domain": dom,
                                "repeat": r, "wall_ms": round(wall_ms, 1),
                                "unique_ratio": corpus["unique_ratio"],
                                "reply_preview": str(resp.get("choices", [{}])[0].get("message", {}).get("content", ""))[:120]})
                    json_rows.append(row)
                    print(f"     prefill {row['prefill_tok_s']:.0f} tok/s · decode {row['decode_tok_s']:.1f} tok/s "
                          f"· TTFT {row['ttft_ms'] / 1000:.1f}s · wall {wall_ms / 1000:.1f}s "
                          f"· draft {row.get('drafts_accepted', 0)}/{row.get('drafts_offered', 0)}", flush=True)

            if image_path is not None:
                before = metric_lines(metrics_file)
                t0 = time.monotonic()
                print(f"  -> {ctx_label}/image r0 ({image_path.name}) ...", flush=True)
                try:
                    resp = post_json(args.port, "/v1/chat/completions", {
                        "model": "qwen4-35b-a3b-xxq",
                        "messages": [{"role": "user", "content": [
                            {"type": "image_url", "image_url": {
                                "url": f"data:{image_mime};base64,{image_b64}"}},
                            {"type": "text", "text": "Describe the image in one short sentence."},
                        ]}],
                        "max_tokens": args.decode_tokens,
                        "temperature": 0,
                    }, timeout=args.timeout)
                except urllib.error.HTTPError as exc:
                    body = exc.read().decode("utf-8", "replace")[:500]
                    raise SystemExit(f"image request failed HTTP {exc.code}: {body}")
                wall_ms = (time.monotonic() - t0) * 1000.0
                new_rows = read_metrics(metrics_file, before)
                if not new_rows:
                    raise SystemExit("engine metrics row missing for image request (check server log)")
                row = new_rows[-1]
                row.update({"context": ctx_label, "max_context": max_ctx, "domain": "image",
                            "repeat": 0, "wall_ms": round(wall_ms, 1), "unique_ratio": 1.0,
                            "reply_preview": str(resp.get("choices", [{}])[0].get("message", {}).get("content", ""))[:120]})
                json_rows.append(row)
                print(f"     prefill {row['prefill_tok_s']:.1f} tok/s · decode {row['decode_tok_s']:.1f} tok/s "
                      f"· TTFT {row['ttft_ms'] / 1000:.1f}s · wall {wall_ms / 1000:.1f}s "
                      f"· prompt {row.get('prompt_tokens', '?')} tok", flush=True)

        for dom in domains:
            rows = [x for x in json_rows if x["max_context"] == max_ctx and x["domain"] == dom]
            if rows:
                buckets.append({"context": ctx_label, "max_context": max_ctx, "domain": dom,
                                "summary": summarize(rows), "rows": rows,
                                "engine": engine_log_info(log_file)})
        if image_path is not None:
            rows = [x for x in json_rows if x["max_context"] == max_ctx and x["domain"] == "image"]
            if rows:
                buckets.append({"context": ctx_label, "max_context": max_ctx, "domain": "image",
                                "summary": summarize(rows), "rows": rows,
                                "engine": engine_log_info(log_file)})

    if True:
        meta = {
            "hardware": hw, "model": model_dir.name, "model_path": str(model_dir),
            "profile": args.profile, "mtp": args.mtp, "forecaster": args.forecaster,
            "vision": vision_on, "vision_path": vision_path,
            "image": str(image_path) if image_path else "",
            "decode_tokens": args.decode_tokens, "output_dir": str(out_dir),
        }
        md = render_md(f"xxq Benchmark — {args.label}", meta, hw, buckets)
        (out_dir / "summary.md").write_text(md + "\n", encoding="utf-8")
        (out_dir / "summary.json").write_text(
            json.dumps({"metadata": meta, "buckets": buckets, "rows": json_rows}, indent=2) + "\n",
            encoding="utf-8")
        print("\n" + md)
        print(f"Saved: {out_dir / 'summary.md'} and summary.json")
        if args.json:
            print(json.dumps({"metadata": meta, "buckets": buckets}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
