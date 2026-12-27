"""Metrics reader (XXQ_METRICS_FILE JSONL + stderr fallback) and statistical summaries."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

_DETAIL_RE = re.compile(
    r"request detail:\s*finish=(?P<finish>\S+)\s+new_prompt=(?P<prefill_tokens>\d+)\s+"
    r"reused=(?P<cached_tokens>\d+)\s+prefill_ms=(?P<prefill_ms>[\d.]+)\s+"
    r"prefill_tok_s=(?P<prefill_tok_s>[\d.]+)\s+ttft_ms=(?P<ttft_ms>[\d.]+)\s+"
    r"decode_tokens=(?P<decode_tokens>\d+)\s+decode_ms=(?P<decode_ms>[\d.]+)\s+"
    r"decode_tok_s=(?P<decode_tok_s>[\d.]+)\s+vram_hits=(?P<expert_hits>\d+)\s+"
    r"vram_misses=(?P<expert_misses>\d+)\s+ram_hits=(?P<ram_hits>\d+)\s+"
    r"ram_misses=(?P<ram_misses>\d+)\s+hit_pct=[\d.]+\s+"
    r"spec_rounds=(?P<spec_rounds>\d+)\s+drafts=(?P<drafts_accepted>\d+)/(?P<drafts_offered>\d+)"
)


def read_metrics_jsonl(path: Path, start_line: int = 0) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < start_line:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "prompt_tokens" not in row:
                row["prompt_tokens"] = int(row.get("cached_tokens", 0)) + int(row.get("prefill_tokens", 0))
            rows.append(row)
    return rows


def count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def parse_stderr_details(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in _DETAIL_RE.finditer(text):
        d: dict[str, Any] = m.groupdict()
        for k in ("prefill_tokens", "cached_tokens", "decode_tokens", "expert_hits",
                  "expert_misses", "ram_hits", "ram_misses", "spec_rounds",
                  "drafts_accepted", "drafts_offered"):
            d[k] = int(d[k])
        for k in ("prefill_ms", "prefill_tok_s", "ttft_ms", "decode_ms", "decode_tok_s"):
            d[k] = float(d[k])
        d["prompt_tokens"] = d["cached_tokens"] + d["prefill_tokens"]
        rows.append(d)
    return rows


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize_values(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0, "median": 0.0, "p10": 0.0, "p90": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "n": len(values),
        "median": round(percentile(values, 0.50), 2),
        "p10": round(percentile(values, 0.10), 2),
        "p90": round(percentile(values, 0.90), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "mean": round(sum(values) / len(values), 2),
    }


def summarize_bucket(
    rows: list[dict[str, Any]],
    *,
    min_prefill_tokens: int = 50_000,
    min_decode_tokens: int = 128,
) -> dict[str, Any]:
    clean_rows = [r for r in rows if not r.get("excluded") and r.get("role", "primary") == "primary"]
    excluded_rows = [r for r in rows if r.get("excluded") or r.get("role", "primary") != "primary"]
    prefill_rates = [
        float(r["prefill_tok_s"])
        for r in clean_rows
        if int(r.get("prefill_tokens", 0)) >= min_prefill_tokens and float(r.get("prefill_ms", 0)) > 0
    ]
    decode_rates = [
        float(r["decode_tok_s"])
        for r in clean_rows
        if int(r.get("decode_tokens", 0)) >= min_decode_tokens and float(r.get("decode_ms", 0)) > 0
    ]
    steady_rates = [
        float(r["steady_tok_s"])
        for r in clean_rows
        if float(r.get("steady_tok_s", 0)) > 0
    ]
    stabilized_n = sum(1 for r in clean_rows if r.get("stabilized") is True)
    steady_total = sum(1 for r in clean_rows if "stabilized" in r)
    v_hits = sum(int(r.get("expert_hits", 0)) for r in clean_rows)
    v_miss = sum(int(r.get("expert_misses", 0)) for r in clean_rows)
    r_hits = sum(int(r.get("ram_hits", 0)) for r in clean_rows)
    r_miss = sum(int(r.get("ram_misses", 0)) for r in clean_rows)
    d_acc = sum(int(r.get("drafts_accepted", 0)) for r in clean_rows)
    d_off = sum(int(r.get("drafts_offered", 0)) for r in clean_rows)
    v_tot = v_hits + v_miss
    return {
        "requests": len(clean_rows),
        "excluded_requests": len(excluded_rows),
        "prefill_tok_s": summarize_values(prefill_rates),
        "decode_tok_s": summarize_values(decode_rates),
        "steady_tok_s": summarize_values(steady_rates),
        "stabilized_count": stabilized_n,
        "stabilized_total": steady_total,
        "vram_hits": v_hits,
        "vram_misses": v_miss,
        "vram_hit_pct": round(100.0 * v_hits / v_tot, 2) if v_tot else 0.0,
        "ram_hits": r_hits,
        "ram_misses": r_miss,
        "drafts_accepted": d_acc,
        "drafts_offered": d_off,
        "draft_accept_pct": round(100.0 * d_acc / d_off, 2) if d_off else 0.0,
        "total_decode_tokens": sum(int(r.get("decode_tokens", 0)) for r in clean_rows),
        "total_prefill_tokens": sum(int(r.get("prefill_tokens", 0)) for r in clean_rows),
        "total_cached_tokens": sum(int(r.get("cached_tokens", 0)) for r in clean_rows),
    }


def render_markdown(title: str, metadata: dict[str, Any], buckets: list[dict[str, Any]]) -> str:
    lines = [f"# {title}", ""]
    for k, v in metadata.items():
        lines.append(f"- **{k}:** `{v}`")
    lines += [
        "",
        "| Context | Domain | Reqs | Prefill tok/s (med [p10–p90]) | Steady tok/s (med [p10–p90]) | Overall tok/s | Stable | VRAM hit % | RAM hit/miss | Draft accept |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in buckets:
        pf = b["prefill_tok_s"]
        dc = b["decode_tok_s"]
        st = b.get("steady_tok_s", {"n": 0, "median": 0.0, "p10": 0.0, "p90": 0.0})
        pf_s = f"{pf['median']:.1f} [{pf['p10']:.1f}–{pf['p90']:.1f}]" if pf["n"] else "—"
        st_s = f"{st['median']:.1f} [{st['p10']:.1f}–{st['p90']:.1f}]" if st["n"] else "—"
        dc_s = f"{dc['median']:.1f}" if dc["n"] else "—"
        stb_s = f"{b.get('stabilized_count', 0)}/{b.get('stabilized_total', 0)}" if b.get("stabilized_total", 0) else "—"
        da_s = f"{b['drafts_accepted']}/{b['drafts_offered']} ({b['draft_accept_pct']:.1f}%)" if b["drafts_offered"] else "—"
        lines.append(
            f"| {b['context']} | {b['domain']} | {b['requests']} | {pf_s} | {st_s} | {dc_s} | {stb_s} | "
            f"{b['vram_hit_pct']:.1f}% | {b['ram_hits']}/{b['ram_misses']} | {da_s} |"
        )
    excluded_total = sum(int(b.get("excluded_requests", 0)) for b in buckets)
    if excluded_total > 0:
        lines.append("")
        lines.append(f"> Note: {excluded_total} unexpected side/extra request(s) excluded from all metrics above (see `requests.jsonl`).")
    lines.append("")
    return "\n".join(lines)
