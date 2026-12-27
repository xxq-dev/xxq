"""Deterministic real-text corpus builder for coding and prose benchmarks.

Coding corpora are packed strictly from unique source files in this repo (~1.7M tokens available,
zero repetition even at 512K). Prose corpora prefer an explicit ``--prose-file`` (recommended for
200K/300K/512K uniqueness); otherwise clean markdown/comments/docstrings are extracted from the
repo and the returned metadata explicitly records ``unique_ratio`` (< 1.0 warns about wrapping).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_PARTS = frozenset({".git", "build", "dist", "vendor", "__pycache__", "node_modules", "benchmark"})

# Context targets leave margin for OpenCode system prompt, tool schemas, and reply room.
CONTEXT_SPECS: dict[str, dict[str, int]] = {
    "200k": {"max_context": 200_000, "target_tokens": 188_000},
    "300k": {"max_context": 300_000, "target_tokens": 286_000},
    "512k": {"max_context": 524_288, "target_tokens": 506_000},
}


DEFAULT_TMP_ROOT = Path("/tmp/xxq-bench")
DEFAULT_CACHE_DIR = DEFAULT_TMP_ROOT / "cache"
DEFAULT_RESULTS_DIR = DEFAULT_TMP_ROOT / "results"


def load_xxq_tokenizer(model_dir: Path | None = None, cache_dir: Path | None = None):
    """Load xxq's pure-Python strata_tokenizer from the cached tokenizer dir if available."""
    tok_dir = (cache_dir or (Path.home() / ".cache" / "xxq")) / "tokenizer"
    if not (tok_dir / "vocab.json").is_file() and model_dir is not None:
        # Build tokenizer cache under /tmp/xxq-bench/cache/tokenizer via server/build_tokenizer.py.
        tok_src = model_dir / "tokenizer.json"
        if tok_src.is_file():
            import subprocess
            out = DEFAULT_CACHE_DIR / "tokenizer"
            out.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "server" / "build_tokenizer.py"), str(tok_src), str(out)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            tok_dir = out
    if not (tok_dir / "vocab.json").is_file():
        return None
    tools_dir = str(REPO_ROOT / "server" / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import strata_tokenizer as st  # type: ignore

    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens: list[str] = [""] * len(vocab)
    for t_str, idx in vocab.items():
        tokens[int(idx)] = t_str
    merges_p = tok_dir / "merges.txt"
    merges = [m for m in merges_p.read_text(encoding="utf-8").split("\n") if m] if merges_p.is_file() else []
    types_p = tok_dir / "token_type.json"
    types = json.loads(types_p.read_text(encoding="utf-8")) if types_p.is_file() else None
    cfg_p = tok_dir / "tokenizer.json"
    tcfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    return st.Tokenizer(
        tokens,
        merges,
        types,
        tcfg.get("pre") or "qwen35",
        tcfg.get("special_ids") or None,
        normalizer=tcfg.get("normalizer"),
    )


def _iter_repo_files(exts: set[str]) -> list[Path]:
    files: list[Path] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if any(part in SKIP_PARTS for part in p.parts):
            continue
        if p.is_file() and p.suffix in exts and p.name != "stb_image.h":
            files.append(p)
    return files


def _build_coding_blocks() -> list[str]:
    exts = {".cpp", ".hpp", ".cu", ".cuh", ".c", ".h", ".py"}
    blocks: list[str] = []
    for p in _iter_repo_files(exts):
        rel = p.relative_to(REPO_ROOT)
        txt = p.read_text(encoding="utf-8", errors="ignore").strip()
        if txt:
            blocks.append(f"// ===== FILE: {rel} =====\n{txt}\n")
    return blocks


def _build_prose_blocks(prose_file: Path | None) -> list[str]:
    if prose_file is not None:
        raw = prose_file.read_text(encoding="utf-8", errors="ignore")
        paras = [x.strip() for x in re.split(r"\n\s*\n", raw) if x.strip()]
        if not paras:
            raise ValueError(f"prose file is empty: {prose_file}")
        return paras
    seen: set[str] = set()
    blocks: list[str] = []
    for p in _iter_repo_files({".md", ".py", ".cpp", ".hpp", ".cu", ".h"}):
        if p.suffix == ".md":
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                blocks.append(txt)
        elif p.suffix == ".py":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r'^[ \t]*"""(.*?)"""|^[ \t]*#\s+([A-Za-z].{35,})$', txt, re.S | re.M):
                g = (m.group(1) or m.group(2) or "").strip()
                if 40 < len(g) < 4000 and g not in seen:
                    seen.add(g)
                    blocks.append(g)
        else:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r"^[ \t]*//\s+([A-Za-z].{35,})$", txt, re.M):
                g = m.group(1).strip()
                if g not in seen:
                    seen.add(g)
                    blocks.append(g)
    return blocks


def _estimate_tokens(text: str) -> int:
    # Conservative fallback when tokenizer cache is unavailable (~3.4 chars/tok for code, ~4.2 for prose).
    return max(1, int(len(text) / 3.6))


def _pack_blocks(blocks: list[str], target_tokens: int, tok=None, *, offset: int = 0) -> tuple[str, int, float]:
    """Pack blocks up to target_tokens. Returns (text, token_count, unique_ratio)."""
    if not blocks:
        raise ValueError("no source blocks available")
    n = len(blocks)
    out: list[str] = []
    total = 0
    used_unique: set[int] = set()
    i = 0
    while total < target_tokens:
        idx = (offset + i) % n
        seg = blocks[idx]
        seg_tok = len(tok.encode(seg)) + 2 if tok is not None else _estimate_tokens(seg) + 2
        if total + seg_tok > target_tokens and out:
            # Trim final block roughly to hit target_tokens cleanly.
            rem = target_tokens - total
            if tok is not None:
                ids = tok.encode(seg)[: max(0, rem)]
                # Keep full lines when possible so text stays coherent.
                frac = max(0.05, min(1.0, len(ids) / max(1, seg_tok)))
                cut = int(len(seg) * frac)
                nl = seg.rfind("\n", 0, cut)
                piece = seg[:nl] if nl > 0 else seg[:cut]
                if piece.strip():
                    out.append(piece)
                    total += len(tok.encode(piece))
                    used_unique.add(idx)
            else:
                cut = int(len(seg) * (rem / max(1, seg_tok)))
                piece = seg[:cut]
                if piece.strip():
                    out.append(piece)
                    total += _estimate_tokens(piece)
                    used_unique.add(idx)
            break
        out.append(seg)
        total += seg_tok
        used_unique.add(idx)
        i += 1
        if i > n * 32:
            break
    unique_ratio = min(1.0, len(used_unique) / max(1, i))
    return "\n\n".join(out) + "\n", total, unique_ratio


def build_corpus_file(
    domain: str,
    target_tokens: int,
    out_path: Path,
    *,
    tok=None,
    prose_file: Path | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    """Build and cache a deterministic corpus text file for ``domain`` and ``target_tokens``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    source_key = str(prose_file.resolve()) if (domain == "prose" and prose_file) else "repo"
    if out_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("domain") == domain
            and meta.get("target_tokens") == target_tokens
            and meta.get("source") == source_key
            and meta.get("offset") == offset
            and meta.get("tokenized") == (tok is not None)
        ):
            meta["path"] = str(out_path)
            return meta

    blocks = _build_coding_blocks() if domain == "coding" else _build_prose_blocks(prose_file)
    text, tok_count, unique_ratio = _pack_blocks(blocks, target_tokens, tok=tok, offset=offset)
    out_path.write_text(text, encoding="utf-8")
    meta = {
        "domain": domain,
        "target_tokens": target_tokens,
        "tokens": tok_count,
        "bytes": len(text.encode("utf-8")),
        "unique_ratio": round(unique_ratio, 4),
        "source": source_key,
        "offset": offset,
        "tokenized": tok is not None,
        "path": str(out_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_token_ids(
    domain: str,
    target_tokens: int,
    tok,
    *,
    prose_file: Path | None = None,
    offset: int = 0,
) -> tuple[list[int], float]:
    """Return exact token IDs and unique_ratio for direct-engine dev estimate replay."""
    if tok is None:
        raise RuntimeError("strata_tokenizer is required for run_dev.py (pass --model with tokenizer.json)")
    blocks = _build_coding_blocks() if domain == "coding" else _build_prose_blocks(prose_file)
    ids: list[int] = []
    n = len(blocks)
    used_unique: set[int] = set()
    i = 0
    while len(ids) < target_tokens:
        idx = (offset + i) % n
        seg_ids = tok.encode(blocks[idx])
        ids.extend(seg_ids)
        used_unique.add(idx)
        i += 1
        if i > n * 32:
            break
    ids = ids[:target_tokens]
    unique_ratio = min(1.0, len(used_unique) / max(1, i))
    return ids, round(unique_ratio, 4)


def parse_contexts(spec: str) -> list[str]:
    out: list[str] = []
    for item in spec.split(","):
        key = item.strip().lower()
        if not key:
            continue
        if key not in CONTEXT_SPECS:
            raise ValueError(f"unknown context {key!r}; expected one of {sorted(CONTEXT_SPECS)}")
        out.append(key)
    if not out:
        raise ValueError("no contexts selected")
    return out


def env_flag_set(name: str) -> bool:
    v = os.environ.get(name, "").strip().lower()
    return v in ("1", "true", "yes", "on")
