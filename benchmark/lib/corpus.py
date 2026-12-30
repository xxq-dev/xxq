"""Deterministic real-text corpora and tokenizer helpers for the xxq benchmark."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TMP_ROOT = Path("/tmp/xxq-bench")
TOKENIZER_CACHE = Path.home() / ".cache" / "xxq" / "tokenizer"

# Context label -> max_context tokens (the prompt leaves room for chat template + reply).
CONTEXT_TARGETS: dict[str, int] = {
    "4k": 4_000,
    "16k": 16_000,
    "32k": 32_000,
    "64k": 64_000,
    "128k": 128_000,
    "200k": 200_000,
    "256k": 256_000,
    "300k": 300_000,
    "512k": 512_000,
}

_SKIP_PARTS = frozenset({".git", "build", "dist", "vendor", "__pycache__", "node_modules",
                         "benchmark", "assets-social", ".venv", "venv"})
_CODE_EXTS = {".cpp", ".hpp", ".cu", ".cuh", ".c", ".h", ".py", ".js", ".ts", ".rs"}
_PROSE_EXTS = {".md", ".txt", ".rst"}


def load_tokenizer(model_dir: Path):
    """Load xxq's pure-Python tokenizer from cache, or build it from model_dir."""
    sys.path.insert(0, str(REPO_ROOT / "server" / "tools"))
    import strata_tokenizer as st  # type: ignore

    tok_dir = TOKENIZER_CACHE
    if not (tok_dir / "vocab.json").is_file():
        src = model_dir / "tokenizer.json"
        if not src.is_file() and (model_dir / "tokenizer" / "tokenizer.json").is_file():
            src = model_dir / "tokenizer" / "tokenizer.json"
        if src.is_file():
            import subprocess
            tok_dir = DEFAULT_TMP_ROOT / "cache" / "tokenizer"
            tok_dir.mkdir(parents=True, exist_ok=True)
            tbase = src.parent
            tmpl = tbase / "chat_template.jinja"
            if not tmpl.is_file():
                tmpl = model_dir / "chat_template.jinja"
            if not tmpl.is_file():
                tmpl = REPO_ROOT / "server" / "chat_template.jinja"
            cfg = model_dir / "config.json"
            cmd = [sys.executable, str(REPO_ROOT / "server" / "build_tokenizer.py"),
                   "--tokenizer-json", str(src), "--template", str(tmpl), "--out", str(tok_dir)]
            if cfg.is_file():
                cmd += ["--config-json", str(cfg)]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    if not (tok_dir / "vocab.json").is_file():
        return None
    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens = [""] * len(vocab)
    for text, idx in vocab.items():
        tokens[int(idx)] = text
    merges_p = tok_dir / "merges.txt"
    merges = [m for m in merges_p.read_text(encoding="utf-8").split("\n") if m] if merges_p.is_file() else []
    types_p = tok_dir / "token_type.json"
    types = json.loads(types_p.read_text(encoding="utf-8")) if types_p.is_file() else None
    cfg_p = tok_dir / "tokenizer.json"
    tcfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    return st.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35",
                        tcfg.get("special_ids") or None, normalizer=tcfg.get("normalizer"))


def _iter_files(root: Path, exts: set[str]):
    if not root.is_dir():
        return
    for p in sorted(root.rglob("*")):
        if any(part in _SKIP_PARTS for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in exts and p.name != "stb_image.h":
            yield p


def _source_roots() -> list[Path]:
    roots = [REPO_ROOT]
    for name in ("basalt", "Strata", "llama.cpp/src", "llama.cpp/ggml/src",
                 "llama.cpp/docs", "exllamav3"):
        p = REPO_ROOT.parent / name
        if p.is_dir():
            roots.append(p)
    return roots


def _coding_segments(offset: int):
    """Yield real source files in a deterministic order, starting at block `offset`."""
    segs: list[tuple[Path, str]] = []
    for root in _source_roots():
        for p in _iter_files(root, _CODE_EXTS):
            segs.append((p, "code"))
    if not segs:
        return
    start = offset % len(segs)
    for i in range(len(segs)):
        p, _ = segs[(start + i) % len(segs)]
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if not txt:
            continue
        rel = p.relative_to(p.parents[max(0, len(p.parts) - 3)])
        yield f"// ===== FILE: {rel} =====\n{txt}\n"


def _prose_segments(prose_file: Path | None, offset: int):
    if prose_file is not None:
        raw = prose_file.read_text(encoding="utf-8", errors="ignore")
        paras = [x.strip() for x in re.split(r"\n\s*\n", raw) if x.strip()]
        n = len(paras)
        for i in range(n):
            yield paras[(offset + i) % n]
        return
    files: list[Path] = []
    for root in _source_roots():
        for p in _iter_files(root, _PROSE_EXTS | {".py", ".cpp", ".hpp", ".cu"}):
            if root == REPO_ROOT and p.is_relative_to(REPO_ROOT / "benchmark"):
                continue
            files.append(p)
    n = len(files)
    if n == 0:
        return
    start = offset % n
    for i in range(n):
        p = files[(start + i) % n]
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if p.suffix.lower() in _PROSE_EXTS:
            for para in re.split(r"\n\s*\n", txt):
                para = para.strip()
                if len(para) >= 200:
                    yield para
        else:
            for m in re.finditer(r'^[ \t]*"""(.*?)"""|^[ \t]*#\s+([A-Za-z].{35,})$', txt, re.S | re.M):
                g = (m.group(1) or m.group(2) or "").strip()
                if len(g) >= 80:
                    yield g
            for m in re.finditer(r"^[ \t]*//\s+([A-Za-z].{35,})$", txt, re.M):
                g = m.group(1).strip()
                if len(g) >= 80:
                    yield g


def build_corpus(domain: str, target_tokens: int, tok, *, prose_file: Path | None = None,
                 offset: int = 0) -> dict:
    """Pack deterministic real text up to ~target_tokens. Returns text, tokens, unique_ratio."""
    if tok is None:
        raise RuntimeError("tokenizer is required to size benchmark corpora")
    seg_iter = _coding_segments(offset) if domain == "coding" else _prose_segments(prose_file, offset)
    out: list[str] = []
    total = 0
    unique = 0
    count = 0
    for seg in seg_iter:
        seg_ids = tok.encode(seg)
        if total + len(seg_ids) + 1 > target_tokens:
            if out:
                remain = target_tokens - total
                ids = seg_ids[: max(0, remain)]
                if ids:
                    # Fit the tail proportionally; never clamp up past the remaining budget.
                    frac = min(1.0, len(ids) / max(1, len(seg_ids)))
                    cut = max(1, int(len(seg) * frac))
                    nl = seg.rfind("\n", 0, cut)
                    piece = seg[:nl] if nl > 0 else seg[:cut]
                    if piece.strip():
                        out.append(piece)
                        total += len(tok.encode(piece))
                        unique += 1
                        count += 1
                break
            # first segment is larger than target: trim it directly
            ids = seg_ids[:target_tokens]
            frac = max(0.05, min(1.0, len(ids) / max(1, len(seg_ids))))
            piece = seg[: int(len(seg) * frac)]
            if piece.strip():
                out.append(piece)
                total += len(tok.encode(piece))
                unique += 1
                count += 1
            break
        out.append(seg)
        total += len(seg_ids) + 1
        unique += 1
        count += 1
        if count > 200_000:
            break
    text = "\n\n".join(out) + "\n"
    return {"text": text, "tokens": total, "unique_ratio": round(unique / max(1, count), 4),
            "domain": domain, "target_tokens": target_tokens, "offset": offset}


def parse_contexts(spec: str) -> list[str]:
    out = []
    for raw in spec.split(","):
        key = raw.strip().lower()
        if not key:
            continue
        if key not in CONTEXT_TARGETS:
            raise SystemExit(f"unknown context {key!r}; choose from {', '.join(CONTEXT_TARGETS)}")
        out.append(key)
    if not out:
        raise SystemExit("no contexts selected")
    return out
