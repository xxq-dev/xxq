"""Qwen4 vision support for the native xxq engine: image files and token-row accounting.

The engine reads the original BF16 vision tower from the checkpoint directly (INFO images=1 when
enabled).  Pictures are normalized to PNG/JPEG/BMP/GIF by the generic vision helpers and sent as
`image=<path>` GEN keys in prompt order; the engine resizes each to the Qwen4 processor's smart
resize grid, encodes it and expands the single <|vision_pad|> placeholder into its embeddings.
"""
from __future__ import annotations

import math
import os

NO_IMAGES_REPLY = ("this xxq engine has vision disabled (start with `xxq serve --vision`), or the "
                   "model directory has no Qwen4 vision tower")

FACTOR = 32
MIN_PIXELS = 65536
MODEL_MAX_PIXELS = 16 * 1024 * 1024


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_xxq_exe(exe) -> bool:
    return _base(exe).startswith("xxq-engine") or _base(exe) == "xxq"


def encode_path(path) -> str:
    return str(path).replace("%", "%25").replace(" ", "%20")


def write_images(sources, load, normalize, cancel=None, folder=None) -> list:
    from serve import hy4_kind
    from pathlib import Path
    import tempfile
    return hy4_kind.write_images(sources, load, normalize, cancel,
                                 folder or Path(tempfile.gettempdir()) / "xxq-images")


def max_pixels() -> int:
    try:
        v = int(os.environ.get("XXQ_VISION_MAX_PIXELS", "4194304"))
    except ValueError:
        v = 4194304
    return max(MIN_PIXELS, min(MODEL_MAX_PIXELS, v))


def _dims(data: bytes):
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return (int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big"))
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        return (int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little"))
    if data[:2] == b"BM" and len(data) >= 26:
        w = int.from_bytes(data[18:22], "little", signed=True)
        h = int.from_bytes(data[22:26], "little", signed=True)
        return (abs(w), abs(h))
    if data[:3] == b"\xff\xd8\xff":
        i = 2
        n = len(data)
        while i + 4 <= n:
            if data[i] != 0xFF:
                i += 1
                continue
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                continue
            if i + 2 > n:
                break
            seg = int.from_bytes(data[i:i + 2], "big")
            if seg < 2 or i + seg > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if seg >= 7:
                    h = int.from_bytes(data[i + 3:i + 5], "big")
                    w = int.from_bytes(data[i + 5:i + 7], "big")
                    return (w, h)
            i += seg
    raise ValueError("could not read the image dimensions")


def fit_size(w: int, h: int, cap: int | None = None):
    """Mirrors src/vision/preprocess.cpp fit_size for a (w, h) picture; returns the canvas."""
    max_px = cap if cap is not None else max_pixels()
    max_px = max(MIN_PIXELS, min(MODEL_MAX_PIXELS, int(max_px)))
    f = FACTOR
    if w <= 0 or h <= 0:
        return 0, 0

    def round_f(x):
        # Python round() is half-to-even like nearbyint under the default FP rounding mode.
        return int(round(x / f)) * f

    def ceil_f(x):
        return int(math.ceil(x / f)) * f

    def floor_f(x):
        return int(math.floor(x / f)) * f

    wb, hb = round_f(w), round_f(h)
    if hb * wb > max_px:
        beta = math.sqrt((h * w) / max_px)
        hb = max(f, floor_f(h / beta))
        wb = max(f, floor_f(w / beta))
    elif hb * wb < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (h * w))
        hb = ceil_f(h * beta)
        wb = ceil_f(w * beta)
    hb = max(f, hb)
    wb = max(f, wb)
    max_tokens = max_px // (f * f)
    while (hb // f) * (wb // f) > max_tokens:
        if hb == f and wb == f:
            break
        if hb == f:
            wb = max(f, max_tokens * f)
        elif wb == f:
            hb = max(f, max_tokens * f)
        else:
            beta = math.sqrt(hb * wb / max_px)
            h2 = max(f, floor_f(hb / beta))
            w2 = max(f, floor_f(wb / beta))
            if h2 == hb and w2 == wb:
                if hb > wb:
                    hb -= f
                else:
                    wb -= f
            else:
                hb, wb = h2, w2
    return wb, hb


def rows_of(path: str) -> int:
    from pathlib import Path
    data = Path(path).read_bytes()
    w, h = _dims(data)
    wb, hb = fit_size(w, h)
    return (wb // FACTOR) * (hb // FACTOR)


def extra_prompt_tokens(paths: list) -> int:
    # Each image replaces one <|image_pad|> placeholder with `rows` image tokens.
    return sum(max(0, rows_of(p) - 1) for p in paths)
