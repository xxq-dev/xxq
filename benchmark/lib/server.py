"""Hardware inventory, xxq HTTP server lifecycle, and metrics/report helpers."""
from __future__ import annotations

import json
import os
import platform
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def collect_hardware() -> dict[str, Any]:
    hw: dict[str, Any] = {}
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,memory.total,driver_version,clocks.max.sm,power.limit",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        parts = [x.strip() for x in out.splitlines()[0].split(",")]
        def _num(s):
            try:
                return float(s)
            except ValueError:
                return 0.0
        hw.update(gpu=parts[0], vram_mib=int(_num(parts[1])), driver=parts[2],
                  gpu_max_sm_mhz=int(_num(parts[3])), gpu_power_limit_w=_num(parts[4]))
    except Exception:
        hw["gpu"] = "unknown"
    try:
        cpu = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5, check=True).stdout
        for pat, key in ((r"Model name:\s*(.+)", "cpu"), (r"CPU\(s\):\s*(\d+)", "cpu_threads")):
            m = re.search(pat, cpu)
            if m:
                hw[key] = m.group(1).strip() if key == "cpu" else int(m.group(1))
    except Exception:
        pass
    try:
        mem = Path("/proc/meminfo").read_text()
        m = re.search(r"MemTotal:\s*(\d+)\s*kB", mem)
        if m:
            hw["ram_mib"] = int(m.group(1)) // 1024
    except Exception:
        pass
    hw["os"] = platform.platform()
    try:
        hw["cuda"] = subprocess.run(["/opt/cuda/bin/nvcc", "--version"], capture_output=True,
                                    text=True, timeout=5).stdout.split("release ")[1].split(",")[0]
    except Exception:
        hw["cuda"] = ""
    try:
        hw["commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                                      capture_output=True, text=True, timeout=5).stdout.strip()
        hw["dirty"] = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                                          capture_output=True, text=True, timeout=5).stdout.strip())
    except Exception:
        pass
    try:
        hw["xxq_version"] = (REPO_ROOT / "VERSION").read_text().strip()
    except Exception:
        pass
    return hw


class XxqServer:
    """Start `xxq serve` (the real HTTP API/engine stack) and wait until it answers /health."""

    def __init__(self, *, model_dir: Path, max_context: int, port: int, mtp: int,
                 kv_fp16: bool = False, forecaster: str = "", dflash2: str = "",
                 draft_w: int = 0, experts: int = 0, ram_experts: int = 0,
                 warmup: bool = True, log_file: Path, metrics_file: Path,
                 vision: bool = False, vision_path: str = "",
                 extra_args: list[str] | None = None) -> None:
        self.model_dir = model_dir
        self.max_context = max_context
        self.port = port
        self.mtp = mtp
        self.kv_fp16 = kv_fp16
        self.forecaster = forecaster
        self.dflash2 = dflash2
        self.draft_w = draft_w
        self.experts = experts
        self.ram_experts = ram_experts
        self.warmup = warmup
        self.vision = vision
        self.vision_path = vision_path
        self.log_file = log_file
        self.metrics_file = metrics_file
        self.extra_args = extra_args or []
        self.proc: subprocess.Popen[str] | None = None
        self.startup_s = 0.0
        self._log_fh = None

    def __enter__(self) -> "XxqServer":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def start(self, timeout_s: float = 600.0) -> None:
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.metrics_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(REPO_ROOT / "xxq"), "serve",
            "--model", str(self.model_dir),
            "--host", "127.0.0.1", "--port", str(self.port),
            "--max-context", str(self.max_context),
            "--experts", str(self.experts), "--ram-experts", str(self.ram_experts),
            "--mtp", str(self.mtp),
            "--log-level", "info", "--log-file", str(self.log_file),
        ]
        if self.vision or self.vision_path:
            cmd.append("--vision")
            if self.vision_path:
                cmd.append(str(self.vision_path))
        else:
            cmd.append("--no-vision")
        if self.warmup:
            cmd.append("--warmup")
        else:
            cmd.append("--no-warmup")
        if self.kv_fp16:
            cmd.append("--kv-fp16")
        if self.forecaster:
            cmd += ["--forecaster", self.forecaster]
        if self.dflash2:
            cmd += ["--dflash2", self.dflash2]
            if self.draft_w:
                cmd += ["--draft-w", str(self.draft_w)]
        cmd += self.extra_args
        env = dict(os.environ)
        env["XXQ_METRICS_FILE"] = str(self.metrics_file)
        env["PYTHONUNBUFFERED"] = "1"
        self._log_fh = self.log_file.open("a", encoding="utf-8")
        t0 = time.monotonic()
        self.proc = subprocess.Popen(cmd, stdout=self._log_fh, stderr=subprocess.STDOUT,
                                     text=True, env=env, start_new_session=True)
        deadline = time.monotonic() + timeout_s
        url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"xxq serve exited early (code {self.proc.returncode}); see {self.log_file}")
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        self.startup_s = time.monotonic() - t0
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(0.4)
        self.stop()
        raise RuntimeError(f"xxq serve did not become healthy in {timeout_s:.0f}s; see {self.log_file}")

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None


def post_json(port: int, path: str, body: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(port: int, path: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def read_metrics(path: Path, start_line: int = 0) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if i < start_line or not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "decode_tok_s" in row:
            rows.append(row)
    return rows


def metric_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    return len(path.read_text(encoding="utf-8").splitlines())


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    lo, hi = int(k), min(len(s) - 1, int(k) + 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pf = [float(r["prefill_tok_s"]) for r in rows if float(r.get("prefill_ms", 0)) > 0]
    dc = [float(r["decode_tok_s"]) for r in rows if int(r.get("decode_tokens", 0)) > 1]
    ttft = [float(r.get("ttft_ms", 0)) / 1000.0 for r in rows]
    wall = [float(r.get("wall_ms", 0)) / 1000.0 for r in rows]
    v_hit = sum(int(r.get("expert_hits", 0)) for r in rows)
    v_miss = sum(int(r.get("expert_misses", 0)) for r in rows)
    d_acc = sum(int(r.get("drafts_accepted", 0)) for r in rows)
    d_off = sum(int(r.get("drafts_offered", 0)) for r in rows)
    return {
        "requests": len(rows),
        "prefill_med": percentile(pf, 0.5), "prefill_p10": percentile(pf, 0.1),
        "prefill_p90": percentile(pf, 0.9),
        "decode_med": percentile(dc, 0.5), "decode_p10": percentile(dc, 0.1),
        "decode_p90": percentile(dc, 0.9),
        "ttft_med": percentile(ttft, 0.5),
        "wall_med": percentile(wall, 0.5),
        "prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in rows),
        "new_prompt_tokens": sum(int(r.get("prefill_tokens", 0)) for r in rows),
        "decode_tokens": sum(int(r.get("decode_tokens", 0)) for r in rows),
        "vram_hit_pct": round(100.0 * v_hit / (v_hit + v_miss), 1) if (v_hit + v_miss) else 0.0,
        "draft_accept_pct": round(100.0 * d_acc / d_off, 1) if d_off else 0.0,
    }
