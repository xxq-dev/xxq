"""Lifecycle helpers for xxq HTTP server (release bench) and xxq-engine daemon (dev estimate)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def poll_live_metrics(port: int, timeout_s: float = 1.5) -> dict[str, Any] | None:
    """Fetch live decode state and generated token count from xxq's GET /metrics."""
    url = f"http://127.0.0.1:{port}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            live = data.get("live")
            return live if isinstance(live, dict) else None
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None


class XxqHttpServer:
    def __init__(
        self,
        *,
        model_dir: Path,
        max_context: int,
        port: int,
        mtp: int,
        metrics_file: Path,
        log_file: Path,
        kv_mode: str = "ram",
        experts: int = 0,
        ram_experts: int = 0,
        vision: bool = False,
        warmup: bool = False,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.max_context = max_context
        self.port = port
        self.mtp = mtp
        self.metrics_file = metrics_file
        self.log_file = log_file
        self.kv_mode = kv_mode
        self.experts = experts
        self.ram_experts = ram_experts
        self.vision = vision
        self.warmup = warmup
        self.extra_env = extra_env or {}
        self._proc: subprocess.Popen[str] | None = None
        self._log_fh = None

    def __enter__(self) -> "XxqHttpServer":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def start(self, ready_timeout_s: int = 300) -> None:
        self.metrics_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(REPO_ROOT / "xxq"), "serve",
            "--model", str(self.model_dir),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--max-context", str(self.max_context),
            "--experts", str(self.experts),
            "--ram-experts", str(self.ram_experts),
            "--mtp", str(self.mtp),
            "--log-level", "debug",
            "--log-file", str(self.log_file),
        ]
        cmd.append("--vision" if self.vision else "--no-vision")
        cmd.append("--warmup" if self.warmup else "--no-warmup")

        env = dict(os.environ)
        env["XXQ_KV_MODE"] = self.kv_mode
        env["XXQ_METRICS_FILE"] = str(self.metrics_file)
        env.update(self.extra_env)

        self._log_fh = self.log_file.open("a", encoding="utf-8")
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        deadline = time.monotonic() + ready_timeout_s
        url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"xxq serve exited early (code {self._proc.returncode}); see {self.log_file}")
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(0.5)
        self.stop()
        raise RuntimeError(f"xxq serve did not become healthy within {ready_timeout_s}s; see {self.log_file}")

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None


class XxqDirectEngine:
    def __init__(
        self,
        *,
        engine_bin: Path,
        model_dir: Path,
        max_context: int,
        mtp: int,
        metrics_file: Path,
        kv_mode: str = "ram",
        experts: int = 0,
        ram_experts: int = 0,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.engine_bin = engine_bin
        self.model_dir = model_dir
        self.max_context = max_context
        self.mtp = mtp
        self.metrics_file = metrics_file
        self.kv_mode = kv_mode
        self.experts = experts
        self.ram_experts = ram_experts
        self.extra_env = extra_env or {}
        self._proc: subprocess.Popen[str] | None = None
        self.stderr_lines: list[str] = []
        self._err_thread: threading.Thread | None = None

    def __enter__(self) -> "XxqDirectEngine":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def start(self) -> None:
        self.metrics_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.engine_bin), "--serve",
            "--model", str(self.model_dir),
            "--max-context", str(self.max_context),
            "--experts", str(self.experts),
            "--ram-experts", str(self.ram_experts),
            "--no-vision",
            "--no-warmup",
            "--mtp", str(self.mtp),
            "--log-level", "debug",
        ]
        env = dict(os.environ)
        env["XXQ_KV_MODE"] = self.kv_mode
        env["XXQ_METRICS_FILE"] = str(self.metrics_file)
        env.update(self.extra_env)

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

        def _drain() -> None:
            assert self._proc and self._proc.stderr
            for line in self._proc.stderr:
                self.stderr_lines.append(line.rstrip("\n"))

        self._err_thread = threading.Thread(target=_drain, daemon=True)
        self._err_thread.start()

        assert self._proc.stdout
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("xxq-engine exited before READY:\n" + "\n".join(self.stderr_lines[-20:]))
            if line.startswith("READY"):
                return

    def generate(
        self,
        prompt_ids: list[int],
        n_decode: int,
        *,
        temperature: float = 0.0,
        cache_prompt: int = 0,
        tracker: Any = None,
        stop_on_stable: bool = True,
    ) -> tuple[list[int], str]:
        assert self._proc and self._proc.stdin and self._proc.stdout
        joined = ",".join(str(t) for t in prompt_ids)
        req = f"GEN {n_decode + 1} ignore_eos=1 temperature={temperature} cache_prompt={cache_prompt} {joined}\n"
        self._proc.stdin.write(req)
        self._proc.stdin.flush()
        toks: list[int] = []
        done = ""
        sent_stop = False
        while True:
            line = self._proc.stdout.readline()
            if not line:
                break
            now = time.monotonic()
            line = line.strip()
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
                if tracker is not None and len(toks) > 1:
                    # Exclude prefill's first emitted token (T0) from decode throughput windows.
                    if tracker.update(len(toks) - 1, now) and stop_on_stable and not sent_stop:
                        self._proc.stdin.write("STOP\n")
                        self._proc.stdin.flush()
                        sent_stop = True
            elif line.startswith("DONE "):
                done = line
                break
            elif line.startswith("ERR "):
                raise RuntimeError(f"engine error: {line}")
        return toks, done

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                assert proc.stdin
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if self._err_thread is not None:
            self._err_thread.join(timeout=2)
