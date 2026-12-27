"""Pinned OpenCode binary downloader and low-overhead isolated runner (bwrap + XDG_*)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import tarfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            target = (dest / member.name).resolve()
            if not (target == dest_resolved or str(target).startswith(str(dest_resolved) + os.sep)):
                raise RuntimeError(f"refusing unsafe tar member path: {member.name}")
            if member.issym() or member.islnk():
                raise RuntimeError(f"refusing symlink/hardlink in archive: {member.name}")
        tf.extractall(dest)


def _find_opencode_bin(root: Path) -> Path:
    for cand in sorted(root.rglob("opencode")):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    # Some tarballs unpack without +x on the binary.
    for cand in sorted(root.rglob("opencode")):
        if cand.is_file():
            cand.chmod(cand.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            return cand
    raise RuntimeError(f"opencode binary not found inside extracted directory {root}")


def ensure_opencode(pin_path: Path, cache_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Download and SHA-256-verify the pinned OpenCode release binary if not already cached."""
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    ver = pin["version"]
    expected_sha = pin["sha256"].lower()
    expected_size = int(pin.get("size_bytes", 0))
    ver_dir = cache_dir / "opencode" / ver
    extract_dir = ver_dir / "unpacked"
    bin_marker = ver_dir / "bin_path.txt"

    if bin_marker.is_file():
        bp = Path(bin_marker.read_text(encoding="utf-8").strip())
        if bp.is_file() and os.access(bp, os.X_OK):
            return bp, pin

    ver_dir.mkdir(parents=True, exist_ok=True)
    archive = ver_dir / pin["asset"]
    if not archive.is_file() or sha256_file(archive) != expected_sha:
        print(f"[bench] downloading OpenCode {ver} ({pin['asset']}) ...", flush=True)
        tmp = archive.with_suffix(archive.suffix + ".part")
        req = urllib.request.Request(pin["url"], headers={"User-Agent": "xxq-benchmark/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        actual_size = tmp.stat().st_size
        if expected_size and actual_size != expected_size:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"size mismatch for {pin['asset']}: got {actual_size}, expected {expected_size}")
        actual_sha = sha256_file(tmp)
        if actual_sha != expected_sha:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {pin['asset']}: got {actual_sha}, expected {expected_sha}")
        tmp.replace(archive)

    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    _safe_extract_tar(archive, extract_dir)
    bp = _find_opencode_bin(extract_dir)
    bin_marker.write_text(str(bp) + "\n", encoding="utf-8")
    return bp, pin


def build_sandbox_config(port: int, max_context: int, max_output: int, temperature: float | None) -> dict[str, Any]:
    model_cfg: dict[str, Any] = {
        "name": "Qwen4-35B-A3B (xxq-bench)",
        "capabilities": {
            "tools": True,
            "input": ["text", "image"],
            "output": ["text"],
            "reasoning": {
                "supported": True,
                "toggle": True,
                "effort": ["low", "high", "xhigh"],
            },
        },
        "limit": {
            "context": max_context,
            "output": max_output,
        },
    }
    model_cfg["body"] = {"max_tokens": max_output}
    if temperature is not None:
        model_cfg["body"]["temperature"] = temperature
    return {
        "$schema": "https://opencode.ai/config.json",
        "providers": {
            "xxq": {
                "name": "xxq (benchmark)",
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {
                    "baseURL": f"http://127.0.0.1:{port}/v1",
                    "headerTimeout": 1800000,
                },
                "models": {
                    "qwen4-35b-a3b-xxq": model_cfg,
                },
            }
        },
        # Keep runs pure, deterministic, and offline inside the throwaway workspace.
        "permissions": [
            {"action": "read", "resource": "*", "effect": "allow"},
            {"action": "glob", "resource": "*", "effect": "allow"},
            {"action": "grep", "resource": "*", "effect": "allow"},
            {"action": "shell", "resource": "*", "effect": "deny"},
            {"action": "edit", "resource": "*", "effect": "deny"},
            {"action": "webfetch", "resource": "*", "effect": "deny"},
            {"action": "websearch", "resource": "*", "effect": "deny"},
            {"action": "subagent", "resource": "*", "effect": "deny"},
        ],
    }


def detect_isolation_mode(requested: str = "auto") -> str:
    if requested == "env":
        return "env"
    has_bwrap = shutil.which("bwrap") is not None
    if requested == "bwrap":
        if not has_bwrap:
            raise RuntimeError("isolation=bwrap requested, but bubblewrap ('bwrap') is not installed")
        return "bwrap"
    return "bwrap" if has_bwrap else "env"


def _make_isolated_env(home_dir: str, cfg_path: str, db_path: str) -> dict[str, str]:
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": home_dir,
        "TMPDIR": "/tmp",
        "XDG_CONFIG_HOME": f"{home_dir}/.config",
        "XDG_DATA_HOME": f"{home_dir}/.local/share",
        "XDG_STATE_HOME": f"{home_dir}/.local/state",
        "XDG_CACHE_HOME": f"{home_dir}/.cache",
        "OPENCODE_CONFIG": cfg_path,
        "OPENCODE_DB": db_path,
        "OPENCODE_DISABLE_AUTOUPDATE": "true",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "NO_COLOR": "1",
    }


def _wrap_bwrap(
    cmd: list[str],
    *,
    opencode_bin: Path,
    host_home: Path,
    host_work: Path,
    env_map: dict[str, str],
) -> list[str]:
    bwrap_cmd = [
        "bwrap",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--new-session",
        "--ro-bind", "/usr", "/usr",
    ]
    for sys_dir in ("/bin", "/sbin", "/lib", "/lib64", "/etc"):
        if Path(sys_dir).exists():
            bwrap_cmd += ["--ro-bind", sys_dir, sys_dir]
    bwrap_cmd += [
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--tmpfs", "/home",
        "--dir", "/home/bench",
        "--bind", str(host_home), "/home/bench",
        "--dir", "/opt/opencode",
        "--ro-bind", str(opencode_bin), "/opt/opencode/opencode",
        "--bind", str(host_work), "/work",
        "--chdir", "/work",
        "--clearenv",
    ]
    for k, v in env_map.items():
        bwrap_cmd += ["--setenv", k, v]
    bwrap_cmd += cmd
    return bwrap_cmd


def run_opencode_isolated(
    *,
    opencode_bin: Path,
    sandbox_root: Path,
    port: int,
    max_context: int,
    max_output: int,
    variant: str,
    corpus_file: Path,
    prompt: str,
    title: str = "xxq-bench",
    temperature: float | None = None,
    isolation: str = "auto",
    timeout_s: int = 1800,
    keep_sandbox: bool = False,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run one non-interactive ``opencode run`` completely isolated from host config/sessions.

    If ``stop_event`` is set by the caller (e.g., once steady-state decode throughput stabilizes),
    the sandboxed OpenCode process group is terminated cleanly so xxq cancels and records metrics.
    """
    mode = detect_isolation_mode(isolation)
    host_home = sandbox_root / "home"
    host_work = sandbox_root / "work"
    for d in (
        host_home / ".config" / "opencode",
        host_home / ".local" / "share" / "opencode",
        host_home / ".local" / "state" / "opencode",
        host_home / ".cache" / "opencode",
        host_work,
    ):
        d.mkdir(parents=True, exist_ok=True)

    cfg = build_sandbox_config(port, max_context, max_output, temperature)
    cfg_host = host_home / ".config" / "opencode" / "opencode.json"
    cfg_host.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Copy corpus file into throwaway workspace so host repo is never mounted or touched.
    ctx_name = f"context_{corpus_file.name}"
    shutil.copy2(corpus_file, host_work / ctx_name)

    model_ref = "xxq/qwen4-35b-a3b-xxq"
    if variant and variant != "default":
        model_ref = f"{model_ref}#{variant}"

    t0 = time.monotonic()
    if mode == "bwrap":
        env_map = _make_isolated_env(
            "/home/bench",
            "/home/bench/.config/opencode/opencode.json",
            "/home/bench/.local/share/opencode/opencode.db",
        )
        inner = [
            "/opt/opencode/opencode", "run",
            "--standalone", "--archived",
            "--format", "json",
            "--title", title,
            "--model", model_ref,
            "--file", f"/work/{ctx_name}",
            prompt,
        ]
        full_cmd = _wrap_bwrap(
            inner,
            opencode_bin=opencode_bin,
            host_home=host_home,
            host_work=host_work,
            env_map=env_map,
        )
        popen_kwargs: dict[str, Any] = {}
    else:
        env_map = _make_isolated_env(
            str(host_home),
            str(cfg_host),
            str(host_home / ".local" / "share" / "opencode" / "opencode.db"),
        )
        full_cmd = [
            str(opencode_bin), "run",
            "--standalone", "--archived",
            "--format", "json",
            "--title", title,
            "--model", model_ref,
            "--file", str(host_work / ctx_name),
            prompt,
        ]
        popen_kwargs = {"cwd": host_work, "env": env_map}

    proc = subprocess.Popen(
        full_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        **popen_kwargs,
    )
    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _drain(stream, bucket: list[str]) -> None:
        if stream is None:
            return
        for line in stream:
            bucket.append(line)

    tout = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    terr = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    tout.start()
    terr.start()

    stopped_early = False
    timed_out = False
    deadline = t0 + timeout_s
    while proc.poll() is None:
        if stop_event is not None and stop_event.is_set():
            stopped_early = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
            break
        if time.monotonic() >= deadline:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
            break
        time.sleep(0.2)

    tout.join(timeout=2)
    terr.join(timeout=2)
    elapsed_s = time.monotonic() - t0

    if not keep_sandbox:
        shutil.rmtree(sandbox_root, ignore_errors=True)

    return {
        "isolation": mode,
        "returncode": proc.returncode if proc.returncode is not None else -1,
        "stopped_early": stopped_early,
        "timed_out": timed_out,
        "wall_s": round(elapsed_s, 3),
        "stdout": "".join(out_chunks),
        "stderr": "".join(err_chunks),
        "model_ref": model_ref,
    }


def probe_opencode_version(opencode_bin: Path, sandbox_root: Path, isolation: str = "auto") -> tuple[str, str]:
    """Verify the pinned binary runs cleanly under the chosen isolation mode."""
    mode = detect_isolation_mode(isolation)
    host_home = sandbox_root / "home"
    host_work = sandbox_root / "work"
    for d in (
        host_home / ".config" / "opencode",
        host_home / ".local" / "share" / "opencode",
        host_home / ".local" / "state" / "opencode",
        host_home / ".cache" / "opencode",
        host_work,
    ):
        d.mkdir(parents=True, exist_ok=True)
    try:
        if mode == "bwrap":
            env_map = _make_isolated_env(
                "/home/bench",
                "/home/bench/.config/opencode/opencode.json",
                "/home/bench/.local/share/opencode/opencode.db",
            )
            full_cmd = _wrap_bwrap(
                ["/opt/opencode/opencode", "--version"],
                opencode_bin=opencode_bin,
                host_home=host_home,
                host_work=host_work,
                env_map=env_map,
            )
            proc = subprocess.run(full_cmd, capture_output=True, text=True, timeout=30)
        else:
            env_map = _make_isolated_env(
                str(host_home),
                str(host_home / ".config" / "opencode" / "opencode.json"),
                str(host_home / ".local" / "share" / "opencode" / "opencode.db"),
            )
            proc = subprocess.run([str(opencode_bin), "--version"], cwd=host_work, env=env_map, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            raise RuntimeError(f"opencode --version failed under {mode}: {proc.stderr.strip()}")
        return mode, (proc.stdout.strip() or proc.stderr.strip())
    finally:
        shutil.rmtree(sandbox_root, ignore_errors=True)
