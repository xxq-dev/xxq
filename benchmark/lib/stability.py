"""Adaptive ramp-up / plateau detector for decode throughput stabilization.

Real long-context runs start slow (cold expert cache, GPU boost ramp, MTP warm-up), ramp up,
and then plateau. This tracker skips the initial warmup dip, records windowed tok/s into a
ramp curve, and detects when ``stable_windows`` consecutive windows agree within
``max_rel_spread`` so benchmarks stop only after throughput has stabilized.
"""
from __future__ import annotations

from typing import Any


class SteadyTracker:
    def __init__(
        self,
        *,
        window_tokens: int = 32,
        warmup_tokens: int = 32,
        min_tokens: int = 160,
        stable_windows: int = 3,
        max_rel_spread: float = 0.08,
    ) -> None:
        self.window_tokens = max(8, int(window_tokens))
        self.warmup_tokens = max(0, int(warmup_tokens))
        self.min_tokens = max(self.warmup_tokens + self.window_tokens, int(min_tokens))
        self.stable_windows = max(2, int(stable_windows))
        self.max_rel_spread = float(max_rel_spread)

        self._started = False
        self._win_start_tok = 0
        self._win_start_t = 0.0
        self._last_tok = 0
        self._last_t = 0.0
        self._warmup_done = (self.warmup_tokens == 0)
        self.windows: list[dict[str, float]] = []
        self.stabilized = False
        self.steady_tok_s = 0.0

    def update(self, total_tokens: int, now_s: float) -> bool:
        """Observe cumulative decoded tokens at monotonic time ``now_s``. Returns True once stable."""
        if total_tokens <= 0:
            return False
        if not self._started:
            self._started = True
            self._win_start_tok = total_tokens
            self._win_start_t = now_s
            self._last_tok = total_tokens
            self._last_t = now_s
            return False
        if total_tokens <= self._last_tok:
            return self.stabilized

        self._last_tok = total_tokens
        self._last_t = now_s

        if not self._warmup_done:
            if total_tokens - self._win_start_tok >= self.warmup_tokens:
                self._warmup_done = True
                self._win_start_tok = total_tokens
                self._win_start_t = now_s
            return False

        dt_tok = total_tokens - self._win_start_tok
        dt_s = now_s - self._win_start_t
        if dt_tok >= self.window_tokens and dt_s > 0.0:
            tps = dt_tok / dt_s
            self.windows.append({
                "at_token": float(total_tokens),
                "tokens": float(dt_tok),
                "elapsed_s": round(dt_s, 4),
                "tok_s": round(tps, 2),
            })
            self._win_start_tok = total_tokens
            self._win_start_t = now_s

            if total_tokens >= self.min_tokens and len(self.windows) >= self.stable_windows:
                tail = self.windows[-self.stable_windows:]
                rates = [w["tok_s"] for w in tail]
                mean_r = sum(rates) / len(rates)
                spread = (max(rates) - min(rates)) / mean_r if mean_r > 0 else 1.0
                if spread <= self.max_rel_spread:
                    tot_t = sum(w["tokens"] for w in tail)
                    tot_s = sum(w["elapsed_s"] for w in tail)
                    self.steady_tok_s = round(tot_t / tot_s, 2) if tot_s > 0 else round(mean_r, 2)
                    self.stabilized = True
                    return True
        return self.stabilized

    def finalize(self) -> dict[str, Any]:
        """Return final steady-state estimate and ramp curve even if cap hit before plateau."""
        if not self.stabilized and self.windows:
            rates = sorted(w["tok_s"] for w in self.windows)
            mid = len(rates) // 2
            med = rates[mid] if len(rates) % 2 == 1 else 0.5 * (rates[mid - 1] + rates[mid])
            steady = round(med, 2)
        else:
            steady = self.steady_tok_s
        curve = " -> ".join(f"{w['tok_s']:.1f}" for w in self.windows)
        return {
            "stabilized": self.stabilized,
            "steady_tok_s": steady,
            "window_count": len(self.windows),
            "windows": self.windows,
            "curve_str": curve,
            "last_tokens": self._last_tok,
        }
