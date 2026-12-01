"""Step-level JSONL metric logging (`MetricsLogger`, `json_safe`)."""

import json
import math
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def json_safe(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively replace non-finite floats (`NaN`, `±inf`) with `None` so JSON output is strictly valid."""
    cleaned: dict[str, Any] = {}
    for key, val in metrics.items():
        if isinstance(val, float) and not math.isfinite(val):
            cleaned[key] = None
        elif isinstance(val, Mapping):
            cleaned[key] = json_safe(val)
        else:
            cleaned[key] = val
    return cleaned


class MetricsLogger:
    """Writes `NaN`-safe JSON Lines records (`train.jsonl`, `eval.jsonl`) during a training run."""

    def __init__(self, path: Path, *, start_time: float | None = None) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.unlink(missing_ok=True)
        self._start_time = time.monotonic() if start_time is None else start_time
        self._paused_sec: float = 0.0
        self._pause_depth: int = 0
        self._pause_started_at: float | None = None

    def pause(self) -> None:
        """Pause active-time accounting; safe to nest with matching `resume()` calls."""
        if self._pause_depth == 0:
            self._pause_started_at = time.monotonic()
        self._pause_depth += 1

    def resume(self) -> None:
        """Resume active-time accounting after a matching `pause()` call."""
        if self._pause_depth == 0:
            raise RuntimeError("MetricsLogger.resume() called when not paused")
        self._pause_depth -= 1
        if self._pause_depth == 0:
            assert self._pause_started_at is not None
            self._paused_sec += time.monotonic() - self._pause_started_at
            self._pause_started_at = None

    @contextmanager
    def paused(self) -> Generator[None, None, None]:
        """Context manager that excludes its duration from `active_elapsed_sec()`."""
        self.pause()
        try:
            yield
        finally:
            self.resume()

    def active_elapsed_sec(self) -> float:
        """Return elapsed seconds since initialisation excluding paused intervals."""
        now = time.monotonic()
        total_paused = self._paused_sec
        if self._pause_started_at is not None:
            total_paused += now - self._pause_started_at
        return round(max(0.0, (now - self._start_time) - total_paused), 3)

    def log(self, step: int, metrics: Mapping[str, Any]) -> dict[str, Any]:
        """Append one JSON record with `step`, `elapsed_sec`, and `json_safe(metrics)`."""
        record: dict[str, Any] = {
            "step": step,
            "elapsed_sec": round(time.monotonic() - self._start_time, 3),
            **json_safe(metrics),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        return record
