"""Tests for `yessir.metrics` (`MetricsLogger`, `json_safe`)."""

import json
import math
from pathlib import Path

import pytest

import yessir.metrics as metrics_mod
from yessir.metrics import MetricsLogger, json_safe


def test_json_safe_replaces_nan_and_inf():
    raw = {
        "loss": 0.25,
        "nan_rate": math.nan,
        "pos_inf": math.inf,
        "neg_inf": -math.inf,
        "count": 10,
        "splits": {"id": {"exact_match": 1.0, "carry_accuracy": math.nan}},
    }
    cleaned = json_safe(raw)
    assert cleaned == {
        "loss": 0.25,
        "nan_rate": None,
        "pos_inf": None,
        "neg_inf": None,
        "count": 10,
        "splits": {"id": {"exact_match": 1.0, "carry_accuracy": None}},
    }
    # Must be accepted by strict JSON (allow_nan=False).
    assert json.loads(json.dumps(cleaned, allow_nan=False)) == cleaned


def test_metrics_logger_writes_valid_jsonl(tmp_path: Path):
    metrics_path = tmp_path / "run" / "metrics.jsonl"
    logger = MetricsLogger(metrics_path)
    logger.log(1, {"loss": 1.5, "undef": math.nan})
    logger.log(2, {"loss": 0.5, "exact_match": 1.0})

    lines = metrics_path.read_text().splitlines()
    assert len(lines) == 2
    rec1 = json.loads(lines[0])
    rec2 = json.loads(lines[1])
    assert rec1["step"] == 1
    assert rec1["loss"] == 1.5
    assert rec1["undef"] is None
    assert isinstance(rec1["elapsed_sec"], float)
    assert rec2["step"] == 2
    assert rec2["exact_match"] == 1.0


def test_metrics_logger_clears_existing_file_on_reuse(tmp_path: Path):
    metrics_path = tmp_path / "run" / "train.jsonl"
    first = MetricsLogger(metrics_path)
    first.log(10, {"loss": 2.0})
    first.log(20, {"loss": 1.0})
    assert len(metrics_path.read_text().splitlines()) == 2

    second = MetricsLogger(metrics_path)
    assert not metrics_path.exists()
    second.log(1, {"loss": 0.75})

    lines = metrics_path.read_text().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["step"] == 1
    assert rec["loss"] == 0.75


def test_metrics_logger_pause_resume_excludes_paused_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    now = 100.0
    monkeypatch.setattr(metrics_mod.time, "monotonic", lambda: now)

    logger = MetricsLogger(tmp_path / "train.jsonl")
    assert logger.active_elapsed_sec() == 0.0

    now = 102.5
    assert logger.active_elapsed_sec() == 2.5

    logger.pause()
    now = 107.5
    # Active elapsed time freezes while paused, while wall-clock `elapsed_sec` advances.
    assert logger.active_elapsed_sec() == 2.5
    rec_paused = logger.log(
        1, {"train_elapsed_sec": logger.active_elapsed_sec(), "loss": 1.0}
    )
    assert rec_paused["elapsed_sec"] == 7.5
    assert rec_paused["train_elapsed_sec"] == 2.5

    logger.resume()
    now = 110.0
    assert logger.active_elapsed_sec() == 5.0
    rec_resumed = logger.log(
        2, {"train_elapsed_sec": logger.active_elapsed_sec(), "loss": 0.5}
    )
    assert rec_resumed["elapsed_sec"] == 10.0
    assert rec_resumed["train_elapsed_sec"] == 5.0


def test_metrics_logger_paused_context_manager_supports_nesting_and_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    now = 10.0
    monkeypatch.setattr(metrics_mod.time, "monotonic", lambda: now)

    logger = MetricsLogger(tmp_path / "train.jsonl")
    now = 11.25
    assert logger.active_elapsed_sec() == 1.25

    with logger.paused():
        now = 13.0
        with logger.paused():
            now = 16.0
        # Still inside the outer `paused()` block; clock remains frozen.
        now = 18.0
        assert logger.active_elapsed_sec() == 1.25
        now = 20.0

    now = 22.5
    assert logger.active_elapsed_sec() == 3.75

    # Exceptions inside `paused()` must still resume active-time accounting.
    with pytest.raises(ValueError, match="boom"), logger.paused():
        now = 25.5
        raise ValueError("boom")

    now = 27.0
    assert logger.active_elapsed_sec() == 5.25


def test_metrics_logger_resume_when_not_paused_raises(tmp_path: Path):
    logger = MetricsLogger(tmp_path / "train.jsonl")
    with pytest.raises(RuntimeError, match="not paused"):
        logger.resume()

    logger.pause()
    logger.resume()
    with pytest.raises(RuntimeError, match="not paused"):
        logger.resume()
