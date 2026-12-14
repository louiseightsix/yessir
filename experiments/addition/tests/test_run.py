"""Tests for `experiments.addition.run`, `train_and_evaluate`, and CLI registration."""

import json
from pathlib import Path

import pytest

from experiments.__main__ import EXPERIMENTS
from experiments.addition.config import (
    AdditionAddressedArConfig,
    AdditionAddressedStepArConfig,
    AdditionArConfig,
    AdditionClsConfig,
    AdditionStepArConfig,
    AdditionStepForkConfig,
)
from experiments.addition.inputs import StepOrder
from experiments.addition.run import ADDITION_EXPERIMENT
from experiments.addition.run import main as addition_main
from yessir.experiment import run_experiments_cli


def test_addition_registered_in_top_level_experiments():
    names = [exp.name for exp in EXPERIMENTS]
    assert "addition" in names
    assert ADDITION_EXPERIMENT in EXPERIMENTS
    assert [v.name for v in ADDITION_EXPERIMENT.variants] == [
        "cls",
        "step_fork",
        "step_ar",
        "ar",
        "addressed_step_ar",
        "addressed_ar",
    ]


def test_addition_main_no_args_prints_help(capsys: pytest.CaptureFixture[str]):
    addition_main([])
    out = capsys.readouterr().out
    for name in (
        "cls",
        "step_fork",
        "step_ar",
        "ar",
        "addressed_step_ar",
        "addressed_ar",
    ):
        assert name in out


def test_dispatch_addition_cls_smoke_run_writes_headline_and_diagnostic_artefacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    run_dir = tmp_path / "2026-11-16-0000000-calm-heron"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "addition",
            "cls",
            "--out-dir",
            str(run_dir),
            "--bases",
            "2,4",
            "--min-length",
            "1",
            "--max-length",
            "3",
            "--eval-ood-bases",
            "3",
            "--eval-extrap-max-length",
            "5",
            "--eval-permuted-canonical",
            "--max-steps",
            "5",
            "--log-every",
            "2",
            "--batch-size",
            "4",
            "--num-eval-problems",
            "4",
            "--eval-batch-size",
            "2",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--no-fixed-d-model",
            "--d-scratch",
            "0",
        ],
    )
    assert eval_results is not None
    expected_headline_keys = [
        "exact_match",
        "step_accuracy",
        "ood_base3_exact_match",
        "ood_base3_step_accuracy",
        "extrap_len_exact_match",
        "extrap_len_step_accuracy",
        "permuted_exact_match",
        "permuted_step_accuracy",
    ]
    # Order matters: `web/` uses the first key (`exact_match`) as `headlineMetric`.
    assert list(eval_results.keys()) == expected_headline_keys
    for val in eval_results.values():
        assert 0.0 <= val <= 1.0

    config_file = run_dir / "config.json"
    train_file = run_dir / "train.jsonl"
    eval_jsonl_file = run_dir / "eval.jsonl"
    eval_file = run_dir / "eval.json"
    eval_splits_file = run_dir / "eval_splits.json"
    assert config_file.is_file()
    assert train_file.is_file()
    assert eval_jsonl_file.is_file()
    assert eval_file.is_file()
    assert eval_splits_file.is_file()

    config_payload = json.loads(config_file.read_text())
    assert config_payload["experiment"] == "addition"
    assert config_payload["variant"] == "cls"
    assert config_payload["device"] in ("cpu", "mps", "cuda")
    assert config_payload["dtype"] in ("float32", "bfloat16")
    loaded_cfg = AdditionClsConfig.from_dict(config_payload["config"])
    assert loaded_cfg.max_steps == 5
    assert loaded_cfg.log_every == 2
    assert loaded_cfg.eval_permuted_canonical is True

    # With max_steps=5 and log_every=2, steps 1, 2, 4, and 5 are logged;
    # each `cls` step at `batch_size=4` supervises `4 * 3 = 12` targets.
    train_lines = [json.loads(line) for line in train_file.read_text().splitlines()]
    assert [row["step"] for row in train_lines] == [1, 2, 4, 5]
    assert [row["tokens_seen"] for row in train_lines] == [12, 24, 48, 60]
    for row in train_lines:
        assert isinstance(row["elapsed_sec"], float)
        assert isinstance(row["train_elapsed_sec"], float)
        assert 0.0 <= row["train_elapsed_sec"] <= row["elapsed_sec"]
        assert isinstance(row["loss"], float)
        assert isinstance(row["lr"], float)

    eval_lines = [json.loads(line) for line in eval_jsonl_file.read_text().splitlines()]
    assert len(eval_lines) == 1
    assert isinstance(eval_lines[0]["elapsed_sec"], float)
    assert isinstance(eval_lines[0]["train_elapsed_sec"], float)
    assert 0.0 <= eval_lines[0]["train_elapsed_sec"] <= eval_lines[0]["elapsed_sec"]

    loaded_eval = json.loads(eval_file.read_text())
    assert list(loaded_eval.keys()) == expected_headline_keys
    assert loaded_eval == eval_results

    loaded_splits = json.loads(eval_splits_file.read_text())
    expected_split_metric_keys = {
        "exact_match",
        "step_accuracy",
        "oracle_step_accuracy",
        "digit_accuracy",
        "carry_out_accuracy",
        "carry_accuracy",
        "ripple_carry_accuracy",
        "halt_accuracy",
        "address_accuracy",
        "syntax_malformation",
        "out_of_alphabet",
        "prior_intrusion",
        "procedural_error",
    }
    # Top-level splits are always present; multi-base splits (`id`, `extrap_len`)
    # also emit `{split}_base{b}` slices, while `permuted` on `--bases 2,4`
    # excludes B=2 (`permuted.bases == (4,)`), so no `permuted_base*` slice is emitted.
    assert {"id", "ood_base3", "extrap_len", "permuted"}.issubset(loaded_splits.keys())
    assert not any(k.startswith("permuted_base") for k in loaded_splits)
    assert not any(k.startswith("ood_base3_base") for k in loaded_splits)
    assert any(k in loaded_splits for k in ("id_base2", "id_base4"))
    assert any(k in loaded_splits for k in ("extrap_len_base2", "extrap_len_base4"))
    for split_dict in loaded_splits.values():
        assert set(split_dict.keys()) == expected_split_metric_keys
    for split_name, prefix in (
        ("id", ""),
        ("ood_base3", "ood_base3_"),
        ("extrap_len", "extrap_len_"),
        ("permuted", "permuted_"),
    ):
        split_dict = loaded_splits[split_name]
        assert split_dict["exact_match"] == loaded_eval[f"{prefix}exact_match"]
        assert split_dict["step_accuracy"] == loaded_eval[f"{prefix}step_accuracy"]

    out = capsys.readouterr().out
    assert "[addition:cls] Starting run:" in out
    assert f"device={config_payload['device']}, dtype={config_payload['dtype']}" in out
    assert "[addition:cls] step=1/5 loss=" in out
    assert "[addition:cls] step=3/5" not in out
    assert "[addition:cls] step=5/5 loss=" in out
    assert "[addition:cls] eval[id] (4 problems):" in out
    assert "[addition:cls] eval[ood_base3] (4 problems):" in out
    assert f"artefacts written to {run_dir}" in out


def test_dispatch_addition_step_fork_smoke_run_writes_artefacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    run_dir = tmp_path / "2026-11-16-0000000-brisk-finch"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "addition",
            "step_fork",
            "--out-dir",
            str(run_dir),
            "--bases",
            "2,4",
            "--min-length",
            "1",
            "--max-length",
            "2",
            "--eval-ood-bases",
            "3",
            "--eval-extrap-max-length",
            "4",
            "--max-steps",
            "2",
            "--batch-size",
            "4",
            "--grad-accum-steps",
            "2",
            "--max-grad-norm",
            "none",
            "--num-eval-problems",
            "3",
            "--eval-batch-size",
            "2",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--no-fixed-d-model",
            "--d-scratch",
            "0",
        ],
    )
    assert eval_results is not None
    assert list(eval_results.keys()) == [
        "exact_match",
        "step_accuracy",
        "ood_base3_exact_match",
        "ood_base3_step_accuracy",
        "extrap_len_exact_match",
        "extrap_len_step_accuracy",
        "permuted_exact_match",
        "permuted_step_accuracy",
    ]

    config_payload = json.loads((run_dir / "config.json").read_text())
    assert config_payload["experiment"] == "addition"
    assert config_payload["variant"] == "step_fork"
    loaded_cfg = AdditionStepForkConfig.from_dict(config_payload["config"])
    assert loaded_cfg.batch_size == 4
    assert loaded_cfg.grad_accum_steps == 2
    assert loaded_cfg.max_grad_norm is None
    assert (run_dir / "eval.json").is_file()
    assert (run_dir / "eval_splits.json").is_file()

    out = capsys.readouterr().out
    assert "[addition:step_fork] Starting run:" in out


def test_dispatch_addition_step_ar_smoke_run_writes_artefacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    run_dir = tmp_path / "2026-11-16-0000000-amber-wren"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "addition",
            "step_ar",
            "--out-dir",
            str(run_dir),
            "--bases",
            "2,4",
            "--min-length",
            "1",
            "--max-length",
            "2",
            "--eval-ood-bases",
            "3",
            "--eval-extrap-max-length",
            "4",
            "--step-order",
            "carry_first",
            "--use-query-tokens",
            "--max-steps",
            "2",
            "--batch-size",
            "2",
            "--num-eval-problems",
            "3",
            "--eval-batch-size",
            "2",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--no-fixed-d-model",
            "--d-scratch",
            "0",
        ],
    )
    assert eval_results is not None
    assert "exact_match" in eval_results

    config_payload = json.loads((run_dir / "config.json").read_text())
    assert config_payload["experiment"] == "addition"
    assert config_payload["variant"] == "step_ar"
    loaded_cfg = AdditionStepArConfig.from_dict(config_payload["config"])
    assert loaded_cfg.step_order == StepOrder.CARRY_FIRST
    assert loaded_cfg.use_query_tokens is True
    assert (run_dir / "eval.json").is_file()
    assert (run_dir / "eval_splits.json").is_file()

    out = capsys.readouterr().out
    assert "[addition:step_ar] Starting run:" in out


def test_dispatch_addition_ar_smoke_run_writes_artefacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    run_dir = tmp_path / "2026-11-16-0000000-swift-otter"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "addition",
            "ar",
            "--out-dir",
            str(run_dir),
            "--bases",
            "2,4",
            "--min-length",
            "1",
            "--max-length",
            "2",
            "--eval-ood-bases",
            "3",
            "--eval-extrap-max-length",
            "4",
            "--step-order",
            "carry_first",
            "--use-query-tokens",
            "--max-steps",
            "2",
            "--batch-size",
            "2",
            "--num-eval-problems",
            "3",
            "--eval-batch-size",
            "2",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--d-scratch",
            "0",
        ],
    )
    assert eval_results is not None
    assert "exact_match" in eval_results

    config_payload = json.loads((run_dir / "config.json").read_text())
    assert config_payload["experiment"] == "addition"
    assert config_payload["variant"] == "ar"
    loaded_cfg = AdditionArConfig.from_dict(config_payload["config"])
    assert loaded_cfg.step_order == StepOrder.CARRY_FIRST
    assert loaded_cfg.use_query_tokens is True
    assert (run_dir / "eval.json").is_file()
    assert (run_dir / "eval_splits.json").is_file()

    out = capsys.readouterr().out
    assert "[addition:ar] Starting run:" in out


def test_dispatch_addition_addressed_step_ar_zero_preamble_smoke_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    run_dir = tmp_path / "2026-11-16-0000000-calm-heron"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "addition",
            "addressed_step_ar",
            "--out-dir",
            str(run_dir),
            "--bases",
            "2,4",
            "--min-length",
            "1",
            "--max-length",
            "4",
            "--eval-ood-bases",
            "3",
            "--eval-extrap-max-length",
            "6",
            "--step-order",
            "carry_first",
            "--use-query-tokens",
            "--no-include-alphabet",
            "--max-steps",
            "2",
            "--batch-size",
            "2",
            "--num-eval-problems",
            "3",
            "--eval-batch-size",
            "2",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--no-fixed-d-model",
            "--d-scratch",
            "0",
        ],
    )
    assert eval_results is not None
    assert "exact_match" in eval_results
    assert "ood_base3_exact_match" in eval_results

    config_payload = json.loads((run_dir / "config.json").read_text())
    assert config_payload["experiment"] == "addition"
    assert config_payload["variant"] == "addressed_step_ar"
    loaded_cfg = AdditionAddressedStepArConfig.from_dict(config_payload["config"])
    assert loaded_cfg.step_order == StepOrder.CARRY_FIRST
    assert loaded_cfg.use_query_tokens is True
    assert loaded_cfg.include_alphabet is False
    assert (run_dir / "eval.json").is_file()
    assert (run_dir / "eval_splits.json").is_file()

    out = capsys.readouterr().out
    assert "[addition:addressed_step_ar] Starting run:" in out


def test_dispatch_addition_addressed_ar_zero_preamble_smoke_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    run_dir = tmp_path / "2026-11-16-0000000-vivid-ibis"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "addition",
            "addressed_ar",
            "--out-dir",
            str(run_dir),
            "--bases",
            "2,4",
            "--min-length",
            "1",
            "--max-length",
            "4",
            "--eval-ood-bases",
            "3",
            "--eval-extrap-max-length",
            "6",
            "--step-order",
            "carry_first",
            "--use-query-tokens",
            "--no-include-alphabet",
            "--max-steps",
            "2",
            "--batch-size",
            "2",
            "--num-eval-problems",
            "3",
            "--eval-batch-size",
            "2",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--d-scratch",
            "0",
        ],
    )
    assert eval_results is not None
    assert "exact_match" in eval_results
    assert "ood_base3_exact_match" in eval_results

    config_payload = json.loads((run_dir / "config.json").read_text())
    assert config_payload["experiment"] == "addition"
    assert config_payload["variant"] == "addressed_ar"
    loaded_cfg = AdditionAddressedArConfig.from_dict(config_payload["config"])
    assert loaded_cfg.step_order == StepOrder.CARRY_FIRST
    assert loaded_cfg.use_query_tokens is True
    assert loaded_cfg.include_alphabet is False
    assert (run_dir / "eval.json").is_file()
    assert (run_dir / "eval_splits.json").is_file()

    out = capsys.readouterr().out
    assert "[addition:addressed_ar] Starting run:" in out


def test_addition_periodic_eval_every_records_eval_jsonl_without_perturbing_training(
    tmp_path: Path,
):
    periodic_dir = tmp_path / "periodic"
    final_only_dir = tmp_path / "final_only"
    common_args = [
        "addition",
        "step_ar",
        "--bases",
        "2,4",
        "--min-length",
        "1",
        "--max-length",
        "2",
        "--eval-ood-bases",
        "3",
        "--eval-extrap-max-length",
        "4",
        "--max-steps",
        "5",
        "--log-every",
        "2",
        "--batch-size",
        "2",
        "--num-eval-problems",
        "3",
        "--eval-batch-size",
        "2",
        "--n-layers",
        "1",
        "--n-heads",
        "4",
        "--d-ff",
        "32",
        "--d-position",
        "8",
        "--d-scratch",
        "0",
        "--seed",
        "77",
    ]
    res_periodic = run_experiments_cli(
        EXPERIMENTS,
        [*common_args, "--out-dir", str(periodic_dir), "--eval-every", "2"],
    )
    res_final = run_experiments_cli(
        EXPERIMENTS,
        [*common_args, "--out-dir", str(final_only_dir), "--eval-every", "0"],
    )
    assert res_periodic == res_final

    # Training steps, losses, LRs, and cumulative `tokens_seen` must be identical regardless of mid-training evaluations.
    periodic_train_rows = [
        json.loads(line)
        for line in (periodic_dir / "train.jsonl").read_text().splitlines()
    ]
    for row in periodic_train_rows:
        assert isinstance(row["elapsed_sec"], float)
        assert isinstance(row["train_elapsed_sec"], float)
        assert 0.0 <= row["train_elapsed_sec"] <= row["elapsed_sec"]
    periodic_train = [
        (row["step"], row["loss"], row["lr"], row["tokens_seen"])
        for row in periodic_train_rows
    ]
    final_train = [
        (row["step"], row["loss"], row["lr"], row["tokens_seen"])
        for row in (
            json.loads(line)
            for line in (final_only_dir / "train.jsonl").read_text().splitlines()
        )
    ]
    assert [step for step, _, _, _ in periodic_train] == [1, 2, 4, 5]
    assert [toks for _, _, _, toks in periodic_train] == [6, 12, 24, 30]
    assert periodic_train == final_train
    assert json.loads((periodic_dir / "eval_splits.json").read_text()) == json.loads(
        (final_only_dir / "eval_splits.json").read_text()
    )

    eval_rows = [
        json.loads(line)
        for line in (periodic_dir / "eval.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in eval_rows] == [2, 4, 5]
    headline_keys = [
        "exact_match",
        "step_accuracy",
        "ood_base3_exact_match",
        "ood_base3_step_accuracy",
        "extrap_len_exact_match",
        "extrap_len_step_accuracy",
        "permuted_exact_match",
        "permuted_step_accuracy",
    ]
    for row in eval_rows:
        assert isinstance(row["elapsed_sec"], float)
        assert isinstance(row["train_elapsed_sec"], float)
        assert 0.0 <= row["train_elapsed_sec"] <= row["elapsed_sec"]
        for key in headline_keys:
            assert 0.0 <= row[key] <= 1.0
        assert {"id", "ood_base3", "extrap_len", "permuted"}.issubset(
            row["splits"].keys()
        )
        assert any(k in row["splits"] for k in ("id_base2", "id_base4"))
        assert any(k in row["splits"] for k in ("extrap_len_base2", "extrap_len_base4"))
        assert row["splits"]["id"]["exact_match"] == row["exact_match"]
        assert row["splits"]["ood_base3"]["exact_match"] == row["ood_base3_exact_match"]
        assert len(row["splits"]["id"]) == 13

    assert {k: eval_rows[-1][k] for k in headline_keys} == res_periodic
    assert eval_rows[-1]["splits"] == json.loads(
        (periodic_dir / "eval_splits.json").read_text()
    )


def test_addition_dtype_flag_rejects_unsupported_bf16_on_cpu_before_writing(
    tmp_path: Path,
):
    bf16_dir = tmp_path / "cpu_bf16_rejected"
    with pytest.raises(
        ValueError,
        match="device 'cpu' does not have hardware bfloat16 support",
    ):
        run_experiments_cli(
            EXPERIMENTS,
            [
                "addition",
                "ar",
                "--device",
                "cpu",
                "--dtype",
                "bfloat16",
                "--out-dir",
                str(bf16_dir),
                "--max-steps",
                "1",
            ],
        )
    assert not bf16_dir.exists()


def test_addition_interior_length_gap_smoke_run_writes_interp_len_artefacts(
    tmp_path: Path,
):
    """Interior length-gap CLI run records `interp_len` across `eval.json`, `eval_splits.json`, and `eval.jsonl`."""
    run_dir = tmp_path / "2026-11-30-0000000-interp-smoke"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "addition",
            "ar",
            "--out-dir",
            str(run_dir),
            "--bases",
            "2,4",
            "--min-length",
            "1",
            "--max-length",
            "6",
            "--exclude-min-length",
            "3",
            "--exclude-max-length",
            "4",
            "--eval-ood-bases",
            "3",
            "--eval-extrap-max-length",
            "8",
            "--max-steps",
            "3",
            "--eval-every",
            "2",
            "--batch-size",
            "2",
            "--num-eval-problems",
            "4",
            "--eval-batch-size",
            "2",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--d-scratch",
            "0",
        ],
    )
    assert eval_results is not None
    expected_headline_keys = [
        "exact_match",
        "step_accuracy",
        "ood_base3_exact_match",
        "ood_base3_step_accuracy",
        "interp_len_exact_match",
        "interp_len_step_accuracy",
        "extrap_len_exact_match",
        "extrap_len_step_accuracy",
        "permuted_exact_match",
        "permuted_step_accuracy",
    ]
    assert list(eval_results.keys()) == expected_headline_keys

    config_payload = json.loads((run_dir / "config.json").read_text())
    loaded_cfg = AdditionArConfig.from_dict(config_payload["config"])
    assert loaded_cfg.exclude_min_length == 3
    assert loaded_cfg.exclude_max_length == 4
    assert loaded_cfg.exclude_length_range == (3, 4)

    loaded_eval = json.loads((run_dir / "eval.json").read_text())
    assert loaded_eval == eval_results

    loaded_splits = json.loads((run_dir / "eval_splits.json").read_text())
    assert {"id", "ood_base3", "interp_len", "extrap_len", "permuted"}.issubset(
        loaded_splits.keys()
    )
    assert any(k in loaded_splits for k in ("interp_len_base2", "interp_len_base4"))
    assert (
        loaded_splits["interp_len"]["exact_match"]
        == loaded_eval["interp_len_exact_match"]
    )
    assert (
        loaded_splits["interp_len"]["step_accuracy"]
        == loaded_eval["interp_len_step_accuracy"]
    )

    eval_rows = [
        json.loads(line) for line in (run_dir / "eval.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in eval_rows] == [2, 3]
    for row in eval_rows:
        assert 0.0 <= row["interp_len_exact_match"] <= 1.0
        assert 0.0 <= row["interp_len_step_accuracy"] <= 1.0
        assert "interp_len" in row["splits"]
        assert (
            row["splits"]["interp_len"]["exact_match"] == row["interp_len_exact_match"]
        )
    assert eval_rows[-1]["splits"] == loaded_splits


def test_addition_eval_carry_chain_smoke_run_writes_carry_chain_artefacts(
    tmp_path: Path,
):
    """Opt-in `--eval-carry-chain` records `carry_chain` and `ripple_carry_accuracy` across artefacts."""
    run_dir = tmp_path / "2026-12-01-0000000-carry-chain-smoke"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "addition",
            "ar",
            "--out-dir",
            str(run_dir),
            "--bases",
            "2,4",
            "--min-length",
            "1",
            "--max-length",
            "6",
            "--eval-ood-bases",
            "",
            "--eval-extrap-max-length",
            "none",
            "--no-eval-permuted-canonical",
            "--eval-carry-chain",
            "--max-steps",
            "2",
            "--eval-every",
            "1",
            "--batch-size",
            "2",
            "--num-eval-problems",
            "16",
            "--eval-batch-size",
            "8",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--d-scratch",
            "0",
        ],
    )
    assert eval_results is not None
    expected_headline_keys = [
        "exact_match",
        "step_accuracy",
        "carry_chain_exact_match",
        "carry_chain_step_accuracy",
    ]
    assert list(eval_results.keys()) == expected_headline_keys

    config_payload = json.loads((run_dir / "config.json").read_text())
    loaded_cfg = AdditionArConfig.from_dict(config_payload["config"])
    assert loaded_cfg.eval_carry_chain is True

    loaded_eval = json.loads((run_dir / "eval.json").read_text())
    assert loaded_eval == eval_results

    loaded_splits = json.loads((run_dir / "eval_splits.json").read_text())
    assert {"id", "carry_chain"}.issubset(loaded_splits.keys())
    assert any(k in loaded_splits for k in ("carry_chain_base2", "carry_chain_base4"))
    cc_metrics = loaded_splits["carry_chain"]
    assert cc_metrics["exact_match"] == loaded_eval["carry_chain_exact_match"]
    assert cc_metrics["step_accuracy"] == loaded_eval["carry_chain_step_accuracy"]
    assert isinstance(cc_metrics["ripple_carry_accuracy"], float)
    assert 0.0 <= cc_metrics["ripple_carry_accuracy"] <= 1.0

    eval_rows = [
        json.loads(line) for line in (run_dir / "eval.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in eval_rows] == [1, 2]
    for row in eval_rows:
        assert 0.0 <= row["carry_chain_exact_match"] <= 1.0
        assert 0.0 <= row["carry_chain_step_accuracy"] <= 1.0
        assert "carry_chain" in row["splits"]
        assert (
            row["splits"]["carry_chain"]["exact_match"]
            == row["carry_chain_exact_match"]
        )
    assert eval_rows[-1]["splits"] == loaded_splits


def test_all_addition_variant_datasets_forward_exclude_length_range():
    """Every variant dataset accepts `exclude_length_range` and never emits lengths inside the gap."""
    import itertools

    from experiments.addition.inputs import AdditionToken, TokenType
    from experiments.addition.variants.addressed_ar.dataset import (
        AdditionAddressedArDataset,
    )
    from experiments.addition.variants.addressed_step_ar.dataset import (
        AdditionAddressedStepArDataset,
    )
    from experiments.addition.variants.ar.dataset import AdditionArDataset
    from experiments.addition.variants.cls.dataset import AdditionClsDataset
    from experiments.addition.variants.step_ar.dataset import AdditionStepArDataset
    from experiments.addition.variants.step_fork.dataset import AdditionStepForkDataset
    from yessir.special_tokens import SpecialToken

    # Unaddressed variants: prefix is `[BOS] alphabet [SEP] a [SEP] b [SEP] ...`
    for dataset_cls in (
        AdditionClsDataset,
        AdditionStepForkDataset,
        AdditionStepArDataset,
        AdditionArDataset,
    ):
        ds = dataset_cls(
            bases=(2, 4),
            min_length=1,
            max_length=8,
            exclude_length_range=(4, 5),
            seed=11,
        )
        for ex in itertools.islice(ds, 30):
            seps = [
                idx
                for idx, tok in enumerate(ex.example.input_ids)
                if tok == SpecialToken.SEP
            ]
            len_a = seps[1] - seps[0] - 1
            len_b = seps[2] - seps[1] - 1
            assert not (4 <= len_a <= 5)
            assert not (4 <= len_b <= 5)

    # Addressed variants (including `include_alphabet=False`): count `[IDX]` entries in `a` and `b`.
    for dataset_cls in (AdditionAddressedStepArDataset, AdditionAddressedArDataset):
        for include_alphabet in (True, False):
            ds = dataset_cls(
                bases=(2, 4),
                min_length=1,
                max_length=8,
                exclude_length_range=(4, 5),
                include_alphabet=include_alphabet,
                seed=11,
            )
            for ex in itertools.islice(ds, 30):
                ids = ex.example.input_ids
                seps = [idx for idx, tok in enumerate(ids) if tok == SpecialToken.SEP]
                a_start = seps[0] + 1 if include_alphabet else 1
                a_end = seps[1] if include_alphabet else seps[0]
                b_start = a_end + 1
                b_end = seps[2] if include_alphabet else seps[1]
                len_a = sum(1 for tok in ids[a_start:a_end] if tok == AdditionToken.IDX)
                len_b = sum(1 for tok in ids[b_start:b_end] if tok == AdditionToken.IDX)
                assert not (4 <= len_a <= 5)
                assert not (4 <= len_b <= 5)
                if not include_alphabet and ex.example.token_type_ids is not None:
                    assert TokenType.ALPHABET not in ex.example.token_type_ids


def test_dispatch_addition_ar_and_cls_with_use_rope(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    ar_dir = tmp_path / "2026-12-14-0000000-rope-ar"
    ar_eval = run_experiments_cli(
        EXPERIMENTS,
        [
            "addition",
            "ar",
            "--out-dir",
            str(ar_dir),
            "--bases",
            "2,4",
            "--min-length",
            "1",
            "--max-length",
            "3",
            "--eval-ood-bases",
            "3",
            "--eval-extrap-max-length",
            "5",
            "--use-rope",
            "--use-ssmax",
            "--max-steps",
            "4",
            "--log-every",
            "2",
            "--batch-size",
            "4",
            "--num-eval-problems",
            "4",
            "--eval-batch-size",
            "2",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--d-scratch",
            "0",
        ],
    )
    assert ar_eval is not None
    out = capsys.readouterr().out
    assert "ssmax=True, rope=True" in out
    ar_cfg = json.loads((ar_dir / "config.json").read_text(encoding="utf-8"))
    assert ar_cfg["config"]["use_rope"] is True
    assert ar_cfg["config"]["use_ssmax"] is True

    cls_dir = tmp_path / "2026-12-14-0000000-rope-cls"
    cls_eval = run_experiments_cli(
        EXPERIMENTS,
        [
            "addition",
            "cls",
            "--out-dir",
            str(cls_dir),
            "--bases",
            "2,4",
            "--min-length",
            "1",
            "--max-length",
            "3",
            "--eval-ood-bases",
            "none",
            "--eval-extrap-max-length",
            "none",
            "--no-eval-permuted-canonical",
            "--embedding-mode",
            "token_type_nope",
            "--use-rope",
            "--max-steps",
            "2",
            "--log-every",
            "2",
            "--batch-size",
            "4",
            "--num-eval-problems",
            "4",
            "--eval-batch-size",
            "2",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--no-fixed-d-model",
            "--d-scratch",
            "16",
        ],
    )
    assert cls_eval is not None
    out_cls = capsys.readouterr().out
    assert "rope=True" in out_cls
    cls_cfg = json.loads((cls_dir / "config.json").read_text(encoding="utf-8"))
    assert cls_cfg["config"]["use_rope"] is True
    assert cls_cfg["config"]["embedding_mode"] == "token_type_nope"


def test_rope_batched_kv_cache_matches_uncached_rollout_across_addition_variants():
    """Batched KV-cached evaluation with `use_rope=True` matches uncached single-problem rollout."""
    from itertools import islice

    from experiments.addition.inputs import EmbeddingMode, iter_problems
    from experiments.addition.variants.addressed_ar.evaluation import (
        evaluate_addressed_ar,
    )
    from experiments.addition.variants.addressed_step_ar.evaluation import (
        evaluate_addressed_step_ar,
    )
    from experiments.addition.variants.ar.evaluation import evaluate_ar
    from yessir.heads import HeadType
    from yessir.model import Transformer
    from yessir.training import seed_everything

    problems = list(
        islice(iter_problems(bases=(2, 4, 8), min_length=1, max_length=5, seed=77), 8)
    )
    seed_everything(7)
    model = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=2,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=16,
        use_ssmax=True,
        use_rope=True,
    ).eval()

    # Comparing `batch_size=1` (no padding) vs `batch_size=4` (mixed lengths + left-padding,
    # including left-padded tails after cached headers in `addressed_step_ar`) verifies
    # exact RoPE position invariance under batched KV-cached decoding.
    assert evaluate_ar(model, problems, num_problems=8, batch_size=4) == evaluate_ar(
        model, problems, num_problems=8, batch_size=1
    )
    assert evaluate_addressed_ar(
        model,
        problems,
        num_problems=8,
        batch_size=4,
        use_value_token=True,
        permute_operands=True,
    ) == evaluate_addressed_ar(
        model,
        problems,
        num_problems=8,
        batch_size=1,
        use_value_token=True,
        permute_operands=True,
    )
    assert evaluate_addressed_step_ar(
        model,
        problems,
        num_problems=8,
        batch_size=4,
        embedding_mode=EmbeddingMode.NOPE,
    ) == evaluate_addressed_step_ar(
        model,
        problems,
        num_problems=8,
        batch_size=1,
        embedding_mode=EmbeddingMode.NOPE,
    )
