"""Tests for `experiments.successor.run` and the top-level `experiments` CLI dispatcher."""

import json
from pathlib import Path

import pytest

from experiments.__main__ import EXPERIMENTS
from experiments.__main__ import main as experiments_main
from experiments.successor.config import SuccessorClsConfig, SuccessorConfig
from experiments.successor.run import SUCCESSOR_EXPERIMENT
from yessir.experiment import run_experiments_cli


def test_successor_registered_in_top_level_experiments():
    names = [exp.name for exp in EXPERIMENTS]
    assert "successor" in names
    assert SUCCESSOR_EXPERIMENT in EXPERIMENTS
    assert [v.name for v in SUCCESSOR_EXPERIMENT.variants] == ["cls", "ar"]


def test_dispatch_successor_smoke_run_writes_artefacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    run_dir = tmp_path / "2026-11-12-953e4d9-amber-falcon"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "successor",
            "cls",
            "--out-dir",
            str(run_dir),
            "--max-steps",
            "2",
            "--batch-size",
            "4",
            "--num-eval-problems",
            "4",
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
    assert set(eval_results.keys()) == {
        "exact_match",
        "step_accuracy",
        "halt_accuracy",
        "wrap_around_accuracy",
    }
    assert 0.0 <= eval_results["exact_match"] <= 1.0
    assert 0.0 <= eval_results["step_accuracy"] <= 1.0
    assert 0.0 <= eval_results["halt_accuracy"] <= 1.0
    assert eval_results["wrap_around_accuracy"] is None or (
        0.0 <= eval_results["wrap_around_accuracy"] <= 1.0
    )

    # Verify config.json, train.jsonl, eval.jsonl, eval.json, and eval_splits.json were written.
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
    assert not (run_dir / "eval_corruption.json").exists()
    assert not (run_dir / "model.pt").exists()

    config_payload = json.loads(config_file.read_text())
    assert config_payload["experiment"] == "successor"
    assert config_payload["variant"] == "cls"
    assert config_payload["device"] in ("cpu", "mps", "cuda")
    assert config_payload["dtype"] in ("float32", "bfloat16")
    assert "git_commit_sha" in config_payload
    loaded_cfg = SuccessorClsConfig.from_dict(config_payload["config"])
    assert loaded_cfg.max_steps == 2
    assert loaded_cfg.n_layers == 1

    train_lines = [json.loads(line) for line in train_file.read_text().splitlines()]
    assert len(train_lines) == 2
    for row in train_lines:
        assert isinstance(row["elapsed_sec"], float)
        assert isinstance(row["train_elapsed_sec"], float)
        assert 0.0 <= row["train_elapsed_sec"] <= row["elapsed_sec"]
    assert train_lines[0]["step"] == 1
    assert isinstance(train_lines[0]["loss"], float)
    assert isinstance(train_lines[0]["lr"], float)
    # `cls` `single_pass` at `L=3`, `batch_size=4` supervises `2 * 3 * 4 = 24` targets per step.
    assert train_lines[0]["tokens_seen"] == 24
    assert train_lines[1]["step"] == 2
    assert isinstance(train_lines[1]["loss"], float)
    assert train_lines[1]["lr"] < train_lines[0]["lr"]
    assert train_lines[1]["tokens_seen"] == 48

    eval_lines = [json.loads(line) for line in eval_jsonl_file.read_text().splitlines()]
    assert len(eval_lines) == 1
    assert isinstance(eval_lines[0]["elapsed_sec"], float)
    assert isinstance(eval_lines[0]["train_elapsed_sec"], float)
    assert 0.0 <= eval_lines[0]["train_elapsed_sec"] <= eval_lines[0]["elapsed_sec"]

    loaded_eval = json.loads(eval_file.read_text())
    assert loaded_eval == eval_results

    loaded_eval_splits = json.loads(eval_splits_file.read_text())
    assert loaded_eval_splits == {"id": eval_results}
    assert "wrap_around_accuracy" in loaded_eval_splits["id"]

    out = capsys.readouterr().out
    assert "[successor:cls] Starting run: B=4, L=3" in out
    assert f"device={config_payload['device']}, dtype={config_payload['dtype']}" in out
    assert "[successor:cls] step=1/2 loss=" in out
    assert "[successor:cls] step=2/2 loss=" in out
    assert "[successor:cls] eval (4 problems):" in out
    assert f"artefacts written to {run_dir}" in out


def test_experiments_main_no_args_prints_help(capsys: pytest.CaptureFixture[str]):
    experiments_main([])
    out = capsys.readouterr().out
    assert "successor" in out


def test_dispatch_successor_ar_smoke_run_writes_artefacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    run_dir = tmp_path / "2026-11-12-953e4d9-quiet-otter"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "successor",
            "ar",
            "--out-dir",
            str(run_dir),
            "--max-steps",
            "5",
            "--log-every",
            "2",
            "--batch-size",
            "4",
            "--num-eval-problems",
            "4",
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
    assert set(eval_results.keys()) == {
        "exact_match",
        "step_accuracy",
        "halt_accuracy",
        "wrap_around_accuracy",
    }
    assert json.loads((run_dir / "eval.json").read_text()) == eval_results
    assert json.loads((run_dir / "eval_splits.json").read_text()) == {
        "id": eval_results
    }
    config_payload = json.loads((run_dir / "config.json").read_text())
    assert config_payload["experiment"] == "successor"
    assert config_payload["variant"] == "ar"
    assert config_payload["device"] in ("cpu", "mps", "cuda")
    assert config_payload["dtype"] in ("float32", "bfloat16")
    loaded_cfg = SuccessorConfig.from_dict(config_payload["config"])
    assert loaded_cfg.max_steps == 5
    assert loaded_cfg.log_every == 2
    train_steps = [
        json.loads(line)["step"]
        for line in (run_dir / "train.jsonl").read_text().splitlines()
    ]
    assert train_steps == [1, 2, 4, 5]
    out = capsys.readouterr().out
    assert "[successor:ar] Starting run:" in out
    assert f"dtype={config_payload['dtype']}" in out


def test_successor_dtype_flag_float32_and_unsupported_bf16_on_cpu(
    tmp_path: Path,
):
    fp32_dir = tmp_path / "cpu_fp32"
    run_experiments_cli(
        EXPERIMENTS,
        [
            "successor",
            "ar",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--out-dir",
            str(fp32_dir),
            "--max-steps",
            "1",
            "--batch-size",
            "2",
            "--num-eval-problems",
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
    cfg = json.loads((fp32_dir / "config.json").read_text())
    assert cfg["device"] == "cpu"
    assert cfg["dtype"] == "float32"

    bf16_dir = tmp_path / "cpu_bf16_rejected"
    with pytest.raises(
        ValueError,
        match="device 'cpu' does not have hardware bfloat16 support",
    ):
        run_experiments_cli(
            EXPERIMENTS,
            [
                "successor",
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


@pytest.mark.parametrize(
    ("variant", "extra_args", "expected_tokens"),
    [
        ("cls", ["--d-position", "8"], [24, 48, 72, 96, 120]),
        ("ar", [], [16, 32, 48, 64, 80]),
    ],
)
def test_successor_periodic_eval_every_records_history_without_perturbing_training(
    tmp_path: Path,
    variant: str,
    extra_args: list[str],
    expected_tokens: list[int],
):
    periodic_dir = tmp_path / f"periodic_{variant}"
    final_only_dir = tmp_path / f"final_only_{variant}"
    common_args = [
        "successor",
        variant,
        "--max-steps",
        "5",
        "--log-every",
        "1",
        "--batch-size",
        "4",
        "--num-eval-problems",
        "4",
        "--n-layers",
        "1",
        "--n-heads",
        "4",
        "--d-ff",
        "32",
        "--d-scratch",
        "0",
        "--seed",
        "123",
        *extra_args,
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

    periodic_train_rows = [
        json.loads(line)
        for line in (periodic_dir / "train.jsonl").read_text().splitlines()
    ]
    for row in periodic_train_rows:
        assert isinstance(row["elapsed_sec"], float)
        assert isinstance(row["train_elapsed_sec"], float)
        assert 0.0 <= row["train_elapsed_sec"] <= row["elapsed_sec"]
    periodic_train = [
        (row["loss"], row["lr"], row["tokens_seen"]) for row in periodic_train_rows
    ]
    final_train = [
        (row["loss"], row["lr"], row["tokens_seen"])
        for row in (
            json.loads(line)
            for line in (final_only_dir / "train.jsonl").read_text().splitlines()
        )
    ]
    assert periodic_train == final_train
    assert [toks for _, _, toks in periodic_train] == expected_tokens

    eval_rows = [
        json.loads(line)
        for line in (periodic_dir / "eval.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in eval_rows] == [2, 4, 5]
    for row in eval_rows:
        assert isinstance(row["elapsed_sec"], float)
        assert isinstance(row["train_elapsed_sec"], float)
        assert 0.0 <= row["train_elapsed_sec"] <= row["elapsed_sec"]
        assert row["splits"]["id"]["exact_match"] == row["exact_match"]
        assert row["splits"]["id"]["step_accuracy"] == row["step_accuracy"]
        assert row["splits"]["id"]["halt_accuracy"] == row["halt_accuracy"]
        assert (
            row["splits"]["id"]["wrap_around_accuracy"] == row["wrap_around_accuracy"]
        )
        wrap_val = row["wrap_around_accuracy"]
        assert wrap_val is None or (0.0 <= wrap_val <= 1.0)
    assert {
        k: eval_rows[-1][k]
        for k in (
            "exact_match",
            "step_accuracy",
            "halt_accuracy",
            "wrap_around_accuracy",
        )
    } == res_periodic
    assert (
        json.loads((periodic_dir / "eval_splits.json").read_text())
        == eval_rows[-1]["splits"]
    )


@pytest.mark.parametrize(
    ("variant", "extra_args"),
    [
        ("cls", ["--d-position", "8"]),
        ("ar", []),
    ],
)
def test_successor_ood_splits_write_eval_splits_json_and_slices(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    variant: str,
    extra_args: list[str],
):
    run_dir = tmp_path / f"ood_{variant}"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "successor",
            variant,
            "--out-dir",
            str(run_dir),
            "--alphabet-sizes",
            "5,6",
            "--offsets",
            "1,2",
            "--include-offset",
            "--eval-ood-alphabet-sizes",
            "4,8",
            "--eval-ood-offsets",
            "3,4",
            "--max-steps",
            "2",
            "--eval-every",
            "1",
            "--batch-size",
            "4",
            "--num-eval-problems",
            "12",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--d-scratch",
            "0",
            *extra_args,
        ],
    )
    assert eval_results is not None
    expected_headline_keys = {
        "exact_match",
        "step_accuracy",
        "halt_accuracy",
        "wrap_around_accuracy",
        "ood_alphabet_size_exact_match",
        "ood_alphabet_size_step_accuracy",
        "ood_alphabet_size_halt_accuracy",
        "ood_alphabet_size_wrap_around_accuracy",
        "ood_offset_exact_match",
        "ood_offset_step_accuracy",
        "ood_offset_halt_accuracy",
        "ood_offset_wrap_around_accuracy",
    }
    assert set(eval_results.keys()) == expected_headline_keys

    eval_splits_file = run_dir / "eval_splits.json"
    assert eval_splits_file.is_file()
    eval_splits = json.loads(eval_splits_file.read_text())
    expected_split_keys = {
        "id",
        "ood_alphabet_size",
        "ood_alphabet_size_b4",
        "ood_alphabet_size_b8",
        "ood_offset",
        "ood_offset_n3",
        "ood_offset_n4",
    }
    assert set(eval_splits.keys()) == expected_split_keys
    for split_metrics in eval_splits.values():
        assert set(split_metrics.keys()) == {
            "exact_match",
            "step_accuracy",
            "halt_accuracy",
            "wrap_around_accuracy",
        }

    eval_rows = [
        json.loads(line) for line in (run_dir / "eval.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in eval_rows] == [1, 2]
    assert eval_rows[-1]["splits"] == eval_splits
    assert json.loads((run_dir / "eval.json").read_text()) == eval_results

    out = capsys.readouterr().out
    assert f"[successor:{variant}] Starting run: B=5,6, L=3" in out
    assert f"[successor:{variant}] eval[id] (12 problems):" in out
    assert (
        f"[successor:{variant}] eval[ood_alphabet_size] (24 problems, 12/slice):" in out
    )
    assert f"[successor:{variant}] eval[ood_offset] (24 problems, 12/slice):" in out


@pytest.mark.parametrize(
    ("variant", "extra_args"),
    [
        ("cls", ["--d-position", "8"]),
        ("ar", []),
    ],
)
def test_successor_output_corruption_training_smoke_run(
    tmp_path: Path,
    variant: str,
    extra_args: list[str],
):
    run_dir = tmp_path / f"corrupt_{variant}"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "successor",
            variant,
            "--out-dir",
            str(run_dir),
            "--output-corruption-rate",
            "0.5",
            "--output-corruption-type",
            "sep",
            "--max-steps",
            "2",
            "--batch-size",
            "4",
            "--num-eval-problems",
            "4",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--d-scratch",
            "0",
            *extra_args,
        ],
    )
    assert eval_results is not None
    cfg_payload = json.loads((run_dir / "config.json").read_text())
    assert cfg_payload["config"]["output_corruption_rate"] == 0.5
    assert cfg_payload["config"]["output_corruption_type"] == "sep"
    assert not (run_dir / "model.pt").exists()
    assert not (run_dir / "eval_corruption.json").exists()


@pytest.mark.parametrize(
    ("variant", "extra_args"),
    [
        ("cls", ["--d-position", "8"]),
        ("ar", []),
    ],
)
def test_successor_save_checkpoint_inline_and_posthoc_corruption_probe(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    variant: str,
    extra_args: list[str],
):
    from experiments.successor.evaluate_corruption import (
        load_successor_model_from_run_dir,
    )
    from experiments.successor.evaluate_corruption import (
        main as eval_corruption_main,
    )

    run_dir = tmp_path / f"ckpt_{variant}"
    eval_results = run_experiments_cli(
        EXPERIMENTS,
        [
            "successor",
            variant,
            "--out-dir",
            str(run_dir),
            "--device",
            "cpu",
            "--symbol-set",
            "decimal",
            "--alphabet-size",
            "4",
            "--offsets",
            "1,2",
            "--include-offset",
            "--x-length",
            "4",
            "--save-checkpoint",
            "--eval-output-corruption-types",
            "wrong_in_alphabet,out_of_alphabet,sep",
            "--eval-output-corruption-positions",
            "0,2",
            "--max-steps",
            "2",
            "--batch-size",
            "4",
            "--num-eval-problems",
            "6",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "32",
            "--d-scratch",
            "0",
            *extra_args,
        ],
    )
    assert eval_results is not None
    # Existing eval.json keys remain untouched.
    assert set(eval_results.keys()) == {
        "exact_match",
        "step_accuracy",
        "halt_accuracy",
        "wrap_around_accuracy",
    }
    assert json.loads((run_dir / "eval.json").read_text()) == eval_results

    # Checkpoint and inline eval_corruption.json were written.
    ckpt_path = run_dir / "model.pt"
    corrupt_path = run_dir / "eval_corruption.json"
    assert ckpt_path.is_file()
    assert corrupt_path.is_file()

    inline_payload = json.loads(corrupt_path.read_text())
    assert inline_payload["step_k"] == 3
    assert inline_payload["num_problems"] == 6
    assert inline_payload["corrupt_positions"] == [0, 2]
    assert inline_payload["num_corrupt_positions"] is None
    assert set(inline_payload["results"].keys()) == {
        "wrong_in_alphabet",
        "out_of_alphabet",
        "sep",
    }
    for metrics in inline_payload["results"].values():
        assert 0.0 <= metrics["step_accuracy"] <= 1.0
        if variant == "ar":
            assert metrics["flag_accuracy"] is None
        else:
            assert 0.0 <= metrics["flag_accuracy"] <= 1.0

    # Reload model from run_dir and verify post-hoc CLI matches inline results identically.
    model, loaded_cfg, loaded_variant = load_successor_model_from_run_dir(
        run_dir, device="cpu"
    )
    assert loaded_variant == variant
    assert loaded_cfg.save_checkpoint is True
    assert loaded_cfg.include_offset is True
    assert model.training is False

    capsys.readouterr()
    posthoc_payload = eval_corruption_main(
        [
            "--run-dir",
            str(run_dir),
            "--types",
            "wrong_in_alphabet,out_of_alphabet,sep",
            "--positions",
            "0,2",
            "--device",
            "cpu",
        ]
    )
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload == posthoc_payload
    assert posthoc_payload["results"] == inline_payload["results"]

    # Post-hoc CLI also supports --count, --step-k, --positions "" (clean baseline), and --out.
    out_file = tmp_path / f"posthoc_{variant}.json"
    count_payload = eval_corruption_main(
        [
            "--run-dir",
            str(run_dir),
            "--types",
            "wrong_in_alphabet,sep",
            "--count",
            "2",
            "--step-k",
            "2",
            "--device",
            "cpu",
            "--out",
            str(out_file),
        ]
    )
    assert out_file.is_file()
    assert json.loads(out_file.read_text()) == count_payload
    assert count_payload["step_k"] == 2
    assert count_payload["corrupt_positions"] is None
    assert count_payload["num_corrupt_positions"] == 2
    assert set(count_payload["results"].keys()) == {"wrong_in_alphabet", "sep"}

    clean_payload = eval_corruption_main(
        [
            "--run-dir",
            str(run_dir),
            "--types",
            "sep",
            "--positions",
            "",
            "--num-problems",
            "4",
            "--device",
            "cpu",
        ]
    )
    assert clean_payload["corrupt_positions"] == []
    assert clean_payload["num_corrupt_positions"] is None

    # Missing model.pt raises a clear FileNotFoundError.
    ckpt_path.unlink()
    with pytest.raises(FileNotFoundError, match="missing model checkpoint"):
        load_successor_model_from_run_dir(run_dir, device="cpu")


def test_successor_inline_eval_corruption_count_mode(tmp_path: Path):
    run_dir = tmp_path / "inline_count_ar"
    run_experiments_cli(
        EXPERIMENTS,
        [
            "successor",
            "ar",
            "--out-dir",
            str(run_dir),
            "--device",
            "cpu",
            "--x-length",
            "4",
            "--eval-output-corruption-types",
            "sep",
            "--eval-output-corruption-count",
            "2",
            "--max-steps",
            "1",
            "--batch-size",
            "2",
            "--num-eval-problems",
            "4",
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
    payload = json.loads((run_dir / "eval_corruption.json").read_text(encoding="utf-8"))
    assert payload["step_k"] == 3
    assert payload["corrupt_positions"] is None
    assert payload["num_corrupt_positions"] == 2
    assert set(payload["results"].keys()) == {"sep"}
    assert not (run_dir / "model.pt").exists()


def test_prepare_eval_split_allocates_per_value_quotas_and_repeats_deterministically():
    from experiments.successor.config import EvalSplit
    from experiments.successor.evaluation import (
        parse_prompt_prefix,
        resolve_problem_offset,
    )
    from experiments.successor.train_and_evaluate import _prepare_eval_split
    from experiments.successor.variants.ar.dataset import SuccessorArDataset
    from yessir.dataset import IGNORE_INDEX

    def _build_ar(split: EvalSplit) -> SuccessorArDataset:
        return SuccessorArDataset(
            alphabet_sizes=split.alphabet_sizes,
            offsets=split.offsets,
            include_offset=True,
            x_length=3,
            seed=split.seed,
        )

    size_split = EvalSplit(
        name="ood_alphabet_size",
        prefix="ood_alphabet_size_",
        alphabet_sizes=(5, 6, 7, 8, 9),
        offsets=(1, 2),
        seed="999:eval:ood_alphabet_size",
        slice_by="alphabet_size",
    )
    size_dataset, size_total = _prepare_eval_split(
        size_split, build_eval_dataset=_build_ar, num_eval_problems=2
    )
    assert size_total == 10
    first_pass = list(size_dataset)
    second_pass = list(size_dataset)
    assert len(first_pass) == 10
    assert first_pass == second_pass
    size_counts: dict[int, int] = {}
    for item in first_pass:
        targets = [t for t in item.labels if isinstance(t, int) and t != IGNORE_INDEX]
        prefix_len = len(item.example) - (len(targets) - 1)
        alphabet, _, _ = parse_prompt_prefix(item.example.input_ids[:prefix_len])
        size_counts[len(alphabet)] = size_counts.get(len(alphabet), 0) + 1
    assert size_counts == {5: 2, 6: 2, 7: 2, 8: 2, 9: 2}

    offset_split = EvalSplit(
        name="ood_offset",
        prefix="ood_offset_",
        alphabet_sizes=(8, 9),
        offsets=(0, 3, 4, 5, 6),
        seed="999:eval:ood_offset",
        slice_by="offset",
    )
    offset_dataset, offset_total = _prepare_eval_split(
        offset_split, build_eval_dataset=_build_ar, num_eval_problems=2
    )
    assert offset_total == 10
    offset_first = list(offset_dataset)
    offset_second = list(offset_dataset)
    assert len(offset_first) == 10
    assert offset_first == offset_second
    offset_counts: dict[int, int] = {}
    for item in offset_first:
        targets = [t for t in item.labels if isinstance(t, int) and t != IGNORE_INDEX]
        prefix_len = len(item.example) - (len(targets) - 1)
        alphabet, x, parsed_offset = parse_prompt_prefix(
            item.example.input_ids[:prefix_len]
        )
        offset = resolve_problem_offset(alphabet, x, targets[0], parsed_offset)
        offset_counts[offset] = offset_counts.get(offset, 0) + 1
    assert offset_counts == {0: 2, 3: 2, 4: 2, 5: 2, 6: 2}


@pytest.mark.parametrize(
    ("variant", "extra_args"),
    [
        ("cls", ["--d-position", "8"]),
        ("ar", []),
    ],
)
def test_successor_ood_per_value_slices_populated_microaveraged_and_deterministic(
    tmp_path: Path,
    variant: str,
    extra_args: list[str],
):
    ood_sizes = (6, 7, 8, 9, 10)
    ood_offsets = (0, 3, 4, 5, 6)
    common_args = [
        "successor",
        variant,
        "--device",
        "cpu",
        "--alphabet-sizes",
        "11,12",
        "--offsets",
        "1,2",
        "--include-offset",
        "--eval-ood-alphabet-sizes",
        ",".join(str(b) for b in ood_sizes),
        "--eval-ood-offsets",
        ",".join(str(n) for n in ood_offsets),
        "--max-steps",
        "2",
        "--batch-size",
        "4",
        "--num-eval-problems",
        "2",
        "--n-layers",
        "1",
        "--n-heads",
        "4",
        "--d-ff",
        "32",
        "--d-scratch",
        "0",
        "--seed",
        "123",
        *extra_args,
    ]
    periodic_dir = tmp_path / f"ood_periodic_{variant}"
    final_dir = tmp_path / f"ood_final_{variant}"

    res_periodic = run_experiments_cli(
        EXPERIMENTS,
        [*common_args, "--out-dir", str(periodic_dir), "--eval-every", "1"],
    )
    res_final = run_experiments_cli(
        EXPERIMENTS,
        [*common_args, "--out-dir", str(final_dir), "--eval-every", "0"],
    )
    assert res_periodic == res_final

    periodic_splits = json.loads((periodic_dir / "eval_splits.json").read_text())
    final_splits = json.loads((final_dir / "eval_splits.json").read_text())
    assert periodic_splits == final_splits

    expected_keys = {
        "id",
        "ood_alphabet_size",
        *(f"ood_alphabet_size_b{b}" for b in ood_sizes),
        "ood_offset",
        *(f"ood_offset_n{n}" for n in ood_offsets),
    }
    assert set(periodic_splits.keys()) == expected_keys

    eval_rows = [
        json.loads(line)
        for line in (periodic_dir / "eval.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in eval_rows] == [1, 2]
    for row in eval_rows:
        assert set(row["splits"].keys()) == expected_keys
        assert row["splits"]["ood_offset_n0"]["wrap_around_accuracy"] is None
        for metric in ("exact_match", "step_accuracy", "halt_accuracy"):
            size_mean = sum(
                row["splits"][f"ood_alphabet_size_b{b}"][metric] for b in ood_sizes
            ) / len(ood_sizes)
            assert row["splits"]["ood_alphabet_size"][metric] == pytest.approx(
                size_mean
            )
            offset_mean = sum(
                row["splits"][f"ood_offset_n{n}"][metric] for n in ood_offsets
            ) / len(ood_offsets)
            assert row["splits"]["ood_offset"][metric] == pytest.approx(offset_mean)
