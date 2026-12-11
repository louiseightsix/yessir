"""Tests for `yessir.vertex` (`VertexSettings`, `VertexJobRecord`, `build_custom_job_spec`, `cmd_submit`, `cmd_list`, `cmd_pull`, `cmd_build_image`)."""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from yessir.artefacts import GitInfo, get_git_info
from yessir.experiment import Experiment, ExperimentConfig, ExperimentVariant
from yessir.vertex import (
    GPU_PRESETS,
    RunNotFoundError,
    VertexJobRecord,
    VertexSettings,
    apply_hardware_overrides,
    build_custom_job_spec,
    build_probe_job_spec,
    cmd_build_image,
    cmd_clean,
    cmd_list,
    cmd_logs,
    cmd_probe,
    cmd_pull,
    cmd_submit,
    find_local_vertex_runs,
    find_runs,
    format_job_log,
    gpu_quota_by_region,
    is_commit_pushed_to_remote,
    load_vertex_settings,
    never_started,
    probe_outcome,
    quota_gpu_key,
    read_vertex_json,
    resolve_gpu_preset,
    run_vertex_cli,
    write_vertex_json,
)


@dataclass(frozen=True, kw_only=True)
class _SampleConfig(ExperimentConfig):
    max_steps: int = 10
    lr: float = 1e-3


def _make_sample_experiment() -> Experiment:
    def _noop_run(
        cfg: _SampleConfig,
        out_dir: Path | None = None,
        *,
        device: str = "auto",
        dtype: str = "auto",
    ) -> dict[str, Any]:
        return {
            "max_steps": cfg.max_steps,
            "out_dir": str(out_dir),
            "device": device,
            "dtype": dtype,
        }

    return Experiment(
        name="successor",
        description="Sample experiment.",
        variants=(
            ExperimentVariant(
                name="cls",
                description="Parallel classification.",
                config_cls=_SampleConfig,
                run=_noop_run,
            ),
        ),
    )


def _sample_settings() -> VertexSettings:
    return VertexSettings(
        project="test-gcp-project",
        region="us-central1",
        bucket="gs://test-yessir-bucket/",
        image_uri="us-central1-docker.pkg.dev/test-gcp-project/yessir/runner:latest",
    )


def test_load_vertex_settings_valid_and_validation(tmp_path: Path):
    missing_path = tmp_path / "vertex.toml"
    with pytest.raises(FileNotFoundError, match="Copy vertex.example.toml"):
        load_vertex_settings(missing_path)

    missing_path.write_text(
        """
project = "my-proj"
region = "us-central1"
bucket = "gs://my-bucket/"
image_uri = "us-central1-docker.pkg.dev/my-proj/yessir/runner:latest"
""",
        encoding="utf-8",
    )
    settings = load_vertex_settings(missing_path)
    assert settings.project == "my-proj"
    assert settings.bucket == "my-bucket"
    assert settings.machine_type == "g2-standard-4"
    assert settings.accelerator_type == "NVIDIA_L4"
    assert settings.accelerator_count == 1
    assert settings.scheduling == "standard"

    bad_sched = tmp_path / "bad_sched.toml"
    bad_sched.write_text(
        """
project = "my-proj"
region = "us-central1"
bucket = "my-bucket"
image_uri = "us-central1-docker.pkg.dev/my-proj/yessir/runner:latest"
scheduling = "bogus"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="scheduling must be one of"):
        load_vertex_settings(bad_sched)

    # Placeholder rejection
    example_copy = tmp_path / "placeholder.toml"
    example_copy.write_text(
        (Path(__file__).resolve().parents[2] / "vertex.example.toml").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="placeholder"):
        load_vertex_settings(example_copy)

    # Unknown key rejection
    bad_key = tmp_path / "unknown.toml"
    bad_key.write_text(
        """
project = "my-proj"
region = "us-central1"
bucket = "my-bucket"
image_uri = "us-central1-docker.pkg.dev/my-proj/yessir/runner:latest"
typo_key = 123
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown keys"):
        load_vertex_settings(bad_key)


def test_build_custom_job_spec_writes_locally_and_syncs_to_gcs():
    settings = _sample_settings()
    spec = build_custom_job_spec(
        settings=settings,
        experiment_name="successor",
        variant_name="cls",
        run_name="2026-11-12-953e4d9-amber-falcon",
        git_commit_sha="953e4d9abe8aaa741cb41ecb831b173f59b30f8a",
    )
    pool = spec["workerPoolSpecs"][0]
    assert pool["machineSpec"] == {
        "machineType": "g2-standard-4",
        "acceleratorType": "NVIDIA_L4",
        "acceleratorCount": 1,
    }
    container = pool["containerSpec"]
    assert container["imageUri"] == settings.image_uri
    fuse_dir = (
        "/gcs/test-yessir-bucket/results/successor/2026-11-12-953e4d9-amber-falcon"
    )
    assert container["env"] == [
        {
            "name": "YESSIR_GIT_SHA",
            "value": "953e4d9abe8aaa741cb41ecb831b173f59b30f8a",
        },
        {
            "name": "YESSIR_REPO_URL",
            "value": "https://github.com/louiseightsix/yessir.git",
        },
        {
            "name": "YESSIR_LOCAL_OUT_DIR",
            "value": "/workspace/output",
        },
        {
            "name": "YESSIR_GCS_OUT_DIR",
            "value": fuse_dir,
        },
    ]
    assert container["args"] == [
        "successor",
        "cls",
        "--config",
        f"{fuse_dir}/config.json",
        "--out-dir",
        "/workspace/output",
        "--device",
        "auto",
        "--dtype",
        "auto",
    ]
    assert "scheduling" not in spec

    flex_spec = build_custom_job_spec(
        settings=VertexSettings(
            project="test-gcp-project",
            region="us-central1",
            bucket="gs://test-yessir-bucket/",
            image_uri="us-central1-docker.pkg.dev/test-gcp-project/yessir/runner:latest",
            scheduling="flex_start",
        ),
        experiment_name="successor",
        variant_name="cls",
        run_name="2026-11-12-953e4d9-amber-falcon",
        git_commit_sha="953e4d9abe8aaa741cb41ecb831b173f59b30f8a",
    )
    assert flex_spec["scheduling"] == {
        "strategy": "FLEX_START",
        "maxWaitDuration": "86400s",
    }


def test_get_git_info_ignores_untracked_files_in_results(tmp_path: Path):
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / ".keep").write_text("", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init", "--quiet"], cwd=tmp_path, check=True)

    # New run files under results/ do not make the tree dirty.
    new_run = tmp_path / "results" / "successor" / "2026-11-12-abcdef0-amber-falcon"
    new_run.mkdir(parents=True)
    (new_run / "config.json").write_text("{}\n", encoding="utf-8")
    assert get_git_info(tmp_path).dirty is False

    # Modifying code outside results/ DOES make the tree dirty.
    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert get_git_info(tmp_path).dirty is True


def test_is_commit_pushed_to_remote_checks_repo_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sha = "953e4d9abe8aaa741cb41ecb831b173f59b30f8a"
    other_head = "1111111111111111111111111111111111111111"
    seen_urls: list[str] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:4] == ["git", "ls-remote", "--heads", "--tags"]:
            seen_urls.append(cmd[4])
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"{other_head}\trefs/heads/main\n", stderr=""
            )
        if cmd[:3] == ["git", "merge-base", "--is-ancestor"]:
            assert cmd[3] == sha and cmd[4] == other_head
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    assert is_commit_pushed_to_remote(
        sha, "https://github.com/custom/fork.git", repo_dir=tmp_path
    )
    assert seen_urls == ["https://github.com/custom/fork.git"]


def test_cmd_submit_writes_local_config_and_vertex_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    settings = _sample_settings()
    exp = _make_sample_experiment()
    fake_git = GitInfo(
        commit_date="2026-11-12",
        short_sha="953e4d9",
        commit_sha="953e4d9abe8aaa741cb41ecb831b173f59b30f8a",
        dirty=False,
    )

    calls: list[list[str]] = []

    submitted_specs: list[dict[str, Any]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        if cmd[:4] == ["git", "ls-remote", "--heads", "--tags"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=f"{fake_git.commit_sha}\trefs/heads/main\n",
                stderr="",
            )
        if cmd[:3] == ["gcloud", "storage", "cp"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:4] == ["gcloud", "ai", "custom-jobs", "create"]:
            cfg_idx = cmd.index("--config") + 1
            submitted_specs.append(
                json.loads(Path(cmd[cfg_idx]).read_text(encoding="utf-8"))
            )
            reg_idx = cmd.index("--region") + 1
            used_region = cmd[reg_idx]
            payload = {
                "name": f"projects/123/locations/{used_region}/customJobs/987654321",
                "createTime": "2026-11-12T23:00:00Z",
                "state": "JOB_STATE_PENDING",
            }
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(payload), stderr=""
            )
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    record = cmd_submit(
        [exp],
        [
            "--region",
            "us-east4",
            "--bucket",
            "gs://yessir-results-asia/",
            "--scheduling",
            "flex_start",
            "successor",
            "cls",
            "--max-steps",
            "42",
            "--lr",
            "0.005",
            "--device",
            "cuda",
            "--dtype",
            "bfloat16",
        ],
        settings=settings,
        results_root=tmp_path,
        git_info=fake_git,
        interactive=False,
    )
    assert record is not None
    assert record.job_id == "987654321"
    assert record.region == "us-east4"
    # --bucket overrides vertex.toml for this run only, and is recorded in vertex.json.
    assert record.gcs_run_uri == (
        f"gs://yessir-results-asia/results/successor/{record.run_name}"
    )
    assert "/gcs/yessir-results-asia/results/successor/" in json.dumps(
        submitted_specs[0]
    )
    assert record.scheduling == "flex_start"
    assert submitted_specs[0]["scheduling"] == {
        "strategy": "FLEX_START",
        "maxWaitDuration": "86400s",
    }
    assert record.experiment == "successor"
    assert record.variant == "cls"
    assert record.run_name.startswith("2026-11-12-953e4d9-")

    run_dir = tmp_path / "successor" / record.run_name
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "vertex.json").is_file()

    saved_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["device"] == "cuda"
    assert saved_cfg["dtype"] == "bfloat16"
    assert saved_cfg["config"] == {"max_steps": 42, "lr": 0.005}
    assert saved_cfg["git_commit_sha"] == fake_git.commit_sha
    assert submitted_specs[0]["workerPoolSpecs"][0]["containerSpec"]["args"][-4:] == [
        "--device",
        "cuda",
        "--dtype",
        "bfloat16",
    ]

    loaded_rec = read_vertex_json(run_dir)
    assert loaded_rec == record
    assert find_local_vertex_runs(tmp_path) == [(run_dir, record)]


def test_cmd_submit_runs_git_checks_before_interactive_editor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    settings = _sample_settings()
    exp = _make_sample_experiment()
    dirty_git = GitInfo(
        commit_date="2026-11-12",
        short_sha="953e4d9",
        commit_sha="953e4d9abe8aaa741cb41ecb831b173f59b30f8a",
        dirty=True,
    )
    editor_called = False

    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        nonlocal editor_called
        editor_called = True
        raise AssertionError("interactive editor should not be opened on dirty tree")

    monkeypatch.setattr("yessir.tui.interactive_edit_config", _fail_if_called)

    with pytest.raises(RuntimeError, match="uncommitted code changes"):
        cmd_submit(
            [exp],
            ["successor", "cls", "-i"],
            settings=settings,
            results_root=tmp_path,
            git_info=dirty_git,
            interactive=True,
        )
    assert editor_called is False


def test_cmd_submit_opens_editor_by_default_when_invoked_from_cli_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    settings_file = tmp_path / "vertex.toml"
    settings_file.write_text(
        """
project = "test-gcp-project"
region = "us-central1"
bucket = "test-yessir-bucket"
image_uri = "us-central1-docker.pkg.dev/test-gcp-project/yessir/runner:latest"
""",
        encoding="utf-8",
    )
    exp = _make_sample_experiment()
    editor_calls: list[str] = []

    def _fake_editor(experiment: Experiment, **kwargs: Any) -> None:
        editor_calls.append(experiment.name)
        # Cancel run after verifying editor opened

    monkeypatch.setattr("yessir.tui.interactive_edit_config", _fake_editor)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(
        sys,
        "argv",
        ["yessir.vertex", "submit", "successor", "--allow-dirty", "--allow-unpushed"],
    )

    run_vertex_cli(
        [exp],
        None,  # Simulates `main()` passing `argv=None`
        settings_path=settings_file,
        results_root=tmp_path,
    )
    assert editor_calls == ["successor"]


def test_cmd_submit_leaves_no_local_files_and_surfaces_stderr_when_gcloud_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    settings = _sample_settings()
    exp = _make_sample_experiment()
    fake_git = GitInfo(
        commit_date="2026-11-12",
        short_sha="953e4d9",
        commit_sha="953e4d9abe8aaa741cb41ecb831b173f59b30f8a",
        dirty=False,
    )

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:4] == ["git", "ls-remote", "--heads", "--tags"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"{fake_git.commit_sha}\trefs/heads/main\n", stderr=""
            )
        if cmd[:3] == ["gcloud", "storage", "cp"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:4] == ["gcloud", "ai", "custom-jobs", "create"]:
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="ERROR: (gcloud.ai.custom-jobs.create) PERMISSION_DENIED: Vertex AI API has not been used",
            )
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(RuntimeError, match="PERMISSION_DENIED"):
        cmd_submit(
            [exp],
            ["successor", "cls", "--max-steps", "10"],
            settings=settings,
            results_root=tmp_path,
            git_info=fake_git,
            interactive=False,
        )

    assert "PERMISSION_DENIED" in capsys.readouterr().err
    # No phantom run directory or config.json left behind in results_root.
    assert list(tmp_path.glob("*/*")) == []


def test_cmd_submit_rejects_out_dir_and_no_save(tmp_path: Path):
    settings = _sample_settings()
    exp = _make_sample_experiment()
    with pytest.raises(ValueError, match="--out-dir is not supported"):
        cmd_submit(
            [exp],
            [
                "successor",
                "cls",
                "--max-steps",
                "10",
                "--out-dir",
                str(tmp_path / "custom"),
            ],
            settings=settings,
            results_root=tmp_path,
            interactive=False,
        )
    with pytest.raises(ValueError, match="Cannot submit a Vertex job with --no-save"):
        cmd_submit(
            [exp],
            ["successor", "cls", "--max-steps", "10", "--no-save"],
            settings=settings,
            results_root=tmp_path,
            interactive=False,
        )
    for bad_device in (["--device", "mps"], ["--device=gpu"]):
        with pytest.raises(
            ValueError,
            match="Unsupported --device .* for `vertex submit`; expected one of 'auto', 'cpu', 'cuda'",
        ):
            cmd_submit(
                [exp],
                ["successor", "cls", "--max-steps", "10", *bad_device],
                settings=settings,
                results_root=tmp_path,
                interactive=False,
            )
    for bad_dtype in (["--dtype", "fp16"], ["--dtype=float16"]):
        with pytest.raises(
            ValueError,
            match="Unsupported --dtype .* for `vertex submit`; expected one of 'auto', 'float32', 'bfloat16'",
        ):
            cmd_submit(
                [exp],
                ["successor", "cls", "--max-steps", "10", *bad_dtype],
                settings=settings,
                results_root=tmp_path,
                interactive=False,
            )


def test_cmd_list_and_cmd_pull(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    settings = _sample_settings()
    run_dir = tmp_path / "successor" / "2026-11-12-953e4d9-amber-falcon"
    rec = VertexJobRecord(
        job_name="projects/123/locations/us-central1/customJobs/987654321",
        job_id="987654321",
        display_name="successor-2026-11-12-953e4d9-amber-falcon",
        project=settings.project,
        region=settings.region,
        experiment="successor",
        variant="cls",
        run_name="2026-11-12-953e4d9-amber-falcon",
        git_commit_sha="953e4d9abe8aaa741cb41ecb831b173f59b30f8a",
        repo_url=settings.repo_url,
        image_uri=settings.image_uri,
        gcs_run_uri="gs://test-yessir-bucket/results/successor/2026-11-12-953e4d9-amber-falcon",
        machine_type="g2-standard-4",
        accelerator_type="NVIDIA_L4",
        accelerator_count=1,
        submitted_at="2026-11-12T23:00:00Z",
    )
    write_vertex_json(run_dir, rec)

    other_dir = tmp_path / "successor" / "2026-11-12-953e4d9-east-otter"
    other_rec = VertexJobRecord(
        job_name="projects/123/locations/us-east4/customJobs/222222222",
        job_id="222222222",
        display_name="successor-2026-11-12-953e4d9-east-otter",
        project=settings.project,
        region="us-east4",
        experiment="successor",
        variant="cls",
        run_name="2026-11-12-953e4d9-east-otter",
        git_commit_sha="953e4d9abe8aaa741cb41ecb831b173f59b30f8a",
        repo_url=settings.repo_url,
        image_uri=settings.image_uri,
        gcs_run_uri="gs://test-yessir-bucket/results/successor/2026-11-12-953e4d9-east-otter",
        machine_type="g2-standard-4",
        accelerator_type="NVIDIA_L4",
        accelerator_count=1,
        submitted_at="2026-11-12T23:05:00Z",
    )
    write_vertex_json(other_dir, other_rec)

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:4] == ["gcloud", "ai", "custom-jobs", "list"]:
            reg_idx = cmd.index("--region") + 1
            queried_region = cmd[reg_idx]
            if queried_region == "us-central1":
                jobs = [
                    {
                        "name": rec.job_name,
                        "displayName": rec.display_name,
                        "state": "JOB_STATE_SUCCEEDED",
                        "createTime": "2026-11-12T23:00:00Z",
                    },
                    {
                        "name": "projects/123/locations/us-central1/customJobs/111111111",
                        "displayName": "historical-job",
                        "state": "JOB_STATE_FAILED",
                        "createTime": "2026-11-10T12:00:00Z",
                    },
                ]
            elif queried_region == "us-east4":
                jobs = [
                    {
                        "name": other_rec.job_name,
                        "displayName": other_rec.display_name,
                        "state": "JOB_STATE_RUNNING",
                        "createTime": "2026-11-12T23:05:00Z",
                    },
                ]
            else:
                raise AssertionError(f"unexpected region {queried_region}")
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(jobs), stderr=""
            )
        if cmd[:3] == ["gcloud", "storage", "cp"]:
            dest_dir = Path(cmd[-1])
            (dest_dir / "eval.json").write_text(
                '{"exact_match": 1.0}\n', encoding="utf-8"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    jobs = cmd_list(settings, results_root=tmp_path)
    assert len(jobs) == 3
    list_out = capsys.readouterr().out
    assert "987654321" in list_out
    assert "us-central1" in list_out
    assert "SUCCEEDED" in list_out
    assert "222222222" in list_out
    assert "us-east4" in list_out
    assert "RUNNING" in list_out
    assert "111111111" in list_out
    assert "historical-job" in list_out

    east_only = cmd_list(settings, region="us-east4", results_root=tmp_path)
    assert len(east_only) == 1

    # Pull populates eval.json across regions, and a subsequent pull skips already-pulled runs unless --force.
    pulled = cmd_pull(results_root=tmp_path)
    assert pulled == [run_dir, other_dir]
    assert (run_dir / "eval.json").is_file()
    assert (other_dir / "eval.json").is_file()

    pulled_again = cmd_pull(results_root=tmp_path)
    assert pulled_again == []

    pulled_forced = cmd_pull(run_filter="987654321", force=True, results_root=tmp_path)
    assert pulled_forced == [run_dir]


def test_cmd_build_image_and_cli_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    settings_file = tmp_path / "vertex.toml"
    settings_file.write_text(
        """
project = "test-gcp-project"
region = "us-central1"
bucket = "test-yessir-bucket"
image_uri = "us-central1-docker.pkg.dev/test-gcp-project/yessir/runner:latest"
""",
        encoding="utf-8",
    )

    recorded: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    settings = load_vertex_settings(settings_file)
    cmd_build_image(settings, local_docker=True, repo_dir=tmp_path)
    assert recorded[-1][:3] == ["docker", "buildx", "build"]

    run_vertex_cli(
        [_make_sample_experiment()],
        ["build-image"],
        settings_path=settings_file,
        results_root=tmp_path,
    )
    assert recorded[-1][:3] == ["gcloud", "builds", "submit"]


def test_gpu_quota_by_region_keeps_only_non_zero_custom_training_gpu_quotas():
    # Trimmed from real `gcloud beta quotas info list` output.
    quota_infos = [
        {
            "metric": "aiplatform.googleapis.com/custom_model_training_nvidia_l4_gpus",
            "dimensionsInfos": [
                {"applicableLocations": ["us-east1"], "details": {"value": "28"}},
                {"applicableLocations": ["us-west2"], "details": {}},
                # The default entry covers several regions at once.
                {
                    "applicableLocations": ["asia-east1", "europe-west1"],
                    "details": {"value": "0"},
                },
            ],
        },
        {
            "metric": "aiplatform.googleapis.com/custom_model_training_nvidia_t4_gpus",
            "dimensionsInfos": [
                {"applicableLocations": ["us-east1"], "details": {"value": "2"}},
                {
                    "applicableLocations": ["europe-west4", "asia-south1"],
                    "details": {"value": "-1"},
                },
            ],
        },
        # Not a custom-training GPU quota: ignored even though it is non-zero.
        {
            "metric": "aiplatform.googleapis.com/restricted_image_training_nvidia_l4_gpus",
            "dimensionsInfos": [
                {"applicableLocations": ["us-west2"], "details": {"value": "28"}}
            ],
        },
    ]

    assert gpu_quota_by_region(quota_infos) == {
        "us-east1": {"L4": 28, "T4": 2},
        "europe-west4": {"T4": -1},
        "asia-south1": {"T4": -1},
    }


def test_never_started_only_for_stockouts():
    stockout = {
        "state": "JOB_STATE_FAILED",
        # Trimmed from a real us-central1 stockout: startTime is set regardless.
        "startTime": "2026-11-18T18:59:19.745450Z",
        "error": {
            "code": 14,
            "message": "Resources are insufficient in region: us-central1. Try a different region.",
        },
    }
    assert never_started(stockout)
    # Started, then crashed: its logs matter, so keep it.
    assert not never_started(
        {"state": "JOB_STATE_FAILED", "error": {"code": 3, "message": "exit 1"}}
    )
    # Still waiting: may yet start.
    assert not never_started({"state": "JOB_STATE_PENDING"})


def test_probe_outcome_classifies_job_states():
    assert probe_outcome({"state": "JOB_STATE_PENDING"}) == "waiting"
    assert probe_outcome({"state": "JOB_STATE_QUEUED"}) == "waiting"
    # RUNNING already means it got a machine; no need to wait for it to finish.
    assert probe_outcome({"state": "JOB_STATE_RUNNING"}) == "available"
    assert probe_outcome({"state": "JOB_STATE_SUCCEEDED"}) == "available"
    assert (
        probe_outcome(
            {
                "state": "JOB_STATE_FAILED",
                "error": {
                    "code": 14,
                    "message": "Resources are insufficient in region",
                },
            }
        )
        == "no GPU"
    )
    assert (
        probe_outcome(
            {"state": "JOB_STATE_FAILED", "error": {"code": 3, "message": "exit 1"}}
        )
        == "error: exit 1"
    )


def test_build_probe_job_spec_uses_real_hardware_and_skips_entrypoint():
    spec = build_probe_job_spec(_sample_settings())
    (pool,) = spec["workerPoolSpecs"]
    assert pool["machineSpec"] == {
        "machineType": "g2-standard-4",
        "acceleratorType": "NVIDIA_L4",
        "acceleratorCount": 1,
    }
    assert pool["containerSpec"]["command"] == ["nvidia-smi", "-L"]
    assert "scheduling" not in spec


def test_cmd_probe_reports_each_region_and_cancels_unanswered_probes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    # us-east4 gets a GPU on the first poll, us-central1 stocks out on the
    # second, and asia-south1 never answers, so it gets cancelled.
    states: dict[str, list[dict[str, Any]]] = {
        "us-east4": [{"state": "JOB_STATE_RUNNING"}],
        "us-central1": [
            {"state": "JOB_STATE_PENDING"},
            {
                "state": "JOB_STATE_FAILED",
                "error": {
                    "code": 14,
                    "message": "Resources are insufficient in region",
                },
            },
        ],
        "asia-south1": [{"state": "JOB_STATE_PENDING"}],
    }
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        region = cmd[cmd.index("--region") + 1]
        if cmd[3] == "create":
            name = f"projects/123/locations/{region}/customJobs/{region}"
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"name": name}), "")
        if cmd[3] == "describe":
            history = states[region]
            job = history.pop(0) if len(history) > 1 else history[0]
            return subprocess.CompletedProcess(cmd, 0, json.dumps(job), "")
        assert cmd[3] == "cancel"
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    now = [0.0]
    outcomes = cmd_probe(
        _sample_settings(),
        regions=["us-east4", "us-central1", "asia-south1"],
        wait_minutes=2,
        poll_seconds=60,
        sleep=lambda s: now.__setitem__(0, now[0] + s),
        clock=lambda: now[0],
    )

    assert outcomes == {
        "us-east4": "available",
        "us-central1": "no GPU",
        "asia-south1": "waiting",
    }
    cancelled = [c for c in calls if c[3] == "cancel"]
    assert cancelled == [
        [
            "gcloud",
            "ai",
            "custom-jobs",
            "cancel",
            "projects/123/locations/asia-south1/customJobs/asia-south1",
            "--region",
            "asia-south1",
        ]
    ]
    out = capsys.readouterr().out
    assert "asia-south1  no answer after 2m00s (probe cancelled)" in out


def test_cmd_probe_cancels_submitted_probes_on_ctrl_c_during_submission(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        region = cmd[cmd.index("--region") + 1]
        if cmd[3] == "create" and region == "us-central1":
            raise KeyboardInterrupt
        name = f"projects/123/locations/{region}/customJobs/{region}"
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"name": name}), "")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    # Ctrl-C stops the probe without a traceback and still reports every region.
    outcomes = cmd_probe(
        _sample_settings(), regions=["us-east4", "us-central1", "us-west1"]
    )

    # us-east4 was submitted before the interrupt, so it is cancelled; us-west1 never was.
    assert [c[3] for c in calls] == ["create", "create", "cancel"]
    assert calls[-1][4] == "projects/123/locations/us-east4/customJobs/us-east4"
    assert outcomes == {
        "us-east4": "waiting",
        "us-central1": "not submitted",
        "us-west1": "not submitted",
    }


def test_gpu_presets_quota_keys_and_hardware_overrides():
    t4 = resolve_gpu_preset("T4")
    assert t4 == GPU_PRESETS["t4"]
    assert t4.accelerator_type == "NVIDIA_TESLA_T4"
    assert t4.machine_type == "n1-standard-4"
    assert t4.quota_key == "T4"

    # Hyphens and case are normalised.
    assert resolve_gpu_preset("A100-80GB") == GPU_PRESETS["a100_80gb"]
    with pytest.raises(ValueError, match="Unknown GPU preset"):
        resolve_gpu_preset("rtx4090")

    assert quota_gpu_key("NVIDIA_L4") == "L4"
    assert quota_gpu_key("NVIDIA_TESLA_T4") == "T4"
    assert quota_gpu_key("NVIDIA_TESLA_A100") == "A100"
    assert quota_gpu_key("NVIDIA_A100_80GB") == "A100_80GB"
    assert quota_gpu_key("NVIDIA_B200") == "B200"

    base = _sample_settings()
    a100_settings = apply_hardware_overrides(base, gpu="a100")
    assert a100_settings.machine_type == "a2-highgpu-1g"
    assert a100_settings.accelerator_type == "NVIDIA_TESLA_A100"
    assert a100_settings.accelerator_count == 1

    # Explicit --machine-type overrides the preset's default.
    custom_machine = apply_hardware_overrides(
        base, gpu="t4", machine_type="n1-standard-8", accelerator_count=2
    )
    assert custom_machine.machine_type == "n1-standard-8"
    assert custom_machine.accelerator_type == "NVIDIA_TESLA_T4"
    assert custom_machine.accelerator_count == 2

    # When vertex.toml defaults to CPU (0 accelerators), --gpu bumps count to 1.
    cpu_base = VertexSettings(
        project="test-gcp-project",
        region="us-central1",
        bucket="test-yessir-bucket",
        image_uri="us-central1-docker.pkg.dev/test-gcp-project/yessir/runner:latest",
        machine_type="n1-standard-4",
        accelerator_type="",
        accelerator_count=0,
    )
    assert apply_hardware_overrides(cpu_base, gpu="t4").accelerator_count == 1

    with pytest.raises(
        ValueError, match="Cannot specify both --gpu and --accelerator-type"
    ):
        apply_hardware_overrides(base, gpu="t4", accelerator_type="NVIDIA_L4")
    with pytest.raises(ValueError, match="--gpu requires --accelerator-count >= 1"):
        apply_hardware_overrides(base, gpu="t4", accelerator_count=0)


def test_cmd_probe_auto_discovers_non_l4_quota_and_respects_count(
    monkeypatch: pytest.MonkeyPatch,
):
    quota_infos = [
        {
            "metric": "aiplatform.googleapis.com/custom_model_training_nvidia_t4_gpus",
            "dimensionsInfos": [
                {"applicableLocations": ["us-east1"], "details": {"value": "1"}},
                {"applicableLocations": ["us-central1"], "details": {"value": "4"}},
                {"applicableLocations": ["europe-west4"], "details": {"value": "-1"}},
            ],
        },
        {
            "metric": "aiplatform.googleapis.com/custom_model_training_nvidia_l4_gpus",
            "dimensionsInfos": [
                {"applicableLocations": ["us-west1"], "details": {"value": "8"}},
            ],
        },
    ]
    submitted: list[tuple[str, str, dict[str, Any]]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:4] == ["gcloud", "beta", "quotas", "info"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(quota_infos), "")
        region = cmd[cmd.index("--region") + 1]
        if cmd[3] == "create":
            display_name = cmd[cmd.index("--display-name") + 1]
            spec = json.loads(
                Path(cmd[cmd.index("--config") + 1]).read_text(encoding="utf-8")
            )
            submitted.append((region, display_name, spec))
            name = f"projects/123/locations/{region}/customJobs/{region}"
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"name": name}), "")
        if cmd[3] == "describe":
            return subprocess.CompletedProcess(
                cmd, 0, json.dumps({"state": "JOB_STATE_RUNNING"}), ""
            )
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    t4_x2 = apply_hardware_overrides(_sample_settings(), gpu="t4", accelerator_count=2)
    now = [0.0]
    outcomes = cmd_probe(
        t4_x2,
        wait_minutes=2,
        poll_seconds=30,
        sleep=lambda s: now.__setitem__(0, now[0] + s),
        clock=lambda: now[0],
    )

    # us-east1 has quota 1 (< 2) so it is skipped; europe-west4 (-1) and us-central1 (4) are probed.
    assert outcomes == {"europe-west4": "available", "us-central1": "available"}
    assert [r for r, _, _ in submitted] == ["europe-west4", "us-central1"]
    for region, display_name, spec in submitted:
        assert display_name.startswith(f"gpuprobe-t4-{region}-")
        assert spec["workerPoolSpecs"][0]["machineSpec"] == {
            "machineType": "n1-standard-4",
            "acceleratorType": "NVIDIA_TESLA_T4",
            "acceleratorCount": 2,
        }

    cpu_only = VertexSettings(
        project="test-gcp-project",
        region="us-central1",
        bucket="test-yessir-bucket",
        image_uri="us-central1-docker.pkg.dev/test-gcp-project/yessir/runner:latest",
        accelerator_count=0,
    )
    with pytest.raises(ValueError, match="probe requires accelerator_count >= 1"):
        cmd_probe(cpu_only, regions=["us-central1"])


def test_vertex_cli_probe_gpu_flag_and_submit_gpu_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    settings_file = tmp_path / "vertex.toml"
    settings_file.write_text(
        """
project = "test-gcp-project"
region = "us-central1"
bucket = "test-yessir-bucket"
image_uri = "us-central1-docker.pkg.dev/test-gcp-project/yessir/runner:latest"
""",
        encoding="utf-8",
    )
    submitted_specs: list[dict[str, Any]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:4] == ["gcloud", "ai", "custom-jobs", "create"]:
            spec = json.loads(
                Path(cmd[cmd.index("--config") + 1]).read_text(encoding="utf-8")
            )
            submitted_specs.append(spec)
            region = cmd[cmd.index("--region") + 1]
            payload = {
                "name": f"projects/123/locations/{region}/customJobs/555",
                "createTime": "2026-12-11T14:00:00Z",
                "state": "JOB_STATE_PENDING",
            }
            return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")
        if cmd[:4] == ["gcloud", "ai", "custom-jobs", "describe"]:
            return subprocess.CompletedProcess(
                cmd, 0, json.dumps({"state": "JOB_STATE_RUNNING"}), ""
            )
        if cmd[:3] == ["gcloud", "storage", "cp"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr("yessir.vertex.time.sleep", lambda _: None)

    run_vertex_cli(
        [_make_sample_experiment()],
        ["probe", "--gpu", "a100", "us-central1"],
        settings_path=settings_file,
        results_root=tmp_path,
    )
    assert submitted_specs[-1]["workerPoolSpecs"][0]["machineSpec"] == {
        "machineType": "a2-highgpu-1g",
        "acceleratorType": "NVIDIA_TESLA_A100",
        "acceleratorCount": 1,
    }

    with pytest.raises(SystemExit) as excinfo:
        run_vertex_cli(
            [_make_sample_experiment()],
            ["probe", "--gpu", "bogus", "us-central1"],
            settings_path=settings_file,
            results_root=tmp_path,
        )
    assert excinfo.value.code == 2

    fake_git = GitInfo(
        commit_date="2026-12-11",
        short_sha="953e4d9",
        commit_sha="953e4d9abe8aaa741cb41ecb831b173f59b30f8a",
        dirty=False,
    )
    record = cmd_submit(
        [_make_sample_experiment()],
        [
            "--gpu",
            "t4",
            "--machine-type",
            "n1-standard-8",
            "--allow-unpushed",
            "successor",
            "cls",
            "--max-steps",
            "10",
        ],
        settings=_sample_settings(),
        results_root=tmp_path,
        git_info=fake_git,
        interactive=False,
    )
    assert record is not None
    assert record.machine_type == "n1-standard-8"
    assert record.accelerator_type == "NVIDIA_TESLA_T4"
    assert record.accelerator_count == 1
    assert submitted_specs[-1]["workerPoolSpecs"][0]["machineSpec"] == {
        "machineType": "n1-standard-8",
        "acceleratorType": "NVIDIA_TESLA_T4",
        "acceleratorCount": 1,
    }


def _fail_if_asked(prompt: str) -> str:
    raise AssertionError("cmd_clean asked despite --yes")


def test_cmd_clean_prints_errors_and_deletes_only_once_confirmed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    settings = _sample_settings()

    def _write_run(run_name: str, job_id: str) -> Path:
        run_dir = tmp_path / "addition" / run_name
        write_vertex_json(
            run_dir,
            VertexJobRecord(
                job_name=f"projects/123/locations/us-east4/customJobs/{job_id}",
                job_id=job_id,
                display_name=f"addition-{run_name}",
                project=settings.project,
                region="us-east4",
                experiment="addition",
                variant="cls",
                run_name=run_name,
                git_commit_sha="b8e3e7b438bb03b66ccde3709d0792e5dc49f008",
                repo_url=settings.repo_url,
                image_uri=settings.image_uri,
                gcs_run_uri=f"gs://test-yessir-bucket/results/addition/{run_name}",
                machine_type="g2-standard-4",
                accelerator_type="NVIDIA_L4",
                accelerator_count=1,
                submitted_at="2026-11-18T19:14:00Z",
            ),
        )
        return run_dir

    stocked_out = _write_run("2026-11-18-b8e3e7b-stocked-out", "1")
    crashed = _write_run("2026-11-18-b8e3e7b-crashed", "2")
    pending = _write_run("2026-11-18-b8e3e7b-pending", "3")

    jobs = [
        {
            "name": "projects/123/locations/us-east4/customJobs/1",
            "state": "JOB_STATE_FAILED",
            "startTime": "2026-11-18T19:14:00Z",
            "error": {"code": 14, "message": "Resources are insufficient in region"},
        },
        {
            "name": "projects/123/locations/us-east4/customJobs/2",
            "state": "JOB_STATE_FAILED",
            "startTime": "2026-11-18T19:20:00Z",
            "error": {"code": 3, "message": "The replica workerpool0-0 exited"},
        },
        {
            "name": "projects/123/locations/us-east4/customJobs/3",
            "state": "JOB_STATE_PENDING",
        },
    ]

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[:4] == ["gcloud", "ai", "custom-jobs", "list"]
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(jobs), stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    # Without --yes and not in a terminal: prints the run and its error, deletes nothing.
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert cmd_clean(settings, results_root=tmp_path) == []
    out = capsys.readouterr().out
    assert "addition/2026-11-18-b8e3e7b-stocked-out" in out
    assert "Resources are insufficient in region" in out
    assert "crashed" not in out
    assert stocked_out.is_dir()

    # In a terminal it asks; anything but "y" keeps the runs.
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert cmd_clean(settings, results_root=tmp_path) == []
    assert stocked_out.is_dir()

    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert cmd_clean(settings, results_root=tmp_path) == [stocked_out]
    assert not stocked_out.exists()
    assert crashed.is_dir()
    assert pending.is_dir()

    # --yes deletes without asking.
    stocked_out = _write_run("2026-11-18-b8e3e7b-stocked-out", "1")
    monkeypatch.setattr("builtins.input", _fail_if_asked)
    assert cmd_clean(settings, yes=True, results_root=tmp_path) == [stocked_out]
    assert not stocked_out.exists()
    assert crashed.is_dir()
    assert pending.is_dir()


def test_format_job_log_puts_status_first_and_reads_both_payload_kinds():
    job = {
        "name": "projects/123/locations/us-east4/customJobs/2",
        "state": "JOB_STATE_FAILED",
        "error": {"code": 3, "message": "The replica workerpool0-0 exited"},
    }
    entries = [
        {"timestamp": "2026-11-18T19:20:01Z", "textPayload": "checked out b8e3e7b\n"},
        {
            "timestamp": "2026-11-18T19:25:00Z",
            "jsonPayload": {"message": "Tearing down training program."},
        },
    ]
    assert format_job_log(job, entries) == (
        "job: projects/123/locations/us-east4/customJobs/2\n"
        "state: FAILED\n"
        "error: 3 The replica workerpool0-0 exited\n"
        "\n"
        "2026-11-18T19:20:01Z  checked out b8e3e7b\n"
        "2026-11-18T19:25:00Z  Tearing down training program.\n"
    )


def test_cmd_logs_for_one_run_and_for_failed_runs_without_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    settings = _sample_settings()

    def _write_run(run_name: str, job_id: str) -> Path:
        run_dir = tmp_path / "addition" / run_name
        write_vertex_json(
            run_dir,
            VertexJobRecord(
                job_name=f"projects/123/locations/us-east4/customJobs/{job_id}",
                job_id=job_id,
                display_name=f"addition-{run_name}",
                project=settings.project,
                region="us-east4",
                experiment="addition",
                variant="cls",
                run_name=run_name,
                git_commit_sha="b8e3e7b438bb03b66ccde3709d0792e5dc49f008",
                repo_url=settings.repo_url,
                image_uri=settings.image_uri,
                gcs_run_uri=f"gs://test-yessir-bucket/results/addition/{run_name}",
                machine_type="g2-standard-4",
                accelerator_type="NVIDIA_L4",
                accelerator_count=1,
                submitted_at="2026-11-18T19:14:00Z",
            ),
        )
        return run_dir

    crashed = _write_run("2026-11-18-b8e3e7b-crashed", "2")
    pending = _write_run("2026-11-18-b8e3e7b-pending", "3")
    jobs = {
        "2": {
            "name": "projects/123/locations/us-east4/customJobs/2",
            "state": "JOB_STATE_FAILED",
            "error": {"code": 3, "message": "The replica workerpool0-0 exited"},
        },
        "3": {
            "name": "projects/123/locations/us-east4/customJobs/3",
            "state": "JOB_STATE_PENDING",
        },
    }
    logging_reads: list[str] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:4] == ["gcloud", "ai", "custom-jobs", "list"]:
            out = json.dumps(list(jobs.values()))
        elif cmd[:4] == ["gcloud", "ai", "custom-jobs", "describe"]:
            out = json.dumps(jobs[cmd[4].rsplit("/", 1)[-1]])
        elif cmd[:3] == ["gcloud", "logging", "read"]:
            logging_reads.append(cmd[3])
            out = json.dumps(
                [{"timestamp": "2026-11-18T19:20:01Z", "textPayload": "boom"}]
            )
        else:
            raise AssertionError(f"unexpected command: {cmd}")
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    # --failed fetches only the failed run, then skips it once it has a vertex.log.
    assert cmd_logs(settings, failed=True, results_root=tmp_path) == [
        crashed / "vertex.log"
    ]
    assert logging_reads == ['resource.type="ml_job" AND resource.labels.job_id="2"']
    assert "state: FAILED" in (crashed / "vertex.log").read_text(encoding="utf-8")
    assert "boom" in (crashed / "vertex.log").read_text(encoding="utf-8")
    assert not (pending / "vertex.log").exists()
    assert cmd_logs(settings, failed=True, results_root=tmp_path) == []

    # A named run is fetched whatever its state.
    assert cmd_logs(
        settings, run_filter="2026-11-18-b8e3e7b-pending", results_root=tmp_path
    ) == [pending / "vertex.log"]
    assert "state: PENDING" in (pending / "vertex.log").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="either a run or --failed"):
        cmd_logs(settings, results_root=tmp_path)


def test_find_runs_accepts_full_or_short_names():
    def _rec(experiment: str, run_name: str, job_id: str) -> VertexJobRecord:
        return VertexJobRecord(
            job_name=f"projects/123/locations/us-east4/customJobs/{job_id}",
            job_id=job_id,
            display_name=f"{experiment}-{run_name}",
            project="test-gcp-project",
            region="us-east4",
            experiment=experiment,
            variant="cls",
            run_name=run_name,
            git_commit_sha="7431adafefaf394447865140bab52f4059c69990",
            repo_url="https://github.com/louiseightsix/yessir.git",
            image_uri="runner:latest",
            gcs_run_uri=f"gs://bucket/results/{experiment}/{run_name}",
            machine_type="n1-standard-4",
            accelerator_type="NVIDIA_TESLA_T4",
            accelerator_count=1,
            submitted_at="2026-11-18T20:51:00Z",
        )

    escargot = (Path("a"), _rec("addition", "2026-11-18-7431ada-blessed-escargot", "1"))
    first_mammal = (
        Path("b"),
        _rec("addition", "2026-11-18-7431ada-ultimate-mammal", "2"),
    )
    other_mammal = (
        Path("c"),
        _rec("successor", "2026-11-12-1eb53a1-ultimate-mammal", "3"),
    )
    runs = [escargot, first_mammal, other_mammal]

    assert find_runs(runs, "2026-11-18-7431ada-blessed-escargot") == [escargot]
    assert find_runs(runs, "1") == [escargot]
    assert find_runs(runs, "blessed-escargot") == [escargot]
    assert find_runs(runs, "7431ada-blessed-escargot") == [escargot]
    # The suffix must start at a "-", so a partial word matches nothing.
    with pytest.raises(RunNotFoundError, match="No local Vertex run"):
        find_runs(runs, "escargo")
    with pytest.raises(RunNotFoundError, match="more than one run") as excinfo:
        find_runs(runs, "ultimate-mammal")
    assert "successor/2026-11-12-1eb53a1-ultimate-mammal" in str(excinfo.value)
