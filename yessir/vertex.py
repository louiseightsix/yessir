"""Vertex AI Custom Job submission, listing, result syncing, logs, cleanup, and image building (`./yessir.sh vertex`)."""

import argparse
import dataclasses
import datetime
import json
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yessir.artefacts import GitInfo, get_git_info, write_config_json
from yessir.experiment import Experiment, resolve_experiments_cli

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONTAINER_LOCAL_OUT_DIR = "/workspace/output"
_PLACEHOLDERS = frozenset(
    {
        "your-gcp-project-id",
        "your-gcs-bucket-name",
        "us-central1-docker.pkg.dev/your-gcp-project-id/yessir/runner:latest",
    }
)
_SCHEDULING_CHOICES = ("standard", "flex_start")


@dataclass(frozen=True)
class GpuPreset:
    """Default Vertex AI accelerator, machine type, and quota key for a GPU shorthand."""

    name: str
    accelerator_type: str
    machine_type: str
    quota_key: str


# Shorthand names match the GPU labels printed by `vertex quota` (case-insensitively,
# with hyphens accepted in place of underscores). Each entry pairs a Vertex AI
# acceleratorType with a compatible 1-GPU machineType.
GPU_PRESETS: dict[str, GpuPreset] = {
    preset.name: preset
    for preset in (
        GpuPreset("l4", "NVIDIA_L4", "g2-standard-4", "L4"),
        GpuPreset("t4", "NVIDIA_TESLA_T4", "n1-standard-4", "T4"),
        GpuPreset("v100", "NVIDIA_TESLA_V100", "n1-standard-4", "V100"),
        GpuPreset("p100", "NVIDIA_TESLA_P100", "n1-standard-4", "P100"),
        GpuPreset("p4", "NVIDIA_TESLA_P4", "n1-standard-4", "P4"),
        GpuPreset("a100", "NVIDIA_TESLA_A100", "a2-highgpu-1g", "A100"),
        GpuPreset("a100_80gb", "NVIDIA_A100_80GB", "a2-ultragpu-1g", "A100_80GB"),
        GpuPreset("h100_80gb", "NVIDIA_H100_80GB", "a3-highgpu-1g", "H100_80GB"),
    )
}


def resolve_gpu_preset(raw: str) -> GpuPreset:
    """Look up a `GpuPreset` by shorthand name (case-insensitive, `-` or `_`)."""
    if not isinstance(raw, str):
        raise TypeError(f"gpu must be a str, got {raw!r}")
    key = raw.strip().lower().replace("-", "_")
    preset = GPU_PRESETS.get(key)
    if preset is None:
        choices = ", ".join(GPU_PRESETS)
        raise ValueError(f"Unknown GPU preset {raw!r}; expected one of: {choices}")
    return preset


def quota_gpu_key(accelerator_type: str) -> str:
    """Map a Vertex AI `acceleratorType` (e.g. `NVIDIA_TESLA_T4`) to its `gpu_quota_by_region` key (`T4`)."""
    upper = accelerator_type.strip().upper()
    for preset in GPU_PRESETS.values():
        if preset.accelerator_type == upper:
            return preset.quota_key
    return upper.removeprefix("NVIDIA_TESLA_").removeprefix("NVIDIA_")


def _normalise_scheduling(raw: str) -> str:
    """Validate and normalise a scheduling strategy string to `'standard'` or `'flex_start'`."""
    if not isinstance(raw, str):
        raise TypeError(
            f"scheduling must be a str in {_SCHEDULING_CHOICES}, got {raw!r}"
        )
    cleaned = raw.strip().lower()
    if cleaned not in _SCHEDULING_CHOICES:
        choices = ", ".join(repr(c) for c in _SCHEDULING_CHOICES)
        raise ValueError(f"scheduling must be one of {choices}, got {raw!r}")
    return cleaned


@dataclass(frozen=True, kw_only=True)
class VertexSettings:
    """Local GCP / Vertex AI settings loaded from `vertex.toml`."""

    project: str
    region: str
    bucket: str
    image_uri: str
    repo_url: str = "https://github.com/louiseightsix/yessir.git"
    machine_type: str = "g2-standard-4"
    accelerator_type: str = "NVIDIA_L4"
    accelerator_count: int = 1
    scheduling: str = "standard"

    def __post_init__(self) -> None:
        cleaned_bucket = self.bucket.removeprefix("gs://").strip("/")
        object.__setattr__(self, "bucket", cleaned_bucket)
        for field_name in ("project", "region", "bucket", "image_uri", "repo_url"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"vertex.toml: {field_name!r} must be a non-empty string"
                )
            if val.strip() in _PLACEHOLDERS:
                raise ValueError(
                    f"vertex.toml: {field_name!r} is still set to placeholder value {val!r}"
                )
        if self.accelerator_count < 0:
            raise ValueError("vertex.toml: 'accelerator_count' must be >= 0")
        object.__setattr__(self, "scheduling", _normalise_scheduling(self.scheduling))


def load_vertex_settings(path: Path | None = None) -> VertexSettings:
    """Load and validate `VertexSettings` from `vertex.toml`."""
    settings_path = path if path is not None else (_REPO_ROOT / "vertex.toml")
    if not settings_path.is_file():
        raise FileNotFoundError(
            f"Vertex settings file not found at {settings_path}. "
            f"Copy vertex.example.toml to vertex.toml and fill in your GCP settings."
        )
    raw = tomllib.loads(settings_path.read_text(encoding="utf-8"))
    known = {f.name for f in dataclasses.fields(VertexSettings)}
    unknown = set(raw) - known
    if unknown:
        unknown_list = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown keys in {settings_path}: {unknown_list}")
    missing = {"project", "region", "bucket", "image_uri"} - set(raw)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"Missing required keys in {settings_path}: {missing_list}")
    return VertexSettings(**raw)


def apply_hardware_overrides(
    settings: VertexSettings,
    *,
    gpu: str | None = None,
    machine_type: str | None = None,
    accelerator_type: str | None = None,
    accelerator_count: int | None = None,
) -> VertexSettings:
    """Return `settings` with optional `--gpu` preset and explicit hardware overrides applied."""
    if gpu is not None and accelerator_type is not None:
        raise ValueError("Cannot specify both --gpu and --accelerator-type")

    resolved_machine = settings.machine_type
    resolved_accel = settings.accelerator_type
    resolved_count = settings.accelerator_count

    if gpu is not None:
        preset = resolve_gpu_preset(gpu)
        resolved_machine = preset.machine_type
        resolved_accel = preset.accelerator_type
        if resolved_count == 0:
            resolved_count = 1

    if machine_type is not None:
        resolved_machine = machine_type
    if accelerator_type is not None:
        resolved_accel = accelerator_type
    if accelerator_count is not None:
        resolved_count = accelerator_count

    if gpu is not None and resolved_count < 1:
        raise ValueError("--gpu requires --accelerator-count >= 1")

    return dataclasses.replace(
        settings,
        machine_type=resolved_machine,
        accelerator_type=resolved_accel,
        accelerator_count=resolved_count,
    )


@dataclass(frozen=True, kw_only=True)
class VertexJobRecord:
    """Metadata written to `results/<experiment>/<run_name>/vertex.json` when a job is submitted."""

    job_name: str
    job_id: str
    display_name: str
    project: str
    region: str
    experiment: str
    variant: str
    run_name: str
    git_commit_sha: str
    repo_url: str
    image_uri: str
    gcs_run_uri: str
    machine_type: str
    accelerator_type: str
    accelerator_count: int
    submitted_at: str
    scheduling: str = "standard"

    def to_dict(self) -> dict[str, Any]:
        """Serialise job metadata to a JSON-compatible dictionary."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VertexJobRecord":
        """Construct a `VertexJobRecord` from a parsed `vertex.json` dictionary."""
        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


def write_vertex_json(out_dir: Path, record: VertexJobRecord) -> Path:
    """Write `record` to `out_dir / 'vertex.json'`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "vertex.json"
    path.write_text(
        json.dumps(record.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def read_vertex_json(path: Path) -> VertexJobRecord:
    """Read a `VertexJobRecord` from `path` (`vertex.json` or a run directory containing it)."""
    file_path = path / "vertex.json" if path.is_dir() else path
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"expected a JSON object in {file_path}")
    return VertexJobRecord.from_dict(raw)


def find_local_vertex_runs(
    results_root: Path | None = None,
) -> list[tuple[Path, VertexJobRecord]]:
    """Return `(run_dir, VertexJobRecord)` for all local run directories containing `vertex.json`."""
    root = results_root if results_root is not None else (_REPO_ROOT / "results")
    if not root.is_dir():
        return []
    found: list[tuple[Path, VertexJobRecord]] = []
    for vertex_path in sorted(root.glob("*/*/vertex.json")):
        try:
            record = read_vertex_json(vertex_path)
        except (OSError, json.JSONDecodeError, TypeError, KeyError):
            continue
        found.append((vertex_path.parent, record))
    return found


def _machine_spec(settings: VertexSettings) -> dict[str, Any]:
    """Return the `machineSpec` for a job: machine type plus accelerators, if any."""
    machine_spec: dict[str, Any] = {"machineType": settings.machine_type}
    if settings.accelerator_count > 0 and settings.accelerator_type:
        machine_spec["acceleratorType"] = settings.accelerator_type
        machine_spec["acceleratorCount"] = settings.accelerator_count
    return machine_spec


def build_custom_job_spec(
    *,
    settings: VertexSettings,
    experiment_name: str,
    variant_name: str,
    run_name: str,
    git_commit_sha: str,
    device: str = "auto",
    dtype: str = "auto",
) -> dict[str, Any]:
    """Build the Vertex AI `CustomJobSpec` payload (`workerPoolSpecs`) for `gcloud ai custom-jobs create`.

    Why `--out-dir` points to local container disk (`/workspace/output`) instead of `/gcs/...`:
    `MetricsLogger` opens, appends, and closes `train.jsonl` on every step. On Cloud Storage FUSE,
    each close re-uploads the entire object (O(steps^2) network traffic). Writing to local container
    disk during training and syncing `/workspace/output` to `/gcs/<bucket>/...` on exit via
    `entrypoint.sh` keeps per-step logging O(1).
    """
    fuse_run_dir = f"/gcs/{settings.bucket}/results/{experiment_name}/{run_name}"
    spec: dict[str, Any] = {
        "workerPoolSpecs": [
            {
                "machineSpec": _machine_spec(settings),
                "replicaCount": 1,
                "containerSpec": {
                    "imageUri": settings.image_uri,
                    "env": [
                        {"name": "YESSIR_GIT_SHA", "value": git_commit_sha},
                        {"name": "YESSIR_REPO_URL", "value": settings.repo_url},
                        {
                            "name": "YESSIR_LOCAL_OUT_DIR",
                            "value": _CONTAINER_LOCAL_OUT_DIR,
                        },
                        {"name": "YESSIR_GCS_OUT_DIR", "value": fuse_run_dir},
                    ],
                    "args": [
                        experiment_name,
                        variant_name,
                        "--config",
                        f"{fuse_run_dir}/config.json",
                        "--out-dir",
                        _CONTAINER_LOCAL_OUT_DIR,
                        "--device",
                        device,
                        "--dtype",
                        dtype,
                    ],
                },
            }
        ],
    }
    if settings.scheduling == "flex_start":
        spec["scheduling"] = {
            "strategy": "FLEX_START",
            "maxWaitDuration": "86400s",
        }
    return spec


def is_commit_pushed_to_remote(
    commit_sha: str,
    repo_url: str,
    *,
    repo_dir: Path = _REPO_ROOT,
) -> bool:
    """Return `True` if `commit_sha` is reachable from any branch or tag on `repo_url`.

    Queries `repo_url` directly with `git ls-remote --heads --tags` rather than relying on
    potentially stale local `origin/*` tracking refs or assuming `origin` matches `repo_url`.
    """
    try:
        res = subprocess.run(
            ["git", "ls-remote", "--heads", "--tags", repo_url],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False

    remote_shas: list[str] = []
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if parts:
            remote_shas.append(parts[0])

    if commit_sha in remote_shas:
        return True

    for remote_sha in remote_shas:
        anc = subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit_sha, remote_sha],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if anc.returncode == 0:
            return True
    return False


def _run_checked(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
) -> str:
    """Run `cmd`, returning `stdout` and surfacing `stderr`/`stdout` in a `RuntimeError` on failure."""
    res = subprocess.run(
        list(cmd),
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        if detail:
            print(detail, file=sys.stderr)
        cmd_str = " ".join(cmd)
        raise RuntimeError(
            f"Command failed (exit {res.returncode}): {cmd_str}"
            + (f"\n{detail}" if detail else "")
        )
    return res.stdout


def cmd_build_image(
    settings: VertexSettings,
    *,
    local_docker: bool = False,
    repo_dir: Path = _REPO_ROOT,
) -> None:
    """Build and push `cloud/vertex/Dockerfile` to `settings.image_uri`."""
    if local_docker:
        cmd = [
            "docker",
            "buildx",
            "build",
            "--platform",
            "linux/amd64",
            "--push",
            "-t",
            settings.image_uri,
            "-f",
            "cloud/vertex/Dockerfile",
            ".",
        ]
        subprocess.run(cmd, cwd=repo_dir, check=True)
        return

    cloudbuild_config = {
        "steps": [
            {
                "name": "gcr.io/cloud-builders/docker",
                "args": [
                    "build",
                    "-t",
                    settings.image_uri,
                    "-f",
                    "cloud/vertex/Dockerfile",
                    ".",
                ],
            }
        ],
        "images": [settings.image_uri],
    }
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".json",
        prefix="yessir-cloudbuild-",
        encoding="utf-8",
    ) as tmp:
        json.dump(cloudbuild_config, tmp, indent=2)
        tmp.flush()
        cmd = [
            "gcloud",
            "builds",
            "submit",
            "--project",
            settings.project,
            "--region",
            settings.region,
            "--config",
            tmp.name,
            ".",
        ]
        subprocess.run(cmd, cwd=repo_dir, check=True)


_VERTEX_DEVICES = ("auto", "cpu", "cuda")
_VERTEX_DTYPES = ("auto", "float32", "bfloat16")


def _check_no_disallowed_submit_flags(exp_argv: Sequence[str]) -> None:
    """Reject `--out-dir`, `--no-save`, and unsupported `--device` / `--dtype` values on `vertex submit`."""
    for idx, token in enumerate(exp_argv):
        if token == "--no-save":
            raise ValueError("Cannot submit a Vertex job with --no-save")
        if token == "--out-dir" or token.startswith("--out-dir="):
            raise ValueError(
                "--out-dir is not supported with `vertex submit`; runs are always created "
                "under results/<experiment>/<run_name> so `vertex list` and `vertex pull` can track them."
            )
        device_val: str | None = None
        if token == "--device" and idx + 1 < len(exp_argv):
            device_val = exp_argv[idx + 1]
        elif token.startswith("--device="):
            device_val = token.split("=", 1)[1]
        if device_val is not None and device_val.strip().lower() not in _VERTEX_DEVICES:
            choices = ", ".join(repr(d) for d in _VERTEX_DEVICES)
            raise ValueError(
                f"Unsupported --device {device_val!r} for `vertex submit`; expected one of {choices}"
            )
        dtype_val: str | None = None
        if token == "--dtype" and idx + 1 < len(exp_argv):
            dtype_val = exp_argv[idx + 1]
        elif token.startswith("--dtype="):
            dtype_val = token.split("=", 1)[1]
        if dtype_val is not None and dtype_val.strip().lower() not in _VERTEX_DTYPES:
            choices = ", ".join(repr(d) for d in _VERTEX_DTYPES)
            raise ValueError(
                f"Unsupported --dtype {dtype_val!r} for `vertex submit`; expected one of {choices}"
            )


def cmd_submit(
    experiments: Sequence[Experiment],
    argv: Sequence[str],
    *,
    settings: VertexSettings,
    results_root: Path | None = None,
    repo_dir: Path = _REPO_ROOT,
    git_info: GitInfo | None = None,
    interactive: bool | None = None,
    default_interactive_on_tty: bool = False,
) -> VertexJobRecord | None:
    """Resolve experiment config, upload config to GCS, submit a Vertex Custom Job, and record local run files."""
    wrapper = argparse.ArgumentParser(add_help=False)
    wrapper.add_argument("--region", default=None)
    wrapper.add_argument("--bucket", default=None)
    wrapper.add_argument("--gpu", default=None)
    wrapper.add_argument("--machine-type", default=None)
    wrapper.add_argument("--accelerator-type", default=None)
    wrapper.add_argument("--accelerator-count", type=int, default=None)
    wrapper.add_argument(
        "--scheduling",
        type=_normalise_scheduling,
        choices=_SCHEDULING_CHOICES,
        default=None,
    )
    wrapper.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow submitting when the local git working tree has uncommitted changes",
    )
    wrapper.add_argument(
        "--allow-unpushed",
        action="store_true",
        help="Allow submitting even if HEAD is not pushed to the remote repo_url",
    )
    vertex_args, exp_argv = wrapper.parse_known_args(argv)
    _check_no_disallowed_submit_flags(exp_argv)

    effective_settings = apply_hardware_overrides(
        dataclasses.replace(
            settings,
            region=vertex_args.region or settings.region,
            bucket=vertex_args.bucket or settings.bucket,
            scheduling=(
                vertex_args.scheduling
                if vertex_args.scheduling is not None
                else settings.scheduling
            ),
        ),
        gpu=vertex_args.gpu,
        machine_type=vertex_args.machine_type,
        accelerator_type=vertex_args.accelerator_type,
        accelerator_count=vertex_args.accelerator_count,
    )

    info = git_info if git_info is not None else get_git_info(repo_dir)
    wants_help = not exp_argv or any(a in ("-h", "--help") for a in exp_argv)
    if not wants_help:
        if info.dirty and not vertex_args.allow_dirty:
            raise RuntimeError(
                "Local working tree has uncommitted code changes (outside results/). "
                "Commit and push your changes so the remote Vertex container runs the exact "
                "same code, or pass --allow-dirty."
            )
        if not vertex_args.allow_unpushed and not is_commit_pushed_to_remote(
            info.commit_sha,
            effective_settings.repo_url,
            repo_dir=repo_dir,
        ):
            raise RuntimeError(
                f"Commit {info.short_sha} ({info.commit_sha}) is not pushed to "
                f"{effective_settings.repo_url}. Run `git push` before submitting so the "
                f"Vertex container can fetch it, or pass --allow-unpushed."
            )

    resolved = resolve_experiments_cli(
        experiments,
        exp_argv,
        interactive=interactive,
        default_interactive_on_tty=default_interactive_on_tty,
        prog="./yessir.sh vertex submit",
        results_root=results_root,
        git_info=info,
    )
    if resolved is None or resolved.out_dir is None:
        return None

    out_dir = resolved.out_dir
    run_name = out_dir.name
    display_name = f"{resolved.experiment.name}-{run_name}"
    gcs_run_uri = f"gs://{effective_settings.bucket}/results/{resolved.experiment.name}/{run_name}"

    job_spec = build_custom_job_spec(
        settings=effective_settings,
        experiment_name=resolved.experiment.name,
        variant_name=resolved.variant.name,
        run_name=run_name,
        git_commit_sha=info.commit_sha,
        device=resolved.device,
        dtype=resolved.dtype,
    )

    with tempfile.TemporaryDirectory(prefix="yessir-vertex-stage-") as stage_str:
        stage_dir = Path(stage_str)
        staged_config = write_config_json(
            stage_dir,
            experiment_name=resolved.experiment.name,
            variant_name=resolved.variant.name,
            config=resolved.config,
            device=resolved.device,
            dtype=resolved.dtype,
            git_info=info,
        )
        _run_checked(
            [
                "gcloud",
                "storage",
                "cp",
                str(staged_config),
                f"{gcs_run_uri}/config.json",
            ]
        )

        job_spec_path = stage_dir / "job_spec.json"
        job_spec_path.write_text(json.dumps(job_spec, indent=2), encoding="utf-8")
        stdout = _run_checked(
            [
                "gcloud",
                "ai",
                "custom-jobs",
                "create",
                "--project",
                effective_settings.project,
                "--region",
                effective_settings.region,
                "--display-name",
                display_name,
                "--config",
                str(job_spec_path),
                "--format=json",
            ]
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(staged_config, out_dir / "config.json")

    created = json.loads(stdout) if stdout.strip() else {}
    job_name = str(created.get("name", ""))
    job_id = job_name.rsplit("/", 1)[-1] if "/" in job_name else job_name
    submitted_at = str(
        created.get("createTime")
        or datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z")
    )

    record = VertexJobRecord(
        job_name=job_name,
        job_id=job_id,
        display_name=display_name,
        project=effective_settings.project,
        region=effective_settings.region,
        experiment=resolved.experiment.name,
        variant=resolved.variant.name,
        run_name=run_name,
        git_commit_sha=info.commit_sha,
        repo_url=effective_settings.repo_url,
        image_uri=effective_settings.image_uri,
        gcs_run_uri=gcs_run_uri,
        machine_type=effective_settings.machine_type,
        accelerator_type=effective_settings.accelerator_type,
        accelerator_count=effective_settings.accelerator_count,
        submitted_at=submitted_at,
        scheduling=effective_settings.scheduling,
    )
    write_vertex_json(out_dir, record)
    hardware = effective_settings.machine_type
    if effective_settings.accelerator_count > 0 and effective_settings.accelerator_type:
        hardware += (
            f" + {effective_settings.accelerator_count}x "
            f"{effective_settings.accelerator_type}"
        )
    print(
        f"Submitted Vertex job {job_id} ({display_name}) in {effective_settings.region} "
        f"[{effective_settings.scheduling}]"
    )
    print(f"  hardware:  {hardware}")
    print(f"  local dir: {out_dir}")
    print(f"  gcs uri:   {gcs_run_uri}")
    return record


def _list_custom_jobs(project: str, region: str) -> list[dict[str, Any]]:
    """Return every Vertex AI Custom Job in `region`, as parsed `gcloud` JSON."""
    stdout = _run_checked(
        [
            "gcloud",
            "ai",
            "custom-jobs",
            "list",
            "--project",
            project,
            "--region",
            region,
            "--format=json",
        ]
    )
    return json.loads(stdout) if stdout.strip() else []


def cmd_list(
    settings: VertexSettings,
    *,
    region: str | None = None,
    results_root: Path | None = None,
) -> list[dict[str, Any]]:
    """List all Vertex AI Custom Jobs (including historical ones) paired with local run directories."""
    local_runs = find_local_vertex_runs(results_root)
    local_by_job_name: dict[str, tuple[Path, VertexJobRecord]] = {}
    local_by_display: dict[str, tuple[Path, VertexJobRecord]] = {}
    for run_dir, rec in local_runs:
        if rec.job_name:
            local_by_job_name[rec.job_name] = (run_dir, rec)
        local_by_display[rec.display_name] = (run_dir, rec)

    if region is not None:
        regions_to_query = [region]
    else:
        seen_regions: dict[str, None] = {settings.region: None}
        for _, rec in local_runs:
            if rec.region:
                seen_regions[rec.region] = None
        regions_to_query = list(seen_regions)

    remote_jobs: list[dict[str, Any]] = []
    rows: list[tuple[str, str, str, str, str, str, str]] = []
    for reg in regions_to_query:
        reg_jobs = _list_custom_jobs(settings.project, reg)
        remote_jobs.extend(reg_jobs)
        for job in reg_jobs:
            name = str(job.get("name", ""))
            job_id = name.rsplit("/", 1)[-1] if "/" in name else name
            state = str(job.get("state", "UNKNOWN")).removeprefix("JOB_STATE_")
            created = str(job.get("createTime", ""))[:19].replace("T", " ")
            display = str(job.get("displayName", ""))
            match = local_by_job_name.get(name) or local_by_display.get(display)
            if match is not None:
                run_dir, _ = match
                local_label = f"{run_dir.parent.name}/{run_dir.name}"
                pulled = "yes" if (run_dir / "eval.json").is_file() else "no"
            else:
                local_label = "-"
                pulled = "-"
            rows.append((job_id, reg, state, created, display, local_label, pulled))

    if not rows:
        print("No Vertex AI custom jobs found.")
        return remote_jobs

    headers = (
        "JOB_ID",
        "REGION",
        "STATE",
        "CREATED",
        "DISPLAY_NAME",
        "LOCAL_RUN",
        "PULLED",
    )
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for row in rows:
        print(fmt.format(*row))
    return remote_jobs


def never_started(job: dict[str, Any]) -> bool:
    """Return True if a Vertex AI job failed because no machine was available.

    Vertex sets `startTime` as soon as it begins looking for a machine, so it
    can't tell a stockout from a crash. A stockout fails with code 14
    (UNAVAILABLE) and a "Resources are insufficient in region" message.
    """
    error = job.get("error", {})
    return (
        job.get("state") == "JOB_STATE_FAILED"
        and error.get("code") == 14
        and str(error.get("message", "")).startswith("Resources are insufficient")
    )


def cmd_clean(
    settings: VertexSettings,
    *,
    yes: bool = False,
    results_root: Path | None = None,
) -> list[Path]:
    """Delete local run directories whose Vertex AI job never started.

    Prints each job's error first, since it is the only record of why the job
    failed. Without `yes`, asks before deleting when run in a terminal, and
    otherwise only prints what would be deleted.
    """
    local_runs = find_local_vertex_runs(results_root)
    regions = sorted({rec.region for _, rec in local_runs if rec.region})
    jobs_by_name: dict[str, dict[str, Any]] = {}
    for reg in regions:
        for job in _list_custom_jobs(settings.project, reg):
            jobs_by_name[str(job.get("name", ""))] = job

    targets: list[Path] = []
    for run_dir, rec in local_runs:
        job = jobs_by_name.get(rec.job_name)
        if job is None or not never_started(job):
            continue
        state = str(job.get("state", "")).removeprefix("JOB_STATE_")
        error = job.get("error", {}).get("message", "(no error message)")
        print(f"{run_dir.parent.name}/{run_dir.name}  {rec.region}  {state}")
        print(f"  {error}")
        targets.append(run_dir)

    if not targets:
        print("No local runs whose Vertex AI job never started.")
        return []
    print(f"\n{len(targets)} run(s) never started.")
    if not yes:
        if not sys.stdin.isatty():
            print("Re-run with --yes to delete them.")
            return []
        answer = input("Delete them? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("Nothing deleted.")
            return []
    for run_dir in targets:
        shutil.rmtree(run_dir)
    print(f"Deleted {len(targets)} run directories.")
    return targets


_GPU_QUOTA_PREFIX = "aiplatform.googleapis.com/custom_model_training_nvidia_"
_GPU_QUOTA_SUFFIX = "_gpus"


def gpu_quota_by_region(
    quota_infos: Sequence[dict[str, Any]],
) -> dict[str, dict[str, int]]:
    """Return `{region: {gpu_type: limit}}` for every non-zero custom-training GPU quota.

    `quota_infos` is the parsed JSON from `gcloud beta quotas info list`. Each GPU type has
    its own metric (e.g. `custom_model_training_nvidia_l4_gpus`). A metric's limits come as a
    list of entries, each applying to the regions in its `applicableLocations`. An entry with
    no `value` is a limit of 0. A value of -1 means unlimited and is kept as -1.
    """
    quotas: dict[str, dict[str, int]] = {}
    for info in quota_infos:
        metric = info.get("metric", "")
        if not (
            metric.startswith(_GPU_QUOTA_PREFIX) and metric.endswith(_GPU_QUOTA_SUFFIX)
        ):
            continue
        gpu_type = (
            metric.removeprefix(_GPU_QUOTA_PREFIX)
            .removesuffix(_GPU_QUOTA_SUFFIX)
            .upper()
        )
        for entry in info.get("dimensionsInfos", []):
            limit = int(entry.get("details", {}).get("value", 0))
            if limit == 0:
                continue
            for region in entry.get("applicableLocations", []):
                quotas.setdefault(region, {})[gpu_type] = limit
    return quotas


def _fetch_gpu_quota(settings: VertexSettings) -> dict[str, dict[str, int]]:
    """Return `{region: {gpu_type: limit}}` for the project's non-zero custom-training GPU quotas."""
    stdout = _run_checked(
        [
            "gcloud",
            "beta",
            "quotas",
            "info",
            "list",
            "--service=aiplatform.googleapis.com",
            f"--project={settings.project}",
            "--format=json",
        ]
    )
    return gpu_quota_by_region(json.loads(stdout or "[]"))


def cmd_quota(settings: VertexSettings) -> dict[str, dict[str, int]]:
    """Print every region with non-zero Vertex AI custom-training quota for any GPU type."""
    quotas = _fetch_gpu_quota(settings)
    if not quotas:
        print("No region has custom-training GPU quota.")
        return quotas

    width = max(len(region) for region in quotas)
    print(f"{'REGION':<{width}}  GPUS")
    for region in sorted(quotas):
        gpus = ", ".join(
            f"{gpu}={'unlimited' if limit == -1 else limit}"
            for gpu, limit in sorted(quotas[region].items())
        )
        print(f"{region:<{width}}  {gpus}")
    return quotas


def build_probe_job_spec(settings: VertexSettings) -> dict[str, Any]:
    """Build a `CustomJobSpec` that asks for the usual machine and GPU, lists the GPU, and exits.

    The probe uses the same machine spec as a real job, so it answers whether a
    real job would get a GPU. Its `command` replaces the runner image's
    entrypoint, so it clones nothing and writes nothing to the bucket. It always
    uses standard scheduling: a FLEX_START probe could wait up to a day, which
    says nothing about what is available now.
    """
    return {
        "workerPoolSpecs": [
            {
                "machineSpec": _machine_spec(settings),
                "replicaCount": 1,
                "containerSpec": {
                    "imageUri": settings.image_uri,
                    "command": ["nvidia-smi", "-L"],
                },
            }
        ],
    }


def probe_outcome(job: dict[str, Any]) -> str:
    """Classify a probe job as `available`, `no GPU`, `waiting`, or `error: <message>`.

    A probe is `available` as soon as it is RUNNING: it already has its machine.
    """
    state = job.get("state")
    if state in ("JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED"):
        return "available"
    if never_started(job):
        return "no GPU"
    if state in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
        message = job.get("error", {}).get("message", state.removeprefix("JOB_STATE_"))
        return f"error: {message}"
    return "waiting"


def cmd_probe(
    settings: VertexSettings,
    *,
    regions: Sequence[str] | None = None,
    wait_minutes: float = 20,
    poll_seconds: float = 30,
    sleep: Any = time.sleep,
    clock: Any = time.monotonic,
) -> dict[str, str]:
    """Submit one probe job per region to see which regions have a GPU free right now.

    Quota only says how many GPUs a region may give us, not whether it has any
    free, so the only way to know is to ask for one. By default this probes every
    region with quota for `settings.accelerator_type`. It polls until every probe
    has an answer or `wait_minutes` pass, then cancels any probe still waiting so
    it doesn't take a GPU later. Nothing is written to the repo.

    Returns `{region: outcome}`, with outcomes as in `probe_outcome`.
    """
    if settings.accelerator_count < 1 or not settings.accelerator_type.strip():
        raise ValueError(
            "probe requires accelerator_count >= 1 and a non-empty accelerator_type"
        )
    accelerator = f"{settings.accelerator_count}x {settings.accelerator_type}"
    gpu_key = quota_gpu_key(settings.accelerator_type)
    if regions is None:
        print(f"Looking up regions with {accelerator} quota...", flush=True)
        quotas = _fetch_gpu_quota(settings)
        regions = sorted(
            r
            for r, gpus in quotas.items()
            if (limit := gpus.get(gpu_key, 0)) == -1
            or limit >= settings.accelerator_count
        )
        if not regions:
            print(f"No region has quota for {accelerator}.")
            return {}
    print(
        f"Probing {len(regions)} region(s) for {settings.machine_type} + {accelerator}: "
        + ", ".join(regions),
        flush=True,
    )

    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
    gpu_slug = gpu_key.lower().replace("_", "-")
    job_names: dict[str, str] = {}
    outcomes: dict[str, str] = {}
    # Regions whose probe is submitted but has no answer yet. Kept up to date from
    # the first submission on, so Ctrl-C at any point cancels exactly these.
    waiting: list[str] = []
    start = clock()
    try:
        with tempfile.TemporaryDirectory(prefix="yessir-probe-") as tmp:
            spec_path = Path(tmp) / "probe_spec.json"
            spec_path.write_text(
                json.dumps(build_probe_job_spec(settings)), encoding="utf-8"
            )
            for region in regions:
                try:
                    stdout = _run_checked(
                        [
                            "gcloud",
                            "ai",
                            "custom-jobs",
                            "create",
                            "--project",
                            settings.project,
                            "--region",
                            region,
                            "--display-name",
                            f"gpuprobe-{gpu_slug}-{region}-{stamp}",
                            "--config",
                            str(spec_path),
                            "--format=json",
                        ]
                    )
                except RuntimeError as e:
                    # One region refusing the job (e.g. a disabled API) shouldn't stop the rest.
                    reason = str(e).splitlines()[-1]
                    outcomes[region] = f"error: could not submit ({reason})"
                    print(f"  {region}: could not submit: {reason}", flush=True)
                    continue
                job_names[region] = str(json.loads(stdout).get("name", ""))
                outcomes[region] = "waiting"
                waiting.append(region)
                job_id = job_names[region].rsplit("/", 1)[-1]
                print(f"  {region}: submitted (job {job_id})", flush=True)

        print(
            f"Checking every {poll_seconds:g}s for up to {wait_minutes:g} min "
            "(Ctrl-C cancels the remaining probes)...",
            flush=True,
        )
        while waiting and clock() - start < wait_minutes * 60:
            sleep(poll_seconds)
            for region in list(waiting):
                job = json.loads(
                    _run_checked(
                        [
                            "gcloud",
                            "ai",
                            "custom-jobs",
                            "describe",
                            job_names[region],
                            "--region",
                            region,
                            "--format=json",
                        ]
                    )
                )
                outcome = probe_outcome(job)
                if outcome != "waiting":
                    outcomes[region] = outcome
                    waiting.remove(region)
                    print(
                        f"  [{_elapsed(clock() - start)}] {region}: {outcome}",
                        flush=True,
                    )
            if waiting:
                print(
                    f"  [{_elapsed(clock() - start)}] still waiting: "
                    + ", ".join(waiting),
                    flush=True,
                )
    except KeyboardInterrupt:
        # Ctrl-C is how you stop early once you've seen enough, so it isn't an
        # error: cancel what's left (below) and still print the summary.
        print("\nInterrupted.", flush=True)
    finally:
        # Also runs on Ctrl-C, so an abandoned probe can't grab a GPU later.
        if waiting:
            print(f"Cancelling {len(waiting)} unanswered probe(s)...", flush=True)
        for region in waiting:
            res = subprocess.run(
                [
                    "gcloud",
                    "ai",
                    "custom-jobs",
                    "cancel",
                    job_names[region],
                    "--region",
                    region,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            # Vertex cancels asynchronously: success means the request was accepted.
            if res.returncode == 0:
                print(f"  {region}: cancel requested", flush=True)
            else:
                print(
                    f"  {region}: could not cancel {job_names[region]}: "
                    f"{res.stderr.strip()}",
                    flush=True,
                )

    stopped_after = _elapsed(clock() - start)
    width = max(len(r) for r in regions)
    print(f"\n{'REGION':<{width}}  OUTCOME")
    for region in regions:
        # A region has no outcome if Ctrl-C came before its probe was submitted.
        outcome = outcomes.setdefault(region, "not submitted")
        if outcome == "waiting":
            outcome = f"no answer after {stopped_after} (probe cancelled)"
        print(f"{region:<{width}}  {outcome}")
    return outcomes


def _elapsed(seconds: float) -> str:
    """Format a duration as `MmSSs`, e.g. `3m05s`."""
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m{secs:02d}s"


class RunNotFoundError(ValueError):
    """`run_filter` names no local run, or more than one. The CLI prints it without a traceback."""


def find_runs(
    local_runs: Sequence[tuple[Path, VertexJobRecord]], run_filter: str
) -> list[tuple[Path, VertexJobRecord]]:
    """Return the local runs `run_filter` names.

    An exact run name, display name, job ID, or <experiment>/<run_name> wins.
    Otherwise a short name such as `blessed-escargot` matches the run whose name
    ends in `-blessed-escargot`, as long as exactly one does.
    """
    exact = [
        (run_dir, rec)
        for run_dir, rec in local_runs
        if run_filter
        in (
            rec.run_name,
            rec.display_name,
            rec.job_id,
            f"{rec.experiment}/{rec.run_name}",
        )
    ]
    if exact:
        return exact
    by_suffix = [
        (run_dir, rec)
        for run_dir, rec in local_runs
        if rec.run_name.endswith(f"-{run_filter}")
    ]
    if not by_suffix:
        raise RunNotFoundError(
            f"No local Vertex run matching {run_filter!r} found under results/"
        )
    if len(by_suffix) > 1:
        names = "\n".join(f"  {rec.experiment}/{rec.run_name}" for _, rec in by_suffix)
        raise RunNotFoundError(
            f"{run_filter!r} matches more than one run; use the full name:\n{names}"
        )
    return by_suffix


def cmd_pull(
    *,
    run_filter: str | None = None,
    force: bool = False,
    results_root: Path | None = None,
) -> list[Path]:
    """Pull remote GCS artefacts (`train.jsonl`, `eval.json`, etc.) into local run directories."""
    local_runs = find_local_vertex_runs(results_root)
    if run_filter is not None:
        targets = find_runs(local_runs, run_filter)
    else:
        targets = [
            (run_dir, rec)
            for run_dir, rec in local_runs
            if force or not (run_dir / "eval.json").is_file()
        ]

    pulled_dirs: list[Path] = []
    for run_dir, rec in targets:
        print(f"Pulling {rec.gcs_run_uri} -> {run_dir} ...")
        res = subprocess.run(
            ["gcloud", "storage", "cp", f"{rec.gcs_run_uri}/*", str(run_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            print(f"  warning: could not pull {rec.run_name}: {res.stderr.strip()}")
            continue
        pulled_dirs.append(run_dir)
    if not targets:
        print("All local Vertex runs already have eval.json (pass --force to re-pull).")
    return pulled_dirs


def format_job_log(job: dict[str, Any], log_entries: Sequence[dict[str, Any]]) -> str:
    """Render a job's final status and its Cloud Logging entries as plain text for `vertex.log`.

    The status comes first because a job that never got a machine has no log
    entries: its error is the only record of what happened.
    """
    lines = [
        f"job: {job.get('name', '')}",
        f"state: {str(job.get('state', 'UNKNOWN')).removeprefix('JOB_STATE_')}",
    ]
    error = job.get("error")
    if error:
        lines.append(f"error: {error.get('code', '')} {error.get('message', '')}")
    lines.append("")
    for entry in log_entries:
        # Vertex writes container output as plain text, and its own messages as JSON.
        text = entry.get("textPayload") or entry.get("jsonPayload", {}).get(
            "message", ""
        )
        lines.append(f"{entry.get('timestamp', '')}  {str(text).rstrip()}")
    return "\n".join(lines) + "\n"


def _read_job_logs(project: str, job_id: str) -> list[dict[str, Any]]:
    """Return a job's Cloud Logging entries, oldest first."""
    stdout = _run_checked(
        [
            "gcloud",
            "logging",
            "read",
            f'resource.type="ml_job" AND resource.labels.job_id="{job_id}"',
            "--project",
            project,
            "--order=asc",
            # Without this, gcloud only looks at the last day. 30 days is Cloud Logging's default retention.
            "--freshness=30d",
            "--format=json",
        ]
    )
    return json.loads(stdout) if stdout.strip() else []


def cmd_logs(
    settings: VertexSettings,
    *,
    run_filter: str | None = None,
    failed: bool = False,
    results_root: Path | None = None,
) -> list[Path]:
    """Write each job's status and logs to `vertex.log` in its local run directory.

    Fetches one run (`run_filter`, always re-fetched), or every run whose job
    failed and that has no `vertex.log` yet (`failed`).
    """
    if (run_filter is None) == (not failed):
        raise ValueError("pass either a run or --failed")
    local_runs = find_local_vertex_runs(results_root)

    targets: list[tuple[Path, VertexJobRecord, dict[str, Any]]] = []
    if run_filter is not None:
        for run_dir, rec in find_runs(local_runs, run_filter):
            stdout = _run_checked(
                [
                    "gcloud",
                    "ai",
                    "custom-jobs",
                    "describe",
                    rec.job_name,
                    "--region",
                    rec.region,
                    "--format=json",
                ]
            )
            targets.append((run_dir, rec, json.loads(stdout)))
    else:
        regions = sorted({rec.region for _, rec in local_runs if rec.region})
        jobs_by_name: dict[str, dict[str, Any]] = {}
        for reg in regions:
            for job in _list_custom_jobs(settings.project, reg):
                jobs_by_name[str(job.get("name", ""))] = job
        for run_dir, rec in local_runs:
            job = jobs_by_name.get(rec.job_name)
            if job is None or job.get("state") != "JOB_STATE_FAILED":
                continue
            if (run_dir / "vertex.log").is_file():
                continue
            targets.append((run_dir, rec, job))

    if not targets:
        print("No failed runs without a vertex.log.")
        return []
    written: list[Path] = []
    for run_dir, rec, job in targets:
        log_path = run_dir / "vertex.log"
        entries = _read_job_logs(settings.project, rec.job_id)
        log_path.write_text(format_job_log(job, entries), encoding="utf-8")
        print(
            f"{run_dir.parent.name}/{run_dir.name}: {len(entries)} log entries -> {log_path}"
        )
        written.append(log_path)
    return written


def run_vertex_cli(
    experiments: Sequence[Experiment],
    argv: Sequence[str] | None = None,
    *,
    settings_path: Path | None = None,
    results_root: Path | None = None,
) -> None:
    """CLI entry point for `./yessir.sh vertex <subcommand>`."""
    from_cli = argv is None
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="./yessir.sh vertex",
        description="Manage Vertex AI Custom Jobs and results for yessir experiments.",
    )
    sub = parser.add_subparsers(dest="subcommand", metavar="<subcommand>")

    p_build = sub.add_parser(
        "build-image",
        aliases=["build"],
        help="Build and push the reusable Vertex runner Docker image to Artifact Registry",
    )
    p_build.add_argument(
        "--local-docker",
        action="store_true",
        help="Build and push locally with `docker buildx` instead of Google Cloud Build",
    )

    sub.add_parser(
        "submit",
        help="Create a local run directory, upload config.json, and submit a Vertex AI Custom Job",
        add_help=False,
    )

    p_list = sub.add_parser(
        "list",
        help="List all Vertex AI Custom Jobs (including historical jobs) and their local status",
    )
    p_list.add_argument(
        "--region",
        default=None,
        help="Optional region to list jobs from (default: vertex.toml region plus any region in local vertex.json files)",
    )

    p_clean = sub.add_parser(
        "clean",
        help="Delete local run directories whose Vertex AI job failed because no GPU was available",
    )
    p_clean.add_argument(
        "--yes",
        action="store_true",
        help="Delete without asking (default: list each run and its job's error, then ask)",
    )

    sub.add_parser(
        "quota",
        help="List regions with non-zero Vertex AI custom-training quota for any GPU type",
    )

    p_probe = sub.add_parser(
        "probe",
        help="Submit a tiny GPU job per region to see which regions have a GPU free right now",
    )
    p_probe.add_argument(
        "regions",
        nargs="*",
        help="Regions to probe (default: every region with quota for the chosen GPU)",
    )
    p_probe.add_argument(
        "--gpu",
        default=None,
        metavar="GPU",
        help=(
            f"GPU preset to probe ({', '.join(GPU_PRESETS)}); "
            "sets both accelerator and default machine type"
        ),
    )
    p_probe.add_argument(
        "--machine-type",
        default=None,
        help="Override the machine type (default: preset's machine type, or vertex.toml)",
    )
    p_probe.add_argument(
        "--accelerator-type",
        default=None,
        help="Override the Vertex AI accelerator type (e.g. NVIDIA_TESLA_T4)",
    )
    p_probe.add_argument(
        "--accelerator-count",
        type=int,
        default=None,
        help="Override the number of GPUs per probe job (default: vertex.toml)",
    )
    p_probe.add_argument(
        "--wait",
        type=float,
        default=20,
        metavar="MINUTES",
        help="How long to wait for answers before cancelling the remaining probes (default: 20)",
    )

    p_logs = sub.add_parser(
        "logs",
        help="Write a job's status and logs to vertex.log in its local run directory",
    )
    p_logs.add_argument(
        "run",
        nargs="?",
        default=None,
        help="Run name, job ID, or <experiment>/<run_name> to fetch logs for",
    )
    p_logs.add_argument(
        "--failed",
        action="store_true",
        help="Fetch logs for every failed run that has no vertex.log yet",
    )

    p_pull = sub.add_parser(
        "pull",
        aliases=["pull-results"],
        help="Pull results from GCS for local Vertex runs",
    )
    p_pull.add_argument(
        "run",
        nargs="?",
        default=None,
        help="Optional run name, job ID, or <experiment>/<run_name> to pull (default: all unpulled runs)",
    )
    p_pull.add_argument(
        "--force",
        action="store_true",
        help="Re-pull runs even if eval.json already exists locally",
    )

    if len(args_list) > 0 and args_list[0] == "submit":
        settings = load_vertex_settings(settings_path)
        cmd_submit(
            experiments,
            args_list[1:],
            settings=settings,
            results_root=results_root,
            default_interactive_on_tty=from_cli,
        )
        return

    parsed = parser.parse_args(args_list)
    if parsed.subcommand is None:
        parser.print_help()
        return

    if parsed.subcommand in ("pull", "pull-results"):
        cmd_pull(
            run_filter=parsed.run,
            force=parsed.force,
            results_root=results_root,
        )
        return

    settings = load_vertex_settings(settings_path)
    if parsed.subcommand in ("build-image", "build"):
        cmd_build_image(settings, local_docker=parsed.local_docker)
    elif parsed.subcommand == "list":
        cmd_list(settings, region=parsed.region, results_root=results_root)
    elif parsed.subcommand == "logs":
        if (parsed.run is None) == (not parsed.failed):
            parser.error("logs: pass either a run or --failed")
        cmd_logs(
            settings,
            run_filter=parsed.run,
            failed=parsed.failed,
            results_root=results_root,
        )
    elif parsed.subcommand == "clean":
        cmd_clean(settings, yes=parsed.yes, results_root=results_root)
    elif parsed.subcommand == "quota":
        cmd_quota(settings)
    elif parsed.subcommand == "probe":
        try:
            probe_settings = apply_hardware_overrides(
                settings,
                gpu=parsed.gpu,
                machine_type=parsed.machine_type,
                accelerator_type=parsed.accelerator_type,
                accelerator_count=parsed.accelerator_count,
            )
        except ValueError as e:
            parser.error(f"probe: {e}")
        cmd_probe(
            probe_settings, regions=parsed.regions or None, wait_minutes=parsed.wait
        )


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for `python -m yessir.vertex`."""
    from experiments.__main__ import EXPERIMENTS

    try:
        run_vertex_cli(EXPERIMENTS, argv)
    except RunNotFoundError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
