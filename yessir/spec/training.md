# Shared Training — Optimisation, Precision & Artefacts

This specification covers the shared loss functions, optimiser and learning-rate schedule, mixed-precision and determinism controls, and run/study artefact schemas in `yessir` (`training.py`, `defaults.py`, `metrics.py`, `artefacts.py`).

## 1. Loss Functions & Target Counting (`yessir/training.py`)

Both loss functions upcast logits to `float32` before computing log-sum-exp so mixed-precision (`bfloat16`) forward passes never suffer 7-bit mantissa rounding in the loss reduction, and both return scalar loss in **`nats / target`**:

- **`next_token_cross_entropy(logits, labels)` (`SubspaceLMHead`)**: computes unshifted per-position cross-entropy on `(B, T, 256)` logits against pre-shifted `(B, T)` `labels` (see [`inputs.md` §3](inputs.md#3-examples--supervision-labels-yessirexamplepy-yessirdatasetpy)), averaging over all positions where `labels != IGNORE_INDEX` (`-100`).
- **`parallel_classification_cross_entropy(logits, labels)` (`ParallelClassificationHead`)**: computes mean cross-entropy over non-`IGNORE_INDEX` positions for each of the `H` heads (supporting both single-step `(B, H)` and per-position `(B, T, H)` `labels`), then divides their sum by `H`. Dividing by `H` normalises the joint negative log-likelihood `sum_h CE_h` into mean cross-entropy per supervised target (`nats / target`), keeping loss magnitudes directly comparable across variants while scaling gradients by the constant factor `1 / H`.

### Supervised positions vs. `tokens_seen`

On each micro-batch, `supervised_targets = (labels != IGNORE_INDEX).sum()`, and `train(..., on_step_tokens=...)` reports the step total as `step_tokens`, accumulated in `train.jsonl` under **`tokens_seen`**:
- **`tokens_seen` counts non-ignored scalar target labels**, *not* input prompt/sequence tokens processed by the Transformer.
- Under `SubspaceLMHead`, each supervised position contributes `1` target to `tokens_seen`; under an `H`-head `ParallelClassificationHead`, each supervised position contributes `H` targets to `tokens_seen` (e.g. `2 * L` targets across `L` positions in `successor` `cls` `single_pass`).

## 2. Optimisation, Schedule & Gradient Accumulation (`yessir/training.py`, `yessir/defaults.py`)

- **`AdamW` (`build_optimizer`)**: uses `betas = (0.9, 0.95)` and `eps = 1e-8` with default peak learning rate `DEFAULT_LR = 3e-4` and `DEFAULT_WEIGHT_DECAY = 0.1`. Trainable parameters are split by tensor rank:
  - `param.ndim >= 2` (attention, FFN, and classification-head matrices): decoupled `weight_decay`.
  - `param.ndim < 2` (`RMSNorm` gain vectors): `weight_decay = 0.0` (avoiding decaying unit-initialised multiplicative gains toward zero).
- **Warmup + cosine LR schedule (`build_lr_scheduler`)**: over 1-based optimiser steps `s = 1 .. max_steps` (`effective_warmup = min(warmup_steps, max(max_steps - 1, 0))`):
  - *Linear warmup* (`s = 1 .. effective_warmup`): `lr * (s / effective_warmup)`.
  - *Cosine decay* (`s = effective_warmup + 1 .. max_steps`): smooth cosine decay from `1.0 * lr` down to `min_lr_ratio * lr` (`DEFAULT_MIN_LR_RATIO = 0.1`) at `max_steps` (`warmup_steps = 0` and `min_lr_ratio = 1.0` gives a constant learning rate). `scheduler.step()` runs after `on_step` / `on_step_tokens` so step loggers record the exact learning rate used on step `s`.
- **Target-weighted gradient accumulation & clipping (`train_step`, `train`)**: `batch_size` must be divisible by `grad_accum_steps >= 1`. When `grad_accum_steps > 1`, each micro-batch loss is weighted by `mb.supervised_targets / total_targets` before `.backward()`, producing the exact same mean loss and parameter gradient as `grad_accum_steps = 1` even when sequence lengths vary across micro-batches. Global gradient norm clipping (`DEFAULT_MAX_GRAD_NORM = 1.0`, or `None` to disable) runs immediately before `optimizer.step()`.

## 3. Devices, Mixed Precision & Determinism (`yessir/training.py`)

- **Device resolution (`resolve_device`)**: `'auto'` (or `None`) selects `'cuda'` if available, else `'mps'`, else `'cpu'`; explicit device strings validate backend availability.
- **Hardware-only `bfloat16` (`resolve_dtype`, `autocast_context`)**: master weights and `AdamW` moments remain in `float32`. `'auto'` selects `torch.bfloat16` (`torch.autocast`) **only** when `device` is a CUDA GPU with native hardware `bfloat16` Tensor Cores (`torch.cuda.is_bf16_supported(including_emulation=False)`, e.g. L4, A100, H100), and `torch.float32` otherwise (pre-Ampere GPUs such as T4, macOS Metal `mps`, and `cpu`). Requesting `'bfloat16'` without hardware support raises `ValueError` rather than falling back to slow software emulation.
- **Reproducibility & streaming (`seed_everything`, `train`)**: seeds Python `random`, `torch.manual_seed`, and `torch.use_deterministic_algorithms(True, warn_only=True)` (with `CUBLAS_WORKSPACE_CONFIG=":4096:8"`). Passing a persistent iterator `stream = iter(dataset)` across periodic evaluation chunks continues the synthetic problem stream seamlessly without resetting RNG, optimiser, or scheduler state. On CUDA, a single background thread prefetches, collates, and page-locks up to 2 step batches in strict sequential order so RNG draws match synchronous CPU/MPS execution identically.

## 4. Run Artefacts & Studies (`yessir/metrics.py`, `yessir/artefacts.py`)

Each saved run writes to `results/<experiment>/<YYYY-MM-DD>-<short_sha>-<adj>-<noun>/` (`default_run_dir`), using `json_safe` (`allow_nan=False`, mapping non-finite floats to `null`) so all JSON files are strictly standard-compliant:

- **`config.json` (`write_config_json`)**: records `experiment`, `variant`, resolved `device` and `dtype`, UTC ISO-8601 `started_at`, git provenance (`git_commit_sha`, `git_short_sha`, `git_commit_date`, `git_dirty`), and nested `"config": config.to_dict()`. (`read_config_dict` accepts either a full `config.json` or a flat config object for `--config` replay.)
- **`train.jsonl` (`MetricsLogger`)**: step-level JSON Lines records `{"step", "elapsed_sec", "loss", "lr", "tokens_seen"}`.
- **`eval.jsonl` (`MetricsLogger`)**: evaluation-checkpoint JSON Lines records `{"step", "elapsed_sec", ..., "splits": {<split_name>: {...}}}` (default cadence `default_eval_every` targets 20 checkpoints across `max_steps`).
- **`eval.json` (`write_eval_json`)**: flat final-step headline evaluation metrics.
- **`eval_splits.json`** *(optional, written by multi-split experiments)*: final-step full metric dictionaries keyed by split and diagnostic slice name, matching the final `eval.jsonl` `"splits"` map.

### Studies (`studies/<experiment>/<slug>.json`)

`Study` (`write_study_json`, `read_study_json`, `load_studies`) groups zero or more runs many-to-many around a research question:
- **`title`** (`str`): concise human-readable study title.
- **`status`** (`StudyStatus`): `"draft"` | `"in_progress"` | `"concluded"`.
- **`kind`** (`StudyKind | null`): `"exploratory"` (baseline, pilot, or capability probe), `"ablation"` (removing a component relative to a baseline), `"comparison"` (A vs. B where neither is a removal), or `"sweep"` (varying one setting over a range).
- **`question`** (`str | null`): 1–2 plain sentences stating what the study aims to learn (shown on the studies overview index).
- **`notes`** (`list[str]`, omitted when empty): non-obvious caveats, confounds, or experimental design rationale (shown on the study detail page).
- **`runs`** (`list[{"run_name": str, "label"?: str}]`): referenced run directory names under `results/<experiment>/`.
- **`conclusion`** (`str | null`): summary of findings once concluded.
