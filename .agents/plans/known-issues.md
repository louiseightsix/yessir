# Known Codebase, Tooling, Web UI & Evaluation Issues (`fb90444`)

- **Audited commit:** `fb90444` (`main`)
- **Synthesised from:**
  - `A`: [2026-11-30-study-code-review-fb90444.md](2026-11-30-study-code-review-fb90444.md)
  - `B`: [study-code-review.md](study-code-review.md)
- **Scope:** All codebase, CLI/TUI, experiment configuration, evaluation/metric mechanics, web viewer (`web/`), specification/docstring, and test-harness issues remaining at `fb90444`.
- **Explicitly excluded:** Issues specific to individual historical run artefacts in `results/` (provenance relative to `fb90444`, missing `OUTDATED:` markers on existing runs, historical hardware/step-budget mismatches) and issues specific to individual early study definitions in `studies/*/*.json` (study notes, study-level `headline_metric` choices, per-study sample-size/overlap tuning).
- **Baseline status on `fb90444`:** Zero `CRITICAL` bugs in core model, attention-masking, optimiser, loss, target-weighted gradient accumulation, reference oracle, or greedy rollout code (`476 passed, 8 deselected` in pytest; `ruff check` and `ty check` clean).

---

## Summary Index

| ID | Area | Kind | Summary | Sources |
| :--- | :--- | :--- | :--- | :--- |
| `KI-01` | `yessir/` + `web/` | Bug | Saved `config.json` envelope & retired `"all_steps": false` crash `--config` CLI replay and break duplicate-run matching | `A:H2, L3`; `B:H1.2, H1.3` |
| `KI-02` | `yessir/tui.py` | Bug | Interactive TUI multi-hop variant switching leaks stale `embedding_mode = "token_type_pe"` into `addressed_step_ar` | `A:M1`; `B:M1` |
| `KI-03` | Repo / `yessir/` | Hygiene | `.gitignore` omits `~77 MB` `results/*/*/model.pt` checkpoints; `config.json` records `"device": "cuda"` without GPU model | `A:H3.2, M3.1`; `B:H2, M8.1` |
| `KI-04` | `yessir.sh` | Hygiene | `./yessir.sh test` runs `uv run pytest` directly, failing (`os error 2`) when `.venv-linux/bin/pytest` has a stale host shebang | `A:§1` |
| `KI-05` | `addition` | Validation / Design | Zero-preamble (`include_alphabet = False`) with `exclude_min_length <= max(bases)` wipes out the lower training band; `interp_len` halting & `G x G` caveats | `A:M4`; `B:M4` |
| `KI-06` | `addition` | Validation | `p_prior = 1.0` validation conflicts with `symbol_set` / `eval_ood_bases` and permits untrained OOD base symbols (`max(eval_ood_bases) > max(bases)`) | `A:H5`; `B:M3.2` |
| `KI-07` | `addition` | Eval Design | `AdditionConfig.eval_splits()` couples `id` and `ood_base*` test-split `min_length` to training `min_length` | `A:H4.1`; `B:H2.4` |
| `KI-08` | `addition` | Eval / Metric | `carry_chain` split draws short `m in {1, 2}` chains (`61.6%–80.2%` zero-ripple EM ceiling, `~0.50` foil floor) and omits `ripple_carry_accuracy` from `eval.json` | `A:H6.3, M5`; `B:M6` |
| `KI-09` | `addition` | Metric Design | `addressed_ar` routes non-canonical wrong in-alphabet addresses to `SYNTAX_MALFORMATION` instead of `PROCEDURAL_ERROR`, skewing `prior_intrusion` share | `A:M13.2`; `B:M3.1` |
| `KI-10` | `successor` | Bug / Design | Corruption-probe gaps: `positions=""` -> `(0,)`, `probe_run_dir` `seed == config.seed`, `--count` hitting query slot `k - 1` & unpaired RNG, dead bytes under `resample_alphabet=False`, missing `"clean"` row, & `rate -> 1.0` OOD rollout | `A:M3.2–M3.5`; `B:M8.2–M8.5` |
| `KI-11` | `successor` | Validation / UX | `SuccessorConfig` rejects explicit `symbol_pool_size` when `resample_alphabet = False` | `A:M2`; `B:M9.2` |
| `KI-12` | `successor` | Eval / Metric | OOD pooled `wrap_around_accuracy` `1 / B` and `n / B` weighting, `n = B - 1` boundary-blind `-1` shift trap (`100%` wrap), short-`x_length` EM masking, & missing `id_b{B}` slices | `A:M6`; `B:M12.1, M12.2` |
| `KI-13` | `successor` / `yessir/` | Architecture Note | Untied `ParallelClassificationHead` in `cls` can use `14–26` unused special-token / `token_type` coordinates as residual scratchpad at `d_scratch = 0` | `A:M16` |
| `KI-14` | `successor` | Hygiene | `SuccessorClsDataset` uses `self._seed + 1` instead of `f"{self._seed}:step"`; `train_elapsed_sec` starts before `.to(device)` and `_prepare_eval_split` | `A:L1, L2` |
| `KI-15` | `web/` | Bug / Feature | `web/` ignores `train_elapsed_sec` everywhere, never loads `eval_corruption.json`, and drops `dtype` & `vertex.json` (`accelerator_type`) | `A:H3.2, H3.3, H6.2, L5`; `B:M2, M8.2` |
| `KI-16` | `web/` | Bug | Study views ignore `outdatedReason`; run detail shows `"pending eval"` on `null` metrics; `config.json`-less dirs stay `"in_progress"`; unfiltered `study.runs.length` | `A:M9, L6`; `B:H3, L1, L5` |
| `KI-17` | `web/` | Bug | `sweptSetting()` & `SweepChart` break on multi-seed sweeps, cross-variant sweeps, multi-condition sweeps, `seed` polylines, `corruption_rate = 0`, and `240` vs `null` | `A:M7`; `B:M10` |
| `KI-18` | `web/` | Feature / UI | Study views & `EvalChart` hide `eval_splits.json` diagnostics and per-slice curves, omit `Variant` column & overlaid `EvalChart`, limit `peak @step` to col 0, and use final EM + `.toFixed(2)` on `StudiesList` | `A:H6.1, H6.3, M9`; `B:M5, M12.3, L2` |
| `KI-19` | `web/` | UX Trap | Web `ConfigBuilder` summary omits `effective_d_scratch`, hiding the `fixed_d_model = True` (`+32` / `+48` dims at `d_scratch = 0`) trap | `A:M8` |
| `KI-20` | Specs / Docs | Doc Drift | Undocumented fields in `yessir/spec/training.md`, stale `"12"` count in `addition/train_and_evaluate.py`, and missing `k = 14` tuple in `addressed_ar.md` | `A:L4, M14.1`; `B:M2, L3.2, L3.4` |
| `KI-21` | Test Harness | Bug / CI Gap | `web/src/lib/*.test.ts` fails on Linux Node 22 (`ERR_NO_TYPESCRIPT`) and is unwired from `web/package.json`, `./yessir.sh test`, and GitHub Actions CI | `A:§1, §5.6`; `B:M13, §4.7` |

---

## 1. Shared Stack, CLI, TUI & Repo Tooling (`yessir/`, `yessir.sh`, `.gitignore`)

### `KI-01` — Saved `config.json` Envelope & Retired `"all_steps": false` Crash `--config` CLI Replay and Break Duplicate-Run Matching
- **Sources:** `A:H2, L3`; `B:H1.2, H1.3`
- **Locations:**
  - [yessir/experiment.py](../../yessir/experiment.py#L30-L33) (`ExperimentConfig.from_dict`) and [yessir/experiment.py](../../yessir/experiment.py#L180-L198) (`parse_config_cli` / `build_config_from_args`)
  - [yessir/artefacts.py](../../yessir/artefacts.py#L140-L148) (envelope-wrapped local `config.json`) vs [yessir/vertex.py](../../yessir/vertex.py#L152-L165) (flat `resolved.config.to_dict()` for `entrypoint.sh`)
  - [yessir/tui.py](../../yessir/tui.py#L312-L324) (`ConfigEditorState.matching_runs` / `load_existing_run_configs`)
  - [web/src/lib/configBuilder.ts](../../web/src/lib/configBuilder.ts#L988-L1018) (`configsEqual` and `valuesFromRun`), [web/src/components/ConfigBuilder.tsx](../../web/src/components/ConfigBuilder.tsx#L71-L80)
- **Trigger & Evidence:**
  1. **Envelope crash on every saved local run (`A:H2, L3`):** `parse_config_cli` (`yessir/experiment.py:184-192`) reads `json.loads(config_path.read_text())` expecting flat config fields (which works for Vertex because `yessir/vertex.py:152-165` serialises `resolved.config.to_dict()` flat for `entrypoint.sh`), whereas saved `results/*/*/config.json` wraps fields under `{"experiment": ..., "variant": ..., "config": {...}}` (`yessir/artefacts.py:140-148`). Passing any saved `results/*/*/config.json` directly to `--config` **always** crashes with `TypeError: ... got an unexpected keyword argument 'experiment'` — even on brand-new `HEAD` runs.
  2. **Retired-field crash (`A:H2`, `B:H1.2`):** `ExperimentConfig.from_dict` (`yessir/experiment.py:30-33`) forwards all JSON keys directly to `cls(**merged)`. Saved step-variant runs containing retired `"all_steps": false` in `"config"` raise `TypeError: AdditionStepArConfig.__init__() got an unexpected keyword argument 'all_steps'`.
  3. **Broken duplicate-run detection in Web `ConfigBuilder` & Python TUI (`A:H2`, `B:H1.2, H1.3`):**
     - *False negatives on retired keys:* When cloning a run via `?from=<run>` in `web/`, `valuesFromRun` (`configBuilder.ts:1009-1018`) strips unknown keys (`"all_steps"`), after which `configsEqual` (`configBuilder.ts:998-1005`) sees `"all_steps"` still present in `run.config` (`false !== undefined`) and returns `false` — falsely displaying `"New config - no existing run matches."` on an unmodified clone. Python TUI `ConfigEditorState.matching_runs` (`yessir/tui.py:312-324`) fails identically.
     - *False positives on `OUTDATED:` / `FLAWED:` or pre-schema runs (`B:H1.3`):* Neither `configsEqual` nor `load_existing_run_configs` excludes `OUTDATED:` / `FLAWED:` runs (or checks schema/default drift when new fields such as `weight_decay`, `warmup_steps`, `min_lr_ratio`, `max_grad_norm` were added after a run was recorded), so legacy runs with matching explicit keys can falsely warn `"Already run"`.
- **Recommended fix:**
  1. In `parse_config_cli` / `build_config_from_args` (`yessir/experiment.py:184-197`), unwrap `loaded["config"]` when `loaded` is a saved run envelope (`"config" in loaded and isinstance(loaded["config"], dict)`), optionally verifying `"experiment"` / `"variant"` match when present.
  2. Ignore known retired no-op defaults (`{"all_steps": False}`) — or warn and strip unknown/retired keys unless strict — across `parse_config_cli`, `yessir/tui.py:matching_runs`, and `web/src/lib/configBuilder.ts:configsEqual`.
  3. Exclude `OUTDATED:` and `FLAWED:` runs from `"Already run"` matching in `configsEqual` and `load_existing_run_configs` (and compare missing keys against recorded or schema defaults carefully).

---

### `KI-02` — Python TUI Multi-Hop Variant Switching Leaks Stale Fields (`embedding_mode = "token_type_pe"`) Across Intermediate Variants
- **Sources:** `A:M1`; `B:M1`
- **Location:** [yessir/tui.py](../../yessir/tui.py#L273-L295) (`ConfigEditorState._select_variant` / `_sync_active_variant`)
- **Trigger:** Launching `./yessir.sh run addition` (which starts on `cls` with `embedding_mode = "token_type_pe"`, `d_position = 32`, `d_scratch = 208`) and pressing either `RIGHT` four times (`cls -> step_fork -> step_ar -> ar -> addressed_step_ar`) or `LEFT` twice (`cls -> addressed_ar -> addressed_step_ar`).
- **Mechanism & Verified Impact:**
  - `_select_variant` updates `self.values[s.name] = new_defaults[s.name]` only when `s.name not in self.values or (s.name in old_defaults and self.values[s.name] == old_defaults[s.name])`, **never pruning keys absent from `new_defaults`**.
  - When stepping onto `ar` or `addressed_ar` (neither of which has `embedding_mode` or `d_position`), `self.values` retains `"embedding_mode": "token_type_pe"`, `"d_position": 32`, `"d_scratch": 208`.
  - Stepping next onto `addressed_step_ar` evaluates both branches of `if key not in self.values or (key in old_defaults and self.values[key] == old_defaults[key]):` as `False` (`"embedding_mode"` is still in `self.values` while absent from `AdditionArConfig().to_dict()`).
  - Verified empirically in Python: `state.validate()` builds `AdditionAddressedStepArConfig(embedding_mode='token_type_pe', d_position=32, d_scratch=208)` (`err = None`) instead of its `AdditionAddressedStepArConfig` default `embedding_mode = 'nope'`, `d_scratch = 256` (`experiments/addition/config.py:736-742`), silently re-introducing sinusoidal PE.
  - *(Note: Web `switchVariantValues` at [web/src/lib/configBuilder.ts](../../web/src/lib/configBuilder.ts#L1025-L1042) builds a fresh `next` object per hop and does not have this bug.)*
- **Recommended fix:** Prune keys not in `new_defaults` on each variant switch in `yessir/tui.py` (matching `switchVariantValues` in `configBuilder.ts`), or track explicitly user-edited keys so unedited fields always adopt the active variant's default.

---

### `KI-03` — `.gitignore` Omits `results/*/*/model.pt` Checkpoints (~77 MB), and `config.json` Omits GPU Hardware Model
- **Sources:** `A:H3.2, M3.1`; `B:H2, M8.1`
- **Locations:**
  - [.gitignore](../../.gitignore#L1-L40), [experiments/successor/config.py](../../experiments/successor/config.py#L162), [experiments/successor/train_and_evaluate.py](../../experiments/successor/train_and_evaluate.py#L408-L409)
  - [yessir/artefacts.py](../../yessir/artefacts.py#L140-L148) (`config.json` envelope metadata)
- **Details:**
  1. **Unignored binary checkpoints (`A:M3.1`, `B:M8.1`):** Passing `--save-checkpoint` writes `results/<experiment>/<run>/model.pt` (`~76.9 MB` for `successor` `cls` and `~75.9 MB` for `successor` `ar` in `float32` at default 6-layer `d_model = 512`), while `.gitignore` has no `results/*/*/model.pt` or `*.pt` rule, risking accidental staging of large binary weights inside git-tracked `results/`. (Note also that `save_checkpoint` defaults to `False`, so downstream checkpoint probes fail unless `--save-checkpoint` was passed.)
  2. **Missing GPU device name in `config.json` (`A:H3.2`, `B:H2`):** Local/CUDA `config.json` records only `"device": "cuda"` (hardware accelerator type is only visible in `vertex.json` when launched via Vertex, and absent entirely on non-Vertex CUDA runs despite `2.67x–3.30x` wall-clock differences between e.g. `NVIDIA_TESLA_A100` and `NVIDIA_L4`).
- **Recommended fix:** Add `results/*/*/model.pt` (or `*.pt`) to `.gitignore`, and record `device_name` (via `torch.cuda.get_device_name()` when `device.type == "cuda"`) in the `config.json` metadata envelope.

---

### `KI-04` — `./yessir.sh test` Calls `uv run pytest` Directly Rather Than `python -m pytest`
- **Sources:** `A:§1`
- **Location:** [yessir.sh](../../yessir.sh#L54-L58)
- **Details:** When `.venv-linux` was created under a different container mount path, `.venv-linux/bin/pytest` carries a stale host shebang (e.g. `#!/atelier/code/workshop/yessir/.venv-linux/bin/python`), causing `./yessir.sh test` (`uv run pytest`) to fail with `os error 2`, whereas `uv run python -m pytest` invokes the active venv interpreter directly and succeeds.
- **Recommended fix:** Change `uv run pytest "$@"` in `yessir.sh` to `uv run python -m pytest "$@"`.

---

## 2. `addition` Experiment — Config Validation, Splits & Evaluation Mechanics (`experiments/addition/`)

### `KI-05` — Zero-Preamble (`include_alphabet = False`) Interior Length Gap Allows Empty Lower Training Band (`exclude_min_length <= max(bases)`), Plus `interp_len` Halting & Cross-Band Properties
- **Sources:** `A:M4`; `B:M4`
- **Locations:**
  - [experiments/addition/config.py](../../experiments/addition/config.py#L718-L723) (`_validate_zero_preamble_lengths`)
  - [experiments/addition/inputs.py](../../experiments/addition/inputs.py#L510-L538) (`sample_problem` length clamping and exclusion)
  - [web/src/lib/configBuilder.ts](../../web/src/lib/configBuilder.ts#L905-L910)
  - [experiments/addition/tests/test_config.py](../../experiments/addition/tests/test_config.py#L520-L530)
- **Trigger & Empirical Details:**
  1. **Lower-band collapse under `include_alphabet = False` (`A:M4.1`, `B:M4`):** `_validate_zero_preamble_lengths` checks only `ex_max >= max_train_base` and that `[eff_min, max_length] \ [ex_min, ex_max]` is non-empty. When `include_alphabet = False` with `bases = "2,4,8,10"`, `min_length = 1`, `max_length = 20`, `exclude_min_length = 9`, `exclude_max_length = 12` (currently permitted in `test_config.py:520-530`), `sample_problem` clamps `eff_min = max(min_length, base)`. For `B = 10`, `eff_min = 10` eliminates **100% of the lower training band `1..8`**, training `B = 10` strictly on `[13..20]` while `interp_len` clamps `B = 10` to `[10, 11, 12]` — measuring **downward extrapolation below `13`**, not interior length interpolation (and for `B = 8`, the lower band shrinks to `{8}` only).
  2. **Zero direct halting supervision inside `G` (`A:M4.2`):** Because training samples `(L_a, L_b)` from `(L_low union L_high)^2`, `max(L_a, L_b)` never lands in `G = [ex_min, ex_max]`. Halting (`[EOS]` / `FLAG_FINISHED` at `k = K`) therefore has **`0%` training supervision on `k in ex_min + 1 .. ex_max`** (and `k = ex_min` is seen only via `L = ex_min - 1` carry-out), whereas `~86%–89%` of `interp_len` problems with `G = 9..12` stop at `k in {9, 10, 11}` (and carry-out on `L = 12` stops at `k = 12`).
  3. **Pure `G x G` evaluation (`A:M4.3`):** `interp_len` draws both `L_a, L_b in G` (`G x G`), leaving mixed cross-band operand lengths (`L_low x G` and `G x L_high`) untested.
- **Recommended fix:** Require `exclude_min_length > max(parsed_bases)` whenever `include_alphabet = False` and `exclude_length_range` is set in both `experiments/addition/config.py:718-723` and `web/src/lib/configBuilder.ts:905-910` (so every training base retains a non-empty lower band `[B, exclude_min_length - 1]`).

---

### `KI-06` — `AdditionConfig` Validation Conflict & Untrained-Symbol Gap at `p_prior = 1.0`
- **Sources:** `A:H5`; `B:M3.2`
- **Locations:**
  - [experiments/addition/config.py](../../experiments/addition/config.py#L225-L248) (`AdditionConfig.__post_init__` pool-size & `p_prior == 1.0` guards)
  - [web/src/lib/configBuilder.ts](../../web/src/lib/configBuilder.ts#L810-L815), [web/src/lib/studies.ts](../../web/src/lib/studies.ts#L36-L48) (`sweptSetting`)
- **Trigger & Empirical Details:**
  1. **Mutual validation trap on `HEX[:10]` / `eval_ood_bases = ""` sweeps (`A:H5`):**
     - On a 10-symbol pool (`symbol_set = "decimal"` or `symbol_set = "hex", symbol_pool_size = 10` with `bases = "2,4,8,10"`), default `eval_ood_bases = "3,12"` raises `ValueError: eval_ood_bases entry 12 exceeds symbol_pool size 10`.
     - Setting `eval_ood_bases = ""` works for `p_prior < 1.0`, **but at `p_prior = 1.0` raises `ValueError`**: `symbol_set and symbol_pool_size are unused when p_prior=1.0 and no eval_ood_bases require symbol_pool; leave symbol_set='all' and symbol_pool_size=None` (`config.py:230-237`) — while `p_prior = 1.0` with `symbol_set = "all"` is itself rejected when `eval_ood_bases` is non-empty (`config.py:225-230`).
     - Forcing `symbol_set` / `symbol_pool_size` / `eval_ood_bases` to change *only* on the `p_prior = 1.0` point causes `sweptSetting()` (`web/src/lib/studies.ts:47`) to see `> 1` varying non-seed keys and return `null`, suppressing `SweepChart`.
  2. **Silent untrained-symbol OOD evaluation at `p_prior = 1.0` (`B:M3.2`):** `AdditionConfig(p_prior=1.0, symbol_set="hex", eval_ood_bases="3,12")` is accepted without error even though `p_prior = 1.0` on `bases = "2,4,8,10"` only ever trains `HEX[:10]` (`'0'..'9'`) and **never trains `'a'` or `'b'`**, so `ood_base12` evaluates completely untrained token coordinates.
- **Recommended fix:** Relax `AdditionConfig.__post_init__` (`config.py:230-237`) so explicit `symbol_set` / `symbol_pool_size` is permitted at `p_prior = 1.0` (enabling single-factor `p_prior` sweeps with `eval_ood_bases = ""`), and reject or warn when `p_prior == 1.0` and `max(parsed_eval_ood_bases) > max(parsed_bases)` (matching in `web/src/lib/configBuilder.ts`).

---

### `KI-07` — `AdditionConfig.eval_splits()` Couples `id` and `ood_base*` Test Lengths to Training `min_length`
- **Sources:** `A:H4.1`; `B:H2.4`
- **Location:** [experiments/addition/config.py](../../experiments/addition/config.py#L459-L488) (`eval_splits()`)
- **Mechanism & Impact:** `eval_splits()` passes `min_length=self.min_length` to `id` and `ood_base{b}`. Raising training `min_length` (e.g. `min_length = 12, max_length = 20`) silently alters the `id`, `ood_base3`, and `ood_base12` test benchmarks to `12..20`-digit problems only (`0%` `1..11`-digit problems; `100%` of `ood_base3` problems hit 3-digit base-3 addresses `k >= 9` and `> 88%` hit unseen `k >= 14` tuples; `98.8%` of `ood_base12` problems hit `>= 2`-digit base-12 addresses `k >= 12`), making `id` and `ood_base*` metrics non-comparable against `min_length = 1` runs. (Note that zero-preamble `include_alphabet = False` only requires `max_length >= max(eval_ood_bases)` at `config.py:711-717` because `sample_problem` already clamps `eff_min = max(min_length, B)` per base.)
- **Recommended fix:** Consider adding an optional `eval_min_length: int | None = None` (or documenting/surfacing split `min_length` prominently) when training `min_length` is varied across runs that need a shared `id` / `ood_base*` benchmark.

---

### `KI-08` — `carry_chain` Split Samples Short Chains `m in {1, 2}` (`61.6%–80.2%` Zero-Ripple EM Ceiling, `~0.50` Foil Floor) and Omits `ripple_carry_accuracy` from `eval.json`
- **Sources:** `A:H6.3, M5`; `B:M6`
- **Locations:**
  - [experiments/addition/inputs.py](../../experiments/addition/inputs.py#L541-L566) (`sample_problem` carry-chain block)
  - [experiments/addition/config.py](../../experiments/addition/config.py#L519-L553) (`carry_chain` `EvalSplit`)
  - [experiments/addition/evaluation.py](../../experiments/addition/evaluation.py#L228-L243) and [experiments/addition/evaluation.py](../../experiments/addition/evaluation.py#L280-L309) (`ripple_carry_accuracy`)
  - [experiments/addition/train_and_evaluate.py](../../experiments/addition/train_and_evaluate.py#L217-L234) (`eval.json` flat export)
- **Empirical Verification:**
  1. **Short chains dilute `carry_chain` (`A:M5`, `B:M6.1`):** Although `carry_chain` enforces `min_length = max(min_length, 4)` so `propagate_run >= 3` (`ripple_carry_accuracy`) is reachable, `sample_problem` still draws `m = rng.randint(1, n_shared - 1)` with `50%` un-triggered `c = 0` foils:
     - Analytically across `L = 4..20` (`p_chain = 1.0`), `31.74%` of problems draw short `m in {1, 2}` chains (`28.0%` empirical at `eval_seed = 999, N = 200`) and only `34.13%` (`38.5%` empirical = `77 / 200` problems, `618` total `ripple >= 3` column steps, `138–192` per base) contain a triggered `m >= 3` ripple; over `4,000` problems on `bases = (2, 4, 8, 10)`, `23.8%` of `L = 4..20` problems (`61.4%` at `L = 4..4`) have **zero** `propagate_run >= 3` columns at all.
     - A dummy model that **never propagates any carry past 2 columns** (predicting `c_in = 0`, `(s_{B-1}, s_0)` whenever `propagate_run >= 3`) still achieves **`61.6%` `carry_chain_exact_match` on `L = 4..20` (`80.2%` on `L = 4`)** and **`49.7%` (`~0.50`) `ripple_carry_accuracy`** (because on the `50%` un-triggered `c = 0` foils, `(s_{B-1}, s_0)` is the ground truth).
  2. **`ripple_carry_accuracy` missing from `eval.json` (`A:H6.3`, `B:M6.2`):** `train_and_evaluate.py:217-234` writes only `exact_match` and `step_accuracy` (`token_accuracy`) per split into flat `eval.json`, keeping `ripple_carry_accuracy`, `carry_accuracy`, and `carry_out_accuracy` exclusively in `eval_splits.json` / `eval.jsonl` (invisible to study-level `headline_metric`, `SweepChart`, and comparison tables in `web/`).
- **Recommended fix:** Add `min_chain_length: int = 1` to `sample_problem` / `EvalSplit` and set `min_chain_length = 3` on the dedicated `carry_chain` split so every problem tests `m >= 3`; export `carry_chain_ripple_carry_accuracy` (and optionally triggered-only ripple accuracy alongside the balanced `0.50`-baseline metric) to flat `eval.json` when `eval_carry_chain = True`.

---

### `KI-09` — `addressed_ar` Routes Non-Canonical Wrong In-Alphabet Addresses to `SYNTAX_MALFORMATION` Instead of `PROCEDURAL_ERROR`
- **Sources:** `A:M13.2`; `B:M3.1`
- **Locations:**
  - [experiments/addition/evaluation.py](../../experiments/addition/evaluation.py#L145-L176) (`classify_addressed_step_error` / address mismatch branch at `L154-L161`)
  - [experiments/addition/variants/addressed_ar/evaluation.py](../../experiments/addition/variants/addressed_ar/evaluation.py#L247-L268)
- **Mechanism & Verified Impact:**
  - For sum/carry value digits across all variants, random uniform in-alphabet errors land in `FirstErrorType.PRIOR_INTRUSION` at rate `1 / (B - 1)` and `FirstErrorType.PROCEDURAL_ERROR` at rate `(B - 2) / (B - 1)`.
  - However, in `addressed_ar`, when the model emits a wrong in-alphabet address token on `permuted` (e.g. at `k = 0` on base-10 deranged 1-digit addition), the `1` canonical address (`canonical_address_ok = True`) is classified as `FirstErrorType.PRIOR_INTRUSION`, whereas the other `B - 2 = 8` wrong in-alphabet addresses (`canonical_address_ok = False`) are classified as **`FirstErrorType.SYNTAX_MALFORMATION`** rather than `PROCEDURAL_ERROR`.
  - Verified in Python: in the conditional ratio `prior_intrusion / (prior_intrusion + procedural_error)`, excluding those `B - 2` wrong in-alphabet addresses from the denominator inflates uniform random wrong-address errors (with `0` value errors) to **`1.0000` (`100%`) instead of the `1 / (B - 1) = 0.1111` (`11.1%`) chance baseline**.
- **Recommended fix:** Either classify same-width wrong in-alphabet non-canonical addresses as `PROCEDURAL_ERROR` (or a dedicated address-error counter) or include wrong-address syntax errors in the conditional prior-intrusion denominator for `addressed_ar`.

---

## 3. `successor` Experiment — Config, Corruption Probes & Evaluation Mechanics (`experiments/successor/`)

### `KI-10` — `successor` Output-Corruption Probe Bugs & Experimental Confounders
- **Sources:** `A:M3.2–M3.5`; `B:M8.2–M8.5`
- **Locations:**
  - [experiments/successor/config.py](../../experiments/successor/config.py#L291-L293), [experiments/successor/config.py](../../experiments/successor/config.py#L336-L340), [experiments/successor/config.py](../../experiments/successor/config.py#L475-L480), [experiments/successor/config.py](../../experiments/successor/config.py#L523-L545)
  - [experiments/successor/evaluate_corruption.py](../../experiments/successor/evaluate_corruption.py#L92-L148), [experiments/successor/evaluate_corruption.py](../../experiments/successor/evaluate_corruption.py#L198-L305), [experiments/successor/evaluate_corruption.py](../../experiments/successor/evaluate_corruption.py#L413-L458)
  - [experiments/successor/train_and_evaluate.py](../../experiments/successor/train_and_evaluate.py#L370-L405)
  - `experiments/successor/variants/{ar,cls}/evaluation.py` (`evaluate_*_output_corruption`)
- **Sub-issues & Verified Behaviour:**
  1. **`eval_output_corruption_positions = ""` silently corrupts `(0,)` (`A:M3.4`, `B:M8.3`):** Verified in Python: `SuccessorArConfig(eval_output_corruption_types="wrong_in_alphabet", eval_output_corruption_positions="")` normalises `"" -> None`, which `parsed_eval_output_corruption_positions` resolves to **`(0,)`** (corrupting `o_0`) — the exact opposite of standalone `python -m experiments.successor.evaluate_corruption --positions ""` (`evaluate_corruption.py:140-148`), which resolves `""` to clean `()`.
  2. **Standalone `probe_run_dir` permits `seed == config.seed` (`A:M3.5`):** `probe_run_dir` (`evaluate_corruption.py:430`) does not enforce `seed != config.seed` (`42`), allowing accidental corruption probing on the exact training problem stream if `--seed 42` is passed (unlike `SuccessorConfig`'s `eval_seed != seed` guard).
  3. **`--count m` (`num_corrupt_positions`) corrupts query token `o_{k-1}` and draws unpaired positions across corruption types (`A:M3.2`, `B:M8.4`):**
     - `rng.sample(range(step_k), num_corrupt_positions)` (`evaluate_corruption.py:252-254`) includes slot `step_k - 1` (`o_{k-1}` at sequence index `P - 1 + k - 1`, the immediate causal query token in `ar` and `cls` `nope` / `token_type_nope`), corrupting it with probability **`m / step_k`** (`48.0%` empirically at `step_k = 2, count = 1`; `100%` at `m = step_k` vs `0%` when `positions = "0"`), confounding multi-token prefix attention noise with direct query-token destruction.
     - `train_and_evaluate.py:378` seeds each `ctype` separately with `f"{eval_seed}:eval:corrupt:{ctype.value}"` and interleaves position draws with replacement-token draws inside one `probe_rng`, so `wrong_in_alphabet` and `out_of_alphabet` corrupt the **same** position on only `48.0%` of problems at `step_k = 2, count = 1` (adding unpaired position variance between corruption types).
  4. **Dead-byte injection under `resample_alphabet = False` (`B:M8.5`):** Verified in Python: on `SuccessorArConfig(alphabet_sizes="4,6", resample_alphabet=False)` (where `symbol_pool_size` is forced to `None`), only bytes `0..5` are ever seen in training, yet `config.symbol_pool` (`config.py:475-480`) retains length `240`, so `out_of_alphabet` corruption training/probing injects `234` completely untrained embedding coordinates (`6..239`).
  5. **No automatic matched `"clean"` baseline row (`B:M8.2`):** Neither `train_and_evaluate.py` nor `evaluate_corruption.py` automatically records `corrupt_positions = ()` (`"clean"`) step-`k` accuracy on the same 200 problems in `eval_corruption.json` alongside corrupted conditions.
  6. **Extreme `output_corruption_rate -> 1.0` makes clean rollout OOD / anti-correlated (`A:M3.3`):** At `output_corruption_rate = 1.0`, clean autoregressive rollout tokens (`o_0 .. o_{L-2}`) are `100%` OOD under `sep` and `out_of_alphabet` (the model never saw an uncorrupted in-alphabet token at `P .. P + L - 2` during training), and under `wrong_in_alphabet` any `r > (B - 1) / B` (`0.75` at `B = 4`) makes `P(seen == o_j) = 1 - r` strictly smaller than `P(seen == c) = r / (B - 1)` (`0%` vs `1 / (B - 1)` at `r = 1.0`), actively anti-correlating clean rollout tokens with `o_j`.
- **Recommended fix:**
  - Reject `eval_output_corruption_positions = ""` in `SuccessorConfig` (or support `"clean"` explicitly to mean `()`);
  - Enforce `seed != config.seed` in `probe_run_dir`;
  - Draw `corrupt_positions` from a `ctype`-independent RNG (separate from replacement-token draws), distinguish earlier-prefix slots `0 .. step_k - 2` from query slot `step_k - 1` under `--count`, and always record a `"clean"` (`corrupt_positions = ()`) baseline row in `eval_corruption.json`;
  - Under `resample_alphabet = False`, restrict `config.symbol_pool` (or warn/guard on `out_of_alphabet`) to `pool[:max(all_train_and_ood_sizes)]` unless a larger active pool was trained.

---

### `KI-11` — `SuccessorConfig` Rejects Explicit `symbol_pool_size` When `resample_alphabet = False`
- **Sources:** `A:M2`; `B:M9.2`
- **Locations:** [experiments/successor/config.py](../../experiments/successor/config.py#L180-L202), [web/src/lib/configBuilder.ts](../../web/src/lib/configBuilder.ts#L636-L639)
- **Mechanism & Impact:** Setting `resample_alphabet = False` while keeping `symbol_pool_size = B` (the natural single-toggle pairing against `resample_alphabet = True, symbol_pool_size = B` when `B < len(symbol_set)`) raises `ValueError: symbol_pool_size is unused when resample_alphabet=False; leave it as None`, forcing two config keys (`resample_alphabet` and `symbol_pool_size`) to change simultaneously and breaking single-factor `sweptSetting()` detection.
- **Recommended fix:** Allow `symbol_pool_size == max(parsed_alphabet_sizes)` (or ignore redundant matching `symbol_pool_size`) when `resample_alphabet = False` in both `experiments/successor/config.py` and `web/src/lib/configBuilder.ts`.

---

### `KI-12` — `successor` OOD Pooled `wrap_around_accuracy` Skew, `n = B - 1` Boundary-Blind `-1` Shift Trap, Short-`x_length` EM Masking & Missing `id_b{B}` Slices
- **Sources:** `A:M6`; `B:M12.1, M12.2`
- **Locations:**
  - [experiments/successor/evaluation.py](../../experiments/successor/evaluation.py#L73-L114), [experiments/successor/evaluation.py](../../experiments/successor/evaluation.py#L140-L154)
  - [experiments/successor/train_and_evaluate.py](../../experiments/successor/train_and_evaluate.py#L66-L108) (`_aggregate_slice_metrics`), [experiments/successor/train_and_evaluate.py](../../experiments/successor/train_and_evaluate.py#L266-L268)
  - [experiments/successor/config.py](../../experiments/successor/config.py#L384-L391) (`eval_splits` on multi-size `id`)
- **Details:**
  1. **Pooled `wrap_around_accuracy` harmonic (`1 / B`) & linear (`n / B`) weighting (`A:M6.1, M6.2`, `B:M12.2`):** `_aggregate_slice_metrics` micro-averages raw `wrap_total = L * N * n / B` across slices with equal problem quotas `N`:
     - On `ood_alphabet_size`, small sizes dominate pooled `ood_alphabet_size_wrap_around_accuracy` by `B_large / B_small` (`18.3x` for `B = 7` vs `B = 128`; `21.3x` for `B = 6` vs `B = 128`), and at `N = 200, L = 3, n = 1`, `B = 128` has only `E[W] = 4.69` wrap steps (`P(W == 0) = 0.90% -> null`; at `B = 240`, `E[W] = 2.5`, `P(W == 0) = 8.16% -> null`).
     - On `ood_offset`, each offset `n` contributes `n / B` wraps (`n = 0` contributes `0` wraps -> `wrap_around_accuracy = null`; `n = B - 1` contributes `(B - 1) / B` wraps).
  2. **`n = B - 1` boundary-blind `-1` shift trap (`A:M6.2`):** Because wrap detection checks `is_wrap = (idx + offset >= B)`, at `n = B - 1` (`-1 mod B`) **every interior step `idx >= 1` (`s_i -> s_{i-1}`, which crosses no alphabet boundary in the prompt!) is counted as `is_wrap == True`**, whereas the true boundary jump `idx = 0` (`s_0 -> s_{B-1}`) has `0 + (B - 1) < B` (`is_wrap == False`). A boundary-blind `-1` backward-shift head therefore scores **`100%` `wrap_around_accuracy`** at `n = B - 1` while failing `s_0 -> s_{B-1}` `100%` of the time.
  3. **`exact_match` masks `0%` wrap-around at default `x_length = 3` and large `B` (`A:H6.1`, `B:H4.2, M12.1`):** A model with `100%` interior `+n` lookup and `0%` wrap-around achieves `exact_match = ((B - n) / B)^L` (`98.8%` at `B = 240, n = 1, L = 3`; `90.9%–97.7%` at `B = 128, n = 1..4, L = 3`) regardless of how large `num_eval_problems` is — only raising `x_length` or inspecting per-slice wrap/boundary metrics exposes wrap failure.
  4. **Multi-size `id` omits `id_b{B}` slices (`A:M6.3`):** When `len(parsed_alphabet_sizes) > 1` (e.g. `alphabet_sizes = "5,6,8,..."`), `id` sets `slice_by = None` (`config.py:384-391`), omitting per-size `id_b{B}` slices from `eval_splits.json` (unlike `addition`, which records `id_base{B}` whenever `len(bases) > 1`).
- **Recommended fix:** Add `id_b{B}` slicing when `len(parsed_alphabet_sizes) > 1`; consider reporting macro-averaged slice wrap accuracy alongside micro-averaged pooled wrap accuracy; and document or refine `is_wrap` semantics for large offsets `n > B / 2` (where backward prompt lookup crosses the boundary at `idx < B - n` rather than `idx >= B - n`).

---

### `KI-13` — `cls` Untied `ParallelClassificationHead` Can Use `14–26` Unused Special-Token / `token_type` Coordinates at `d_scratch = 0`
- **Sources:** `A:M16`
- **Locations:** [yessir/heads.py](../../yessir/heads.py#L42-L83), [yessir/vocab.py](../../yessir/vocab.py#L21-L55)
- **Architectural Mechanism:** Even with `fixed_d_model = False` and `d_scratch = 0`, `TransformerBlock` attention and FFN output projections write freely across all `d_model` residual coordinates — including the `14` unused special-token slots (`242..255` in `successor`, which uses only `PAD = 240` and `SEP = 241`) and `12` unused `token_type` slots (`260..271`). In `ar`, parameter-free `SubspaceLMHead` ties coordinates `0..255` directly to vocabulary logits (so large scratch activations in `242..255` risk argmax special-token emission), whereas `cls`'s untied `ParallelClassificationHead` (`Linear(d_model, 256, bias=False)`) can read and write those `14` (`nope`, `d_model = 256`) or `26` (`token_type_nope`, `d_model = 272`) zero-input coordinates as unconstrained residual scratchpad.
- **Note:** Not a bug in `SubspaceLMHead` or `ParallelClassificationHead`, but an inherent architectural asymmetry between tied `ar` and untied `cls` whenever `d_scratch` capacity is probed near `0`.

---

### `KI-14` — Minor `successor` RNG Domain-Separation & `train_elapsed_sec` Startup Offset Hygiene
- **Sources:** `A:L1, L2`
- **Locations:**
  - [experiments/successor/variants/cls/dataset.py](../../experiments/successor/variants/cls/dataset.py#L126-L129)
  - [experiments/successor/train_and_evaluate.py](../../experiments/successor/train_and_evaluate.py#L174-L209)
- **Details:**
  1. **Integer `seed + 1` stream collision (`A:L1`):** `SuccessorClsDataset` seeds `step_rng` for non-default `autoregressive_step` mode with `self._seed + 1` (overlapping the problem RNG of a neighbouring `seed + 1` run) rather than domain-separated `f"{self._seed}:step"` (used in `experiments/addition/inputs.py:649`).
  2. **`train_elapsed_sec` startup offset (`A:L2`):** `successor/train_and_evaluate.py:174-209` instantiates `train_logger` before `Transformer(...).to(device)` and `_prepare_eval_split`, adding a one-time `~50–300 ms` model-init / eval-prep offset to `train_elapsed_sec` (unlike `addition`, which pauses `train_logger` during eval-split preparation or starts timing immediately before training).
- **Recommended fix:** Seed `step_rng` with `f"{self._seed}:step"` in `SuccessorClsDataset`, and pause `train_logger` during model `.to(device)` and `_prepare_eval_split` in `successor/train_and_evaluate.py`.

---

## 4. Web Viewer (`web/`)

### `KI-15` — `web/` Ignores `train_elapsed_sec` Everywhere, Never Loads `eval_corruption.json`, and Drops `dtype` & `vertex.json`
- **Sources:** `A:H3.2, H3.3, H6.2, L5`; `B:M2, M8.2`
- **Locations:**
  - [web/src/lib/data.ts](../../web/src/lib/data.ts#L21-L52) (`RunMeta`, `TrainPoint`, `EvalPoint`), [web/src/lib/data.ts](../../web/src/lib/data.ts#L86-L112), [web/src/lib/data.ts](../../web/src/lib/data.ts#L209-L263) (`loadRun`)
  - [web/src/lib/studies.ts](../../web/src/lib/studies.ts#L98-L142) (`evalPointMetric`, `PeakMetric`)
  - [web/src/pages/[experiment]/studies/[slug]/index.astro](../../web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L213-L215), [index.astro](../../web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L317)
  - [web/src/pages/[experiment]/runs/[run]/index.astro](../../web/src/pages/%5Bexperiment%5D/runs/%5Brun%5D/index.astro#L38), [index.astro](../../web/src/pages/%5Bexperiment%5D/runs/%5Brun%5D/index.astro#L294)
  - [web/src/pages/[experiment]/runs/index.astro](../../web/src/pages/%5Bexperiment%5D/runs/index.astro#L37)
- **Details:**
  1. **`train_elapsed_sec` ignored everywhere (`A:H3.3`, `B:M2`):** Both Python `train_and_evaluate.py` loops pause `train_logger` during periodic rollouts and log `train_elapsed_sec` in `train.jsonl` and `eval.jsonl`. Yet `readTrainJsonl` and `readEvalJsonl` (`data.ts:34-52`) omit `train_elapsed_sec`, every `time` column in `web/` renders `last.elapsed_sec` (which includes all mid-run multi-split greedy rollouts while excluding the final evaluation at `max_steps`), `PeakMetric` (`studies.ts:98-142`) omits `train_elapsed_sec` at the peak checkpoint, and `evalPointMetric` (`studies.ts:104`) omits `"train_elapsed_sec"` from its reserved-key guard.
  2. **`eval_corruption.json` completely invisible (`A:H6.2`, `B:M8.2`):** `loadRun()` reads `config.json`, `eval.json`, `eval_splits.json`, `train.jsonl`, `eval.jsonl`, and `README.md`, never loading `eval_corruption.json` — so corruption-probe results do not appear on `/successor/runs/[run]/` or study pages.
  3. **`dtype` and `vertex.json` omitted (`A:H3.2, L5`):** `loadRun()` (`data.ts:21-26, 221-227`) loads `device` and `git_commit_sha` from `config.json` while dropping top-level `dtype` (`float32` vs `bfloat16`), and never reads `vertex.json` (`machine_type` / `accelerator_type`).
- **Recommended fix:** Parse `train_elapsed_sec` in `readTrainJsonl` and `readEvalJsonl` (displaying `last.train_elapsed_sec ?? last.elapsed_sec` with raw wall-clock in a tooltip, adding `train_elapsed_sec` to `PeakMetric`, and guarding `"train_elapsed_sec"` in `evalPointMetric`); load and render `eval_corruption.json` on run and study pages; and load `dtype` plus `vertex.json` (`accelerator_type` / `device_name`) into `RunData` for run headers and study tables.

---

### `KI-16` — `web/` Study Views Ignore `outdatedReason`, Run Detail Shows `"pending eval"` on `null` Metrics, `config.json`-less Dirs Stay `"in_progress"`, & Overview Uses Unfiltered `study.runs.length`
- **Sources:** `A:M9, L6`; `B:H3, L1, L5`
- **Locations:**
  - [web/src/lib/data.ts](../../web/src/lib/data.ts#L89), [web/src/lib/data.ts](../../web/src/lib/data.ts#L215-L240) (`loadRun`)
  - [web/src/lib/studies.ts](../../web/src/lib/studies.ts#L22-L25) (`isValid`)
  - [web/src/pages/[experiment]/index.astro](../../web/src/pages/%5Bexperiment%5D/index.astro#L19-L41)
  - [web/src/pages/[experiment]/studies/[slug]/index.astro](../../web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L32-L36), [index.astro](../../web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L76), [index.astro](../../web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L221-L255)
  - [web/src/components/StudiesList.tsx](../../web/src/components/StudiesList.tsx#L8-L13), [web/src/components/RunsTable.tsx](../../web/src/components/RunsTable.tsx#L22)
  - [web/src/pages/[experiment]/runs/[run]/index.astro](../../web/src/pages/%5Bexperiment%5D/runs/%5Brun%5D/index.astro#L166-L177)
- **Details:**
  1. **`OUTDATED:` runs treated as valid current results on study pages (`A:M9`, `B:H3`):** Per `.agents/results.md`, outdated runs stay on disk with `OUTDATED:` in `README.md` and are never cited as current results. While `RunsTable.tsx:56, 257` excludes `row.outdatedReason !== null` from `Current` and renders `<OutdatedTag>`, `loadRun` (`data.ts:239`) sets `status = "evaluated"` for outdated runs and `isValid(run)` (`studies.ts:24`) checks only `run !== null && run.status === "evaluated"`. On `/[experiment]/` and `/[experiment]/studies/[slug]/`, an `OUTDATED:` run gets no `<OutdatedTag>`, is not muted, wins blue `best` / `bestPeak` / `bestLoss` highlights ahead of current runs, and plots on `SweepChart` and `LossChart`.
  2. **`"pending eval"` rendered on completed runs with legitimate `null` metrics (`B:L1`):** `[run]/index.astro:166-177` checks `const has = typeof value === "number"` and renders `pending eval` beneath `n/a` even when `run.evalMetrics !== null` (`run.status === "evaluated"`), e.g. when `wrap_around_accuracy: null` at `offsets = "0"` or `eval_ood_offsets = "0"`. `data.ts:89, 215` and `RunsTable.tsx:22` also type `evalMetrics` as `Record<string, number> | null` rather than `Record<string, number | null> | null`.
  3. **Directories without `config.json` render permanently as `"in_progress"` (`B:L5`):** `loadRun` (`data.ts:238-240`) sets `status = "in_progress"` whenever `flawedReason === null && evalMetrics === null`, without checking `meta !== null` (`config.json` present). Orphan log-only directories (such as `vertex.log`-only folders) therefore appear permanently as `running` under `Current` on `/[experiment]/runs/`.
  4. **Unfiltered `study.runs.length` in `[experiment]/index.astro` (`A:L6`):** `[experiment]/index.astro:32` passes raw `study.runs.length` rather than resolved/valid run count to `StudiesList`.
- **Recommended fix:**
  1. Return `false` from `isValid(run)` when `run.outdatedReason !== null`, exclude outdated runs from `charted` / `best` / `bestPeak` / `bestLoss`, and render `<OutdatedTag reason={run.outdatedReason} />` (plus an `"outdated"` bar state in `StudiesList.tsx`) when listed in a study.
  2. Widen `evalMetrics` to `Record<string, number | null> | null` and render `pending eval` only when `run.evalMetrics === null` (rendering nothing or `no applicable steps` when `value === null`).
  3. Require `meta !== null` before classifying a directory without `eval.json` as `"in_progress"` in `loadRun`.
  4. Use resolved run counts cleanly on `[experiment]/index.astro`.

---

### `KI-17` — `sweptSetting()` & `SweepChart` Break on Multi-Seed, Cross-Variant, Multi-Condition, `seed`, `output_corruption_rate = 0`, and `240` vs `null` Sweeps
- **Sources:** `A:M7`; `B:M10`
- **Locations:**
  - [web/src/lib/studies.ts](../../web/src/lib/studies.ts#L28-L82) (`sweptSetting`, `compareSweepValues`)
  - [web/src/components/charts.tsx](../../web/src/components/charts.tsx#L578-L619) (`SweepChart`)
  - [web/src/pages/[experiment]/studies/[slug]/index.astro](../../web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L70-L104)
- **Verified Failure Modes:**
  1. **Duplicate-`x` vertical polyline spikes & overprinted labels on multi-seed sweeps (`A:M7.2`, `B:M10.1`):** `sweptSetting()` ignores `"seed"` and `"eval_seed"` when another hyperparameter varies, while `[slug]/index.astro:92-103` passes one `SweepPoint` per run into `SweepChart`. `SweepChart` collapses `categories` via `new Set`, plotting all seeds at the same `xOf(p.x)` connected by a single `<polyline>` — drawing vertical spikes at each `x`, connecting the *last* seed at `x_i` to the *first* seed at `x_{i+1}`, and stacking `.toFixed(2)` text labels on top of each other.
  2. **`sweptSetting()` ignores `run.variant` (`A:M7.2`, `B:M10.2`):** `sweptSetting` inspects `Pick<RunData, "config">` without checking `run.variant`. Because `AdditionClsConfig` and `AdditionStepForkConfig` share the exact same 26 config field names and defaults, mixing `cls` and `step_fork` in a sweep merges them into a single spiked polyline instead of separating or rejecting mixed variants.
  3. **Multi-condition `"kind": "sweep"` studies suppress `SweepChart` (`A:M7.1`, `B:M10.3`):** Populating multiple modes/variants on one sweep study (e.g. sweeping `n_layers` or `d_scratch` across `token_type_pe`, `token_type_nope`, `nope`, and `ar`, or raising `max_steps` at a failing boundary) varies multiple config keys (`embedding_mode`, `d_position`, `d_scratch`, `fixed_d_model`, `max_steps`), causing `sweptSetting()` to return `null` and hide `SweepChart`.
  4. **Seed-only `"kind": "sweep"` studies plot nominal RNG seeds as a continuous trend line (`A:M7.3`):** When only `seed` varies across runs, `sweptSetting()` falls back to `"seed"`, sorting nominal integer RNG seeds numerically and connecting them with a trend polyline.
  5. **`output_corruption_rate = 0.0` baseline breaks `"sep"` / `"out_of_alphabet"` sweeps (`A:M7.4`):** Because `SuccessorConfig` requires `output_corruption_type = "wrong_in_alphabet"` whenever `output_corruption_rate == 0.0`, including the `0.0` baseline in a `"sep"` or `"out_of_alphabet"` rate sweep varies two keys (`output_corruption_rate` and `output_corruption_type`), making `sweptSetting()` return `null`.
  6. **`symbol_pool_size = null` vs `240` formatting & sort order (`A:M7.5`):** `symbol_pool_size = null` (`SymbolSet.ALL = 240`) formats as literal tick `"null"` and sorts after `240` in `compareSweepValues`.
- **Recommended fix:**
  - Aggregate replicate points sharing `(series, x)` in `SweepChart` (plotting mean/median polyline with individual seed dots or min–max whiskers);
  - Check `run.variant` in `sweptSetting()` and support optional `swept_setting` / `group_by` multi-series lines on `Study` (or ignore inactive keys such as `output_corruption_type` when `output_corruption_rate == 0`);
  - Render a dot/strip distribution chart rather than a connected polyline when `sweptKey === "seed"`, and format `null` pool size meaningfully when `symbol_set` implies a concrete size.

---

### `KI-18` — Study Views & `EvalChart` Hide `eval_splits.json` Diagnostics & Per-Slice Curves, Omit `Variant` Column & Overlaid `EvalChart`, Limit `peak @step` to Column 0, and Use Final EM + `.toFixed(2)` on `StudiesList`
- **Sources:** `A:H6.1, H6.3, M9`; `B:M5, M12.3, L2`
- **Locations:**
  - [web/src/pages/[experiment]/studies/[slug]/index.astro](../../web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L37-L67), [index.astro](../../web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L91-L104), [index.astro](../../web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L189-L350)
  - [web/src/pages/[experiment]/index.astro](../../web/src/pages/%5Bexperiment%5D/index.astro#L22-L31)
  - [web/src/components/StudiesList.tsx](../../web/src/components/StudiesList.tsx#L86)
  - [web/src/components/charts.tsx](../../web/src/components/charts.tsx#L360) (`EvalChart` `topLevelSplits` filter)
  - [web/src/lib/studies.ts](../../web/src/lib/studies.ts#L102-L104), [web/src/lib/data.ts](../../web/src/lib/data.ts#L378) (`resolveHeadlineMetric`)
- **Details:**
  1. **`eval_splits.json` diagnostics & slices invisible on study pages and `EvalChart` (`A:H6.3`, `B:M12.3`):** Study comparison tables read only flat `run.evalMetrics` (`eval.json`), hiding `eval_splits.json`-only keys (`ripple_carry_accuracy`, `carry_accuracy`, `carry_out_accuracy`, `prior_intrusion`, `address_accuracy`, `id_base*`, `ood_alphabet_size_b{B}`, `ood_offset_n{n}`). Likewise, `EvalChart` (`charts.tsx:360`) filters `eval.jsonl` through `topLevelSplits`, hiding per-slice OOD trajectories over training (`eval_splits.json` on `/[experiment]/runs/[run]/` shows slices only at final `max_steps`).
  2. **Missing `Variant` column on study tables (`A:M9`, `B:L2.1`):** `run.changed` diffs each run against its *own* variant defaults and `[slug]/index.astro` has no `Variant` column, so e.g. `cls (token_type_pe)` and `ar` display identical `DiffChips`, relying solely on free-text labels.
  3. **Missing overlaid `EvalChart` on study detail (`B:L2.2`):** `[slug]/index.astro` overlays `LossChart` (where `cls` vs `ar` losses have different target denominators) but has no overlaid `EvalChart` (`headline_metric` vs `step` from `eval.jsonl`).
  4. **`peak @step` rendered only on column 0 (`A:M9`):** Study detail rows compute and display `peak @step` only for column 0 (`headline_metric`), omitting checkpoint peaks on secondary OOD columns.
  5. **`StudiesList` uses final-step `eval.json` instead of `peakMetric` and rounds `.toFixed(2)` (`A:M9`, `B:L2.3`):** `[experiment]/index.astro:22-31` passes final-step `eval.json` values rather than `peakMetric` (e.g. showing `0.44` final instead of `0.755` peak when a run overtrains post-grokking), and `StudiesList.tsx:86` / `[experiment]/index.astro:25` round `num_eval_problems = 200` (`0.005`-step) metrics to 2 decimals (`0.125 -> 0.13`, `0.015 -> 0.01`).
  6. **Silent `exact_match` fallback when `headline_metric` is omitted (`A:H6.1`, `B:M5`):** `resolveHeadlineMetric` silently falls back to in-domain `"exact_match"` whenever a study omits `headline_metric`, even when all runs enable a dedicated OOD/stress split.
- **Recommended fix:** Allow optional `"metrics": [...]` in `Study` (resolving dotted `eval_splits.json` / `eval.jsonl` `splits.<split>.<metric>` paths as well as `eval.json` keys); allow toggling per-slice trajectories in `EvalChart`; add a `Variant` column, overlaid `EvalChart`, and secondary-column peak tooltips/sublabels on `[slug]/index.astro`; and surface `peakMetric` (with 3-decimal or percentage formatting matching `0.005` resolution) on `StudiesList`.

---

### `KI-19` — Web `ConfigBuilder` Validation Summary Omits `effective_d_scratch`
- **Sources:** `A:M8`
- **Location:** [web/src/lib/configBuilder.ts](../../web/src/lib/configBuilder.ts#L706) vs Python TUI `derived_summary()` at [experiments/successor/config.py](../../experiments/successor/config.py#L690)
- **Mechanism & Impact:** Web `ConfigBuilder` renders `"d_model=304 · pool=240"` without `effective_d_scratch` (unlike Python TUI, which displays `d_scratch=48`). On `cls` (`token_type_nope` or `nope`) with default `fixed_d_model = True` and `d_scratch = 0`, `effective_d_scratch` is silently padded to **`32`** or **`48`** (`d_model = 304`) instead of **`0`** (`d_model = 272` or `256`) unless `fixed_d_model = False` (`--no-fixed-d-model`) is set.
- **Recommended fix:** Include `d_scratch=${effective_d_scratch}` in `configBuilder.ts`'s derived summary string (matching Python's `derived_summary()`).

---

## 5. Specification & Docstring Drift (`yessir/spec/`, `experiments/`)

### `KI-20` — Minor Spec & Docstring Drift Across `yessir/spec/training.md`, `addition/train_and_evaluate.py`, and `addressed_ar.md`
- **Sources:** `A:L4, M14.1`; `B:M2, L3.2, L3.4`
- **Locations & Details:**
  1. **[yessir/spec/training.md](../../yessir/spec/training.md#L39-L53) (`A:L4`, `B:M2`):** Omits `train_elapsed_sec` from the `train.jsonl` / `eval.jsonl` artefact schema description, and omits `headline_metric` and per-run `note` from the study JSON schema description.
  2. **[experiments/addition/train_and_evaluate.py](../../experiments/addition/train_and_evaluate.py#L85-L90) (`A:L4`, `B:L3.4`):** Docstring still states `"12 EvalMetrics fields"` in two places (`EvalMetrics` now has `13` fields including `ripple_carry_accuracy`).
  3. **[experiments/addition/spec/variants/addressed_ar.md](../../experiments/addition/spec/variants/addressed_ar.md#L26) (`A:M14.1`, `B:L3.2`):** States unseen 3-digit base-3 addresses under `bases = {2, 4, 8, 10}` (`k <= 20`) start at `k = 15..20`; in fact **`k = 14`** (`encode_address(14, B=3) = (s_2, s_1, s_1)`, since `(2, 1, 1)_4 = 22 > 20`) is **also** a never-seen 3-digit tuple (`49.5%` empirical / `~53.0%` analytical of `L = 1..20` `ood_base3` problems reach `K >= 14`, and `~45.9%` reach `K >= 15` once `L = 15` carry-outs are included vs `1 - (15/20)^2 = 43.75%`).

---

## 6. Test Harness & Coverage Gaps

### `KI-21` — Web TypeScript Unit Tests (`web/src/lib/*.test.ts`) Fail on Linux Node 22 (`ERR_NO_TYPESCRIPT`) and Are Unwired From `package.json`, `./yessir.sh test`, and CI
- **Sources:** `A:§1, §5.6`; `B:M13, §4.7`
- **Locations:** [web/package.json](../../web/package.json#L6-L10), [yessir.sh](../../yessir.sh#L54-L58), [.github/workflows/checks.yml](../../.github/workflows/checks.yml#L10-L25)
- **Trigger & Impact:**
  - Running `(cd web && node --experimental-strip-types --test src/lib/*.test.ts)` on the Linux container (`Node.js v22.22.1`) fails on all three test files (`configBuilder.test.ts`, `splits.test.ts`, `studies.test.ts`) with `Error [ERR_NO_TYPESCRIPT]: Node.js is not compiled with TypeScript support`.
  - `web/package.json` defines neither a `"test"` script nor a TypeScript runner (`tsx` / `vitest`), and neither `./yessir.sh test` nor `.github/workflows/checks.yml` runs `web` unit tests or `pnpm --dir web build` — so regressions in `web/src/lib/*` or broken Astro builds pass local checks and CI silently.
- **Recommended fix:** Add a lightweight TS test runner in `web/package.json` (e.g. `tsx` with `"test": "tsx --test src/lib/*.test.ts"`) and wire `pnpm --dir web test` and `pnpm --dir web build` into `./yessir.sh` and `.github/workflows/checks.yml`.

---

### Concrete Unit & Integration Test Gaps (`TG-01` – `TG-10`)

Every test below was verified absent across `yessir/tests/`, `experiments/addition/tests/`, `experiments/successor/tests/`, `experiments/tests/test_web_export.py`, and `web/src/lib/*.test.ts` at `fb90444`:

1. **`TG-01` — Saved `results/*/*/config.json` envelope & retired `"all_steps": false` round-trip (`KI-01`; `A:§5.1`, `B:§4.2`):**
   - *Target files:* [yessir/tests/test_experiment.py](../../yessir/tests/test_experiment.py), [yessir/tests/test_tui.py](../../yessir/tests/test_tui.py), [web/src/lib/configBuilder.test.ts](../../web/src/lib/configBuilder.test.ts).
   - *Missing assertions:* Assert `parse_config_cli` loads an envelope-wrapped `{"experiment": ..., "variant": ..., "config": {..., "all_steps": false}}` file without `TypeError`, and that `ConfigEditorState.matching_runs()` and `configsEqual(..., valuesFromRun(variant, run), run.config)` return `true` on unmodified clones containing retired `"all_steps": false` while ignoring `OUTDATED:` / `FLAWED:` runs.
2. **`TG-02` — Multi-hop variant switching in Python TUI (`KI-02`; `A:§5.2`, `B:§4.1`):**
   - *Target file:* [yessir/tests/test_tui.py](../../yessir/tests/test_tui.py) (currently tests only single-hop `cls -> ar` / `cls -> step_ar` at `L350-L422`).
   - *Missing assertions:* Construct `ConfigEditorState` with `ADDITION_EXPERIMENT.variants`, step across `cls -> step_fork -> step_ar -> ar -> addressed_step_ar` (and `cls -> addressed_ar -> addressed_step_ar`), and assert `state.validate()[0].embedding_mode == EmbeddingMode.NOPE` and `d_scratch == 256`.
3. **`TG-03` — Zero-preamble (`include_alphabet = False`) per-base lower-band support under interior length gaps (`KI-05`; `A:§5.3`):**
   - *Target files:* [experiments/addition/tests/test_config.py](../../experiments/addition/tests/test_config.py#L520-L530), [experiments/addition/tests/test_inputs.py](../../experiments/addition/tests/test_inputs.py).
   - *Missing assertions:* When `exclude_length_range` is active with `include_alphabet = False`, assert every configured base `B in bases` retains non-empty lower-band support `[max(min_length, B), exclude_min - 1]` (catching `B = 10` collapsing to `13..20` under `gap = 9..12`).
4. **`TG-04` — `addition` `KVCache` vs `_UncachedProxy` parity for complementary `use_query_tokens` / `include_alphabet` flags (`B:§4.5`):**
   - *Target files:* [experiments/addition/tests/test_step_ar.py](../../experiments/addition/tests/test_step_ar.py), [experiments/addition/tests/test_addressed_step_ar.py](../../experiments/addition/tests/test_addressed_step_ar.py).
   - *Missing assertions:* `test_addressed_step_ar.py` tests `KVCache` vs `_UncachedProxy` only with `use_query_tokens = True, include_alphabet = True` (`t0_offset = -3`), and `test_step_ar.py` tests it only with `use_query_tokens = False` (`t0_offset = -2`); cover the complementary flag combinations in both files.
5. **`TG-05` — `successor` scripted-model rollout, `wrap_around_accuracy` accounting, `KVCache` parity, & mixed-`B` left-padded `evaluate_cls` (`KI-12`; `B:§4.3`):**
   - *Target dir:* `experiments/successor/tests/`.
   - *Missing assertions:* Add deterministic scripted-model unit tests (not marked `convergence`) for `evaluate_ar` / `evaluate_cls` / `greedy_generate_*` verifying exact `wrap_around_accuracy` numerator/denominator accounting (including post-premature-halt steps and `wrap_steps`-weighted micro-averaging across `_SlicedEvalDataset`), `KVCache` vs uncached rollout parity, and mixed-`B` left-padded `evaluate_cls` across `token_type_nope` and `nope` with `include_offset = False`.
6. **`TG-06` — `successor` `ClsSupervision.RANDOM_STEP` end-to-end runner test (`B:§4.4`):**
   - *Target file:* [experiments/successor/tests/test_run.py](../../experiments/successor/tests/test_run.py).
   - *Missing assertions:* Run `run_successor_cls` end-to-end with `--supervision random_step`, asserting `2 * batch_size * step` `tokens_seen` accounting and `SINGLE_PASS` `evaluate_cls` evaluation override.
7. **`TG-07` — `successor` corruption-probe `seed == config.seed` guard & empty `eval_output_corruption_positions=""` (`KI-10`; `A:§5.4`):**
   - *Target files:* [experiments/successor/tests/test_evaluation_and_generation.py](../../experiments/successor/tests/test_evaluation_and_generation.py), [experiments/successor/tests/test_config.py](../../experiments/successor/tests/test_config.py).
   - *Missing assertions:* Assert `probe_run_dir(..., seed=cfg.seed)` raises `ValueError`, and test `SuccessorConfig(eval_output_corruption_types="sep", eval_output_corruption_positions="")` explicitly.
8. **`TG-08` — Strict `train_elapsed_sec` exclusion of evaluation delay in `train_and_evaluate` (`KI-14, KI-15`; `A:§5.5`, `B:§4.6`):**
   - *Target files:* [experiments/successor/tests/test_run.py](../../experiments/successor/tests/test_run.py#L299-L325), [experiments/addition/tests/test_run.py](../../experiments/addition/tests/test_run.py).
   - *Missing assertions:* Existing smoke tests check only `0.0 <= train_elapsed_sec <= elapsed_sec` (which passes even if `train_logger.paused()` is deleted); inject a controlled clock or delay inside `evaluate_fn` and assert `elapsed_sec - train_elapsed_sec >= eval_delay`.
9. **`TG-09` — Web `data.ts` unit tests & `OUTDATED:` / multi-variant / multi-seed `studies.ts` tests (`KI-15, KI-16, KI-17`; `A:§5.6`, `B:§4.7`):**
   - *Target files:* New `web/src/lib/data.test.ts` and [web/src/lib/studies.test.ts](../../web/src/lib/studies.test.ts).
   - *Missing assertions:* Test `loadRun` on `OUTDATED:`, `train_elapsed_sec`, `dtype`, `vertex.json`, `eval_corruption.json`, legitimate `null` metrics, and `config.json`-less directories; extend `studies.test.ts` to cover `isValid` on `outdatedReason !== null`, mixed-variant (`run.variant`) `sweptSetting`, and multi-seed `SweepChart` point aggregation.
10. **`TG-10` — Committed `studies/<experiment>/*.json` schema & enum validation (`A:§5.7`, `B:§4.2`):**
    - *Target file:* [yessir/tests/test_artefacts.py](../../yessir/tests/test_artefacts.py) (currently tests `Study` only on synthetic `tmp_path` fixtures) or new `experiments/tests/test_studies.py`.
    - *Missing assertions:* Load every `studies/{addition,successor}/*.json` file and validate JSON schema, `StudyKind` / `StudyStatus` enums (`"draft"` iff `runs == []`), and resolving run directory references when `runs` is non-empty.
