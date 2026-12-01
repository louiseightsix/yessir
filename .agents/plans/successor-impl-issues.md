# `successor` Branch Review (`louis/succesor-impl`) — Issues & Remediation Context

Diagnostic findings from reviewing `louis/succesor-impl` (`86310a9..a3e656c`, 21 changed files under `experiments/successor/`) for correctness and cross-repo consistency.

This document records verified issues, triggers, and surrounding codebase contracts only; it intentionally omits fix designs and remediation plans.

---

## Verified Baseline (Not In Question)

- **Core task, prompt layout, and label builders**: [reference.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/reference.py#L15-L69), [inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/inputs.py#L276-L366), [ar/inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/ar/inputs.py#L18-L70), and [cls/inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/inputs.py#L17-L126) match [task.md](file:///Users/louis/Atelier/code/yessir/experiments/successor/spec/task.md), [ar.md](file:///Users/louis/Atelier/code/yessir/experiments/successor/spec/variants/ar.md), and [cls.md](file:///Users/louis/Atelier/code/yessir/experiments/successor/spec/variants/cls.md) across `include_offset=False` (`P = B + L + 3`) and `include_offset=True` (`P = B + L + 5`), including `TokenType.OFFSET = 4` and output `position_ids = 1..k` coupling (`[SEP]` at `0`, `o_{k-1}` at `k`, aligned with `x_k` at `k`).
- **Variable-`B` batching and KV-cached rollout**:
  - Mixed-`B` training batches right-pad `input_ids` with `PAD` and `labels` with `IGNORE_INDEX` ([batch.py](file:///Users/louis/Atelier/code/yessir/yessir/batch.py#L172-L282)).
  - `_rollout_ar_chunk` ([ar/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/ar/evaluation.py#L67-L118)) and `_rollout_cls_chunk` ([cls/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/evaluation.py#L105-L200)) left-pad variable-length prompt prefixes (`collate_left_padded`) so every problem's final `[SEP]` sits at `prefill_len - 1`, propagate `key_padding_mask` through `KVCache`, advance `step_pos = slot_idx + 1` in lockstep in `cls`, and allocate `prefill_len + max_steps` without overflow.
  - `resolve_problem_offset` ([evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/evaluation.py#L160-L179)) uniquely recovers `offset = (o0_rank - x0_rank) % B` for both `include_offset=True` and fixed-offset `include_offset=False` runs, and prefix slicing stops at `P` before any output tokens.
- **Training loop, backwards compatibility, and dataset RNG isolation**:
  - Default `SuccessorConfig` keeps `id` seeded with integer `eval_seed` (`999`), writes only `id` metrics to `eval.json`, and omits `eval_splits.json` when no OOD splits are configured ([config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L422-L459), [train_and_evaluate.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/train_and_evaluate.py#L113-L224)).
  - Training corruption in [ar/dataset.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/ar/dataset.py#L103-L126) and [cls/dataset.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/dataset.py#L117-L160) uses `random.Random(f"{self._seed}:corrupt")`, keeping problem sampling (`iter_problems`) and `random_step` index sampling (`step_rng`) invariant to `output_corruption_rate` and `output_corruption_type`.
- **Static checks and tests**: `./yessir.sh check` (`ruff check` + `ty check experiments yessir`), all `442` non-convergence unit tests, and both `successor` CPU convergence tests ([test_convergence.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/tests/test_convergence.py)) pass.

---

## Issue 1 — `web/` Does Not Recognise `successor`'s `_b{B}` and `_n{n}` Diagnostic Split Slices

### Locations

- **Producer (`successor`, added on this branch)**:
  - `EvalSplit` and `SuccessorConfig.eval_splits()` in [config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L45-L55) and [config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L422-L459).
  - Slice recording in `train_and_evaluate` in [train_and_evaluate.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/train_and_evaluate.py#L169-L222).
  - Spec and test contracts in [task.md](file:///Users/louis/Atelier/code/yessir/experiments/successor/spec/task.md#L111-L117) and [test_run.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/tests/test_run.py#L307-L396).
- **Consumers (`web/`, unchanged on this branch)**:
  - `topLevelSplits` in [splits.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/splits.ts#L10-L16).
  - `EvalChart` in [charts.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/charts.tsx#L325-L326), [charts.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/charts.tsx#L359-L405), and [charts.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/charts.tsx#L528-L537).
  - Run detail diagnostics table in [index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/runs/%5Brun%5D/index.astro#L45-L66), [index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/runs/%5Brun%5D/index.astro#L202-L261), and [index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/runs/%5Brun%5D/index.astro#L395-L406).
  - Run loader comments in [data.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/data.ts#L40-L45) and [data.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/data.ts#L89-L93).

### Mechanism & Failure Behaviour

1. **What `successor` writes**:
   - Top-level splits in `SuccessorConfig.eval_splits()` are `"id"`, optional `"ood_alphabet_size"` (`slice_by="alphabet_size"`), and optional `"ood_offset"` (`slice_by="offset"`). Note that `"id"` has `slice_by=None`, so multi-size or multi-offset training does not write `id_b{B}` or `id_n{n}` slices.
   - For `"ood_alphabet_size"`, `train_and_evaluate` writes per-size slices into `eval_splits_results` under `f"{split.name}_b{b}"` (e.g. `ood_alphabet_size_b4`, `ood_alphabet_size_b8`).
   - For `"ood_offset"`, `train_and_evaluate` writes per-offset slices under `f"{split.name}_n{n}"` (e.g. `ood_offset_n3`, `ood_offset_n4`).
   - `eval_splits_results` is written at every checkpoint into `eval.jsonl` (`"splits"`) and at `max_steps` into `eval_splits.json` whenever `len(splits) > 1`. (`loadRun` in [data.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/data.ts#L212-L214) already loads `eval_splits.json` for every experiment.)
2. **How `addition` names splits and slices for comparison**:
   - In [addition/config.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/config.py#L393-L456) and [addition/train_and_evaluate.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/train_and_evaluate.py#L213-L241), each OOD base is its own top-level split (`ood_base3`, `ood_base12`, with no parent `ood` split), while multi-base splits (`id`, `extrap_len`, `permuted`) write diagnostic slices named `{split.name}_base{b}` (`id_base2`, `extrap_len_base4`, etc.).
3. **What `web/` currently assumes**:
   - `topLevelSplits` ([splits.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/splits.ts#L13-L14)) treats `name` as a diagnostic slice iff `/^(.+)_base\d+$/.exec(name)` matches and `all.has(match[1])`.
   - In `EvalChart` ([charts.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/charts.tsx#L359)), `splitNames` retains every `ood_alphabet_size_b{B}` and `ood_offset_n{n}` key as a top-level split curve. If `"id"` plus the OOD parent splits and their `_b{B}` / `_n{n}` slices exceed `SERIES_SLOTS = 8` (`charts.tsx` `L326`, `L396-L397`), later keys (such as `ood_offset`) are truncated with `+{notDrawn} more splits not drawn`.
   - In [index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/runs/%5Brun%5D/index.astro#L56-L60), `diagParents = topLevelSplits(diagNames)` keeps `_b{B}` and `_n{n}` as top-level rows, `slicesOf(parent)` checks `name.startsWith(\`${parent}_base\`)`, and the UI copy (`L208`, `L234`) hardcodes `"Per-base rows fold under their split."` and `· {slices.length} bases`. Every `_b{B}` and `_n{n}` slice therefore renders as a flat top-level split row with no fold toggle under `ood_alphabet_size` or `ood_offset`.

---

## Issue 2 — `web/` `ConfigBuilder.tsx` Drift Against New `SuccessorConfig` Fields and Rules

### Locations

- **Schema export & Python rules**:
  - [web_export.py](file:///Users/louis/Atelier/code/yessir/experiments/web_export.py#L44-L48) and [tui.py](file:///Users/louis/Atelier/code/yessir/yessir/tui.py#L64-L111) (`build_field_specs`).
  - `SuccessorConfig` fields and `__post_init__` in [config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L77-L100), [config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L147-L152), and [config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L171-L314).
- **Web config builder**:
  - `successorChecks`, `formatCliFlag`, `configsEqual`, and `<input type="text">` handling in [ConfigBuilder.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/ConfigBuilder.tsx#L86-L197) and [ConfigBuilder.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/ConfigBuilder.tsx#L394-L401).
  - Pre-existing `ConfigBuilder.tsx` issues already catalogued on `main`: section M2 in [review-code-issues.md](file:///Users/louis/Atelier/code/yessir/.agents/review-code-issues.md#L43-L55).

### New Fields Exposed to `ConfigBuilder.tsx` by This Branch

`build_field_specs` now exports 7 additional fields on both `SuccessorClsConfig` and `SuccessorArConfig`:
- `alphabet_sizes` (`type: "str"`, `is_optional: true`, `default: null`)
- `offsets` (`type: "str"`, `is_optional: false`, `default: "1"`)
- `include_offset` (`type: "bool"`, `is_optional: false`, `default: false`, `choices: [false, true]`)
- `output_corruption_rate` (`type: "float"`, `is_optional: false`, `default: 0.0`, `step: 0.1`)
- `output_corruption_type` (`type: "enum"`, `is_optional: false`, `default: "wrong_in_alphabet"`, `choices: ["wrong_in_alphabet", "out_of_alphabet", "sep"]`)
- `eval_ood_alphabet_sizes` (`type: "str"`, `is_optional: true`, `default: null`)
- `eval_ood_offsets` (`type: "str"`, `is_optional: true`, `default: null`)

### Branch-Specific Failures in `ConfigBuilder.tsx`

1. **False invalidation when `alphabet_sizes` is used with `symbol_pool_size` in `{2, 3}`**:
   - In [config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L174-L197), setting `alphabet_sizes` requires `alphabet_size` to stay at its default `4` while each entry of `alphabet_sizes` is checked against `len(symbol_pool)`.
   - In [ConfigBuilder.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/ConfigBuilder.tsx#L106-L110), `successorChecks` unconditionally requires `alphabetSize >= 2 && alphabetSize <= poolLen`. Setting `alphabet_sizes = "2,3"` and `symbol_pool_size = 3` (valid in `SuccessorConfig`) fails `4 <= 3`, marks the configuration invalid, and disables the Copy button (`L479`).
2. **Clearing optional `str | None` inputs (`alphabet_sizes`, `eval_ood_alphabet_sizes`, `eval_ood_offsets`) produces `""` instead of `null`**:
   - All three fields render via the `<input type="text">` branch ([ConfigBuilder.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/ConfigBuilder.tsx#L394-L401)), which calls `setFieldValue(field.name, e.target.value)`.
   - Typing into one of these inputs and backspacing it empty leaves `values[field.name] === ""` rather than `null` (unlike `handleNumericInput` at `L277-L280`, which maps `""` to `null` when `field.is_optional` is true).
   - Because `"" !== null`, the field remains flagged as changed (`L298`, `L304`) and `formatCliFlag` (`L180-L189`) emits `--alphabet-sizes ` with no value token rather than omitting the flag or emitting `--alphabet-sizes none` (in a shell command with subsequent flags, the next `--flag` is consumed as `--alphabet-sizes`'s argument). In addition, `formatCliFlag` (`L188`) interpolates strings without shell quoting if spaces are typed in CSVs (e.g. `"5, 6, 8"`).
3. **Missing validation for the new cross-field rules in `successorChecks` (`L90-L158`)**:
   - `alphabet_sizes`: CSV of distinct ints `>= 2`, each `<= poolLen`, requiring `alphabet_size === 4` ([config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L174-L190)).
   - `offsets` & `include_offset`: `"all"`, `"nonzero"`, or CSV of distinct ints `0 <= n < min(train_sizes)`; `include_offset` must be `true` when `offsets` is `"all"`, `"nonzero"`, or has `> 1` entry ([config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L199-L220)).
   - `eval_ood_alphabet_sizes`: CSV of distinct ints `>= 2`, disjoint from `train_sizes`, each `<= poolLen`, and each `> max(parsed_offsets)` when `offsets` is an explicit list ([config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L222-L249)).
   - `eval_ood_offsets`: CSV of distinct ints `>= 0`, requiring `include_offset === true` and explicit (non-shorthand) `offsets`, disjoint from `parsed_offsets`, and each `< min(train_sizes)` ([config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L251-L279)).
   - `output_corruption_rate` & `output_corruption_type`: `0.0 <= rate <= 1.0`; when `rate === 0.0`, `output_corruption_type` must be `"wrong_in_alphabet"`; when `rate > 0.0`, `x_length >= 2`, and `output_corruption_type === "out_of_alphabet"` requires `max(train_sizes) < 240` ([config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L284-L313)).

### Related Pre-Existing Context

- **Pre-existing `ConfigBuilder.tsx` bugs on `main`** ([review-code-issues.md](file:///Users/louis/Atelier/code/yessir/.agents/review-code-issues.md#L43-L55) M2): `successor/ar` evaluates `Number(values.d_position)` -> `NaN` (marking all `ar` configs invalid), `selectVariant` (`L238-L251`) carries over untouched variant defaults (`d_scratch = 208` on `cls -> ar`), and `successorChecks` omits several older `SuccessorConfig` checks (`d_position = 2` under `token_type_pe`, `d_position != 32` under non-PE modes, `resample_alphabet = false` with `symbol_pool_size != null`, `grad_accum_steps` divisibility, optimiser/logging bounds).
- **Duplicate-run detection against pre-branch runs in `results/successor/`**: Both `configsEqual` ([ConfigBuilder.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/ConfigBuilder.tsx#L191-L197)) and `ConfigEditorState.matching_runs` ([tui.py](file:///Users/louis/Atelier/code/yessir/yessir/tui.py#L312-L322)) compare current fields against raw `config.json` dicts on disk without filling missing keys from current defaults, so runs recorded before these 7 additive fields existed will not match as duplicates of the current default config (though loading them via `--config` in [experiment.py](file:///Users/louis/Atelier/code/yessir/yessir/experiment.py#L180-L198) or `valuesFromRun` in [ConfigBuilder.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/ConfigBuilder.tsx#L200-L206) overlays defaults cleanly).

---

## Issue 3 — PRNG Initial-State Coupling in `evaluate_output_corruption_ar` and `evaluate_output_corruption_cls`

### Locations

- `evaluate_output_corruption_ar` in [ar/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/ar/evaluation.py#L268-L320) (`seed: int = 0` at `L278`; `rng = random.Random(seed)` at `L302`).
- `evaluate_output_corruption_cls` in [cls/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/evaluation.py#L360-L416) (`seed: int = 0` at `L371`; `rng = random.Random(seed)` at `L397`).
- Underlying corruption sampler: `corrupt_output_token` / `corrupt_output_tokens` in [inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/inputs.py#L178-L254).
- Contrast in datasets on the same branch: [ar/dataset.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/ar/dataset.py#L105-L109) and [cls/dataset.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/dataset.py#L119-L128), which domain-separate `corrupt_rng = random.Random(f"{self._seed}:corrupt")` and `step_rng` (`self._seed + 1` or `f"{self._seed}:step"`), and accept `seed: int | str` matching `iter_problems` ([inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/inputs.py#L415)) and `EvalSplit.seed` ([config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L53)).

### Mechanism & Concrete Trigger

- Both probe functions take `problems: Iterable[SuccessorProblem]` and `seed: int = 0`, instantiating `rng = random.Random(seed)` directly without domain separation.
- Whenever a caller constructs `problems = iter_problems(..., seed=S)` and passes the same integer `seed=S` to `evaluate_output_corruption_*` (for example leaving `seed=0` on both, or passing `config.eval_seed` to both), `iter_problems` and `evaluate_output_corruption_*` start from identical Mersenne Twister state on problem 0:
  - Under `resample_alphabet=False`, single `alphabet_size=4`, single `offsets=(1,)`, `corrupt_positions=(0,)`, and `OutputCorruptionType.WRONG_IN_ALPHABET`:
    1. `iter_problems` ([inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/inputs.py#L449-L461)) consumes zero RNG draws for `size`, `alphabet`, or `offset`; its first draw is `rng.choice(alphabet)` (`_randbelow(4)` -> `getrandbits(3) = w >> 29` on the first 32-bit MT word `w`) to pick `x[0]`.
    2. `corrupt_output_token` ([inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/inputs.py#L188-L194)) constructs the 3-element list `candidates = [sym for sym in alphabet if sym != o_0]` and makes its first draw `rng.choice(candidates)` (`_randbelow(3)` -> `getrandbits(2) = w >> 30` on the same `w`).
    3. Whenever `w >> 29 < 4` (no rejection on the 3-bit draw), the top bit of `w` is `0`, restricting `w >> 30` to `{0, 1}` (`k_3 = k_4 // 2`) so `candidates[2]` can never be selected on problem 0.
  - Under `resample_alphabet=True`, problem 0's corruption draws reuse the exact initial MT words that `iter_problems` consumed to sample problem 0's `alphabet` and `x`.
- Additionally, `seed: int = 0` is narrower than `int | str` used by `iter_problems`, `Successor*Dataset`, and `EvalSplit.seed` (where OOD split seeds are strings like `"999:eval:ood_alphabet_size"`).

### Reachability

- Only affects callers of `evaluate_output_corruption_ar` and `evaluate_output_corruption_cls` (the standalone evaluation probe APIs for [output-corruption-eval.json](file:///Users/louis/Atelier/code/yessir/studies/successor/output-corruption-eval.json)). Standard training runs (`run_successor_ar`, `run_successor_cls`) and `evaluate_ar` / `evaluate_cls` do not call these functions.

---

## Issue 4 — `build_*_labelled_example` Validation Boundary on `output_corruption_rate` and `x_length == 1`

### Locations

- `build_ar_labelled_example` in [ar/inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/ar/inputs.py#L18-L70) (`if output_corruption_rate > 0.0:` at `L49`).
- `build_cls_labelled_example` and `build_cls_step_labelled_example` in [cls/inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/inputs.py#L17-L126) (`if output_corruption_rate > 0.0:` at `L56` and `L107`).
- `corrupt_output_tokens` in [inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/inputs.py#L204-L235).
- Spec contract in [task.md](file:///Users/louis/Atelier/code/yessir/experiments/successor/spec/task.md#L95-L99) (`output_corruption_rate` in `0.0..1.0`; `when output_corruption_rate > 0 (requiring x_length >= 2)`).

### Mechanism

- All three builders gate validation and corruption behind `if output_corruption_rate > 0.0:`:
  1. **Asymmetric invalid-rate handling (`< 0` or `NaN` vs `> 1.0`)**: Passing `output_corruption_rate = 1.5` enters the `if` block and raises `ValueError` inside `corrupt_output_tokens` ([inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/inputs.py#L226-L229)), whereas passing `-0.5` or `float("nan")` evaluates `output_corruption_rate > 0.0` as `False` and silently returns an uncorrupted `LabelledExample` (and skips `OutputCorruptionType(output_corruption_type)` validation).
  2. **`len(x) == 1` (`x_length == 1`) with `output_corruption_rate > 0`**:
     - In `build_cls_labelled_example`, `steps[:-1]` is `()`, so `corrupt_output_tokens((), ...)` hits `if rate == 0.0 or not out_list: return tuple(out_list)` ([inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/inputs.py#L230-L231)) and silently produces an uncorrupted example. (Note that in `build_cls_step_labelled_example`, `clean_output` is also legitimately empty at `k == 0` when `len(x) >= 2`.)
     - In `build_ar_labelled_example`, `len(x) == 1` corrupts `(o_0,)`, which only mutates the input token at `P` predicting `[EOS]` rather than any symbol step.
- Related minor difference between `SuccessorConfig` and `Successor*Dataset`: [config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L295-L300) rejects `output_corruption_type != OutputCorruptionType.WRONG_IN_ALPHABET` when `output_corruption_rate == 0.0`, whereas [ar/dataset.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/ar/dataset.py#L68-L86) and [cls/dataset.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/dataset.py#L80-L98) (and their inspect CLIs) accept any `OutputCorruptionType` when `output_corruption_rate == 0.0`.

### Reachability

- Unreachable from `SuccessorConfig`, `SuccessorArDataset`, or `SuccessorClsDataset`, all of which validate `math.isfinite(output_corruption_rate)`, `0.0 <= output_corruption_rate <= 1.0`, `x_length >= 2` when `rate > 0`, and `max(alphabet_sizes) < 240` for `OUT_OF_ALPHABET`. Only direct callers of `build_*_labelled_example` can hit this.

---

## Issue 5 — Precondition Gaps on Hand-Constructed `LabelledExample`s in `parse_prompt_prefix` and `evaluate_ar` / `evaluate_cls`

### Locations

- `parse_prompt_prefix` and `resolve_problem_offset` in [evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/evaluation.py#L116-L179).
- `evaluate_ar` and `_validate_ar_item` in [ar/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/ar/evaluation.py#L32-L52), [ar/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/ar/evaluation.py#L175-L186), and [ar/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/ar/evaluation.py#L206-L225).
- `evaluate_cls` and `_validate_cls_item` in [cls/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/evaluation.py#L33-L65), [cls/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/evaluation.py#L267-L278), and [cls/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/evaluation.py#L298-L315).
- Note: a subset of these standalone helper preconditions existed before this branch (see L7 in [review-code-issues.md](file:///Users/louis/Atelier/code/yessir/.agents/review-code-issues.md#L106)); [evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/evaluation.py) intentionally avoids importing `inputs.py` (`validate_problem` / `create_alphabet`), keeping `evaluation.py` lightweight.

### Mechanism

When `evaluate_ar` or `evaluate_cls` is called with hand-built `LabelledExample`s rather than `Successor*Dataset`:
1. **Out-of-alphabet `x[k]` for `k >= 1` raises `KeyError`**: `resolve_problem_offset` checks `x[0]` in `alphabet` (raising `ValueError`), but `x[1:]` is not checked before `rank_by_symbol[x[k]]` in [ar/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/ar/evaluation.py#L218) and [cls/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/evaluation.py#L305).
2. **`alphabet` invariants not checked in `parse_prompt_prefix`**: `len(alphabet) == 1`, duplicate symbols in `alphabet` (where `alphabet.index(...)` returns the first occurrence while `rank_by_symbol = {sym: idx for idx, sym in enumerate(alphabet)}` stores the last occurrence), and non-`SYMBOL_RANGE` bytes are not rejected.
3. **Target count vs prompt `x` length and contiguous suffix masking**: `_validate_ar_item` and `_validate_cls_item` collect all non-`IGNORE_INDEX` labels without asserting that they form a contiguous suffix at `prefix_len - 1 :` or that `n_steps == len(x)` after `parse_prompt_prefix` extracts `x` (if `n_steps != len(x)`, `prefix_len = len(item.example) - n_steps` (+ `1` in `cls`) mis-slices `item.example` before `parse_prompt_prefix`).

### Reachability

- Unreachable on items yielded by `SuccessorArDataset` or `SuccessorClsDataset`; only affects malformed synthetic `LabelledExample`s in tests or ad-hoc scripts.

---

## Local Container Environment Note (Unrelated to Branch Diff)

- In this Linux container checkout, `.venv-linux/bin/pytest` has a stale shebang (`#!/atelier/code/workshop/yessir/.venv-linux/bin/python`) from an earlier directory path, causing `./yessir.sh test` (`exec uv run pytest "$@"`, [yessir.sh](file:///Users/louis/Atelier/code/yessir/yessir.sh#L54)) to fail with `Failed to spawn: pytest: No such file or directory (os error 2)`. Running `./yessir.sh uv run python -m pytest` uses the current interpreter directly and passes all tests.
