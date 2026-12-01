# Per-Study Code-Correctness & Experimental-Validity Audit (`fb90444`)

- **Audited commit:** `fb90444` (`main`)
- **Audit date:** `2026-11-30`
- **Scope:** All 21 live studies (`9` in `studies/addition/*.json`, `12` in `studies/successor/*.json`), shared stack (`yessir/`), both experiments (`experiments/addition/`, `experiments/successor/`), all 19 cited run directories in `results/addition/` (55 study-run entries), Vertex runner (`yessir/vertex.py`, `cloud/vertex/`), and the static web viewer (`experiments/web_export.py`, `web/src/`).

---

## 1. Executive Summary & Per-Study Readiness Matrix

### Baseline Repo Health

- **Git state:** Audited at commit `fb90444` (clean `main` at audit start; working tree now on branch `louis/re-review` at the same commit with pre-existing `.agents/plans/` changes left untouched).
- **Python test suite (`not convergence`):** `476 passed, 8 deselected in 325.39s` via `./yessir.sh uv run python -m pytest -m "not convergence" -q`.
  - *Environment note:* `./yessir.sh test` (`uv run pytest`) failed to spawn `.venv-linux/bin/pytest` (`os error 2`) because that wrapper script carries a stale host shebang (`#!/atelier/code/workshop/yessir/.venv-linux/bin/python`). Running `python -m pytest` through `./yessir.sh uv run` bypasses the stale wrapper cleanly.
- **Static analysis (`./yessir.sh check`):** `ruff check` passed (`All checks passed!`); `ty check experiments yessir` passed (`All checks passed!`).
- **Web TypeScript tests (`web/src/lib/*.test.ts`):** Not executed at runtime in this container because `node` is `v22.22.1` (without native `.ts` stripping enabled by default) and [package.json](file:///Users/louis/Atelier/code/yessir/web/package.json#L1-L21) defines no `test` script; all three `.test.ts` files and all `web/src/` modules were audited directly and cross-checked against Python's `experiments.web_export` output.

### Headline Assessment

1. **Zero `CRITICAL` code bugs on `HEAD` (`fb90444`):** Every core mathematical and systems invariant in the live codebase is sound. Reference oracles ([addition/reference.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/reference.py#L14-L99), [successor/reference.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/reference.py#L7-L56)), parameter-free `SubspaceEmbedding` ([embedding.py](file:///Users/louis/Atelier/code/yessir/yessir/embedding.py#L52-L161)), right-padded training causal attention and left-padded `KVCache` rollout causal masking with diagonal self-attention guard ([blocks.py](file:///Users/louis/Atelier/code/yessir/yessir/blocks.py#L75-L102)), `IGNORE_INDEX = -100` target masking and float32 loss upcasting ([training.py](file:///Users/louis/Atelier/code/yessir/yessir/training.py#L253-L345)), target-weighted gradient accumulation ([training.py](file:///Users/louis/Atelier/code/yessir/yessir/training.py#L368-L418)), and free-running greedy evaluation (`model.eval()`, `@torch.no_grad()`, zero teacher forcing) across all 6 `addition` variants and both `successor` variants were traced end-to-end and empirically verified. Every numerical metric quoted in the notes of the 4 populated `addition` studies matches `eval.json`, `eval_splits.json`, and `eval.jsonl` on disk.
2. **Six cross-cutting `HIGH`-severity issues require action before extending populated studies or launching draft sweeps:**
   - **H1 (Historical run provenance & PRNG drift):** All 19 cited runs in the 4 `"in_progress"` `addition` studies (`3a69456`, `add1fb0`, `ff075f9`) were trained and evaluated under the pre-`HEAD` carry-chain generator (`100%` triggered ripples, `0%` un-triggered `B - 1` foils, `(B - 1) : 1` `a_i` skew) and pre-`HEAD` sequential evaluation PRNG stream (diverging from `HEAD` after problem ~4 of 200 on every split), with zero `OUTDATED:` markers per [results.md](file:///Users/louis/Atelier/code/yessir/.agents/results.md#L13-L19). Appending `HEAD` runs directly into those studies compares models on different 200-problem test sets and different carry regimes.
   - **H2 (`--config` CLI crash & duplicate-run detection failure):** 13 of 19 historical `results/addition/` runs (34 of 55 study entries) retain retired `"all_steps": false` in `config.json`, crashing `--config` CLI replay with `TypeError` and breaking duplicate-run detection in both Python TUI and Web `ConfigBuilder`.
   - **H3 (`in-domain` Note 1 error, `A100` vs `L4` hardware confounder, & Web `train_elapsed_sec` blindness):** [in-domain.json](file:///Users/louis/Atelier/code/yessir/studies/addition/in-domain.json#L6) falsely classifies `addition` `cls` as a full-trace (`~14x` tokens/step) variant when `AdditionClsDataset` actually supervises 1 column (`3` targets) per problem; `ff075f9` runs executed on `NVIDIA_L4` (`2.67x-3.30x` slower wall-clock than `NVIDIA_TESLA_A100` runs on `3a69456`/`add1fb0`) without disclosure; and `web/` renders eval-contaminated `elapsed_sec` instead of `train_elapsed_sec` everywhere (directly undermining [variants-comparison.json](file:///Users/louis/Atelier/code/yessir/studies/successor/variants-comparison.json#L8)).
   - **H4 (`min_length` eval-split coupling, unconverged ID baselines, & `100k` vs `200k` LR-horizon mismatches):** `AdditionConfig.eval_splits()` couples `id`/`ood_base*` test lengths to training `min_length` (`enough-orca` and `stunning-platypus` evaluated on `L = 12..20` rather than `1..20`); `deciding-dodo` (`81.0%` ID EM) is ranked #1 on `base-extrapolation` as having *"minimal overtraining decay"* while still climbing pre-convergence; and `adjusted-heron` (`100k` steps) is labelled a matched PE baseline for `robust-squid` (`200k` steps) despite a `3.43x` learning-rate gap at step `80k`.
   - **H5 (`prior-override` validation `ValueError` & `SweepChart` suppression):** Executing Notes 1 and 3 of [prior-override.json](file:///Users/louis/Atelier/code/yessir/studies/addition/prior-override.json#L8-L10) (`HEX[:10]` control + `eval_ood_bases = ""` at `p_prior = 1.0`) raises `ValueError` in `AdditionConfig.__post_init__` and suppresses `SweepChart`.
   - **H6 (Missing `headline_metric` & invisible `eval_corruption.json` / `eval_splits.json` diagnostics in `web/`):** Five OOD/wrap-around studies omit `headline_metric` (defaulting to `id` `exact_match`, where a wrap-blind `0%` wrap-around model reaches `98.8%` EM at `B = 240` on `alphabet-size`), `web/` never loads `eval_corruption.json` at all, and study tables ignore `eval_splits.json` diagnostic metrics (`ripple_carry_accuracy`, `prior_intrusion`, `address_accuracy`, per-slice `ood_*`).

### Per-Study Readiness Matrix

| Study | Mode | Runs | Verdict | Primary Reason |
| :--- | :--- | :---: | :--- | :--- |
| [addition/in-domain](file:///Users/louis/Atelier/code/yessir/studies/addition/in-domain.json) | Post-run + `HEAD` | 14 | **`BLOCKED`** | Pre-`HEAD` carry/PRNG drift across all 14 runs (H1); `--config` crash on 10/14 runs (H2); Note 1 misclassifies `cls` + `A100` vs `L4` wall-clock confounder (H3). |
| [addition/base-interpolation](file:///Users/louis/Atelier/code/yessir/studies/addition/base-interpolation.json) | Post-run + `HEAD` | 15 | **`BLOCKED`** | Pre-`HEAD` carry/PRNG drift (H1); `--config` crash on 8/15 runs (H2); `enough-orca` `L = 12..20` split shift, `74.5%`/`81.0%` ID runs, & `100k` vs `200k` LR mismatch (H4). |
| [addition/base-extrapolation](file:///Users/louis/Atelier/code/yessir/studies/addition/base-extrapolation.json) | Post-run + `HEAD` | 14 | **`BLOCKED`** | Pre-`HEAD` carry/PRNG drift (H1); `--config` crash on 7/14 runs (H2); unconverged `deciding-dodo` (`81.0%` ID EM) ranked #1 & Note 4 `min_length >= 12` shifts test splits (H4). |
| [addition/length-extrapolation](file:///Users/louis/Atelier/code/yessir/studies/addition/length-extrapolation.json) | Post-run + `HEAD` | 12 | **`BLOCKED`** | Pre-`HEAD` carry/PRNG drift (H1); `--config` crash on 9/12 runs (H2); `enough-orca` `min_length = 12` confounding & Note 2 overflow/boundary inaccuracies (M14). |
| [addition/prior-override](file:///Users/louis/Atelier/code/yessir/studies/addition/prior-override.json) | Pre-flight | 0 | **`BLOCKED`** | Literal execution of Notes 1 & 3 (`HEX[:10]` + `eval_ood_bases = ""` at `p_prior = 1.0`) raises `ValueError` in `AdditionConfig` and suppresses `SweepChart` (H5). |
| [addition/length-interpolation](file:///Users/louis/Atelier/code/yessir/studies/addition/length-interpolation.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Missing `"headline_metric": "interp_len_exact_match"` (H6); `include_alphabet=False` with `gap = 9..12` wipes out lower band `1..8` on `B = 10` & `0%` gap halting supervision (M4). |
| [addition/carry-chain-injection](file:///Users/louis/Atelier/code/yessir/studies/addition/carry-chain-injection.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Missing `"headline_metric": "carry_chain_exact_match"` and `ripple_carry_accuracy` hidden in `web/` (H6); `50%` un-triggered foil floor & `31.7%` short `m in {1,2}` chains (M5). |
| [addition/seed-stability](file:///Users/louis/Atelier/code/yessir/studies/addition/seed-stability.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | `"kind": "sweep"` plots nominal RNG seeds as a polyline & hides OOD peak values promised in Note 3 (M7, M9); Note 1 cites `.prototypes` runs on public web UI (L9). |
| [addition/step-order](file:///Users/louis/Atelier/code/yessir/studies/addition/step-order.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Python TUI multi-hop variant switch leaks `token_type_pe` into `addressed_step_ar` (M1); Web study table lacks `Variant` column & diagnostic carry metrics (H6, M9). |
| [successor/baseline](file:///Users/louis/Atelier/code/yessir/studies/successor/baseline.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Default `save_checkpoint = False` omits `model.pt` needed by downstream corruption probes, and [.gitignore](file:///Users/louis/Atelier/code/yessir/.gitignore) lacks `results/*/*/model.pt` (~77 MB/run) (M3). |
| [successor/variants-comparison](file:///Users/louis/Atelier/code/yessir/studies/successor/variants-comparison.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Web UI shows eval-contaminated `elapsed_sec` right below Note 2's instruction to use `train_elapsed_sec` (H3); Note 2 misstates `cls` 2-head loss as summed rather than averaged (M11). |
| [successor/minimum-depth](file:///Users/louis/Atelier/code/yessir/studies/successor/minimum-depth.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | `"kind": "sweep"` across 4 conditions causes `sweptSetting()` to return `null` and suppress `SweepChart` (M7); Note 3 misstates `cls` 2-head loss as summed (M11). |
| [successor/residual-scratchpad-size](file:///Users/louis/Atelier/code/yessir/studies/successor/residual-scratchpad-size.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Multi-condition `"kind": "sweep"` suppresses `SweepChart` (M7); Web `ConfigBuilder` hides `effective_d_scratch` (`fixed_d_model=True` trap) & untied `cls` uses 14-26 unused dims (M8, M16). |
| [successor/memorisation-vs-in-context](file:///Users/louis/Atelier/code/yessir/studies/successor/memorisation-vs-in-context.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Note 1 falsely states 1-layer NoPE fails at `L >= 3` instead of `L >= 2` (`<= (B + 1)/(2B)` exact match at `L = 2`) (M12); `resample_alphabet=False` rejects `symbol_pool_size = B` (M2). |
| [successor/symbol-pool-size](file:///Users/louis/Atelier/code/yessir/studies/successor/symbol-pool-size.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Note 2 contains impossible `"at large B (128, 240)"` copy-over & understates train/eval overlap (`18%-87%` at `B = pool = 4, L = 8`) (M15); `240` vs `null` pool formatting quirk (M7). |
| [successor/alphabet-size](file:///Users/louis/Atelier/code/yessir/studies/successor/alphabet-size.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Missing `"headline_metric": "wrap_around_accuracy"` lets a wrap-blind model score `98.8%` EM at `B = 240, L = 3` (H6); `E[W] = 12.5` wraps at `N = 1000, L = 3` & `B = 2` overlap (M15). |
| [successor/within-batch-diversity](file:///Users/louis/Atelier/code/yessir/studies/successor/within-batch-diversity.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Missing `Variant` column and multi-seed `SweepChart` zig-zag spikes in `web/` (M7, M9); requires explicit `alphabet_sizes` universe and `max_steps` LR-horizon pinning. |
| [successor/fixed-offset-ood-alphabet-size](file:///Users/louis/Atelier/code/yessir/studies/successor/fixed-offset-ood-alphabet-size.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Missing `"headline_metric": "ood_alphabet_size_wrap_around_accuracy"` & hidden `ood_alphabet_size_b{B}` slices on study page (H6); pooled wrap metric weights `B` by `1/B` (M6). |
| [successor/fixed-alphabet-size-ood-offset](file:///Users/louis/Atelier/code/yessir/studies/successor/fixed-alphabet-size-ood-offset.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | Missing `"headline_metric": "ood_offset_exact_match"` & hidden `ood_offset_n{n}` slices on study page (H6); pooled wrap weights `n` by `n/B` & blind `-1` shift scores `100%` wrap at `B - 1` (M6). |
| [successor/output-corruption-eval](file:///Users/louis/Atelier/code/yessir/studies/successor/output-corruption-eval.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | `web/` never reads `eval_corruption.json` (H6); `--count m` confounds count with query-position `k - 1` corruption (`P = m/k`) & `probe_run_dir` permits `seed == config.seed` (M3). |
| [successor/output-corruption-training](file:///Users/louis/Atelier/code/yessir/studies/successor/output-corruption-training.json) | Pre-flight | 0 | **`READY WITH CAVEATS`** | `web/` ignores `eval_corruption.json` (H6); mandatory `wrong_in_alphabet` at `rate = 0.0` breaks `sweptSetting()` on `sep`/`out_of_alphabet` sweeps (M7); `rate = 1.0` makes clean rollout OOD (M3). |

---

## 2. Critical & High-Severity Findings

**`CRITICAL` findings:** None (`0`) on `HEAD` (`fb90444`).

---

### `[HIGH]` H1 — Pre-`HEAD` Carry-Chain Shortcut & Sequential Evaluation PRNG Drift Across All 19 Cited Runs in Populated `addition` Studies (`Run-Artefact/Provenance Issue` / `Experimental Confounder`)

- **Affected studies:** [in-domain.json](file:///Users/louis/Atelier/code/yessir/studies/addition/in-domain.json), [base-interpolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-interpolation.json), [base-extrapolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-extrapolation.json), [length-extrapolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/length-extrapolation.json).
- **Code & doc locations:**
  - [inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/inputs.py#L548-L566) (`sample_problem` carry-chain block on `HEAD` vs pre-`HEAD` commits `3a69456`, `add1fb0`, `ff075f9`)
  - [task.md](file:///Users/louis/Atelier/code/yessir/experiments/addition/spec/task.md#L74-L80) (current balanced `50/50` triggered/un-triggered specification)
  - [results.md](file:///Users/louis/Atelier/code/yessir/.agents/results.md#L13-L19) (`OUTDATED:` `README.md` requirement for superseded runs)
- **Triggering scenario:** Interpreting historical runs under `HEAD` specs, or appending new `HEAD` (`fb90444`) runs into any of the 4 `"status": "in_progress"` studies.
- **Empirical derivation & numbers:**
  1. **Zero code difference among the three historical SHAs (`3a69456`, `add1fb0`, `ff075f9`), substantial semantic diff to `HEAD` (`fb90444`):** `git diff` across `yessir/` and `experiments/addition/` confirms all 19 cited runs in `results/addition/` executed identical Python model/data/eval code (`p_chain = 0.25`, `eval_p_chain = 0.25`), predating `HEAD`'s carry-chain and `permuted` fixes.
  2. **Pre-`HEAD` carry-chain shortcut:** On `3a69456`/`add1fb0`/`ff075f9`, every injected chain (`25%` of training and evaluation problems with `min(L_a, L_b) >= 2`) forced a carry entry (`a_vals[start] + b_vals[start] >= B`) and sampled chain columns sequentially (`a_i = randint(1, B - 1); b_i = randint(B - a_i, B - 1)` -> `a_i + b_i >= B` or `B - 1`, skewed `(B - 1) : 1` toward `a_i = 1`), with **`0%` un-triggered `a_i + b_i == B - 1` foil chains**. That allowed a local column heuristic (`a_i + b_i == B - 1 -> c_out = 1`) to score `100%` on injected `B - 1` columns without propagating `c_in` from column `start`. `HEAD` (`fb90444`) fixed this by flipping `triggered = rng.random() < 0.5` and rejection-sampling uniform `(u, v)` pairs summing to `B - 1` ([inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/inputs.py#L549-L565)).
  3. **Sequential evaluation-split PRNG drift:** Because `iter_problems` draws from a single `random.Random("999:eval:<split>")` stream and `HEAD`'s rejection sampler consumes different RNG calls on the first injected chain (~problem 4 of 200 at `eval_p_chain = 0.25`), **problems ~4..199 of every 200-problem evaluation split (`id`, `ood_base3`, `ood_base12`, `extrap_len`) on `HEAD` are completely different problems from those scored in all 19 historical runs** (and `permuted` additionally changed from non-ascending shuffles with glyph-rank `prior_intrusion` to strict derangements with `reference_add(HEX[:B], a, b)`).
  4. **Missing `OUTDATED:` tags:** None of the 19 `results/addition/*/` directories contains a `README.md` marking this generator/eval-split break per [results.md](file:///Users/louis/Atelier/code/yessir/.agents/results.md#L13-L19).
- **Recommended fix / control:**
  - Do **not** mix pre-`HEAD` (`3a69456`/`add1fb0`/`ff075f9`) runs and `HEAD` (`fb90444+`) runs in the same study comparison table. Either freeze the existing 4 studies as historical (`3a69456..ff075f9`) cohorts and start clean `HEAD` studies, or add `README.md` (`OUTDATED: pre-balanced carry-chain generator and pre-fb90444 eval split RNG stream`) to the 19 historical run directories before re-running baselines on `HEAD`.

---

### `[HIGH]` H2 — Retired `"all_steps": false` in Saved `config.json` Crashes `--config` CLI Replay and Breaks Duplicate-Run Matching in TUI & Web UI (`Code Bug` / `Web UI Bug`)

- **Affected studies:** `addition/in-domain` (10/14 runs), `addition/base-interpolation` (8/15 runs), `addition/base-extrapolation` (7/14 runs), `addition/length-extrapolation` (9/12 runs) — 13 of 19 unique run directories in `results/addition/`.
- **Code locations:**
  - [experiment.py](file:///Users/louis/Atelier/code/yessir/yessir/experiment.py#L30-L33), [experiment.py](file:///Users/louis/Atelier/code/yessir/yessir/experiment.py#L180-L198) (`ExperimentConfig.from_dict` and `parse_config_cli` pass all JSON keys directly to `cls(**merged)`)
  - [tui.py](file:///Users/louis/Atelier/code/yessir/yessir/tui.py#L312-L324) (`ConfigEditorState.matching_runs`)
  - [configBuilder.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/configBuilder.ts#L988-L1018) (`configsEqual` and `valuesFromRun`), [ConfigBuilder.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/ConfigBuilder.tsx#L71-L80)
- **Triggering scenario:**
  1. Re-running any historical step-wise run via `./yessir.sh run addition step_ar --config results/addition/2026-11-19-ff075f9-robust-squid/config.json` (noting also that `parse_config_cli` expects a flat config object or unwrapped `"config"` block—passing either the unwrapped `"config"` block or a flat dict containing `"all_steps": false` crashes).
  2. Clicking *"New run from this config"* (`?from=<run>`) on any of the 13 step-wise run pages in `web/`, or opening `./yessir.sh run` in the terminal TUI with matching parameters.
- **Empirical verification:**
  - Confirmed in Python (`scratch/verify_core.py`): `AdditionStepArConfig.from_dict(cfg["config"])` on `2026-11-19-ff075f9-robust-squid/config.json` raises `TypeError: AdditionStepArConfig.__init__() got an unexpected keyword argument 'all_steps'`.
  - Furthermore, `parse_config_cli` ([experiment.py](file:///Users/louis/Atelier/code/yessir/yessir/experiment.py#L184-L192)) reads `json.loads(config_path.read_text())` expecting flat config fields, whereas saved `results/*/*/config.json` wraps fields under `{"experiment": ..., "variant": ..., "config": {...}}` ([artefacts.py](file:///Users/louis/Atelier/code/yessir/yessir/artefacts.py#L140-L148))! Passing a saved `results/*/*/config.json` directly to `--config` **always** crashes with `TypeError: ... got an unexpected keyword argument 'experiment'` even on brand-new `HEAD` runs!
  - In Web `ConfigBuilder`, `valuesFromRun` ([configBuilder.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/configBuilder.ts#L1009-L1018)) drops unknown keys (`"all_steps"`), after which `configsEqual` ([configBuilder.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/configBuilder.ts#L998-L1000)) sees `"all_steps"` in `run.config` (`false !== undefined`) and returns `false`—falsely displaying *"New config - no existing run matches."* on an unmodified clone (and Python TUI `matching_runs` at [tui.py](file:///Users/louis/Atelier/code/yessir/yessir/tui.py#L323) fails identically).
- **Recommended fix:**
  1. In `parse_config_cli` ([experiment.py](file:///Users/louis/Atelier/code/yessir/yessir/experiment.py#L184-L192)), unwrap `loaded["config"]` when `loaded` is a saved run envelope (`"config" in loaded and isinstance(loaded["config"], dict)`), and ignore known retired no-op defaults (`{"all_steps": False}`) (or warn and strip retired default-valued keys) across `parse_config_cli`, `tui.py:matching_runs`, and `configBuilder.ts:configsEqual`.

---

### `[HIGH]` H3 — Factual Misclassification of `addition` `cls` in `in-domain.json` Note 1, Undisclosed `A100` vs `L4` (`2.7x-3.3x`) Hardware Confounder, & Web `train_elapsed_sec` Blindness (`Spec/Study-Note Mismatch` / `Experimental Confounder` / `Web UI Bug`)

- **Affected studies:** [in-domain.json](file:///Users/louis/Atelier/code/yessir/studies/addition/in-domain.json), [variants-comparison.json](file:///Users/louis/Atelier/code/yessir/studies/successor/variants-comparison.json), and runtime columns on `base-interpolation`, `base-extrapolation`, and `length-extrapolation`.
- **Locations:**
  - [in-domain.json](file:///Users/louis/Atelier/code/yessir/studies/addition/in-domain.json#L5-L7) (Note 1), [cls/dataset.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/variants/cls/dataset.py#L69-L89) (`AdditionClsDataset` calls `iter_problem_steps`)
  - `results/addition/*/vertex.json` (`machine_type` / `accelerator_type`)
  - [variants-comparison.json](file:///Users/louis/Atelier/code/yessir/studies/successor/variants-comparison.json#L8) (Note 2), [data.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/data.ts#L21-L52), [studies/[slug]/index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L213-L215), [studies/[slug]/index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L317)
- **Empirical derivation & numbers:**
  1. **`addition` `cls` is single-step (`3` targets/problem), NOT full-trace (`~14x`):** [in-domain.json](file:///Users/louis/Atelier/code/yessir/studies/addition/in-domain.json#L6) states: *"Full-trace variants (`cls`, `ar`, `addressed_ar`) supervise all `K + 1` columns per problem (`~14x` more step transitions per optimizer step than single-step `step_ar`, `step_fork`, and `addressed_step_ar`)."* That confuses `addition` `cls` with `successor` `cls (single_pass)`. In `addition`, `AdditionClsDataset` samples **one column `k` per problem** and supervises `(sum_k, carry_k, flag_k)` = `3` targets/problem: `wondrous-kodiak` (`cls`, `100k` steps, `batch_size = 256`) logged `tokens_seen = 76,800,000` (`768` targets/step), identical to `adjusted-heron` (`step_ar`), `inspired-gopher` (`step_fork`), and `harmless-quetzal` (`addressed_step_ar`), whereas `fond-albacore` (`ar`) logged `735,821,528` (`9.58x` targets/step; `(735,821,528 / 25,600,000 - 1) / 2 = 13.8715` columns/problem). In addition, `ar` with `use_query_tokens = True` (`capable-viper`: `1,446,043,056`) supervises `[S]` and `[C]` tokens (`1.965x` `fond-albacore`), and `addressed_ar` (`solid-anchovy`: `1,488,521,951`) supervises multi-digit address tokens, whereas `step_ar` (`legal-kangaroo`: `76,800,000`) and `addressed_step_ar` mask `[S]`, `[C]`, `[F]`, and prompt addresses with `IGNORE_INDEX = -100`.
  2. **Undisclosed `NVIDIA_TESLA_A100` vs `NVIDIA_L4` hardware split (`2.67x-3.30x` runtime skew):** Inspecting `results/addition/*/vertex.json` reveals that all 11 runs at `3a69456`/`add1fb0` ran on **`NVIDIA_TESLA_A100` (`a2-highgpu-1g`)**, whereas all 6 Vertex runs at `ff075f9` (`picked-husky`, `robust-squid`, `glowing-amoeba`, `tolerant-stingray`, `renewing-mantis`, `legal-kangaroo`) ran on **`NVIDIA_L4` (`g2-standard-4`)** (and 2 runs have no `vertex.json`). At identical `200k` steps and `d_model = 512`, `picked-husky` (`L4`) took `36,878.7s` (`10h 15m`) vs `rational-grub` (`A100`) `13,784.7s` (`3h 50m`, **`2.68x`**), `robust-squid` (`L4`) took `42,088.0s` (`11h 41m`) vs `fluent-duckling` (`A100`) `14,030.1s` (`3h 54m`, **`3.00x`**), and `legal-kangaroo` (`100k` `L4`) took `17,860s` per `50k` steps (`3.30x` `capable-viper` on `A100` at `10,819.8s` for `100k` despite `capable-viper` being full-trace `ar`!). None of the study notes mentions this GPU change, and `web/` never reads `vertex.json`.
  3. **Web UI ignores `train_elapsed_sec`:** Python logs `train_elapsed_sec` (excluding periodic evaluation rollouts via `train_logger.paused()`) in `train.jsonl` and `eval.jsonl` on `HEAD` (though all 19 historical `addition` runs predate `train_elapsed_sec`), and [variants-comparison.json](file:///Users/louis/Atelier/code/yessir/studies/successor/variants-comparison.json#L8) Note 2 explicitly instructs readers to compare `train_elapsed_sec`. Yet [data.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/data.ts#L34-L52) omits `train_elapsed_sec` and every `time` column in `web/` displays raw `elapsed_sec` (including all periodic rollouts).
- **Recommended fix:**
  1. Rewrite `in-domain.json` Note 1 to group `cls`, `step_fork`, `step_ar`, and `addressed_step_ar` as single-step variants (`1` column/problem = `3` targets/problem) vs full-trace `ar` and `addressed_ar` (`K + 1` columns/problem), explain `tokens_seen` query/address supervision differences, and disclose the `A100` vs `L4` hardware split.
  2. Load `train_elapsed_sec` (falling back to `elapsed_sec` for legacy runs) and `vertex.json` (`accelerator_type`) in [data.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/data.ts), surfacing pure training time and hardware tags on run and study tables.

---

### `[HIGH]` H4 — Training `min_length` Shifts `id`/`ood_base*` Evaluation Splits, Unconverged Baselines Are Ranked as Top Performers, & `100k` vs `200k` Cosine-LR Mismatches (`Experimental Confounder` / `Spec/Study-Note Mismatch`)

- **Affected studies:** [base-interpolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-interpolation.json), [base-extrapolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-extrapolation.json), [length-extrapolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/length-extrapolation.json), [in-domain.json](file:///Users/louis/Atelier/code/yessir/studies/addition/in-domain.json).
- **Locations:**
  - [addition/config.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/config.py#L459-L488) (`eval_splits()` passes `min_length=self.min_length` to `id` and `ood_base{b}`)
  - [training.py](file:///Users/louis/Atelier/code/yessir/yessir/training.py#L233-L249) (`build_lr_scheduler` cosine decay over `max_steps`)
  - [base-extrapolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-extrapolation.json#L11), [base-extrapolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-extrapolation.json#L65-L73) (`deciding-dodo`, `enough-orca`, Note 4)
  - [base-interpolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-interpolation.json#L48-L55), [base-interpolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-interpolation.json#L74-L77) (`adjusted-heron` vs `robust-squid`, `enough-orca`)
- **Empirical derivation & numbers:**
  1. **`min_length = 12` shifts `id`, `ood_base3`, and `ood_base12` test sets to `L = 12..20`:** Because `AdditionConfig.eval_splits()` sets `min_length=self.min_length`, `enough-orca` (`addressed_ar`, `min_length = 12`, `include_alphabet = True`, `200k` steps) and `stunning-platypus` (`min_length = 12`, `include_alphabet = False`, `100k` steps) were evaluated on **12-to-20-digit problems only** (`0%` `1..11`-digit problems; `100%` of `ood_base3` problems reach 3-digit base-3 addresses `k >= 9`; `98.8%` of `ood_base12` problems reach `>= 2`-digit base-12 addresses `k >= 12`), while training on `4,591,816,743` supervised tokens (`29.9x` `deciding-dodo`'s `153.6M` and `3.08x` `solid-anchovy`'s `1,488.5M`, plus seed `83624` vs `45`). Worse, [base-extrapolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-extrapolation.json#L11) Note 4 advises setting `min_length >= max(eval_ood_bases)` (`12`) for zero-preamble runs—which silently alters the `id` and `ood_base*` test benchmarks unless all compared runs share `min_length` (note also that `AdditionConfig` only requires `max_length >= max(eval_ood_bases)` at [config.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/config.py#L711-L717), not `min_length >= 12`).
  2. **Unconverged models (`81.0%` and `74.5%` ID EM) mischaracterised on OOD leaderboard:** On [base-extrapolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-extrapolation.json#L66-L68), `deciding-dodo` (`addressed_step_ar`, `200k` steps) sits #1 on the final-step leaderboard (`12.5%` `ood_base12` EM, peak `13.5%`) with note *"minimal overtraining decay compared with full-trace variants"*. In fact, `deciding-dodo`'s final `id` EM at `200k` steps is only **`81.0%`** (`id_base8 = 69.4%`, `id_base10 = 61.2%`, still monotonically climbing from `49.5%` at `100k` -> `69.5%` at `150k` -> `81.0%` at `200k`): it never finished learning in-domain base-8/10 addition, let alone entered post-grokking overtraining! Likewise, `fluent-duckling` (`step_ar nope`, `200k` steps) reached only **`74.5%`** `id` EM (`id_base10 = 38.8%`).
  3. **`100k` vs `200k` cosine-LR schedule mismatch:** [base-interpolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-interpolation.json#L51) labels `adjusted-heron` (`step_ar token_type_pe`, `max_steps = 100k`, `eval_every = 5k`) *"Matched PE baseline for robust-squid"* (`step_ar token_type_nope`, `max_steps = 200k`, `eval_every = 10k`). Because `build_lr_scheduler` stretches cosine decay over `max_steps`, at step `80k` (where `robust-squid` grokked from `14.5%` to `72.5%` `ood_base3` EM), `robust-squid` had `lr = 1.972e-4` whereas `adjusted-heron` had already decayed to `5.75e-5` (`3.43x` lower LR) and halted at `100k` (`wondrous-kodiak` `100k` vs `rational-grub` `200k` peaking at `180k` has the exact same `2x` horizon mismatch).
- **Recommended fix:**
  - Keep `min_length` identical across all runs compared on the same `id`/`ood_base*` table (or decouple `eval_min_length` from training `min_length` when varying `min_length`), require `id` convergence (e.g. `id` EM `>= 98%`) before interpreting OOD "overtraining retention", and match `max_steps` + `eval_every` across paired PE/NoPE baselines.

---

### `[HIGH]` H5 — Validation Conflict (`ValueError`) & `SweepChart` Suppression in `addition/prior-override` Notes 1 & 3 (`Code Bug` / `Spec/Study-Note Mismatch` / `Web UI Bug`)

- **Affected study:** [prior-override.json](file:///Users/louis/Atelier/code/yessir/studies/addition/prior-override.json).
- **Locations:**
  - [prior-override.json](file:///Users/louis/Atelier/code/yessir/studies/addition/prior-override.json#L8-L10) (Notes 1 and 3)
  - [addition/config.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/config.py#L226-L248) (`AdditionConfig.__post_init__` pool-size & `p_prior == 1.0` guards)
  - [configBuilder.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/configBuilder.ts#L810-L815), [studies.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/studies.ts#L36-L48) (`sweptSetting`)
- **Triggering scenario:** Running the fixed `HEX[:10]` control sweep proposed in Note 1 (`symbol_set = "decimal"` or `symbol_set = "hex", symbol_pool_size = 10`) alongside Note 3 (`--eval-ood-bases ""` at `p_prior = 1.0`).
- **Empirical derivation:**
  1. On a 10-symbol pool (`bases = "2,4,8,10"`), default `eval_ood_bases = "3,12"` raises `ValueError: eval_ood_bases entry 12 exceeds symbol_pool size 10` at every `p_prior`.
  2. Setting `eval_ood_bases = ""` (or `"2,4"`) across the `HEX[:10]` sweep works for `p_prior < 1.0`, **but at `p_prior = 1.0` raises `ValueError`**: `symbol_set and symbol_pool_size are unused when p_prior=1.0 and no eval_ood_bases require symbol_pool; leave symbol_set='all' and symbol_pool_size=None` ([addition/config.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/config.py#L230-L237))! Setting `eval_ood_bases = "3"` avoids the `ValueError` at `p_prior = 1.0` only by keeping an OOD split active, contradicting Note 3.
  3. Moreover, changing `eval_ood_bases` (or reverting `symbol_set = "all"` / `symbol_pool_size = None`) **only** on the `p_prior = 1.0` point causes `sweptSetting()` ([studies.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/studies.ts#L47)) to see `> 1` varying non-seed config keys and return `null`, hiding `SweepChart` on this `"kind": "sweep"` study.
- **Recommended fix:**
  - Split the 240-byte pool sweep and any `HEX[:10]` control into separate single-factor sweeps; on the 240-byte sweep keep `eval_ood_bases = "3,12"` uniform across all `p_prior in {0.0, ..., 1.0}` (or set `eval_ood_bases = ""` uniformly across all `p_prior` if OOD base evaluation is unwanted); on a `HEX[:10]` sweep use `symbol_set = "decimal", eval_ood_bases = "3"` uniformly across all `p_prior` (or relax [addition/config.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/config.py#L230-L237) when sweeping `p_prior` on a fixed `symbol_set`).

---

### `[HIGH]` H6 — Omitted `headline_metric` on 5 OOD / Wrap-Around Studies & Complete Invisibility of `eval_corruption.json` and `eval_splits.json` Diagnostics in `web/` (`Spec/Study-Note Mismatch` / `Web UI Bug`)

- **Affected studies:**
  - Missing `headline_metric`: [length-interpolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/length-interpolation.json), [carry-chain-injection.json](file:///Users/louis/Atelier/code/yessir/studies/addition/carry-chain-injection.json), [alphabet-size.json](file:///Users/louis/Atelier/code/yessir/studies/successor/alphabet-size.json), [fixed-offset-ood-alphabet-size.json](file:///Users/louis/Atelier/code/yessir/studies/successor/fixed-offset-ood-alphabet-size.json), [fixed-alphabet-size-ood-offset.json](file:///Users/louis/Atelier/code/yessir/studies/successor/fixed-alphabet-size-ood-offset.json).
  - Invisible `eval_corruption.json` / `eval_splits.json` study metrics: [output-corruption-eval.json](file:///Users/louis/Atelier/code/yessir/studies/successor/output-corruption-eval.json), [output-corruption-training.json](file:///Users/louis/Atelier/code/yessir/studies/successor/output-corruption-training.json), plus diagnostic columns on `carry-chain-injection`, `prior-override`, `step-order`, `fixed-offset-ood-alphabet-size`, and `fixed-alphabet-size-ood-offset`.
- **Locations:**
  - [studies.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/studies.ts#L102-L104) (`resolveHeadlineMetric` defaults to `"exact_match"` = `id` `exact_match`)
  - [data.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/data.ts#L86-L112), [data.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/data.ts#L209-L263) (`loadRun` never reads `eval_corruption.json`)
  - [studies/[slug]/index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L37-L67), [studies/[slug]/index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L91-L104) (study table & `EvalOverlayChart` read only flat `eval.json` keys)
- **Empirical derivation & numbers:**
  1. **Defaulting `headline_metric` to `id` `exact_match` ranks & plots the wrong split:** On `length-interpolation` (`interp_len_exact_match`), `carry-chain-injection` (`carry_chain_exact_match`), `fixed-offset-ood-alphabet-size` (`ood_alphabet_size_wrap_around_accuracy`), and `fixed-alphabet-size-ood-offset` (`ood_offset_exact_match`), omitting `headline_metric` makes `StudiesList`, `SweepChart`, `EvalOverlayChart`, and the study leaderboard sort by **in-domain** `exact_match` (`~1.00` for every converged model) instead of the held-out target split. On `alphabet-size` (`L = 3`), a **wrap-blind model** (`0%` `wrap_around_accuracy`, `100%` interior `+1` copy) achieves `exact_match = ((B - 1) / B)^3`, rising monotonically from `0.422` at `B = 4` to **`0.988`** at `B = 240`—looking like near-perfect scaling on `SweepChart` while completely failing modular wrap-around!
  2. **`eval_corruption.json` is never loaded anywhere in `web/`:** `loadRun()` reads `config.json`, `eval.json`, `eval_splits.json`, `train.jsonl`, `eval.jsonl`, and `README.md`, skipping `eval_corruption.json`. Both `output-corruption-eval` and `output-corruption-training` show **zero corruption-probe metrics** anywhere in the web UI (only clean `id` rollout `1.00`).
  3. **`eval_splits.json`-only diagnostics are absent from study views:** `addition` writes only `exact_match` and `token_accuracy` per split into flat `eval.json` ([addition/train_and_evaluate.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/train_and_evaluate.py#L225-L234)), keeping `ripple_carry_accuracy`, `carry_accuracy`, `carry_out_accuracy`, `prior_intrusion`, `address_accuracy`, and per-base slices (`id_base*`) exclusively in `eval_splits.json` (`splits` in `eval.jsonl`). Likewise, `successor` writes `ood_alphabet_size_b{B}` and `ood_offset_n{n}` exclusively to `eval_splits.json`. Because [studies/[slug]/index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L37-L67) inspects `run.evalMetrics` (`eval.json`), none of those diagnostic or per-slice metrics appears on study comparison tables.
- **Recommended fix:**
  1. Set explicit `headline_metric` on all 5 study JSONs (exact values listed in Section 4).
  2. Load `eval_corruption.json` in [data.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/data.ts) and render corruption-probe columns/panels on run and study pages; allow `studies/[slug]/index.astro` (or optional `"metrics": [...]` in study JSON) to surface `eval_splits.json` diagnostic keys (`carry_chain.ripple_carry_accuracy`, `permuted.prior_intrusion`, `ood_alphabet_size_b*`, `ood_offset_n*`).

---

## 3. Medium & Low Findings (Code, Web UI, Study Notes & Specs)

### 3.1 Python Code, Config, CLI, & TUI Findings

- **`[MEDIUM]` M1 — Python TUI multi-hop variant switching leaks stale fields across intermediate variants (`Code Bug`):**
  - *Location:* [tui.py](file:///Users/louis/Atelier/code/yessir/yessir/tui.py#L273-L295) (`ConfigEditorState._select_variant`).
  - *Mechanism:* `_select_variant` updates `self.values[s.name] = new_defaults[s.name]` only when `s.name not in self.values or (s.name in old_defaults and self.values[s.name] == old_defaults[s.name])`, **never pruning keys absent from `new_defaults`**. Verified empirically (`scratch/verify_core.py`): starting `./yessir.sh run addition` on `cls` (`embedding_mode = "token_type_pe"`, `d_position = 32`, `d_scratch = 208`) and pressing `RIGHT` 4 times (`cls -> step_fork -> step_ar -> ar -> addressed_step_ar`) crosses `ar` (where `embedding_mode` and `d_position` are not in `old_defaults`), leaving `"embedding_mode": "token_type_pe"`, `"d_position": 32`, `"d_scratch": 208` in `self.values` and building `AdditionAddressedStepArConfig(embedding_mode='token_type_pe')` (`err = None`) instead of its `nope` default (`d_scratch = 256`)! (Note: Web `switchVariantValues` at [configBuilder.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/configBuilder.ts#L1025-L1042) builds a fresh `next` object per hop and does not have this bug.)
  - *Fix:* Prune keys not in `new_defaults` on each variant switch (matching `switchVariantValues` in `configBuilder.ts`).

- **`[MEDIUM]` M2 — `SuccessorConfig` rejects explicit `symbol_pool_size` when `resample_alphabet = False` (`Code Bug` / `UX Friction`):**
  - *Location:* [successor/config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L194-L202), [configBuilder.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/configBuilder.ts#L636-L639).
  - *Mechanism:* Setting `resample_alphabet = False` while keeping `symbol_pool_size = B` (the natural paired toggle from cell 2 of [memorisation-vs-in-context.json](file:///Users/louis/Atelier/code/yessir/studies/successor/memorisation-vs-in-context.json#L5)) raises `ValueError: symbol_pool_size is unused when resample_alphabet=False; leave it as None`, forcing `symbol_pool_size` to change alongside `resample_alphabet`.

- **`[MEDIUM]` M3 — Checkpointing, `.gitignore`, `--count` query-token confounding, `rate = 1.0` OOD rollout, & `eval_seed` gaps in `successor` corruption probes (`Experimental Confounder` / `Code Bug`):**
  - *Locations:* [.gitignore](file:///Users/louis/Atelier/code/yessir/.gitignore#L1-L40), [successor/config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L162), [evaluate_corruption.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/evaluate_corruption.py#L229-L263), [evaluate_corruption.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/evaluate_corruption.py#L413-L458).
  - *Details:*
    1. `save_checkpoint` defaults to `False` ([baseline.json](file:///Users/louis/Atelier/code/yessir/studies/successor/baseline.json) does not mention `--save-checkpoint`), while [.gitignore](file:///Users/louis/Atelier/code/yessir/.gitignore) does **not** ignore `results/*/*/model.pt` (`~76.9 MB` for `cls`, `~75.9 MB` for `ar` in `float32`), risking accidental staging of binary weights.
    2. In `evaluate_corruption` ([evaluate_corruption.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/evaluate_corruption.py#L252-L254)), `--count m` samples `rng.sample(range(step_k), m)`, which mutates the immediate causal query position `step_k - 1` (`o_{k-1}` at sequence index `P - 1 + k - 1`) with probability **`m / step_k`**, confounding multi-token attention noise with direct query-token replacement (`0%` query corruption when `positions = "0"` vs `100%` at `m = step_k`).
    3. In [output-corruption-training.json](file:///Users/louis/Atelier/code/yessir/studies/successor/output-corruption-training.json#L5-L9), sweeping `output_corruption_rate` to `1.0` makes **clean** autoregressive rollout tokens (`o_0 .. o_{L-2}`) `100%` OOD under `sep` and `out_of_alphabet` (the model never saw an uncorrupted in-alphabet token at `P .. P + L - 2` during training!), and under `wrong_in_alphabet` any `r > (B - 1) / B` (`0.75` at `B = 4`) makes `P(seen == o_j)` strictly smaller than `P(seen == c)` (`0%` vs `1 / (B - 1)` at `r = 1.0`), actively anti-correlating clean rollout tokens with `o_j`.
    4. Inline `--eval-output-corruption-positions ""` normalises `"" -> None -> (0,)` ([successor/config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L291-L293), [successor/config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L540-L545)) instead of `()` (`0` corruptions), unlike standalone `evaluate_corruption --positions ""` ([evaluate_corruption.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/evaluate_corruption.py#L140-L148)).
    5. Standalone `probe_run_dir` ([evaluate_corruption.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/evaluate_corruption.py#L430)) does not reject `seed == config.seed` (`42`), allowing accidental evaluation on the exact training stream if `--seed 42` is passed.

- **`[MEDIUM]` M4 — `addition/length-interpolation` zero-preamble `B = 10` lower-band collapse & `0%` halting supervision inside `interp_len` (`Experimental Confounder`):**
  - *Locations:* [addition/config.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/config.py#L718-L723), [addition/inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/inputs.py#L510-L533).
  - *Details:*
    1. When `include_alphabet = False` with `bases = "2,4,8,10"`, `min_length = 1`, `max_length = 20`, `exclude_min_length = 9`, `exclude_max_length = 12` (explicitly permitted in [test_config.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/tests/test_config.py#L520-L530)), `sample_problem` clamps `eff_min = max(min_length, base)`. For `B = 10`, `eff_min = 10` eliminates the **entire lower training band `1..8`**, training `B = 10` strictly on `13..20` (`interp_len` on `B = 10` samples `10..12` = downward extrapolation, not interpolation; on `B = 8`, lower band shrinks to `{8}` only!).
    2. Because training samples `(L_a, L_b)` from `(L_low union L_high)^2`, `K = max(L_a, L_b)` never lands in `9..12`, so halting (`[EOS]` / `FLAG_FINISHED` at `k = K`) has **`0%` training supervision on `k in 9..11`** (`~86%-89%` of `interp_len` problems with `G = 9..12` stop at `k = 9, 10, 11`, while `k = 12` appears only via carry-less `L = 13` stopping at `k = 13` vs `L = 12` carry-out—actually `k = 12` also has `0%` training halting supervision because `L >= 13` has `K >= 13` and `L <= 8` has `K <= 9`! Every `K` in `10..12`—and `9` except `L = 8` carry-out—is an unseen halting index!).
    3. Moreover, `interp_len` draws both `L_a, L_b in G` (`G x G`), leaving mixed `(L_low x G)` / `(G x L_high)` untested.

- **`[MEDIUM]` M5 — `addition/carry-chain-injection` `50%` un-triggered foil floor & short `m in {1, 2}` chains (`Metric/Eval Caveat`):**
  - *Locations:* [addition/config.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/config.py#L519-L530), [addition/inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/inputs.py#L541-L566), [addition/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/evaluation.py#L228-L243).
  - *Verified numbers (`scratch/verify_core.py` at `eval_seed = 999`, `N = 200`):** On `carry_chain` (`L = 4..20`, `p_chain = 1.0`), `m = randint(1, max_chain)` with `50%` un-triggered foils yields **`31.74%`** analytical (`28.0%` empirical) short `m in {1, 2}` chains that create zero `ripple >= 3` steps even when triggered; only **`34.13%`** analytical (`38.5%` empirical = `77 / 200` problems, `618` total `ripple >= 3` column steps, `138-192` per base) exercise true `>= 3`-column ripple propagation, and a carry-blind (`c_in = 0`) model scores **`~50%`** on un-triggered foils! Suggest `num_eval_problems >= 1000` and tracking `ripple_carry_accuracy` (`eval_splits.json["carry_chain"]["ripple_carry_accuracy"]`) alongside `carry_chain_exact_match`.

- **`[MEDIUM]` M6 — `successor` OOD pooled wrap-around harmonic/linear skew, `n = B - 1` boundary-blind `-1` copy trap, & missing `id_b{B}` multi-size slices (`Metric/Eval Flaw`):**
  - *Locations:* [successor/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/evaluation.py#L140-L154), [successor/train_and_evaluate.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/train_and_evaluate.py#L66-L108), [successor/train_and_evaluate.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/train_and_evaluate.py#L266-L268).
  - *Details:*
    1. `_aggregate_slice_metrics` micro-averages raw `wrap_total = L * N * n / B` across slices: on `ood_alphabet_size` (`B in {7, ..., 128}`), `B = 7` contributes **`18.3x` more wrap denominators** than `B = 128`, dominating pooled `ood_alphabet_size_wrap_around_accuracy` (and at `N = 200, L = 3, n = 1`, `B = 128` has `E[W] = 4.69` wrap steps -> `P(W == 0) = 0.90%` -> `null`).
    2. On `ood_offset`, `wrap_total` scales as `n / B` (`n = 0` contributes `0` wraps; `n = B - 1` contributes `(B - 1) / B` wraps). Worse, `is_wrap = (idx + offset >= B)`: at `n = B - 1` (`-1 mod B`), **every `idx >= 1` (`s_i -> s_{i-1}`, no modular boundary crossing!) is counted as a wrap**, while the true boundary jump `idx = 0` (`s_0 -> s_{B-1}`) has `0 + B - 1 < B` (`is_wrap == False`), so a boundary-blind `-1` shift head scores **`100%` `wrap_around_accuracy`** at `n = B - 1` while failing `s_0 -> s_{B-1}` `100%` of the time!
    3. Multi-size `id` (`alphabet_sizes = "5,6,8,..."`) sets `slice_by = None` ([successor/config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L384-L391)), omitting `id_b{B}` slices (unlike `addition`, which records `id_base{B}` whenever `len(bases) > 1`).

- **`[LOW]` L1 — `SuccessorClsDataset` uses integer `self._seed + 1` instead of domain-separated `f"{self._seed}:step"` (`Code Hygiene`):**
  - *Location:* [successor/variants/cls/dataset.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/variants/cls/dataset.py#L126-L129) (`step_rng` for non-default `autoregressive_step` mode; contrast `f"{seed}:step"` in [addition/inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/inputs.py#L649)).

- **`[LOW]` L2 — `successor` `train_elapsed_sec` starts before `Transformer(...).to(device)` and `_prepare_eval_split` (`Metric Hygiene`):**
  - *Location:* [successor/train_and_evaluate.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/train_and_evaluate.py#L174-L209) (adds ~50-300 ms one-time startup/device-transfer offset vs `addition`, which pauses `train_logger` during eval-split preparation or starts just before training).

- **`[LOW]` L3 — Vertex entrypoint passes flat `config.json` path while `results/*/*/config.json` is envelope-wrapped (`Code Hygiene`):**
  - *Location:* [vertex.py](file:///Users/louis/Atelier/code/yessir/yessir/vertex.py#L152-L165) (Vertex serialises `resolved.config.to_dict()` flat for `entrypoint.sh`, which works, whereas local `results/*/*/config.json` is envelope-wrapped—reinforcing H2).

- **`[LOW]` L4 — Stale docstring in `addition/train_and_evaluate.py` (`12` vs `13` `EvalMetrics` fields) & undocumented JSONL/study fields in `yessir/spec/training.md` (`Doc Drift`):**
  - *Locations:* [addition/train_and_evaluate.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/train_and_evaluate.py#L85-L89) (says `12` fields; `EvalMetrics` has `13` including `ripple_carry_accuracy`), [yessir/spec/training.md](file:///Users/louis/Atelier/code/yessir/yessir/spec/training.md#L39-L53) (omits `train_elapsed_sec`, `headline_metric`, and per-run `note`).

---

### 3.2 Web UI (`web/`) Rendering, Charting, & Data-Loading Findings

- **`[MEDIUM]` M7 — `sweptSetting()` & `SweepChart` break on multi-condition, multi-seed, `seed-stability`, `output_corruption_type`, and `240` vs `null` sweeps (`Web UI Bug`):**
  - *Locations:* [studies.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/studies.ts#L28-L82), [charts.tsx](file:///Users/louis/Atelier/code/yessir/web/src/components/charts.tsx#L578-L619), [studies/[slug]/index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L70-L89).
  - *Verified failure modes:*
    1. **Multi-condition sweeps suppress `SweepChart`:** `minimum-depth` and `residual-scratchpad-size` declare `"kind": "sweep"` across 4 conditions (`cls` 3 modes + `ar`), where `embedding_mode`, `d_position`, `d_scratch`, and `fixed_d_model` all vary alongside `n_layers` / `d_scratch`, so `sweptSetting()` returns `null` and renders no sweep chart.
    2. **Cross-variant or multi-seed sweeps draw vertical polyline spikes & overlapping labels:** `sweptSetting` takes `Pick<RunData, "config">` (ignoring `run.variant`) and `SweepChart` draws a single `<polyline>` over ungrouped points, so `cls` + `step_fork` (`p_terminal` sweep) or multi-seed sweeps (`3-5` seeds per `x`) plot vertical spikes and stacked `.toFixed(2)` text labels at identical `x` coordinates.
    3. **`seed-stability` (`"kind": "sweep"`):** `sweptSetting` falls back to `"seed"`, plotting arbitrary nominal RNG seeds as a connected line chart sorted numerically by seed integer.
    4. **`output-corruption-training`:** Because `output_corruption_rate = 0.0` requires `output_corruption_type = "wrong_in_alphabet"`, including the `0.0` baseline in a `"sep"` or `"out_of_alphabet"` rate sweep varies 2 keys (`output_corruption_rate` and `output_corruption_type`), returning `sweptSetting = null`.
    5. **`symbol-pool-size` / `alphabet-size` (`symbol_pool_size = null` vs `240`):** `null` (`SymbolSet.ALL = 240`) formats as literal tick `"null"` (`compareSweepValues` places `null` after `240`), or varies 2 keys if mixed with `alphabet_size` on `alphabet-size`.

- **`[MEDIUM]` M8 — Web `ConfigBuilder` summary omits `effective_d_scratch`, masking the `fixed_d_model = True` trap on `residual-scratchpad-size` (`Web UI UX Trap`):**
  - *Location:* [configBuilder.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/configBuilder.ts#L706) (renders `"d_model=304 · pool=240"` without `d_scratch`, unlike Python TUI `derived_summary()` at [successor/config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/config.py#L690), which shows `d_scratch=48`). On `cls` (`token_type_nope`/`nope`) with default `fixed_d_model = True` and `d_scratch = 0`, `effective_d_scratch` is secretly **`32`** or **`48`** (`d_model = 304`) instead of **`0`** (`d_model = 272` or `256`) unless `fixed_d_model = False` is set!

- **`[MEDIUM]` M9 — `StudiesList` ignores `peakMetric`, Study pages omit `OutdatedTag` and `Variant` column, and `peak @step` is shown only on column 0 (`Web UI Bug`):**
  - *Locations:* [web/src/pages/[experiment]/index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/index.astro#L22-L31), [studies/[slug]/index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/studies/%5Bslug%5D/index.astro#L189-L318), [studies.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/studies.ts#L23-L25).
  - *Verified numbers:* On `/addition/`, `StudiesList` reads final-step `eval.json` rather than `peakMetric`, displaying **`0.44`** instead of **`0.76`** (`75.5%` peak on `robust-squid`) for `base-interpolation` and **`0.13`** (unconverged `deciding-dodo`) instead of **`0.28`** (`27.5%` peak on `capable-viper`) for `base-extrapolation`. Study detail rows also omit `OutdatedTag` (even if `README.md` starts with `OUTDATED:`), omit a `Variant` column (forcing readers to parse run notes or click into each run), and compute `peak @step` only for column 0 (`headline_metric`), contradicting [seed-stability.json](file:///Users/louis/Atelier/code/yessir/studies/addition/seed-stability.json#L10) Note 3 for all secondary OOD columns.

- **`[LOW]` L5 — `data.ts` drops top-level `dtype` from `config.json` (`Web UI Hygiene`):**
  - *Location:* [data.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/data.ts#L21-L26), [data.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/data.ts#L221-L227) (loads `device` and `git_commit_sha`, ignoring `dtype`).

- **`[LOW]` L6 — `StudiesList` displays `0 runs` instead of valid/resolved run count when `study.runs` were missing (`Web UI Hygiene`):**
  - *Location:* [web/src/pages/[experiment]/index.astro](file:///Users/louis/Atelier/code/yessir/web/src/pages/%5Bexperiment%5D/index.astro#L32) (uses `study.runs.length` before filtering missing run dirs, though all 55 current run refs resolve cleanly).

---

### 3.3 Study-Note & Spec Mathematical / Factual Corrections

- **`[MEDIUM]` M11 — `successor/minimum-depth` Note 3 & `successor/variants-comparison` Note 2 falsely state `cls` "sums" its two heads (`Spec/Study-Note Mismatch`):**
  - *Locations:* [minimum-depth.json](file:///Users/louis/Atelier/code/yessir/studies/successor/minimum-depth.json#L10), [variants-comparison.json](file:///Users/louis/Atelier/code/yessir/studies/successor/variants-comparison.json#L8), [training.py](file:///Users/louis/Atelier/code/yessir/yessir/training.py#L307).
  - *Verified in PyTorch (`scratch/verify_core.py`):* `parallel_classification_cross_entropy` divides `total_loss` by `num_targets = 2` (`0.5 * CE_symbol + 0.5 * CE_halt`, equal to `5.545177 == ln(256)` at zero logits, **not** `11.090355`). Once halting converges near `0`, `cls` training loss is **`0.5 * CE_symbol`** vs `ar`'s **`(L / (L + 1)) * CE_symbol`** (`0.75 * CE_symbol` at `L = 3`)—making `cls` sit *lower*, not higher, than `ar` on overlaid loss curves and scaling symbol gradients by `0.5` relative to `max_grad_norm = 1.0`.

- **`[MEDIUM]` M12 — `successor/memorisation-vs-in-context` Note 1 misstates 1-layer NoPE failure threshold as `L >= 3` instead of `L >= 2` (`Spec/Study-Note Mismatch`):**
  - *Location:* [memorisation-vs-in-context.json](file:///Users/louis/Atelier/code/yessir/studies/successor/memorisation-vs-in-context.json#L7).
  - *Verified analytically & in PyTorch (`1`-layer `Transformer` on `[s_0..s_3, SEP, x_0, x_1, SEP]`):* At query `k = 0` (the second `[SEP]` at index `B + 3`), `position_ids` are disabled in `token_type_nope`, `nope`, and `ar`, and `x_0, x_1` share identical `TYPE_OPERAND` vectors without masking each other under causal attention. Consequently, layer-1 attention over `{x_0, x_1}` is **strictly permutation-invariant** (`max |logits(a, b) - logits(b, a)| = 1.19e-7` float32 rounding in PyTorch!). Whenever `x_0 != x_1` (`B * (B - 1)` ordered pairs), `(x_0, x_1)` and `(x_1, x_0)` produce identical `o_0` predictions, capping `L = 2` exact match at **`(B + 1) / (2 * B)`** (`62.5%` at `B = 4`, `55.0%` at `B = 10`). Only `L = 1` is 1-layer solvable without `position_ids`.

- **`[MEDIUM]` M13 — `addition/prior-override` Note 1 multi-base canonical probability (`91.3%` / `86.1%`, not `>96%`) & Note 2 `addressed_ar` error-budget discrepancy (`Spec/Study-Note Mismatch`):**
  - *Locations:* [prior-override.json](file:///Users/louis/Atelier/code/yessir/studies/addition/prior-override.json#L8-L9), [addition/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/evaluation.py#L145-L176).
  - *Verified (`scratch/verify_core.py`):*
    1. Note 1's `>96%` figure (`0.5 / (0.5 + 0.5 * 9/240) = 96.39%`) holds only in single-base `B = 10`. Under default uniform `bases = "2,4,8,10"` at `p_prior = 0.5`, prior draws on `B in {2, 4, 8}` **never** assign `'8'` or `'9'`, whereas non-prior draws pick `'8'` or `'9'` at rate `B / 240`, lowering `P(canonical | glyph '8' or '9' in alphabet)` to **`91.29%`** (`86.07%` per operand occurrence when weighted by `L / B` usage; `'4'..'7'` is `95.63%`).
    2. Note 2 states random uniform in-alphabet errors land in `prior_intrusion` at rate `1 / (B - 1)` while `procedural_error` collects the remaining `(B - 2) / (B - 1)`. That holds for sum digits across all variants, **but in `addressed_ar`** ([addition/evaluation.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/evaluation.py#L155-L161)), a canonical wrong address digit goes to `PRIOR_INTRUSION` (`1 / (B - 1)`) whereas the other `B - 2` wrong in-alphabet address digits go to **`SYNTAX_MALFORMATION`** (excluded from `prior_intrusion + procedural_error`!).

- **`[MEDIUM]` M14 — Address-tuple & overflow inaccuracies in `base-interpolation` Note 3, `addressed_ar.md`, & `length-extrapolation` Note 2 + run notes (`Spec/Study-Note Mismatch`):**
  - *Locations:* [base-interpolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/base-interpolation.json#L10), [addressed_ar.md](file:///Users/louis/Atelier/code/yessir/experiments/addition/spec/variants/addressed_ar.md#L26), [length-extrapolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/length-extrapolation.json#L9), [length-extrapolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/length-extrapolation.json#L15-L21).
  - *Verified (`scratch/verify_core.py`):*
    1. In `ood_base3` (`L = 1..20`) after training on `bases = "2,4,8,10"` (`k <= 20`), **`k = 14`** (`addr_3(14) = (s_2, s_1, s_1)`, since `(2, 1, 1)_4 = 22 > 20`) is **also** an unseen 3-digit tuple alongside `k = 15..20`! Across `L_a, L_b in 1..20`, `49.5%` empirical (`~53.0%` analytical) of problems reach `K >= 14`, and `~45.9%` reach `K >= 15` (vs Note 3's `~44%` = `1 - (15/20)^2 = 43.75%`, which ignores `L = 15` carry-outs).
    2. In [length-extrapolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/length-extrapolation.json#L9) Note 2:
       - Calling `k = max_length` (`20`) overflow-only *"across B = 2, 4, and 10 (not just B = 10)"* is imprecise: the **full tuple `addr_B(20)` is overflow-only in EVERY base `B >= 2`** (including `B = 8`, where `20 = (s_4, s_2)` occurs only on carry-out!). What `{2, 4, 10}` share (at `max_length = 20`) is that a **per-slot digit marginal** is overflow-only (`pos 4 = s_1` in `B = 2`, `pos 2 = s_1` in `B = 4`, `pos 1 = s_2` in `B = 10`), whereas in `B = 8` both `pos 0 = s_4` (`k = 4, 12`) and `pos 1 = s_2` (`k = 16..19`) appear on non-overflow steps; and `B = 10` delays its first completely unseen MSD (`s_3`) to `k = 30` vs `k = 24` in `B = 8` (`k = 32` in `B = 2`).
       - Claiming `B = 20` avoids this boundary on `20..39` is also inaccurate: `k = 20` (`(s_0, s_1)`) is still overflow-only in `B = 20`, and `20..39` all have MSD `s_1` (`2` digits), never crossing a width or unseen-MSD boundary until `k = 40` (`(s_0, s_2)`).
       - Run notes on lines 15 and 20 say `"trained on 0..20"` instead of `"1..20"` (lengths) or `"0..19"` (non-overflow column indices; `k = 20` is overflow-only).

- **`[MEDIUM]` M15 — Combinatorial overlap & wrap-sample calculations in `successor/symbol-pool-size` Note 2 & `successor/alphabet-size` Note 3 (`Spec/Study-Note Mismatch`):**
  - *Locations:* [symbol-pool-size.json](file:///Users/louis/Atelier/code/yessir/studies/successor/symbol-pool-size.json#L8), [alphabet-size.json](file:///Users/louis/Atelier/code/yessir/studies/successor/alphabet-size.json#L9).
  - *Verified (`scratch/verify_core.py`):*
    1. `symbol-pool-size` Note 2 says *"at large B (128, 240)"*—a copy-over from `alphabet-size` (at `B = 240`, `symbol_pool_size` has only a single valid value `240`, so no pool-size sweep is possible!). And at `B = 4, pool = 4`, increasing `x_length` from `3` (`1,536` problems) to `8` (`4! * 4^8 = 1,572,864` problems) still gives **`18.4%`** train/eval overlap at `max_steps = 5,000` (`320k` draws) and **`86.9%`** overlap at `max_steps = 50,000` (`3.2M` draws); `x_length >= 10` (`25.2M` problems -> `1.3%` overlap at `5k` steps) is needed to keep overlap negligible.
    2. `alphabet-size` Note 3 recommends `num_eval_problems >= 1000` at `B in {128, 240}`, which at default `L = 3` yields only **`E[W] = 12.5`** wrap transitions at `B = 240` (`8%` quantisation step, `+/- 14%` binomial 95% half-width)—both `x_length >= 8` **and** `num_eval_problems >= 2000` (`E[W] = 66.7`) are needed. Conversely, at `B = 2` with `symbol_pool_size = 32` (`32 * 31 = 992` ordered alphabets), `L = 3` gives only `7,936` problems (`99.97%` train/eval overlap after `1,000` steps at `batch_size = 64`), and `L = 8` gives `253,952` problems (`22.3%` overlap at `1,000` steps, `91.9%` at `5,000` steps)—so `B = 2` requires either `symbol_set = "all"` (`57,360` alphabets) or `x_length >= 12`!

- **`[MEDIUM]` M16 — `successor/residual-scratchpad-size` `cls` untied-head access to unused byte dims `240..255` (`14-26` free coordinates at `d_scratch = 0`) (`Experimental Confounder`):**
  - *Locations:* [residual-scratchpad-size.json](file:///Users/louis/Atelier/code/yessir/studies/successor/residual-scratchpad-size.json#L5-L9), [heads.py](file:///Users/louis/Atelier/code/yessir/yessir/heads.py#L42-L83), [vocab.py](file:///Users/louis/Atelier/code/yessir/yessir/vocab.py#L21-L55).
  - *Details:* Even with `fixed_d_model = False` and `d_scratch = 0`, `TransformerBlock` attention/FFN projections write into all `d_model` coordinates, including the `14` unused special-token slots (`242..255`, since `successor` uses only `PAD = 240` and `SEP = 241`) and `12` unused `token_type` slots (`260..271`)! In `ar`, `SubspaceLMHead` ties `0..255` directly to output logits (so writing large scratch values into `242..255` risks argmax special-token emission), whereas `cls`'s untied `ParallelClassificationHead` (`d_model -> 256`) can freely read/write those `14` (`nope`, `d_model = 256`) or `26` (`token_type_nope`, `d_model = 272`) zero-input coordinates as unconstrained residual scratchpad! This architectural asymmetry explains any apparent `d_scratch = 0` advantage of `cls` over `ar` and should be stated explicitly in the study notes.

- **`[LOW]` L7 — `addition/seed-stability` Note 1 cites unreviewed `"Prototype runs"` on the public web study page (`House-Style / Repo-Rule Drift`):**
  - *Location:* [seed-stability.json](file:///Users/louis/Atelier/code/yessir/studies/addition/seed-stability.json#L8) (rendered verbatim on `/addition/studies/seed-stability/`; `.prototypes/` results are internal leads, not public findings).

- **`[LOW]` L8 — `successor/minimum-depth` Note 2 omits `cls` `ParallelClassificationHead` parameter offset (`+262,656` params, `+7.6%` at `n_layers = 1`) (`Study-Note Precision`):**
  - *Location:* [minimum-depth.json](file:///Users/louis/Atelier/code/yessir/studies/successor/minimum-depth.json#L9) (`n_layers = 1` `ar` has `3,163,648` params vs `cls` `3,426,304` params = `+8.30%` relative increase).

- **`[LOW]` L9 — `addition/step-order` omits explicit `use_query_tokens` and `include_alphabet` pairing instructions (`Study-Note Precision`):**
  - *Location:* [step-order.json](file:///Users/louis/Atelier/code/yessir/studies/addition/step-order.json#L5-L10) (`use_query_tokens = True` alters intra-step attention distance and doubles supervised `tokens_seen` in `ar` / `addressed_ar`; must be held constant or crossed explicitly).

---

## 4. Per-Study Pre-Run / In-Progress Checklists & Note Refinements

### 4.1 Populated `addition` Studies (`status = "in_progress"`)

#### 1. [addition/in-domain](file:///Users/louis/Atelier/code/yessir/studies/addition/in-domain.json) (`BLOCKED` for appending `HEAD` runs)
- **Cross-refs:** H1, H2, H3, H4, M9.
- **Required actions before extending:**
  1. Do not append `fb90444+` runs directly to the `3a69456..ff075f9` table without either tagging the 14 existing runs `OUTDATED:` in `results/addition/*/README.md` or splitting historical vs `HEAD` studies (H1).
  2. Fix `parse_config_cli`, `tui.py`, and `configBuilder.ts` to unwrap saved `config.json` envelopes and ignore retired `"all_steps": false` (H2).
  3. **Exact Note 1 rewrite:** Correct `cls` from *"Full-trace variants (`cls`, `ar`, `addressed_ar`)"* to **single-step** (`cls`, `step_fork`, `step_ar`, `addressed_step_ar` each supervise `1` column = `3` targets/problem = `768` targets/step at `batch_size = 256`; only `ar` and `addressed_ar` supervise all `K + 1` columns, `~13.9` columns/problem), explain `tokens_seen` query/address supervision (`capable-viper` `1.97x` `fond-albacore`), and add a hardware note disclosing `NVIDIA_TESLA_A100` (`3a69456`/`add1fb0`) vs `NVIDIA_L4` (`ff075f9`, `2.7x-3.3x` slower wall-clock) (H3).
  4. Match `max_steps` (`200k` vs `100k`) across paired PE/NoPE runs (`wondrous-kodiak` `100k` vs `rational-grub` `200k`; `adjusted-heron` `100k` vs `robust-squid` `200k`) and note unconverged `fluent-duckling` (`74.5%` ID EM) and `deciding-dodo` (`81.0%` ID EM) (H4).

#### 2. [addition/base-interpolation](file:///Users/louis/Atelier/code/yessir/studies/addition/base-interpolation.json) (`BLOCKED` for appending `HEAD` runs)
- **Cross-refs:** H1, H2, H3, H4, M9, M14.
- **Required actions before extending:**
  1. Separate pre-`HEAD` (`3a69456..ff075f9`) runs from `HEAD` (`fb90444+`) runs (H1) and fix `"all_steps": false` handling (H2).
  2. **Note & run-note refinements:**
     - Relabel `adjusted-heron` (`max_steps = 100k`, `eval_every = 5k`) so it is **not** called a *"Matched PE baseline for robust-squid"* (`max_steps = 200k`, `eval_every = 10k`, `3.43x` higher LR at step `80k`), or run a `200k`-step `step_ar (token_type_pe)` baseline (H4).
     - Flag `enough-orca` (`min_length = 12`, `seed = 83624`) explicitly as non-comparable on `ood_base3` because `eval_splits()` restricted its `ood_base3` test set to `L = 12..20` (`100%` 3-digit base-3 addresses) with `3.08x` more training tokens than `solid-anchovy` (H4).
     - Flag `fluent-duckling` (`74.5%` ID EM) and `deciding-dodo` (`81.0%` ID EM) as unconverged in-domain at `200k` steps (H4).
     - Update Note 3 (and [addressed_ar.md](file:///Users/louis/Atelier/code/yessir/experiments/addition/spec/variants/addressed_ar.md#L26)) to include **`k = 14`** (`(s_2, s_1, s_1)`) alongside `k = 15..20` as an unseen 3-digit tuple (`~50%-53%` of `L = 1..20` problems reach `K >= 14`; `~46%` reach `K >= 15`) (M14).

#### 3. [addition/base-extrapolation](file:///Users/louis/Atelier/code/yessir/studies/addition/base-extrapolation.json) (`BLOCKED` for appending `HEAD` runs)
- **Cross-refs:** H1, H2, H3, H4, M9.
- **Required actions before extending:**
  1. Separate pre-`HEAD` runs from `HEAD` runs (H1) and fix `"all_steps": false` handling (H2).
  2. **Note & run-note refinements:**
     - Revise `deciding-dodo`'s run note (*"minimal overtraining decay"*): at `200k` steps its `id` EM is only **`81.0%`** (`id_base10 = 61.2%`) and still climbing pre-convergence, so its `12.5%` final `ood_base12` EM reflects incomplete training rather than post-grokking retention (H4).
     - Revise Note 4 (`min_length >= max(eval_ood_bases)`): warn that raising `min_length` to `12` shifts `id`, `ood_base3`, and `ood_base12` evaluation splits to `L = 12..20` (affecting `enough-orca` and `stunning-platypus`), and clarify that `AdditionConfig` only requires `max_length >= max(eval_ood_bases)` (`20 >= 12`), so `min_length = 1` works for zero-preamble (`include_alphabet = False`) runs (`sample_problem` clamps `eff_min = max(1, B) = 12` on `ood_base12` while leaving `id` at `max(1, B)`)—or hold `min_length = 12` across *both* `include_alphabet = True` and `False` strictly within a dedicated `L = 12..20` sub-study (H4).

#### 4. [addition/length-extrapolation](file:///Users/louis/Atelier/code/yessir/studies/addition/length-extrapolation.json) (`BLOCKED` for appending `HEAD` runs)
- **Cross-refs:** H1, H2, H3, H4, M9, M14.
- **Required actions before extending:**
  1. Separate pre-`HEAD` runs from `HEAD` runs (H1) and fix `"all_steps": false` handling (H2).
  2. **Note & run-note refinements:**
     - Fix run notes on `solid-anchovy` and `enough-orca` (`"trained on 0..20"` -> `"trained on lengths 1..20"` / `"12..20"`, non-overflow columns `0..19` with `k = 20` seen on carry-out only) and flag `enough-orca`'s `min_length = 12` (`3.08x` tokens, `L = 12..20` ID split) (H4, M14).
     - Rewrite Note 2 to distinguish (a) the full tuple `addr_B(20)`, which is overflow-only in **every** base `B >= 2` (including `B = 8` `(s_4, s_2)`), from (b) per-slot marginal digits that are overflow-only at `max_length = 20` (`B in {2, 4, 10}` vs `B = 8`), and clarify that `B = 20` keeps `20..39` inside 2-digit MSD `s_1` (`k = 20` `(s_0, s_1)` is still overflow-only, and no width/MSD transition occurs until `k = 40`) (M14).

---

### 4.2 Draft `addition` Studies (`status = "draft"`, `runs = []`)

#### 5. [addition/prior-override](file:///Users/louis/Atelier/code/yessir/studies/addition/prior-override.json) (`BLOCKED` until Notes 1 & 3 / config conflict resolved)
- **Cross-refs:** H5, H6, M7, M13.
- **Pre-run checklist & JSON refinements:**
  1. Separate the 240-byte pool sweep (`symbol_set = "all"`, `symbol_pool_size = None`) from any `HEX[:10]` control (`symbol_set = "decimal"`, `eval_ood_bases = "3"`) into distinct sweeps so `sweptSetting()` detects `"p_prior"` cleanly, and keep `eval_ood_bases` identical across **all** `p_prior` points including `1.0` to avoid `AdditionConfig`'s `ValueError` at `p_prior = 1.0` (H5).
  2. Set `"headline_metric": "permuted_exact_match"` (currently present and correct!) and surface `permuted` `prior_intrusion` from `eval_splits.json` in `web/` (H6).
  3. Update Note 1 (`>96%` holds only in single-base `B = 10`; under `bases = "2,4,8,10"` `'8'..'9'` are canonical `91.3%` per alphabet / `86.1%` per operand token at `p_prior = 0.5`) and Note 2 (note that in `addressed_ar`, non-canonical wrong addresses route to `SYNTAX_MALFORMATION` rather than `procedural_error`) (M13).
  4. Hold `max_steps`, `eval_every`, `eval_seed = 999`, and `>= 3` training seeds constant across all `p_prior` values.

#### 6. [addition/length-interpolation](file:///Users/louis/Atelier/code/yessir/studies/addition/length-interpolation.json) (`READY WITH CAVEATS`)
- **Cross-refs:** H6, M4, M7, M9.
- **Pre-run checklist & JSON refinements:**
  1. Add `"headline_metric": "interp_len_exact_match"` to [length-interpolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/length-interpolation.json) (H6).
  2. For zero-preamble (`include_alphabet = False`) runs on `bases = "2,4,8,10"`, **do not** use `exclude_min_length = 9, exclude_max_length = 12` with `min_length = 1` (which wipes out `100%` of the lower training band on `B = 10` since `eff_min = 10`!): shift the interior gap above `max(bases)` (e.g. `exclude_min_length = 13, exclude_max_length = 16` with `max_length = 24`, giving `B = 10` lower band `10..12` and upper band `17..24`) and use that same gap across all compared variants (M4).
  3. Note in [length-interpolation.json](file:///Users/louis/Atelier/code/yessir/studies/addition/length-interpolation.json) that `interp_len` tests `G x G` where halting indices `K in G` have `0%` direct `[EOS]`/`FLAG_FINISHED` supervision during training (only `L_low` carry-out reaches `exclude_min_length`), testing true halting interpolation alongside column-position interpolation (M4).

#### 7. [addition/carry-chain-injection](file:///Users/louis/Atelier/code/yessir/studies/addition/carry-chain-injection.json) (`READY WITH CAVEATS`)
- **Cross-refs:** H6, M5, M7.
- **Pre-run checklist & JSON refinements:**
  1. Add `"headline_metric": "carry_chain_exact_match"` to [carry-chain-injection.json](file:///Users/louis/Atelier/code/yessir/studies/addition/carry-chain-injection.json) and expose `eval_splits.json["carry_chain"]["ripple_carry_accuracy"]` in `web/` (H6).
  2. Pass `--eval-carry-chain` (`eval_carry_chain = True`), hold `eval_p_chain` (`0.25`) and `eval_seed` (`999`) constant across `p_chain in {0.0, 0.1, 0.25, 0.5, 0.75}`, and set `num_eval_problems >= 1000` (`~3,090` `ripple >= 3` steps instead of `618` at `N = 200`) (M5).
  3. Document in Note 1/2 that `carry_chain` (`L = 4..20, p_chain = 1.0`) includes `50%` un-triggered `B - 1` foils (giving a carry-blind model a `~50%` floor) and `~31.7%` short `m in {1, 2}` chains (`~34.1%` triggered `m >= 3` ripples) (M5).

#### 8. [addition/seed-stability](file:///Users/louis/Atelier/code/yessir/studies/addition/seed-stability.json) (`READY WITH CAVEATS`)
- **Cross-refs:** M7, M9, L7.
- **Pre-run checklist & JSON refinements:**
  1. Change `"kind": "sweep"` to `"kind": "comparison"` (or update `SweepChart` to render categorical/dot-strip points when `sweptKey === "seed"`) so nominal RNG seed IDs are not connected as a continuous trend line (M7).
  2. Set explicit fine-grained `eval_every` (e.g. `2500` or `5000`), hold `max_steps` (`200_000`) and `eval_seed = 999` fixed across `>= 5` seeds per variant, and avoid `seed = 999` (`ValueError`).
  3. Remove the `"Prototype runs"` reference from Note 1 (L7) and update `studies/[slug]/index.astro` so `peak @step` is rendered on OOD columns (`ood_base3_exact_match`, `ood_base12_exact_match`, `extrap_len_exact_match`) as promised in Note 3 (M9).

#### 9. [addition/step-order](file:///Users/louis/Atelier/code/yessir/studies/addition/step-order.json) (`READY WITH CAVEATS`)
- **Cross-refs:** H6, M1, M9, L9.
- **Pre-run checklist & JSON refinements:**
  1. Launch via explicit CLI flags (`--step-order sum_first` vs `--step-order carry_first`) rather than multi-hop TUI variant cycling until M1 is fixed (M1).
  2. Hold `use_query_tokens` (`False` by default, or cross `False`/`True` explicitly as a 2x2 sub-grid), `include_alphabet` (`True`), `max_steps` (`200_000`), `eval_every`, and `>= 3` matched seeds identical across `sum_first` and `carry_first` within each of the 4 autoregressive variants (`step_ar`, `ar`, `addressed_step_ar`, `addressed_ar`) (L9).
  3. Surface `Variant` and `eval_splits.json` carry diagnostics (`carry_accuracy`, `carry_out_accuracy`, `ripple_carry_accuracy`) on the study comparison table (H6, M9).

---

### 4.3 Draft `successor` Studies (`status = "draft"`, `runs = []`)

#### 10. [successor/baseline](file:///Users/louis/Atelier/code/yessir/studies/successor/baseline.json) (`READY WITH CAVEATS`)
- **Cross-refs:** M3.
- **Pre-run checklist & JSON refinements:**
  1. Add `results/*/*/model.pt` to [.gitignore](file:///Users/louis/Atelier/code/yessir/.gitignore) before running with `--save-checkpoint` (`~76-77 MB` per checkpoint) (M3).
  2. Pass `--save-checkpoint` explicitly if the baseline runs will be reused as clean (`output_corruption_rate = 0`) checkpoints for `output-corruption-eval` (and note in `baseline.json` that default `max_steps = 1000`, `B = 4`, `L = 3` suffices for `token_type_pe` smoke verification, whereas `cls (nope)` and `ar` on the 240-byte pool typically require larger `max_steps`, e.g. `3000-5000`, to converge reliably across seeds).

#### 11. [successor/variants-comparison](file:///Users/louis/Atelier/code/yessir/studies/successor/variants-comparison.json) (`READY WITH CAVEATS`)
- **Cross-refs:** H3, M11, L2.
- **Pre-run checklist & JSON refinements:**
  1. Surface `train_elapsed_sec` in `web/` before publishing wall-clock comparisons from the web table (H3), and execute all 4 conditions on **identical hardware and `dtype`** (`float32` vs `bfloat16`).
  2. Fix Note 2 in [variants-comparison.json](file:///Users/louis/Atelier/code/yessir/studies/successor/variants-comparison.json#L8): replace *"sums its two heads (`symbol` + `halt`)"* with *"averages its two heads (`0.5 * CE_symbol + 0.5 * CE_halt`, `nats / target`) vs `ar`'s `((L / (L + 1)) * CE_symbol + (1 / (L + 1)) * CE_EOS)`"*, and note `ar`'s parameter-free tied `SubspaceLMHead` vs `cls`'s `+262,656` untied head parameters (M11).
  3. Pin **`max_steps`** (identical cosine LR decay horizon across all 4 conditions!), fine-grained `eval_every` (e.g. `50`), `x_length` (`L >= 6` on `240`-byte pool so universe `>> max_steps * batch_size`), `>= 3` training seeds, and an explicit convergence threshold (e.g. first checkpoint reaching `id` `exact_match >= 0.99`, recording both `step` and `train_elapsed_sec` at that checkpoint).

#### 12. [successor/minimum-depth](file:///Users/louis/Atelier/code/yessir/studies/successor/minimum-depth.json) (`READY WITH CAVEATS`)
- **Cross-refs:** M7, M11, L8.
- **Pre-run checklist & JSON refinements:**
  1. Either change `"kind": "sweep"` to `"kind": "comparison"` or enhance `SweepChart` to group multi-series lines by `(variant, embedding_mode)` across `n_layers in {1, 2, 3, 4, 6}` (currently `sweptSetting()` returns `null` across all 4 conditions combined) (M7).
  2. Fix Note 3 in [minimum-depth.json](file:///Users/louis/Atelier/code/yessir/studies/successor/minimum-depth.json#L10): `cls` **averages** its two heads (`0.5 * CE_symbol + 0.5 * CE_halt`), it does not sum them (M11); and note in Note 2 that `cls` carries `+262,656` head parameters (`+8.3%` at `n_layers = 1`) (L8).
  3. Use `x_length >= 4` (ideally `6` or `8`) with generous `max_steps` (e.g. `10_000+` so 2-layer NoPE induction circuits are not falsely declared incapable due to undertraining) and `>= 3` seeds per `(mode, n_layers)` cell.

#### 13. [successor/residual-scratchpad-size](file:///Users/louis/Atelier/code/yessir/studies/successor/residual-scratchpad-size.json) (`READY WITH CAVEATS`)
- **Cross-refs:** M7, M8, M16.
- **Pre-run checklist & JSON refinements:**
  1. **Critical config control:** On `cls` (`token_type_nope` and `nope`), **always pass `--no-fixed-d-model` (`fixed_d_model = False`)** when sweeping `d_scratch in {0, 16, 32, 64, 128, 256}` so `effective_d_scratch == d_scratch` (leaving `fixed_d_model = True` silently adds `+32` or `+48` dims at `d_scratch = 0`!), and choose `n_heads = 8` (divides `256 + d_scratch` and `272 + d_scratch` cleanly for all `d_scratch in {0, 16, 32, 64, 128, 256}`) (M8).
  2. Add `effective_d_scratch` to Web `ConfigBuilder`'s validation summary (M8), and fix multi-condition `SweepChart` suppression (M7).
  3. Document in [residual-scratchpad-size.json](file:///Users/louis/Atelier/code/yessir/studies/successor/residual-scratchpad-size.json) that at `d_scratch = 0`, `cls`'s untied `ParallelClassificationHead` can still repurpose the `14` unused special-token dims (`242..255`) and `12` unused `token_type` dims (`260..271`) as unconstrained scratchpad, unlike `ar`'s logit-tied `SubspaceLMHead` (M16).

#### 14. [successor/memorisation-vs-in-context](file:///Users/louis/Atelier/code/yessir/studies/successor/memorisation-vs-in-context.json) (`READY WITH CAVEATS`)
- **Cross-refs:** M2, M12.
- **Pre-run checklist & JSON refinements:**
  1. **Fix Note 1 in [memorisation-vs-in-context.json](file:///Users/louis/Atelier/code/yessir/studies/successor/memorisation-vs-in-context.json#L7):** Change `"at L >= 3"` to **`"at L >= 2"`**—a 1-layer model without `position_ids` (`token_type_nope`, `nope`, `ar`) is strictly permutation-invariant over `(x_0, x_1)` at query `k = 0`, capping `L = 2` exact match at `(B + 1) / (2 * B)` (`62.5%` at `B = 4`, `55.0%` at `B = 10`)! Only `L = 1` is 1-layer solvable without `position_ids` (M12).
  2. When running cell 1 (`resample_alphabet = False`), leave `symbol_pool_size = None` (`--symbol-pool-size none`, which slices the first `B` symbols of `symbol_set`) to avoid M2's `ValueError`; for cell 2 (`resample_alphabet = True` over the exact same `B` symbols), set `symbol_pool_size = B` on the same `symbol_set` (e.g. `symbol_set = "decimal", alphabet_size = 8` -> cell 1: `resample_alphabet = False, symbol_pool_size = None`; cell 2: `resample_alphabet = True, symbol_pool_size = 8`; cell 3: `resample_alphabet = True, symbol_set = "all", symbol_pool_size = None`), and choose `B, L` large enough (`B = 8, L = 8` -> `8^8 = 16.8M` `x` strings) that cell 1 learns the fixed-alphabet rule rather than memorising whole `(alphabet, x)` sequences.

#### 15. [successor/symbol-pool-size](file:///Users/louis/Atelier/code/yessir/studies/successor/symbol-pool-size.json) (`READY WITH CAVEATS`)
- **Cross-refs:** M7, M15.
- **Pre-run checklist & JSON refinements:**
  1. **Fix Note 2 in [symbol-pool-size.json](file:///Users/louis/Atelier/code/yessir/studies/successor/symbol-pool-size.json#L8):** Delete the copy-over phrase `"and at large B (128, 240), increase num_eval_problems (>= 1000) so wrap_around_accuracy has enough boundary transitions"` (`B` is fixed at e.g. `4` across the pool sweep, and `B = 240` cannot sweep `symbol_pool_size`!), and recommend **`x_length >= 10`** (or `B >= 6, x_length >= 8` -> `6! * 6^8 = 1.21e9` problems) rather than `x_length = 8` at `B = pool = 4` (`18.4%-86.9%` train/eval overlap for `5k..50k` steps) (M15).
  2. Pass explicit `--symbol-pool-size 240` (rather than `none` / `null`) for the `240` endpoint so `SweepChart` renders tick `"240"` instead of `"null"` (M7).

#### 16. [successor/alphabet-size](file:///Users/louis/Atelier/code/yessir/studies/successor/alphabet-size.json) (`READY WITH CAVEATS`)
- **Cross-refs:** H6, M7, M15.
- **Pre-run checklist & JSON refinements:**
  1. Add `"headline_metric": "wrap_around_accuracy"` to [alphabet-size.json](file:///Users/louis/Atelier/code/yessir/studies/successor/alphabet-size.json) so `SweepChart` and `StudiesList` do not reward a wrap-blind `+1` copy model (`98.8%` `exact_match` at `B = 240, L = 3` with `0%` wrap-around!) (H6).
  2. Keep `symbol_set = "all", symbol_pool_size = None` fixed across **all** `alphabet_size in {2, 4, 8, 16, 32, 64, 128, 240}` (changing `symbol_pool_size` only at `B <= 32` would break `sweptSetting()` and shrink `B = 2, pool = 32, L = 3` to `7,936` problems = `99.97%` overlap!), and set **`x_length >= 8`** + **`num_eval_problems >= 2000`** across the sweep (`E[W] = 66.7` wrap steps even at `B = 240`, and `240 * 239 * 2^8 = 14.7M` problems at `B = 2`) (M7, M15).

#### 17. [successor/within-batch-diversity](file:///Users/louis/Atelier/code/yessir/studies/successor/within-batch-diversity.json) (`READY WITH CAVEATS`)
- **Cross-refs:** M7, M9.
- **Pre-run checklist & JSON refinements:**
  1. Note 1's verification that `batch_size = 64, grad_accum_steps = 64` runs `micro_batch_size = 1` (single problem per forward pass) while keeping effective optimiser step `64` and `tokens_seen` identical is **verified exact** ([training.py](file:///Users/louis/Atelier/code/yessir/yessir/training.py#L368-L418)). Note that `grad_accum_steps = 64` executes `64x` sequential Python/CUDA micro-steps per optimiser step (`~15x-40x` slower wall-clock), so run on CPU/GPU accordingly and compare **steps / problems to convergence** rather than raw wall-clock time.
  2. Hold `max_steps`, `eval_every`, `x_length` (`>= 6`), `alphabet_sizes` (test both fixed `B` and multi-size e.g. `alphabet_sizes = "4,6,8,12"`, where padding-induced length diversity also enters multi-example micro-batches), and `>= 3` seeds constant across `grad_accum_steps in {1, 4, 16, 64}`.

#### 18. [successor/fixed-offset-ood-alphabet-size](file:///Users/louis/Atelier/code/yessir/studies/successor/fixed-offset-ood-alphabet-size.json) (`READY WITH CAVEATS`)
- **Cross-refs:** H6, M6.
- **Pre-run checklist & JSON refinements:**
  1. Add `"headline_metric": "ood_alphabet_size_wrap_around_accuracy"` (or `"ood_alphabet_size_exact_match"` alongside surfaced wrap columns) to [fixed-offset-ood-alphabet-size.json](file:///Users/louis/Atelier/code/yessir/studies/successor/fixed-offset-ood-alphabet-size.json) and surface per-size `ood_alphabet_size_b{B}` slices from `eval_splits.json` on the study page (H6).
  2. Set `x_length >= 8` and `num_eval_problems >= 1000` per slice so large held-out `B` (`64`, `128`) have `>= 60` wrap transitions (`E[W] = 62.5` at `B = 128, L = 8, N = 1000, n = 1`), and note in the study description that pooled `ood_alphabet_size_wrap_around_accuracy` weights sizes by `1 / B` (so per-size `ood_alphabet_size_b{B}` wrap accuracy is the primary diagnostic at large `B`) (M6).

#### 19. [successor/fixed-alphabet-size-ood-offset](file:///Users/louis/Atelier/code/yessir/studies/successor/fixed-alphabet-size-ood-offset.json) (`READY WITH CAVEATS`)
- **Cross-refs:** H6, M6.
- **Pre-run checklist & JSON refinements:**
  1. Add `"headline_metric": "ood_offset_exact_match"` to [fixed-alphabet-size-ood-offset.json](file:///Users/louis/Atelier/code/yessir/studies/successor/fixed-alphabet-size-ood-offset.json) and surface per-offset `ood_offset_n{n}` slices from `eval_splits.json` on the study page (H6).
  2. Document in Note 3 that pooled `ood_offset_wrap_around_accuracy` weights offsets by `n / B` (`n = 0` has `wrap_around_accuracy = null`), and at `n = B - 1` (`-1 mod B`) `idx + (B - 1) >= B` scores `idx >= 1` (`s_i -> s_{i-1}`) rather than the `s_0 -> s_{B-1}` boundary—so **`ood_offset_exact_match`** (and per-offset `ood_offset_n{n}.exact_match`) must be primary over `wrap_around_accuracy` for large offsets (M6).

#### 20. [successor/output-corruption-eval](file:///Users/louis/Atelier/code/yessir/studies/successor/output-corruption-eval.json) (`READY WITH CAVEATS`)
- **Cross-refs:** H6, M3.
- **Pre-run checklist & JSON refinements:**
  1. Load and render `eval_corruption.json` in `web/` (or analyse `eval_corruption.json` / standalone CLI JSON outputs directly until `web/` support lands) (H6).
  2. Ensure source checkpoints are trained with `--save-checkpoint` (`x_length >= 8` so `0 .. step_k - 1` spans distinct non-query prefix positions `0 .. k - 2` vs query position `k - 1`!).
  3. **Critical probe design control:** Separate **non-query prefix corruption** (`--positions "0"`, `"0,1"`, `"0,1,2"` while keeping `step_k - 1` clean!) from **query-position corruption** (`--positions "{step_k - 1}"`), rather than relying solely on `--count m` (which corrupts the immediate query token `o_{k-1}` with probability `m / step_k`, confounding cumulative attention noise with missing `o_{k-1}`) (M3). And never pass `--seed 42` (`== config.seed`) to standalone `evaluate_corruption` (use default `eval_seed = 999`) (M3).

#### 21. [successor/output-corruption-training](file:///Users/louis/Atelier/code/yessir/studies/successor/output-corruption-training.json) (`READY WITH CAVEATS`)
- **Cross-refs:** H6, M3, M7.
- **Pre-run checklist & JSON refinements:**
  1. Load `eval_corruption.json` in `web/` (H6) and pass `--eval-output-corruption-types wrong_in_alphabet,out_of_alphabet,sep` (plus explicit `--eval-output-corruption-positions` on `x_length >= 6`) on every run so clean `id` rollout and corrupted-prefix probe accuracy are recorded together.
  2. Cap the training rate sweep at `output_corruption_rate <= 0.5` (or explicitly label `rate = 0.75, 1.0` as extreme stress points where clean autoregressive rollout tokens become OOD under `sep`/`out_of_alphabet` and anti-correlated with `o_j` for `r > (B - 1) / B` under `wrong_in_alphabet`) (M3).
  3. Note that including `output_corruption_rate = 0.0` (which mandates `output_corruption_type = "wrong_in_alphabet"`) in a `"sep"` or `"out_of_alphabet"` sweep varies 2 config keys and suppresses `SweepChart` in `web/` unless `sweptSetting()` ignores `output_corruption_type` when `output_corruption_rate == 0` (M7).

---

## 5. Genuine Test Coverage Gaps

Every item below was verified absent across `yessir/tests/`, `experiments/addition/tests/`, `experiments/successor/tests/`, `experiments/tests/test_web_export.py`, and `web/src/lib/*.test.ts`:

1. **Saved `results/*/*/config.json` envelope & retired `"all_steps": false` round-trip (`H2`):**
   - *Target file:* [test_experiment.py](file:///Users/louis/Atelier/code/yessir/yessir/tests/test_experiment.py) and [configBuilder.test.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/configBuilder.test.ts).
   - *Missing assertion:* Assert that `parse_config_cli` can load an actual saved run envelope (`{"experiment": ..., "variant": ..., "config": {..., "all_steps": false}}`) without raising `TypeError`, and that `ConfigEditorState.matching_runs()` ([test_tui.py](file:///Users/louis/Atelier/code/yessir/yessir/tests/test_tui.py)) and `configsEqual(..., valuesFromRun(variant, run), run.config)` return `true` when cloning a saved run containing retired `"all_steps": false`.
2. **Multi-hop variant switching in Python TUI (`M1`):**
   - *Target file:* [test_tui.py](file:///Users/louis/Atelier/code/yessir/yessir/tests/test_tui.py) (currently tests only a 2-variant `cls -> ar` hop at lines `350-422`).
   - *Missing assertion:* Construct `ConfigEditorState` with `ADDITION_EXPERIMENT.variants`, step `RIGHT` across `cls -> step_fork -> step_ar -> ar -> addressed_step_ar`, and assert `state.validate()[0].embedding_mode == EmbeddingMode.NOPE` and `d_scratch == 256` (currently fails with `token_type_pe` and `d_scratch == 208`).
3. **Zero-preamble (`include_alphabet = False`) per-base length-support check under interior length gaps (`M4`):**
   - *Target file:* [experiments/addition/tests/test_inputs.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/tests/test_inputs.py) / [experiments/addition/tests/test_config.py](file:///Users/louis/Atelier/code/yessir/experiments/addition/tests/test_config.py#L520-L530).
   - *Missing assertion:* When `exclude_length_range` is active with `include_alphabet = False`, assert whether every configured base `B in bases` retains non-empty lower-band support `[max(min_length, B), exclude_min - 1]` (catching `B = 10` collapsing to `13..20` only under `gap = 9..12`).
4. **Standalone `probe_run_dir` seed-collision guard & inline empty `eval_output_corruption_positions` (`M3`):**
   - *Target file:* [experiments/successor/tests/test_evaluation_and_generation.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/tests/test_evaluation_and_generation.py) / [experiments/successor/tests/test_config.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/tests/test_config.py).
   - *Missing assertion:* Assert `probe_run_dir(..., seed=cfg.seed)` raises `ValueError` (matching `SuccessorConfig`'s `eval_seed != seed` guard), and test `SuccessorConfig(eval_output_corruption_types="sep", eval_output_corruption_positions="")` behaviour explicitly.
5. **End-to-end `train_logger.paused()` exclusion of slow `evaluate_fn` in `train_and_evaluate` (`H3`, `L2`):**
   - *Target file:* [experiments/successor/tests/test_run.py](file:///Users/louis/Atelier/code/yessir/experiments/successor/tests/test_run.py#L299-L325) (currently asserts only `0.0 <= train_elapsed_sec <= elapsed_sec`).
   - *Missing assertion:* Inject a controlled clock or sleep inside `evaluate_fn` during `train_and_evaluate` and assert `train_elapsed_sec` excludes the evaluation delay (`elapsed_sec - train_elapsed_sec >= eval_delay`).
6. **Web `data.ts` loader tests & multi-variant / multi-seed `studies.ts` tests (`H3`, `H6`, `M7`, `M9`):**
   - *Target files:* Add `web/package.json` `"test"` script (e.g. `node --experimental-strip-types --test src/lib/*.test.ts`), create `web/src/lib/data.test.ts` testing `train_elapsed_sec`, `dtype`, `vertex.json`, and `eval_corruption.json` loading, and extend [studies.test.ts](file:///Users/louis/Atelier/code/yessir/web/src/lib/studies.test.ts) to cover mixed-variant (`run.variant`) and multi-seed `sweptSetting` / `SweepChart` grouping.
7. **Study JSON schema & cross-reference test (`H5`, `H6`):**
   - *Target file:* New `experiments/tests/test_studies.py`.
   - *Missing assertion:* Validate every `studies/<experiment>/<slug>.json` against valid `headline_metric` names for its splits, existing `results/<experiment>/<run_name>` directories, and non-conflicting `status` (`"draft"` iff `runs == []`).

---

## 6. Verified Clean

The following components and invariants were traced line-by-line and empirically verified without defect on `HEAD` (`fb90444`):

1. **Shared Vocabulary, Subspace Embedding, Attention Masking, & Transformer Backbone (`yessir/`):**
   - `Vocab` (`256 = 240 symbol bytes + 16 special tokens`, zero overlap; [vocab.py](file:///Users/louis/Atelier/code/yessir/yessir/vocab.py#L21-L65)).
   - `SubspaceEmbedding` orthogonal direct-sum layout (`[token (256) | token_type (0 or 16) | sinusoidal PE (d_pos) | zeros (d_scratch)]`, `0` learnable parameters, zero scratch leakage at input; [embedding.py](file:///Users/louis/Atelier/code/yessir/yessir/embedding.py#L52-L161)).
   - Pre-norm `RMSNorm` + `CausalSelfAttention` + `SwiGLU` `TransformerBlock` ([blocks.py](file:///Users/louis/Atelier/code/yessir/yessir/blocks.py#L140-L315)): right-padded training batches have zero padding before real tokens (`is_causal=True` has zero pad-key leakage), and left-padded `KVCache` prefill/decode masks out `PAD` keys while preserving self-attention on leading `PAD` queries (`mask | diag`) so `softmax` never produces `NaN` gradients or activations ([blocks.py](file:///Users/louis/Atelier/code/yessir/yessir/blocks.py#L75-L102)).
   - `SubspaceLMHead` (`RMSNorm(d_model, gain=False)` slicing `:256`, `0` parameters) and `ParallelClassificationHead` (`RMSNorm(d_model, gain=True)` + `H` bias-free linear heads; `18,978,816` backbone params at `6` layers, `d_model = 512`, `d_ff = 1376`, plus `+262,656` for 2-head `successor` `cls` and `+393,728` for 3-head `addition` `cls`; [heads.py](file:///Users/louis/Atelier/code/yessir/yessir/heads.py#L21-L116)).
2. **Losses, Optimiser, LR Schedule, & Target-Weighted Gradient Accumulation (`yessir/training.py`):**
   - Float32 upcasting before `F.cross_entropy(..., ignore_index=-100)` in both `next_token_cross_entropy` and `parallel_classification_cross_entropy` ([training.py](file:///Users/louis/Atelier/code/yessir/yessir/training.py#L253-L345)).
   - `AdamW` parameter grouping excludes 1D `RMSNorm` gains and biases from `weight_decay` ([training.py](file:///Users/louis/Atelier/code/yessir/yessir/training.py#L172-L203)).
   - `_run_prepared_step` weights micro-batch losses by `micro_targets / total_targets`, producing gradients mathematically identical (up to float rounding) to full-batch forward/backward even on variable-length `ar` / `addressed_ar` traces ([training.py](file:///Users/louis/Atelier/code/yessir/yessir/training.py#L368-L418)).
3. **Oracles, Generators, Variant Datasets, & Free-Running Rollouts (`experiments/addition/` & `experiments/successor/`):**
   - `reference_add` and `reference_successor` verified against Python arbitrary-precision arithmetic and modular indexing across bases `2..240`, offsets `0..B - 1`, and carry chains.
   - Domain-separated evaluation split seeds (`f"{eval_seed}:eval:{split.name}"`) isolate evaluation splits completely from integer training `seed`s (`eval_splits` identical across training-seed sweeps), and `save_rng_state()` / `restore_rng_state()` isolates periodic evaluation from training RNG state.
   - All 6 `addition` variants (`cls`, `step_fork`, `step_ar`, `ar`, `addressed_step_ar`, `addressed_ar`) and both `successor` variants (`cls`, `ar`) run `model.eval()` and `@torch.no_grad()` during evaluation and generate strictly from model predictions (`KVCache` greedy argmax) with zero ground-truth target or teacher-forced length leakage (`max_steps = max_operand_len + 1` in `addition`; `max_steps = L` / `max_tokens = L + 1` in `successor`, requiring exact `FLAG_CONTINUE`/`FLAG_FINISHED` or `[EOS]` termination).
4. **Run-Artefact Integrity on Disk (`results/addition/`):**
   - All 55 `run_name` entries across `in-domain`, `base-interpolation`, `base-extrapolation`, and `length-extrapolation` resolve to complete run directories (`config.json`, `train.jsonl`, `eval.jsonl`, `eval.json`, `eval_splits.json`), with matching `variant`s, valid seeds (`seed = 45` or `83624`, `eval_seed = 999`), zero `NaN`/`Inf` losses, and **100% exact numerical agreement** between every metric/peak quoted in the study JSON notes and the JSON/JSONL artefacts on disk.
