# Study & Codebase Correctness Audit — Remaining Issues (`fb90444`)

- **Review date:** `2026-12-01`
- **Audited commit:** `fb90444` (`main`, clean working tree)
- **Persona:** `.agents/reviewer-code.md` (skeptical external ML researcher auditing whether the implementation, recorded artefacts, and study specifications hold up to scrutiny)
- **Automated check status at `fb90444`:**
  - Python unit tests (`./yessir.sh uv run python -m pytest -q`): **`476 passed, 8 deselected`** (`convergence` tests deselected by default)
  - Static checks (`./yessir.sh check` — `ruff check` and `ty check`): **`All checks passed!`**
  - Web unit tests (`web/src/lib/*.test.ts`): **not wired into `web/package.json`, `./yessir.sh test`, or `.github/workflows/checks.yml`**, and `node --experimental-strip-types --test` fails on the Linux container (`Node.js v22.22.1`, `ERR_NO_TYPESCRIPT`; see `M13`).
- **Scope:** All **21 studies** (`9` in `studies/addition/`, `12` in `studies/successor/`), shared `yessir/` stack, `experiments/addition/`, `experiments/successor/`, `results/`, and `web/`. Everything addressed since `59b12cd` has been removed; this document lists **only** issues, regressions, provenance mismatches, study-specification errors, and test gaps that remain outstanding at `fb90444`.

---

## Per-Study Summary (`21` Studies at `fb90444`)

| Study | Status (`runs`) | Verdict at `fb90444` | Open Issues |
| :--- | :--- | :--- | :--- |
| `studies/addition/in-domain.json` | `in_progress` (`14`) | **`BLOCKED`** (citing pre-`fb90444` runs + factual `cls` note error) | `H1`, `H2`, `H3`, `M1`, `M2`, `L2`, `L3`, `L5` |
| `studies/addition/base-interpolation.json` | `in_progress` (`15`) | **`BLOCKED`** (citing pre-`fb90444` runs + `100k` vs `200k` confound) | `H1`, `H2`, `H3`, `M1`, `M2`, `M11`, `L2`, `L3` |
| `studies/addition/base-extrapolation.json` | `in_progress` (`14`) | **`BLOCKED`** (citing pre-`fb90444` runs + `100k` vs `200k` confound) | `H1`, `H2`, `H3`, `M1`, `M2`, `L2`, `L3` |
| `studies/addition/length-extrapolation.json` | `in_progress` (`12`) | **`BLOCKED`** (citing pre-`fb90444` runs + unconverged `id` confound) | `H1`, `H2`, `H3`, `M1`, `M2`, `L2`, `L3` |
| `studies/addition/length-interpolation.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M1`, `M4`, `M5` |
| `studies/addition/prior-override.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M1`, `M3`, `M10` |
| `studies/addition/carry-chain-injection.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M1`, `M5`, `M6` |
| `studies/addition/seed-stability.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M1`, `M3` (`p_prior=1.0`), `M10`, `L3` |
| `studies/addition/step-order.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M1`, `L2`, `L4` |
| `studies/successor/baseline.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `H1`, `H3`, `M2`, `L2`, `L4` |
| `studies/successor/alphabet-size.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `H4`, `M10`, `L1` |
| `studies/successor/symbol-pool-size.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M7`, `M10` |
| `studies/successor/fixed-alphabet-size-ood-offset.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M5`, `M12`, `L1` |
| `studies/successor/fixed-offset-ood-alphabet-size.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M5`, `M12`, `L1` |
| `studies/successor/memorisation-vs-in-context.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M8`, `M9`, `L4` |
| `studies/successor/minimum-depth.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M7`, `M10` |
| `studies/successor/residual-scratchpad-size.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M10` |
| `studies/successor/variants-comparison.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M2`, `M7`, `L2` |
| `studies/successor/within-batch-diversity.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M2`, `L4` |
| `studies/successor/output-corruption-eval.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M8`, `L4` (`baseline.json`) |
| `studies/successor/output-corruption-training.json` | `draft` (`0`) | **`READY WITH CAVEATS`** | `M8` |

*(Note on per-run numbers: every numerical value quoted in the per-run `note` fields across all four populated `addition` studies matches its stored `eval.json`, `eval_splits.json`, and `eval.jsonl` artefacts to the quoted precision. The blocking issues on those four studies concern run provenance relative to the current `fb90444` specification and uncontrolled experimental confounds in the comparative claims.)*

---

## 1. `HIGH`-Severity Outstanding Issues

### `H1` — Unmarked pre-`fb90444` runs across `results/addition/` (including all 4 populated studies) and `results/successor/` (22 runs), plus `--config` `TypeError` on retired `"all_steps"`
- **Where:**
  - `studies/addition/{in-domain,base-interpolation,base-extrapolation,length-extrapolation}.json`
  - `results/addition/*` (`85` directories, `0` with `README.md`) and `results/successor/*` (`33` directories, `11` marked `OUTDATED:`, `22` unmarked)
  - `.agents/results.md:13-20`
  - `yessir/experiment.py:30-33, 180-198`, `web/src/lib/configBuilder.ts:998-1005`, `yessir/tui.py:317-324`
- **Trigger & Evidence:**
  1. **Populated `addition` studies cite pre-spec runs without `OUTDATED:` markers:** All runs cited in `in-domain.json` (`14`), `base-interpolation.json` (`15`), `base-extrapolation.json` (`14`), and `length-extrapolation.json` (`12`) were executed on commits `3a69456`, `add1fb0`, and `ff075f9` (2026-11-18/19), before `fb90444` changed:
     - **Training and evaluation problem streams (`experiments/addition/inputs.py:548-566`):** Those runs trained (`p_chain = 0.25`) and evaluated (`eval_p_chain = 0.25`) under the one-sided carry-chain injector (100% triggered chains with `(B - 1):1` operand skew and zero carry-blocking foils). At `HEAD`, `sample_problem` consumes extra RNG draws (`rng.random() < 0.5` plus rejection-sampled uniform trigger/foil pairs) on ~25% of problems, so `eval_seed = 999` at `HEAD` generates a **different** 200-problem benchmark on `id`, `ood_base3`, `ood_base12`, and `extrap_len` than every run currently in those four `"in_progress"` studies. Appending new `HEAD` runs will compare models across non-identical test sets and training distributions.
     - **Artefact schemas and `permuted` semantics:** None of the `85` runs in `results/addition/` records `train_elapsed_sec` in `train.jsonl` / `eval.jsonl` (despite `in-domain.json:7` instructing readers to compare on `train_elapsed_sec`), all have `11` split fields in `eval_splits.json` instead of `13` (missing `carry_out_accuracy` and `ripple_carry_accuracy`), and their `permuted` splits used fixed-point-permitting shuffles plus glyph-only `prior_intrusion`.
  2. **`--config <run>/config.json` crashes on historical step-harnessed `addition` runs:** All step-variant runs in those studies (`wondrous-kodiak`, `rational-grub`, `picked-husky`, `neat-redfish`, `adjusted-heron`, `robust-squid`, `glowing-amoeba`, `fluent-duckling`, `harmless-quetzal`, `deciding-dodo`) store the retired field `"all_steps": false` in `config.json`. Passing `--config results/addition/<run>/config.json` merges all JSON keys into `ExperimentConfig.from_dict` (`yessir/experiment.py:33`), crashing with `TypeError: ... got an unexpected keyword argument 'all_steps'`. In `web/`, `valuesFromRun` (`configBuilder.ts:1009-1018`) strips `"all_steps"` while `configsEqual` (`configBuilder.ts:998-1000`) returns `false` because `"all_steps"` remains in `run.config`, breaking `"Already run"` duplicate detection when cloning any of those runs.
  3. **22 unmarked pre-spec runs in `results/successor/`:** Only `11` of the `33` directories in `results/successor/` (`2026-11-12-*`) carry `OUTDATED:` in `README.md`. The other `22` (`17` from `2026-11-17-99e8172-*` and `5` identical `seed=42` Vertex test submissions from `2026-11-18-d9a137a-*`) have no `README.md`, even though they predate `weight_decay = 0.1`, `warmup_steps = 50`, cosine LR decay (`min_lr_ratio = 0.1`), `max_grad_norm = 1.0`, `bfloat16` autocast, `wrap_around_accuracy`, and `eval_splits.json`. `/successor/runs/` therefore lists `Current 22`, and `configsEqual` / `ConfigEditorState.matching_runs` falsely warn that new runs match legacy runs that actually trained with constant LR and zero weight decay.
- **Recommended fix:**
  1. Mark pre-spec directories in `results/addition/` and the `22` pre-spec `99e8172` / `d9a137a` directories in `results/successor/` with `OUTDATED: <reason>` in `README.md` per `.agents/results.md:13-20`, and either re-run the populated `addition` study baselines at `HEAD` or refrain from mixing pre-`fb90444` and post-`fb90444` runs in the same study.
  2. Filter or migrate retired keys (or warn and ignore unknown keys unless strict) in `build_config_from_args` (`yessir/experiment.py:185-197`), and exclude `OUTDATED:` / `FLAWED:` runs (or compare against recorded git/schema defaults) in `configsEqual` and `load_existing_run_configs`.

---

### `H2` — Uncontrolled `2x` training-budget, hardware (`A100` vs `L4`), `grad_accum_steps`, `min_length`, and ID-convergence confounds + factual errors in populated `addition` study notes
- **Where:**
  - `studies/addition/in-domain.json:7, 22-71`
  - `studies/addition/base-interpolation.json:34-62, 69-77`
  - `studies/addition/base-extrapolation.json:35-73`
  - `studies/addition/length-extrapolation.json:27-71`
- **Trigger & Evidence:**
  1. **Factual misclassification of `cls` in `in-domain.json:7`:** Note 1 states *"full-trace variants (cls, ar, addressed_ar) supervise all K + 1 columns per problem (~14x more column transitions per optimiser step) than single-step variants (step_ar, step_fork, addressed_step_ar)"*. In `addition`, `AdditionClsDataset` (`experiments/addition/variants/cls/dataset.py:21-89`) draws **1 column (`3` parallel targets) per dataset item** via `iter_problem_steps` (`tokens_seen = 76,800,000` at step `100k` in `wondrous-kodiak/train.jsonl`, identical to `step_ar` `neat-redfish` and `step_fork` `harmless-quetzal`, vs `735,821,528` in full-trace `ar` `fond-albacore`). Only `(ar, addressed_ar)` are full-trace in `addition`.
  2. **False `"Matched PE baseline"` and `2x` `max_steps` / cosine-LR confound (`100k` vs `200k`):** `base-interpolation.json:51` calls `adjusted-heron` (`step_ar`, `token_type_pe`) a `"Matched PE baseline for robust-squid"`, and both `base-interpolation.json:34-47` and `base-extrapolation.json:35-58` attribute `rational-grub` / `picked-husky` / `robust-squid` gains over `wondrous-kodiak` / `adjusted-heron` to removing sinusoidal PE. However, `wondrous-kodiak` and `adjusted-heron` ran **`max_steps = 100,000`** (`eval_every = 5,000`, decaying LR to `3e-5` by `100k`), whereas `rational-grub`, `picked-husky`, `robust-squid`, and `glowing-amoeba` ran **`max_steps = 200,000`** (`eval_every = 10,000`, `2x` more steps and `2x` slower cosine decay, LR still `~1.65e-4` at `100k`). On `ood_base3`, `rational-grub` peaked (`65.0%`) at `180k` steps; on `ood_base12`, `picked-husky` at `100k` steps was `6.0%` (identical to `wondrous-kodiak`'s `6.0%` peak) before peaking at `180k`, and `robust-squid` peaked (`27.5%`) at `140k` (`13.0%` at `100k`).
  3. **Undocumented `A100` vs `L4` GPU split and `grad_accum_steps` mismatch in `in-domain.json`:** Eleven of the 14 runs ran on `a2-highgpu-1g` (`NVIDIA_TESLA_A100`), whereas the three `ff075f9` runs (`picked-husky`, `robust-squid`, `glowing-amoeba`) ran on `g2-standard-4` (`NVIDIA_L4`). On `/addition/studies/in-domain/`, `picked-husky` (`10h 15m`) appears `2.68x` slower than `rational-grub` (`3h 50m`) at the same `200k` steps purely from GPU hardware (`config.json` records only `"device": "cuda"`). Likewise, `harmless-quetzal` (`step_fork`, described at `in-domain.json:55` as `"~2x slower in wall-clock time than cls/step_ar"`) used `grad_accum_steps = 2` vs `grad_accum_steps = 1` on `wondrous-kodiak` and `neat-redfish`.
  4. **Unsupported `"not just L=12..20"` claim on `enough-orca` and incomplete ID convergence on `deciding-dodo` / `fluent-duckling`:** `base-interpolation.json:76` states `enough-orca` (`min_length = 12, max_length = 20, seed = 45, use_query_tokens = false`) exhibits `"genuine non-transfer, not just L=12..20"`. Because `AdditionConfig.eval_splits` (`config.py:480`) sets `ood_baseb.min_length = self.min_length = 12`, `enough-orca` was **evaluated** exclusively on `L_a, L_b in 12..20` (where `100%` of base-3 traces hit 3-digit addresses and `>88%` hit unseen `k >= 14` tuples, while teacher-forced `ood_base3.oracle_step_accuracy` was `49.3%`). Meanwhile, `deciding-dodo` (`addressed_step_ar`, `carry_first`, `seed = 45`) reached only `81.0%` ID `exact_match` (`61.2%` on `id_base10`, and `fluent-duckling` `74.5%` ID EM), so attributing `deciding-dodo`'s `"minimal overtraining decay"` (`base-extrapolation.json:67`) or `17.3%` `extrap_len` step accuracy (`length-extrapolation.json:60`) to the variant is confounded with incomplete in-distribution convergence and single-seed variance (`N = 1`).
- **Recommended fix:**
  - Move `cls` into the single-step group in `in-domain.json:7`.
  - Match `max_steps`, `eval_every`, `grad_accum_steps`, hardware accelerator, `min_length`, and seeds across compared arms when re-running at `HEAD` (and record GPU model in `config.json` via `torch.cuda.get_device_name`), or explicitly qualify the mismatched `100k`-vs-`200k`, `L = 12..20`, and unconverged-ID notes so no confounded comparison is stated as a clean ablation.

---

### `H3` — `web/` study views ignore `outdatedReason`, displaying `OUTDATED:` runs as valid current results
- **Where:**
  - `web/src/lib/data.ts:227-240`
  - `web/src/lib/studies.ts:22-25`
  - `web/src/pages/[experiment]/index.astro:19-41`
  - `web/src/pages/[experiment]/studies/[slug]/index.astro:3, 32-36, 76, 221-255`
  - `web/src/components/StudiesList.tsx:8-13`
- **Trigger:** Referencing any run whose `README.md` starts with `OUTDATED:` in a `studies/<experiment>/<slug>.json` file (including once historical runs in `H1` are marked `OUTDATED:`).
- **Impact:** `.agents/results.md:19` states *"Outdated runs stay too, and are never cited as current results."* While `RunsTable.tsx:56, 257` excludes `row.outdatedReason !== null` from `Current` and renders `<OutdatedTag>`, `loadRun` (`data.ts:239`) sets `status = "evaluated"` for outdated runs and `isValid(run)` (`studies.ts:24`) checks only `run !== null && run.status === "evaluated"`. On `/[experiment]/` and `/[experiment]/studies/[slug]/`, an `OUTDATED:` run receives no `<OutdatedTag>`, is not muted, wins blue `best` / `bestPeak` / `bestLoss` highlights ahead of current runs, and populates `SweepChart` and `LossChart`.
- **Recommended fix:** Return `false` from `isValid(run)` when `run.outdatedReason !== null`, exclude outdated runs from `charted` / `best` on study pages, and render `<OutdatedTag reason={run.outdatedReason} />` (and an `"outdated"` bar state on `StudiesList.tsx`) if a study still lists an outdated run for historical context.

---

### `H4` — `studies/successor/alphabet-size.json` is underpowered for `wrap_around_accuracy` at `B = 128..240`, omits `headline_metric`, and checks train/eval overlap at `B = 4` instead of bottleneck `B = 2`
- **Where:** `studies/successor/alphabet-size.json:4-10`, interacting with `experiments/successor/config.py:90, 144`, `web/src/lib/studies.ts:28-48`, `web/src/components/charts.tsx:616`
- **Trigger:** Running the `B = 2 .. 240` sweep following `alphabet-size.json` Notes 1–3.
- **Impact:**
  1. **Severe underpowering at `B = 128, 240`:** At fixed `+1` offset, each step wraps with probability `1 / B` (`E[wrap_steps] = N * L / B`). At codebase defaults (`N = 200, L = 3`), `B = 240` expects `2.5` wrap steps with **`P(wrap_steps == 0) = (239/240)^600 = 8.16%`** (`wrap_around_accuracy = null`). Even under Note 3's `"num_eval_problems >= 1000 (or larger x_length)"`, `N = 1000, L = 3` gives only `12.5` expected wrap steps at `B = 240` (`8.0` pp/step; 95% CI width `~45` pp at `p = 0.80`), and `N = 200, L = 8` gives `6.67` wrap steps (`15` pp/step). Furthermore, overriding `num_eval_problems` or `x_length` only on extreme `B` values makes `sweptSetting()` return `null` and hides `SweepChart`.
  2. **Default `exact_match` masks `0%` wrap-around at large `B`:** Because `headline_metric` is omitted, `SweepChart`, `StudiesList`, and `peak @step` plot `exact_match`. A model with `100%` interior induction and **`0%` wrap-around** still achieves `(239/240)^3 = 98.8%` (`0.99` on `SweepChart`) at `L = 3` and `(239/240)^8 = 96.7%` (`0.97`, dark `>= 0.95` bar) at `L = 8`.
  3. **Wrong train/eval overlap bottleneck (`B = 2`, not `B = 4`):** On a fixed pool `P`, `U(P, B, L) = [P! / (P - B)!] * B^L` increases strictly with `B`, so `B = 2` has the smallest universe: on `pool = 4, L = 8`, `U(4, 2, 8) = 12 * 256 = 3,072` (`> 99.9999999%` verbatim train/eval overlap after `1,000 * 64 = 64,000` draws!), and on Note 1's `pool = 32, L = 3`, `U(32, 2, 3) = 7,936` (`99.97%` overlap at `1k` steps).
  4. **Cosine LR & coarse default `eval_every`:** Varying `max_steps` across `B` alters the cosine LR curve and breaks `sweptSetting()`, while fixing a large `max_steps` (e.g. `20,000`) with `eval_every = None` sets `effective_eval_every = 1,000`, so small `B` runs all saturate at the first checkpoint.
- **Recommended fix:** Set `"headline_metric": "wrap_around_accuracy"` in `alphabet-size.json`, hold **both** `x_length >= 16` (`>= 20` on `pool = 4`) and `num_eval_problems >= 1500` (`N * L >= 24,000`, `>= 100` expected wrap steps at `B = 240`) constant across every run in the sweep, and fix an explicit fine `eval_every` (e.g. `100`) and `max_steps` across all runs.

---

## 2. `MEDIUM`-Severity Outstanding Issues

### `M1` — Interactive TUI (`yessir/tui.py:273-295`) variant switching clobbers `addressed_step_ar`'s default `embedding_mode = "nope"` with `"token_type_pe"`
- **Where:** `yessir/tui.py:273-295` (`ConfigEditorState._sync_active_variant`)
- **Trigger:** Launching `./yessir.sh run addition` (which starts on `cls` with `embedding_mode = "token_type_pe"`) and pressing either `RIGHT` four times (`cls -> step_fork -> step_ar -> ar -> addressed_step_ar`) or `LEFT` twice (`cls -> addressed_ar -> addressed_step_ar`).
- **Impact:** Verified empirically in Python: when stepping onto `ar` or `addressed_ar` (neither of which has an `embedding_mode` field), `self.values` retains `"embedding_mode": "token_type_pe"`. Stepping next onto `addressed_step_ar` checks `if key not in self.values or (key in old_defaults and self.values[key] == old_defaults[key]):` — both branches are `False` because `"embedding_mode"` is still in `self.values` while absent from `AdditionArConfig().to_dict()`. Consequently, the TUI silently leaves `addressed_step_ar` on `"token_type_pe"` instead of its `AdditionAddressedStepArConfig` default `"nope"`, directly re-introducing the sinusoidal-PE confound that `AdditionAddressedStepArConfig` (`experiments/addition/config.py:736-742`) was designed to avoid.
- **Recommended fix:** Match `switchVariantValues` in `web/src/lib/configBuilder.ts:965-986`: prune keys not in `new_defaults` (so `self.values` contains only active-variant fields plus `"variant"`), or track user-modified keys explicitly so unedited fields always adopt the new variant's default.

---

### `M2` — `web/` ignores `train_elapsed_sec` everywhere and displays eval-contaminated `elapsed_sec`
- **Where:**
  - `web/src/lib/data.ts:34-52` (`TrainPoint`, `EvalPoint`)
  - `web/src/lib/studies.ts:98-142` (`evalPointMetric`, `PeakMetric`)
  - `web/src/pages/[experiment]/studies/[slug]/index.astro:317`
  - `web/src/pages/[experiment]/runs/[run]/index.astro:38, 294`
  - `web/src/pages/[experiment]/runs/index.astro:37`
  - `yessir/spec/training.md:39-40`
- **Trigger:** Viewing any run with periodic checkpoints (`eval_every > 0`) on study or run pages in `web/`.
- **Impact:** Both `train_and_evaluate.py` loops pause `train_logger` during periodic rollouts and write `train_elapsed_sec` to `train.jsonl` and `eval.jsonl`, and `addition/in-domain.json:7`, `successor/variants-comparison.json:8`, and `successor/within-batch-diversity.json:9` explicitly instruct comparing on `train_elapsed_sec`. Yet `web/` never reads `train_elapsed_sec` and renders `last.elapsed_sec` (which includes all mid-run multi-split evaluation rollouts while excluding the final evaluation at `max_steps`), omits `train_elapsed_sec` at the convergence checkpoint (`PeakMetric`), omits `"train_elapsed_sec"` from the reserved-key guard in `evalPointMetric` (`studies.ts:104`), and leaves `train_elapsed_sec` undocumented in `yessir/spec/training.md:39-40`.
- **Recommended fix:** Parse `train_elapsed_sec` in `readTrainJsonl` and `readEvalJsonl` (`data.ts`), display `last.train_elapsed_sec ?? last.elapsed_sec` in study/run timing columns (with raw wall-clock in a tooltip and convergence `train_elapsed_sec` on `PeakMetric`), guard `"train_elapsed_sec"` in `evalPointMetric`, and document `train_elapsed_sec` in `yessir/spec/training.md`.

---

### `M3` — `addition/prior-override`: `addressed_ar` routes non-canonical wrong addresses to `syntax_malformation`, skewing `prior_intrusion / (prior_intrusion + procedural_error)`, and `p_prior = 1.0` allows `eval_ood_bases`
- **Where:**
  - `experiments/addition/evaluation.py:154-161`
  - `experiments/addition/variants/addressed_ar/evaluation.py:247-268`
  - `experiments/addition/config.py:225-237`
  - `studies/addition/prior-override.json:8-9`
- **Trigger:** Evaluating `addressed_ar` on `permuted`, or running the `p_prior` sweep in `prior-override.json` up to `p_prior = 1.0`.
- **Impact:**
  1. **Conditional-ratio skew in `addressed_ar`:** Verified empirically in Python on base-10 deranged 1-digit addition: when `addressed_ar` emits a wrong in-alphabet address token at `k = 0`, the `1` canonical address (`canonical_address_ok = True`) is classified as `FirstErrorType.PRIOR_INTRUSION`, while the other `B - 2 = 8` wrong in-alphabet addresses (`canonical_address_ok = False`) are classified as `FirstErrorType.SYNTAX_MALFORMATION` rather than `PROCEDURAL_ERROR`. In Note 2's conditional ratio `prior_intrusion / (prior_intrusion + procedural_error)`, those `B - 2` non-canonical address errors are excluded from the denominator, inflating a uniform random wrong address (with `0` value errors) to **`1.0000` (`100%`) instead of the `1 / (B - 1) = 0.1111` (`11.1%`) chance baseline**.
  2. **`p_prior = 1.0` with `eval_ood_bases` & `SweepChart` break:** `AdditionConfig` (`config.py:225-237`) rejects `p_prior = 1.0` with `symbol_set = "all"`, so running `p_prior = 1.0` requires `symbol_set = "hex"` (or `"decimal"`). Yet `AdditionConfig(p_prior=1.0, symbol_set="hex", eval_ood_bases="3,12")` is still accepted without error even though `p_prior = 1.0` on `bases = "2,4,8,10"` never trains symbols `'a'` or `'b'` (`ood_base12` evaluates untrained embeddings). In addition, setting `eval_ood_bases = ""` *only* on the `p_prior = 1.0` run (as Note 3 phrasing permits) varies two config keys (`p_prior` and `eval_ood_bases`), causing `sweptSetting()` to return `null` and hiding `SweepChart`.
- **Recommended fix:** Document that on `addressed_ar`, address-level prior intrusion must be compared against `syntax_malformation` (or include wrong in-alphabet same-width non-canonical addresses in `procedural_error` / a dedicated counter); reject or warn when `p_prior == 1.0` and `max(parsed_eval_ood_bases) > max(parsed_bases)`; and instruct `prior-override.json` to hold `symbol_set = "hex"` and `eval_ood_bases = ""` constant across **all** runs in the `p_prior` sweep.

---

### `M4` — `addition/length-interpolation`: `include_alphabet = False` with `exclude_min_length <= max(bases)` eliminates the lower training bracket and tests downward extrapolation
- **Where:**
  - `experiments/addition/config.py:718-723` (`_validate_zero_preamble_lengths`)
  - `experiments/addition/inputs.py:517-538`
  - `web/src/lib/configBuilder.ts:905-910`
  - `studies/addition/length-interpolation.json:6-9`
- **Trigger:** Running `AdditionAddressedArConfig` or `AdditionAddressedStepArConfig` with `include_alphabet = False` on Note 1's suggested `bases = "2,4,8,10"`, `min_length = 1, max_length = 20, exclude_min_length = 9, exclude_max_length = 12`.
- **Impact:** `_validate_zero_preamble_lengths` checks only `ex_max >= max_train_base` and that `[eff_min, max_length] \ [ex_min, ex_max]` is non-empty. Verified empirically in Python: for `B = 10` (`eff_min = max(1, 10) = 10`), training lengths are strictly `[13..20]` (**zero training examples below the gap**; for `B = 8`, only `[8]`), while `interp_len` clamps `B = 10` to `[10, 11, 12]`. On `B = 10`, `interp_len` therefore measures **downward extrapolation below `13`**, not interior length interpolation.
- **Recommended fix:** Require `exclude_min_length > max(bases)` whenever `include_alphabet = False` and `exclude_length_range` is set in both `experiments/addition/config.py:718-723` and `web/src/lib/configBuilder.ts:905-910`, and note in `length-interpolation.json` to shift the gap above `max(bases)` (e.g. `min_length = 10, exclude = 13..16, max_length = 20`) when testing `include_alphabet = False`.

---

### `M5` — Four OOD / targeted-split draft studies omit `"headline_metric"`, defaulting `web/` charts, bars, and `peak` tracking to in-domain `exact_match`
- **Where:**
  - `studies/addition/length-interpolation.json` (needs `"headline_metric": "interp_len_exact_match"`)
  - `studies/addition/carry-chain-injection.json` (needs `"headline_metric": "carry_chain_exact_match"` or an exported ripple-carry headline key; see `M6`)
  - `studies/successor/fixed-alphabet-size-ood-offset.json` (needs `"headline_metric": "ood_offset_exact_match"`)
  - `studies/successor/fixed-offset-ood-alphabet-size.json` (needs `"headline_metric": "ood_alphabet_size_exact_match"`)
  - `.agents/results.md:27`, `web/src/lib/data.ts:378`, `web/src/pages/[experiment]/studies/[slug]/index.astro:37-66`
- **Trigger:** Populating any of these four studies with evaluated runs.
- **Impact:** Without `"headline_metric"`, `study.headlineMetric ?? exp.headlineMetric` falls back to `"exact_match"` (in-domain `id`). On both `/[experiment]/` and `/[experiment]/studies/[slug]/`, mini-bars, `best`, the leading table column, `SweepChart`, and `peak @step` will all track in-domain `exact_match` (`~1.00`) instead of the held-out / stress split that the study asks about.
- **Recommended fix:** Set `"headline_metric"` explicitly in all four study JSON files (and note `--eval-carry-chain` in `carry-chain-injection.json`).

---

### `M6` — `addition/carry-chain-injection`: `carry_chain` split draws `m` from `1 .. n_shared - 1` (leaving a `61.6%`–`80.2%` zero-ripple `exact_match` ceiling), and `ripple_carry_accuracy` is omitted from `eval.json` with an undocumented `0.50` floor
- **Where:**
  - `experiments/addition/inputs.py:548-566`
  - `experiments/addition/config.py:539-553`
  - `experiments/addition/evaluation.py:280-309`
  - `experiments/addition/train_and_evaluate.py:217-227`
  - `studies/addition/carry-chain-injection.json:6-10`
- **Trigger:** Running with `--eval-carry-chain` (`p_chain = 1.0`, `min_length = max(min_length, 4)`).
- **Impact:** Verified empirically in Python over `4,000` `carry_chain` problems:
  1. Although `carry_chain` enforces `min_length >= 4` so `propagate_run >= 3` (`ripple_carry_accuracy`) is reachable, `sample_problem` still draws `m = rng.randint(1, n_shared - 1)`. On `bases = (2, 4, 8, 10)`, `23.8%` of `L = 4..20` problems (`61.4%` at `L = 4..4`) contain **zero** `propagate_run >= 3` columns at all, and half of `m >= 3` chains are un-triggered `c = 0` foils. A dummy model that **never propagates any carry past 2 columns** (predicting `c_in = 0`, `(s_{B-1}, s_0)` whenever `propagate_run >= 3`) still achieves **`61.6%` `carry_chain_exact_match` on `L = 4..20` (`80.2%` on `L = 4`)** and **`49.7%` (`~0.50`) `ripple_carry_accuracy`** (because on un-triggered `c = 0` foils, `(s_{B-1}, s_0)` is the ground truth!).
  2. `train_and_evaluate.py:217-227` writes only `exact_match` and `step_accuracy` per split into `eval.json`, so `carry_chain_ripple_carry_accuracy` is absent from `eval.json` and study-level tables/charts in `web/`.
- **Recommended fix:** Add `min_chain_length: int = 1` to `sample_problem` / `EvalSplit` and set `min_chain_length = 3` on the `carry_chain` split so every `carry_chain` problem tests `m >= 3`; export `carry_chain_ripple_carry_accuracy` (or `ripple_carry_accuracy`) to `eval.json` when `eval_carry_chain = True`; and document the `0.50` zero-propagation baseline of `ripple_carry_accuracy` (or also report triggered-only ripple accuracy).

---

### `M7` — Factual errors introduced in `studies/successor/minimum-depth.json`, `variants-comparison.json`, and `symbol-pool-size.json`
- **Where:**
  - `studies/successor/minimum-depth.json:10`
  - `studies/successor/variants-comparison.json:8`
  - `studies/successor/symbol-pool-size.json:8`
  - `yessir/training.py:253-307` (`parallel_classification_cross_entropy`)
- **Trigger:** Reading the study notes on `/successor/studies/{minimum-depth,variants-comparison,symbol-pool-size}/`.
- **Impact:**
  1. **`"summed 2-head"` vs averaged 2-head loss (`minimum-depth.json:10`, `variants-comparison.json:8`):** Both notes state that `cls` *"has a summed 2-head (symbol + halt) loss"* / *"sums its two heads (symbol + halt)"*. In fact, `parallel_classification_cross_entropy` (`yessir/training.py:307`, `return total_loss / num_targets`) **averages** across the `H = 2` heads (`0.5 * CE_symbol + 0.5 * CE_flag`, verified in Python as `5.545177 = ln(256)` at uniform initialisation, scaling per-head gradients by `0.5x` rather than `1.0x`). *(Correction note: our initial `59b12cd` audit misstated this as a sum, and `#48` propagated that wording into these two study files.)*
  2. **Copy-pasted `large B (128, 240)` note in `symbol-pool-size.json:8`:** Note 2 states *"use num_eval_problems >= 1000 (or larger x_length) for reliable wrap_around_accuracy at large B (128, 240)."* In `symbol-pool-size.json`, `alphabet_size B` is held **fixed** (e.g. `B = 4`) while `symbol_pool_size` is swept up to `240`; `P(wrap) = 1 / B = 25%` (`150` expected wrap steps at default `N = 200, L = 3`) is completely independent of `symbol_pool_size`.
- **Recommended fix:** Change `"summed 2-head"` / `"sums its two heads"` to `"mean 2-head (0.5 * symbol + 0.5 * halt) loss"` in `minimum-depth.json:10` and `variants-comparison.json:8`, and remove the `"at large B (128, 240)"` clause from `symbol-pool-size.json:8`.

---

### `M8` — `successor` output-corruption probe gaps: untracked `~77 MB` `model.pt` in `.gitignore`, `eval_corruption.json` invisible in `web/`, `--eval-output-corruption-positions ""` corrupts `(0,)`, `--count` corrupts query token `k - 1` & uses unpaired positions, and `resample_alphabet = False` injects dead bytes
- **Where:**
  - `.gitignore` (missing `model.pt` / `*.pt` ignore rule; `experiments/successor/train_and_evaluate.py:408-409`)
  - `web/src/lib/data.ts:209-263`, `web/src/pages/[experiment]/runs/[run]/index.astro`
  - `experiments/successor/config.py:336-340, 475-480, 523-535`
  - `experiments/successor/evaluate_corruption.py:92-120, 198-218, 250-305`
  - `experiments/successor/variants/{ar,cls}/evaluation.py` (`evaluate_*_output_corruption`)
- **Trigger & Impact:**
  1. **Large binary checkpoints not gitignored:** `--save-checkpoint` writes `results/successor/<run>/model.pt` (`~77 MB` in `float32` at default 6-layer `d_model = 512`), and `.gitignore` contains no `*.pt` or `results/*/*/model.pt` rule, risking accidental staging inside git-tracked `results/`.
  2. **`eval_corruption.json` invisible in `web/` & missing matched `"clean"` baseline:** Neither `loadRun` (`web/src/lib/data.ts`) nor `/successor/runs/[run]/` loads or renders `eval_corruption.json`, and neither `train_and_evaluate.py` nor `evaluate_corruption.py` automatically records the `corrupt_positions = ()` (`"clean"`) step-`k` accuracy on the same 200 problems alongside the corrupted conditions.
  3. **`eval_output_corruption_positions = ""` silent mismatch (`config.py:336-340, 530-531`):** Verified in Python: `SuccessorArConfig(eval_output_corruption_types="wrong_in_alphabet", eval_output_corruption_positions="")` normalises `"" -> None`, which `parsed_eval_output_corruption_positions` resolves to **`(0,)`** (corrupting `o_0`!) — the exact opposite of `python -m experiments.successor.evaluate_corruption --positions ""` (which resolves `""` to clean `()`).
  4. **`--count` (`num_corrupt_positions`) corrupts query token `o_{k-1}` and uses unpaired positions across corruption types:** `rng.sample(range(step_k), num_corrupt_positions)` includes slot `step_k - 1` (the predicting query token in `ar` and `cls` `nope` / `token_type_nope`, corrupted `48.0%` of the time at `step_k = 2, count = 1` — confounding prefix noise count with query-token destruction, unlike fixed default `(0,)` which restricts to `0 .. x_length - 2`). Moreover, `train_and_evaluate.py:378` seeds each `ctype` with `f"{eval_seed}:eval:corrupt:{ctype.value}"` and interleaves position draws with replacement-token draws inside one `probe_rng`, so `wrong_in_alphabet` and `out_of_alphabet` corrupt the **same** position on only `48.0%` of problems at `step_k = 2, count = 1` (adding unpaired position noise between types).
  5. **`resample_alphabet = False` dead-byte injection (`config.py:475-480`):** Verified in Python: on `SuccessorArConfig(alphabet_sizes="4,6", resample_alphabet=False)` (where `symbol_pool_size` is forced to `None`), only bytes `0..5` are ever seen in training, yet `config.symbol_pool` has length `240`, so `out_of_alphabet` corruption training/probing injects `234` completely untrained embedding coordinates (`6..239`).
- **Recommended fix:** Add `results/*/*/model.pt` (or `*.pt`) to `.gitignore`; surface `eval_corruption.json` on `/successor/runs/[run]/` and always include a `"clean"` (`corrupt_positions = ()`) baseline row; reject `eval_output_corruption_positions = ""` in `SuccessorConfig` (or support `"clean"` explicitly); draw `corrupt_positions` from a `ctype`-independent RNG (and separate earlier-prefix slots `0 .. step_k - 2` from query slot `step_k - 1`); and restrict `config.symbol_pool` under `resample_alphabet = False` to `pool[:max(all_train_and_ood_sizes)]`.

---

### `M9` — `studies/successor/memorisation-vs-in-context.json`: `15x–24x` per-glyph sample-complexity confound & `B >= n_heads` requirement on `symbol_set = all`, plus `symbol_pool_size = B` friction when `B == len(symbol_set)`
- **Where:** `studies/successor/memorisation-vs-in-context.json:8-10`, `experiments/successor/config.py:180-184`
- **Trigger:** Running Note 3's `symbol_set = all` (`240`-byte pool) shallow capacity-blocking arm at the same `max_steps` as `decimal` (`B = 10`) / `hex` (`B = 16`), or setting `symbol_pool_size = B` when `B == len(symbol_set)` per Note 2.
- **Impact:**
  1. Switching from `10` or `16` symbols to `240` bytes dilutes per-symbol gradient updates in Layer 0 and `cls`'s untied readout head by `24x` (`B = 10`) or `15x` (`B = 16`). Under fixed `max_steps`, a shallow `symbol_set = all` run can fail purely from insufficient per-byte training steps unless paired with a `+1`-layer `symbol_set = all` positive control (`2` layers with `position_ids`; `3` without) that converges at that `max_steps`. Furthermore, 1-layer `token_type_pe` on `240` bytes is only capacity-blocked when `B >= n_heads` (for `B <= n_heads - 1`, `1 + B` heads + `<= 90` SwiGLU units express exact `240`-byte permuted lookup in 1 layer).
  2. When `B == len(symbol_set)` (`decimal` `B = 10`, `hex` `B = 16`), leaving `symbol_pool_size = null` on both arms already uses the exact same `B` glyphs; setting `symbol_pool_size = B` on `resample_alphabet = true` raises `ValueError` when toggling `resample_alphabet = false` (`config.py:180-184`) and adds a second varying key in `sweptSetting()`.
- **Recommended fix:** Update Note 2 to set `symbol_pool_size = B` only when `B < len(symbol_set)`, and update Note 3 to require `B >= n_heads` and a paired `+1`-layer `symbol_set = all` positive-control arm at the chosen `max_steps`.

---

### `M10` — `web/` `SweepChart` & `sweptSetting()` break on multi-seed sweeps, cross-variant sweeps, and multi-mode `"kind": "sweep"` studies
- **Where:**
  - `web/src/components/charts.tsx:578-619` (`SweepChart`)
  - `web/src/lib/studies.ts:36-48` (`sweptSetting`)
  - `web/src/pages/[experiment]/studies/[slug]/index.astro:91-104`
  - `studies/successor/{minimum-depth,residual-scratchpad-size}.json`
- **Trigger & Impact:**
  1. **Duplicate-`x` vertical spikes on multi-seed sweeps (`charts.tsx:578-619`):** `sweptSetting()` ignores `"seed"` and `"eval_seed"` when another hyperparameter varies (e.g. 3 seeds per `p_prior` or `symbol_pool_size` value), but `[slug]/index.astro:92-103` passes one `SweepPoint` per run into `SweepChart`. `SweepChart` collapses `categories` via `new Set`, plotting all seeds at the same `xOf(p.x)` connected by a single `<polyline>` — drawing vertical spikes at each `x`, connecting the *last* seed at `x_i` to the *first* seed at `x_{i+1}`, and overprinting `.toFixed(2)` text labels.
  2. **`sweptSetting()` ignores `run.variant` (`studies.ts:36-48`):** `AdditionClsConfig` and `AdditionStepForkConfig` have the exact same 26 field names and defaults, so mixing `cls` and `step_fork` in a sweep treats them as the same series without checking `run.variant`.
  3. **Multi-mode `"kind": "sweep"` studies never render `SweepChart`:** `minimum-depth.json` (`n_layers` across `token_type_pe`, `token_type_nope`, `nope`, `ar`) and `residual-scratchpad-size.json` (`d_scratch` across the 4 modes with `fixed_d_model = false`) have `"kind": "sweep"`, yet populating more than one mode (or giving extra `max_steps` at the failing boundary per `minimum-depth.json` Note 3) varies multiple keys (`embedding_mode`, `d_scratch`, `fixed_d_model`, `max_steps`), so `sweptSetting()` returns `null` and hides `SweepChart`.
- **Recommended fix:** Aggregate replicate points sharing `x` in `SweepChart` (plotting mean/median polyline with individual seed dots or min-max whiskers), require uniform `run.variant` in `sweptSetting()` unless multi-series `SweepChart` is supported, and either support optional `swept_setting` / `group_by` in `Study` or set `kind: "comparison"` where multi-axis grids are intended.

---

### `M11` — `studies/addition/base-interpolation.json` question scope vs default `eval_ood_bases = "3,12"` and hardcoded `ood_base3_exact_match`
- **Where:** `studies/addition/base-interpolation.json:5-10`, `experiments/addition/config.py:169-203`
- **Trigger:** Running with default `eval_ood_bases = "3,12"`, or testing denser training sets in Note 1 that include base `3` (e.g. `bases = "2,3,4,8,10"` with `--eval-ood-bases 5,6,7,9`).
- **Impact:** `question` asks about interpolating to `B = 3, 5, 6, 7, 9`, yet default `eval_ood_bases = "3,12"` never evaluates `B = 5, 6, 7, 9`, and if any denser-bracket run includes `3` in `bases`, `AdditionConfig.__post_init__` (`config.py:190-201`) strips `3` from `eval_ood_bases` — omitting `ood_base3_exact_match` from `eval.json` and rendering `n/a` on the study page.
- **Recommended fix:** Add a note in `base-interpolation.json` specifying `--eval-ood-bases 3,5,6,7,9` (holding base `3` out of every training set in this study so `ood_base3_exact_match` remains defined across all runs, or adding an aggregate interpolated-OOD metric).

---

### `M12` — `successor` OOD multi-slice metric masking, `1 / B` wrap-around weighting, and training-curve slice visibility
- **Where:**
  - `studies/successor/fixed-offset-ood-alphabet-size.json:8-9`
  - `studies/successor/fixed-alphabet-size-ood-offset.json:7-9`
  - `experiments/successor/evaluation.py:73-114`
  - `web/src/components/charts.tsx:360`
- **Trigger & Impact:**
  1. **`exact_match` masks `0%` wrap-around at default `x_length = 3` and large OOD `B`:** In `fixed-offset-ood-alphabet-size.json`, Note 3 suggests `"raise num_eval_problems (e.g. >= 1000) or x_length"` as alternatives for `B = 96, 128`. Raising `num_eval_problems` alone while leaving `x_length = 3` leaves `(1 - n / B)^3 = 90.9%–97.7%` of `B = 128` (`n = 1..4`) problems with **zero wrap-around steps**, so `exact_match` stays `> 90%` even when wrap-around fails completely; `x_length` itself must be raised (or `wrap_around_accuracy` inspected per slice).
  2. **Asymmetric `wrap_around_accuracy` micro-averaging across slices:** In `ood_alphabet_size`, equal problem quotas across `B` weight small interpolated sizes by `B_large / B_small` (`21.3x` for `B = 6` vs `B = 128`) in parent `ood_alphabet_size_wrap_around_accuracy`. Symmetrically, in `fixed-alphabet-size-ood-offset.json`, each OOD offset `n` wraps at rate `n / B` (`0` at `n = 0`), so training only on `[1, B / 2)` vs `[B / 2, B - 1]` confounds unseen offset generalisation with wrap-around frequency unless `offsets` and `eval_ood_offsets` both span `[1, B / 2)` and `[B / 2, B - 1]` (avoiding `n = 0`).
  3. **Mid-training per-slice peaks hidden in `EvalChart` (`charts.tsx:360`):** `EvalChart` filters checkpoints through `topLevelSplits`, plotting only combined `ood_alphabet_size` / `ood_offset` over training while `eval_splits.json` on `/successor/runs/[run]/` shows `ood_alphabet_size_b{B}` / `ood_offset_n{n}` only at final `max_steps`.
- **Recommended fix:** Clarify `x_length` and balanced offset selection in the two study JSON notes, and allow expanding or selecting per-slice trajectories in `EvalChart` when OOD overtraining decay differs between interpolated and extrapolated slices.

---

### `M13` — `web/src/lib/*.test.ts` fails on Linux (`ERR_NO_TYPESCRIPT`) and is unwired from `web/package.json`, `./yessir.sh test`, and CI
- **Where:** `web/package.json:6-10`, `yessir.sh:54-58`, `.github/workflows/checks.yml:10-25`
- **Trigger:** Running `(cd web && node --experimental-strip-types --test src/lib/*.test.ts)` on Linux (`Node.js v22.22.1`), `./yessir.sh test`, or GitHub Actions CI.
- **Impact:** Verified directly: `Node.js v22.22.1` in the Linux environment throws `Error [ERR_NO_TYPESCRIPT]: Node.js is not compiled with TypeScript support` on all three `.test.ts` files (`configBuilder.test.ts`, `splits.test.ts`, `studies.test.ts`), `web/package.json` has neither a `"test"` script nor a TypeScript runner (`tsx` / `vitest`), and `.github/workflows/checks.yml` runs only Python lint/typecheck/pytest — so regressions in `web/src/lib/*` or broken Astro builds pass both local `./yessir.sh test` and CI silently.
- **Recommended fix:** Add a lightweight TS test runner (e.g. `tsx` in `web/package.json` `"test": "tsx --test src/lib/*.test.ts"`) and wire `pnpm --dir web test` and `pnpm --dir web build` into `./yessir.sh` / `.github/workflows/checks.yml`.

---

## 3. `LOW`-Severity Outstanding Issues

### `L1` — Run detail page renders `"pending eval"` on completed runs whenever an `eval.json` metric is `null`
- **Where:** `web/src/pages/[experiment]/runs/[run]/index.astro:166-177`, `web/src/lib/data.ts:89, 215`, `web/src/components/RunsTable.tsx:22`
- **Trigger:** Viewing any completed run whose `eval.json` legitimately contains a `null` metric (e.g. `wrap_around_accuracy: null` at `offsets = "0"` or `ood_offset_wrap_around_accuracy: null` on `eval_ood_offsets = "0"`).
- **Impact:** `[run]/index.astro:167, 176` checks `const has = typeof value === "number"` and renders `pending eval` beneath `n/a` even when `run.evalMetrics !== null` (`run.status === "evaluated"`). `data.ts` and `RunsTable.tsx` also type `evalMetrics` as `Record<string, number> | null` rather than `Record<string, number | null> | null`.
- **Recommended fix:** Render `pending eval` only when `run.evalMetrics === null` (showing `no applicable steps` or nothing when `value === null`), and widen the TypeScript type to `Record<string, number | null> | null`.

---

### `L2` — Study detail & overview UI omissions: missing `Variant` column, missing overlaid `EvalChart`, and `.toFixed(2)` rounding of `0.005`-step metrics
- **Where:**
  - `web/src/pages/[experiment]/studies/[slug]/index.astro:189-216, 257, 329-350`
  - `web/src/pages/[experiment]/index.astro:25`
  - `web/src/components/StudiesList.tsx:86`
- **Impact:**
  1. `run.changed` diffs each run against its *own* variant defaults and `[slug]/index.astro` has no `Variant` column, so `cls (token_type_pe)` and `ar` display identical `DiffChips`, relying solely on free-text `StudyRun.label`.
  2. `[slug]/index.astro` overlays `LossChart` (where `cls` vs `ar` losses have different target denominators) but has no overlaid `EvalChart` (`headline_metric` vs `step` from `eval.jsonl`).
  3. `StudiesList.tsx:86` (`s.best.toFixed(2)`) and `[experiment]/index.astro:25` (`value.toFixed(2)`) round `num_eval_problems = 200` (`0.005`-resolution) metrics by `0.5` percentage points (`0.125 -> 0.13`, `0.015 -> 0.01`).

---

### `L3` — Minor mathematical, combinatorial, and docstring drift in `addition` studies and `train_and_evaluate.py`
- **Where & Details:**
  1. `studies/addition/length-extrapolation.json:9, 65`: Line 9 states column `k = max_length` (`20`) is carry-overflow-only `"across B = 2, 4, and 10 (not just B = 10)"`; in fact, column `k = 20` (`addr(20)`) is carry-overflow-only across **all four** training bases `B = 2, 4, 8, and 10` (what differs in `B = 8` is that MSD `s_2` was already seen on operand columns `16..19`). Line 65 attributes `enough-orca`'s `9.5%` on `extrap_len_base10` (`4 / 42` problems) to `"the per-base address-width confound"`, whereas `B = 4, 8, and 10` all keep constant address width across `k = 21..40` (the advantage on `L = 21..29` in `B = 10` is in-distribution MSD `s_2` coverage on `k = 20..29` vs `k <= 23` in `B = 8`).
  2. `studies/addition/base-interpolation.json:10` & `experiments/addition/spec/variants/addressed_ar.md:26`: Column `k = 14` (`encode_address(14, B=3) = (s_2, s_1, s_1)`) is also a never-seen 3-digit tuple under `{2, 4, 8, 10}` training (`> 51%` of `ood_base3` problems), and `max(L_a, L_b) == 15` carry-outs raise `k >= 15` incidence from `43.75%` to `~46%`.
  3. `studies/addition/seed-stability.json:9`: Note 3 still says `"(study tables show final eval.json only)"`, which is stale for `headline_metric` after `#47` added `peak @step` (though OOD base peaks still require inspecting `eval.jsonl` because `seed-stability.json` defaults `headline_metric` to in-domain `exact_match`).
  4. `experiments/addition/train_and_evaluate.py:85-90`: Docstring still states `"12 EvalMetrics fields"` in two places (`EvalMetrics` now has `13` fields).

---

### `L4` — Minor study-note omissions across `successor/baseline.json`, `within-batch-diversity.json`, `memorisation-vs-in-context.json`, and `addition/step-order.json`
- **Where & Details:**
  1. `studies/successor/baseline.json:7-9`: Notes 1–2 state the 4 baseline runs serve as anchors for *"downstream corruption probes"* (`output-corruption-eval.json`), but `save_checkpoint` defaults to `False` and `baseline.json` never mentions passing `--save-checkpoint` (omitting it omits `model.pt`, requiring re-training).
  2. `studies/successor/within-batch-diversity.json:7`: Comparing `ar (batch_size = 8)` directly against default `cls (batch_size = 9 / 72)` confounds `nope` vs `token_type_pe`, `64` vs `72` symbol lookups/step (`+ 8 [EOS]`), and `SubspaceLMHead` vs `0.5x`-scaled untied linear heads unless `cls` is also run with `--embedding-mode nope`.
  3. `studies/successor/memorisation-vs-in-context.json:7`: Fixed-order 1-layer NoPE fails at `L >= 2` (`x = (a, b)` vs `(b, a)` have identical step-0 prefix multisets), not just `L >= 3`.
  4. `studies/addition/step-order.json:9`: `carry_out_accuracy`, `digit_accuracy`, and `carry_accuracy` live in `eval_splits.json` / `eval.jsonl` rather than `eval.json`, so study tables only display `exact_match` and `step_accuracy`; also comparing full-trace `(ar, addressed_ar)` against single-step `(step_ar, addressed_step_ar)` requires matching or reporting `tokens_seen` (~14x column transitions/step difference).

---

### `L5` — Orphan `vertex.log`-only directories in `results/addition/` render permanently as `"running"` (`in_progress`) in `web/`
- **Where:** `results/addition/2026-11-18-7431ada-sunny-man/`, `results/addition/2026-11-18-b61a5a0-valued-beagle/`, `web/src/lib/data.ts:238-240`
- **Trigger:** Loading `/addition/runs/` in `web/`.
- **Impact:** Both directories contain only `vertex.log` (from Nov 18 Vertex jobs whose artefacts synced to a staging bucket rather than the repo's results dir) with no `config.json`, `eval.json`, or `README.md`. Because `loadRun` (`data.ts:239`) sets `status = "in_progress"` whenever `flawedReason === null && evalMetrics === null`, both dead directories appear permanently as `running` under `Current` on `/addition/runs/`.
- **Recommended fix:** Add `FLAWED:` / `OUTDATED:` `README.md` annotations (or clean up the two orphan log directories after checking git/GCS provenance), and require `meta !== null` (`config.json` present) before classifying a directory without `eval.json` as `"in_progress"`.

---

## 4. Genuine Remaining Test Gaps at `fb90444`

1. **Interactive TUI multi-hop variant switching (`yessir/tests/test_tui.py`):** Existing tests check single-hop `cls -> step_ar`, missing `cls -> ar -> addressed_step_ar` and `cls -> addressed_ar -> addressed_step_ar` (`M1`).
2. **Committed `studies/<experiment>/*.json` & `results/` repository validation (`yessir/tests/test_artefacts.py`):** Tests cover `Study` only on synthetic `tmp_path` fixtures; no test loads the live `studies/{addition,successor}/*.json` files to verify valid JSON/enums, presence of `headline_metric` in cited runs' `eval.json`, absence of unmarked `OUTDATED:` runs in active studies, or `--config` round-tripping on cited `config.json` files (`H1`, `M5`).
3. **`successor` scripted-model rollout & `wrap_around_accuracy` unit tests (`experiments/successor/tests/`):** Unlike `addition`, `successor` has no non-skipped scripted-model unit tests for `evaluate_ar` / `evaluate_cls` / `greedy_generate_*` verifying exact `wrap_around_accuracy` numerator/denominator accounting (including post-premature-halt steps and `wrap_steps`-weighted micro-averaging across `_SlicedEvalDataset`), `KVCache` vs uncached rollout parity, or mixed-`B` left-padded `evaluate_cls` across `token_type_nope` and `nope` with `include_offset = False`.
4. **`successor` `ClsSupervision.RANDOM_STEP` end-to-end runner test (`experiments/successor/tests/test_run.py`):** `RANDOM_STEP` is tested at the dataset-item and config levels, but no test runs `run_successor_cls` with `--supervision random_step` end-to-end (`2 * batch_size * step` `tokens_seen` + `SINGLE_PASS` `evaluate_cls` override).
5. **`addition` `KVCache` vs `_UncachedProxy` parity for complementary `use_query_tokens` / `include_alphabet` flags (`test_step_ar.py`, `test_addressed_step_ar.py`):** `test_addressed_step_ar.py` tests `KVCache` vs `_UncachedProxy` only with `use_query_tokens = True, include_alphabet = True` (`t0_offset = -3`), while `test_step_ar.py` tests it only with `use_query_tokens = False` (`t0_offset = -2`).
6. **Strict `train_elapsed_sec` exclusion in `train_and_evaluate` (`experiments/{addition,successor}/tests/test_run.py`):** Runner smoke tests assert only `0.0 <= train_elapsed_sec <= elapsed_sec` (which passes even if `train_logger.paused()` is omitted), without injecting a controlled sleep in `evaluate_fn` to assert `elapsed_sec - train_elapsed_sec >= sleep_sec`.
7. **`web/` data loader, `OUTDATED:` study handling, multi-seed `SweepChart`, and CI execution (`web/src/lib/*.test.ts`):** `web/src/lib/data.ts` (`loadRun` on `OUTDATED:`, `train_elapsed_sec`, `null` metrics, and `config.json`-less dirs) has no unit tests, `studies.test.ts` does not test `isValid` on `outdatedReason !== null`, and `web/src/lib/*.test.ts` is not executed in `./yessir.sh test` or `.github/workflows/checks.yml` (`M13`).
