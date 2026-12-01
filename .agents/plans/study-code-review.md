# Pre-Flight Code-Correctness & Experimental-Validity Audit Across All 20 Studies

- **Audited commit:** `59b12cd` (`louis/fixup`, clean working tree)
- **Baseline checks:** `442 passed, 8 deselected` (`pytest -m "not convergence"`), `ruff check` clean, `ty check experiments yessir` clean
- **Scope:** Fresh, from-scratch audit of `yessir/`, `experiments/addition/`, `experiments/successor/`, `web/`, and all 20 study definitions in `studies/{addition,successor}/*.json` (ignoring any prior review notes and `.prototypes/`). Every quantitative claim below was verified directly against the live code and reproduced empirically in Python.

---

## 1. Executive Summary & Study Readiness Matrix

**Good news first:** The core transformer, masking, collation, training, and closed-loop evaluation foundations are genuinely clean. There is **no label leakage, no causal or left-padding KV-cache leak, no teacher-forced evaluation masquerading as generation, no train/eval RNG seed collision in the main runners, and no silent precision bug** in `SubspaceEmbedding`, `RMSNorm`, `KVCache`, `train_step`, or any of the eight variant evaluators (see Section 6 for the full verified-clean inventory).

**What would embarrass you or invalidate claims if you ran today without changes:**
1. **3 studies are `BLOCKED`** (`addition/prior-override`, `addition/length-interpolation`, `successor/output-corruption-eval` + Note 3 of `successor/output-corruption-training`):
   - In `addition/prior-override`, `prior_intrusion` misclassifies actual memorised canonical arithmetic (`'3' + '4' = '7'`) as `procedural_error` (`77.4%–85.0%` missed on a 100%-canonical-fallback model, or `91.5%` swallowed into `syntax_malformation` in `addressed_ar`), and non-derangement permutations break the claimed `1 / (B - 1)` chance baseline (`40.0%` true chance share vs `50.0%` claimed at `B = 3`). Because runs save neither `.pt` checkpoints nor per-problem predictions, **runs cannot be rescored post-hoc**.
   - In `successor/output-corruption-eval`, `evaluate_output_corruption_{ar,cls}` have **zero call sites outside tests**, `SuccessorConfig` has no eval-probe flags, and `train_and_evaluate` never saves `model.state_dict()` to disk. Those probe functions also have an out-of-pool `OUT_OF_ALPHABET` confounder (`240`-byte sampling onto weight-decayed dead coordinates + `ValueError` at `B = 240`), an unseparated `random.Random(seed)` collision on Problem 0, and an unguarded `include_offset=False` default.
   - `addition/length-interpolation` has no interior length-gap sampling/split implementation yet (acknowledged in its study notes), with three concrete split-contamination traps to avoid when building it.
2. **5 cross-cutting experimental-validity & confounder traps** affect the remaining **17 `READY WITH CAVEATS`** studies unless fixed or explicitly controlled in configs/notes:
   - **One-sided carry-chain injection (`addition/carry-chain-injection` and default `p_chain = 0.25`):** Injected `v_a + v_b == B - 1` runs are `100%` triggered (`0%` un-triggered `c_k = s_0` foils), creating a **`99.45%`** (`p_chain = 0.25`) to **`99.97%`** (`p_chain = 1.0`) local `3`-column `B - 1 => carry` shortcut without propagating from column `0`, plus a **`(B - 1):1`** operand skew at the trigger column and no dedicated carry-ripple eval split or metric.
   - **Hidden zero-input scratchpad coordinates at `d_scratch = 0` (`successor/residual-scratchpad-size`):** Even on the full `240`-byte pool (`d_scratch = 0`), `SubspaceEmbedding` leaves **`14`** permanently-zero one-hot coordinates in `ar` / `cls (nope)` and **`26`** in `cls (token_type_pe, token_type_nope)` (`+12` unused `token_type_ids` slots), violating the `0`-scratchpad baseline and confounding `token_type_*` vs `nope`/`ar`.
   - **Refuted `B + 1 <= n_heads` capacity floor & `L = 4` train/eval overlap (`successor/memorisation-vs-in-context`):** On a `B`-symbol pool (`B = 10` or `16`) with `d_head = 64` and `d_ff = 1376`, a **1-layer `token_type_pe` (or 2-layer NoPE) transformer CAN express exact permuted successor lookup with just 2 heads** via linear-rank softmax superposition + `4 * B * (B - 1)` SwiGLU units (`360` at `B = 10`, `960` at `B = 16`, both `<= 1376`), and `L = 4` leaves **`62.3%–99.8%`** verbatim fixed-order train/eval overlap.
   - **Wall-clock `elapsed_sec` includes asymmetric evaluation rollouts (`yessir/metrics.py`):** `MetricsLogger` never pauses during `evaluate_fn`, and `successor` `iter_problems` re-validates all `240` pool bytes per problem (`8x` more Python overhead at `batch_size = 72` vs `9`), biasing wall-clock claims in `within-batch-diversity`, `variants-comparison`, and `addition/in-domain`.
   - **Starved pooled OOD & `wrap_around_accuracy` splits in `successor` (`num_eval_problems = 100` vs `200` in `spec/task.md`, missing `wrap_around_accuracy` in single-split `eval.json`):** Pooling `24` OOD offsets into `100` `L = 3` problems gives `~4.2` problems/offset (`~29%` chance an `ood_offset_n{n}` slice gets `0` problems and disappears; `~45%` chance its `wrap_around_accuracy` is `null`), and single-split runs (`alphabet-size`) omit `wrap_around_accuracy` from `eval.json` and skip writing `eval_splits.json`.

### Per-Study Readiness Matrix

| Experiment / Study | Verdict | Primary Blocker or Must-Know Caveat Before Running |
| :--- | :--- | :--- |
| `addition/prior-override` | **`BLOCKED`** | **[C-1]** `prior_intrusion` misses canonical-arithmetic fallback (`77%–91%` misclassified); non-derangements break `1 / (B - 1)` baseline; `p_prior = 0.5` on 240-byte pool already gives `'0'..'9'` `96.4%` canonical rate; no `.pt`/rollouts saved. |
| `addition/length-interpolation` | **`BLOCKED`** | **[C-3]** Interior length-gap training & `interp_len` eval split not yet implemented; tests halting interpolation rather than unseen positions/addresses; 3 clamping/seed traps documented below. |
| `successor/output-corruption-eval` | **`BLOCKED`** | **[C-2]** `evaluate_output_corruption_{ar,cls}` unwired in runner/CLI; no `.pt` checkpoints saved; `OUT_OF_ALPHABET` draws dead coordinates outside `symbol_pool`; `seed` collides with Problem 0; `include_offset=False` default trap. |
| `addition/carry-chain-injection` | **`READY WITH CAVEATS`** | **[H-1]** `100%` triggered `B - 1` runs create a `99.45%–99.97%` local shortcut (needs `50/50` un-triggered `B - 1` foils + dedicated carry-chain eval split/metric); `(B - 1):1` trigger operand skew; `carry_accuracy` includes 1-step carries. |
| `addition/in-domain` | **`READY WITH CAVEATS`** | **[H-1, H-4, M-1]** `carry_accuracy` is joint `(o_k, c_{k+1})` accuracy; `elapsed_sec` includes `41`-step O(L^2) `step_ar`/`addressed_step_ar` eval rollouts; `step_ar`/`step_fork` require matching `batch_size` or scaling `max_steps` for token parity. |
| `addition/step-order` | **`READY WITH CAVEATS`** | **[M-1, C-1]** `carry_accuracy` requires *both* `o_k` and `c_{k+1}` correct (not marginal `c_{k+1}`); `prior_intrusion` shifts `3x` (`14.7% -> 45.8%`) between `sum_first` and `carry_first` on identical canonical-fallback predictions. |
| `addition/length-extrapolation` | **`READY WITH CAVEATS`** | **[M-2]** Note 2's suggestion to pick `(B, max_length)` with no width transition across `[max_length + 1, eval_extrap_max_length]` is mathematically impossible for any `>= 2x` span; `k = 20` overflow-only exposure affects `B = 2, 4, 10`; `address_accuracy` is `None` on `addressed_step_ar`. |
| `addition/base-interpolation` | **`READY WITH CAVEATS`** | **[M-3]** On default `bases = "2,4,8,10", max_length = 20`, `ood_base3` hits unseen 3-digit base-3 address slots (`k = 15..20`, `43.75%` of problems); must keep `p_prior = 0.0`. |
| `addition/base-extrapolation` | **`READY WITH CAVEATS`** | **[M-3]** Must keep `p_prior = 0.0` (`p_prior = 1.0` leaves `230/240` OOD token coordinates untrained); `include_alphabet = false` clamps training `min_length` per base (`max(min_length, B)`), skewing training lengths upward as `B` grows; small bases (`2,3,4`) cause `22%` unseen `L = 2` 2-digit addresses on `ood_base{12,16,20}`. |
| `addition/seed-stability` | **`READY WITH CAVEATS`** | **[M-5, M-6]** `web/src/lib/studies.ts` ignores `"seed"` in `sweptSetting()`, hiding `SweepChart`; study pages show final-step `eval.json` rather than peak OOD from `eval.jsonl`; set `eval_ood_bases = ""` on `p_prior > 0` arms unless testing dead embeddings. |
| `successor/output-corruption-training` | **`READY WITH CAVEATS`** | **[C-2]** Clean-eval training ablation runs today, **except Note 3** (paired corruption-eval cross-matrix is **`BLOCKED`** by unwired probes & no `.pt` saving); `OUT_OF_ALPHABET` uses full 240-byte `SymbolSet.ALL` even when `symbol_pool_size < 240`. |
| `successor/residual-scratchpad-size` | **`READY WITH CAVEATS`** | **[H-2]** `d_scratch = 0` still leaves `14` (`ar`/`cls nope`) vs `26` (`cls token_type_*`) permanently-zero input coordinates; sweeping `d_scratch = 0..256` at fixed `d_ff = 1376` doubles `d_head` (`32 -> 64`) and grows parameter count `2.19x–2.40x`. |
| `successor/memorisation-vs-in-context` | **`READY WITH CAVEATS`** | **[H-3]** Note 4's `B + 1 <= n_heads` floor on `B`-symbol pools (`decimal`/`hex`) is false (2-head + `<= 960`-unit SwiGLU circuit solves `B = 10, 16` in 1 layer `token_type_pe` / 2 layers NoPE); `L = 4` has `62%–99.8%` train/eval overlap (`use L >= 7`); varying `max_steps` shifts cosine LR decay. |
| `successor/minimum-depth` | **`READY WITH CAVEATS`** | **[M-4]** 2-layer vs 3-layer hypothesis on 240-byte pool holds (prefer `B >= 8`, e.g. `B = 32`, over `B = 3` so `B > n_heads`), **but Note 4 overstates `ar` vs `cls (nope)` isolation** (`+262,656` params, `RMSNorm(gain=True)` vs `gain=False`, `P + L` + `[EOS]` vs `P + L - 1` + 2-head summed loss with `~2x` step-0 grad norm). |
| `successor/within-batch-diversity` | **`READY WITH CAVEATS`** | **[H-4]** `elapsed_sec` includes periodic eval rollouts; `iter_problems` re-validates 240 pool bytes per problem (`8x` higher Python overhead in `random_step` at `batch_size = 72` vs `9`); `L = 3` overlaps `k = L - 1` (`33.3%`) with `FLAG_FINISHED`. |
| `successor/variants-comparison` | **`READY WITH CAVEATS`** | **[H-4, M-4]** Note 2 claims matched rollout overhead, but `evaluate_ar` runs `L + 1` forward passes vs `L` in `evaluate_cls` (`+33%` at `L = 3`) and `elapsed_sec` includes eval; `ar` supervises `L + 1` tokens (`[EOS]`) vs `2 * L` targets across 2 summed heads in `cls`. |
| `successor/alphabet-size` | **`READY WITH CAVEATS`** | **[H-5]** Single-split runs omit `wrap_around_accuracy` from `eval.json` and skip writing `eval_splits.json` (hiding one of the study's 3 headline metrics); at `num_eval_problems = 100, L = 3`, `B = 240` expects only `1.25` wrap-around steps (`28.6%` chance of `null`); `B = 2` + `L = 3` has only `8` possible strings (`100%` train/eval overlap). |
| `successor/fixed-alphabet-size-ood-offset` | **`READY WITH CAVEATS`** | **[H-5]** Pooling `24` OOD offsets into `num_eval_problems = 100` leaves `~4.2` problems/offset (`29%` empty-slice rate, `45%` `null` wrap rate); at `n = B - 1` (`-1` shift), `wrap_around_accuracy` measures `(B - 1) / B` interior steps rather than `s_0 -> s_{B-1}`; `web/` fails to fold `ood_offset_n{n}` slices and caps `EvalChart` at 8 series. |
| `successor/fixed-offset-ood-alphabet-size` | **`READY WITH CAVEATS`** | **[H-5]** Pooling OOD sizes into `num_eval_problems = 100` starves large-`B` `wrap_around_accuracy` (`~0.3` wrap steps on `B = 128`); `token_type_pe` extrapolation `B > max(B_train)` tests unseen `ALPHABET` `position_ids` (`d_position = 32` max wavelength `~1608` covers `B <= 240` cleanly, unlike NoPE causal-count shift); `web/` fails to fold `ood_alphabet_size_b{B}`. |
| `successor/symbol-pool-size` | **`READY WITH CAVEATS`** | **[H-3, M-5]** At `symbol_pool_size = B, L = 3` (fixed-order control), `B^3` has only `64` (`B = 4`) or `512` (`B = 8`) total strings (`100%` train/eval overlap; use `L >= 8` for `B = 4`); mixing `symbol_pool_size = null` (`240`) with ints in `web/` `SweepChart` sorts `x`-axis lexicographically (`128, 16, 240, 32, 4, ...`). |

---

## 2. Critical & High-Severity Findings (Fix or Control Before Running)

### [C-1] CRITICAL (`addition/prior-override` & all `addition` `permuted` diagnostics): `prior_intrusion` misclassifies memorised canonical arithmetic and has an inaccurate `1 / (B - 1)` chance baseline

- **Where:**
  - `experiments/addition/evaluation.py:85-110` (`_classify_value_mismatch`), `135-155` (`classify_first_error`), `283-287` (`score_predictions`)
  - `experiments/addition/variants/addressed_ar/evaluation.py:225-240` (`_parse_addressed_ar_rollout`)
  - `experiments/addition/inputs.py:437-444` (`sample_problem` with `permuted_canonical=True`)
  - `experiments/addition/spec/task.md:163-169`, `studies/addition/prior-override.json:5-9`
- **Bug 1a — Wrong target value in `_classify_value_mismatch`:**
  `_classify_value_mismatch` checks:
  ```python
  expected_value = alphabet.index(expected_token)
  canonical_token_for_value = SymbolSet.HEX[expected_value]
  if pred_token == canonical_token_for_value:
      return FirstErrorType.PRIOR_INTRUSION
  ```
  `expected_value` was computed using **permuted** operand ranks `val_perm(a_k) + val_perm(b_k) + c_k_perm`. That check only fires if a hybrid model extracted permuted values from `[ALPHABET]`, performed correct base-`B` arithmetic on those permuted values, and reverted to ASCII glyphs only at the final unembedding layer.
  A model that actually **falls back to memorised canonical arithmetic** (ignoring `[ALPHABET]` and computing ASCII `'3' + '4' = '7'` on `alphabet = b"7309418265"`, where `val_perm('3') = 1`, `val_perm('4') = 4`, `expected_value = 5`, `expected_token = '1'`, and `HEX[5] = '5'`) predicts `'7'`. Because `'7' != '5'`, `_classify_value_mismatch` labels it **`PROCEDURAL_ERROR`**, not `PRIOR_INTRUSION`!
- **Empirical reproduction (`2,000` `permuted` problems per base on a `100%`-canonical-arithmetic oracle):**
  - **Base 3 (`sum_first`):** `prior_intrusion = 0.2030` (`20.8%` of value errors — **less than half** the claimed `50.0%` random baseline; **`0.0%`** on all derangements `b"120"` and `b"201"`!), `procedural_error = 0.7745`.
  - **Base 4 (`sum_first`):** `prior_intrusion = 0.3070` (`31.5%` of value errors `< 33.3%`), `procedural_error = 0.6685`.
  - **Base 10 (`sum_first` vs `carry_first`):** `prior_intrusion = 0.1470`, `procedural_error = 0.8500` under `sum_first`, **jumping `3.1x` to `0.4580`** under `carry_first` on the *exact same predictions* (because canonical carry `c_1 in {0, 1}` equals permuted carry `> 50%` of the time, so emitting `'0'` or `'1'` hits `HEX[c_1_perm]`!).
  - **`addressed_ar` (`Base 10`):** A canonical-prior model emits `[IDX] '0'` instead of `[IDX] alphabet[0]` on every non-fixed-point `s_0`, failing `address_ok` (`syntax_ok = False`) before value tokens are checked: `syntax_malformation = 0.9150`, **`prior_intrusion = 0.0070`**!
- **Bug 1b — Non-derangement fixed points falsify the `1 / (B - 1)` chance baseline:**
  `sample_problem` (`inputs.py:441-443`) redraws only `alphabet == canonical` (`S_B \ {id}`, not derangements `D_B`). In `S_B \ {id}`, `60.0%–63.2%` of permutations have fixed points `alphabet[v] == HEX[v]`. Whenever `expected_value` is a fixed point, `HEX[v] == expected_token`, so **zero** of the `B - 1` wrong in-alphabet symbols can trigger `PRIOR_INTRUSION`. Across `S_B \ {id}`, the exact uniform-wrong-symbol share of `prior_intrusion / (prior_intrusion + procedural_error)` is `(B - 1)! / (B! - 1)`, **not** `1 / (B - 1)`:
  - `B = 3`: **`40.00%`** actual vs `50.00%` documented (`20%` relative bias)
  - `B = 4`: **`26.09%`** actual vs `33.33%` documented (`22%` relative bias)
  - `B = 8`: **`12.50%`** actual vs `14.29%` documented
  - `B = 10`: **`10.00%`** actual vs `11.11%` documented
  Moreover, `EvalMetrics.prior_intrusion` divides by `num_problems` (including `exact_match`, `out_of_alphabet`, and `syntax_malformation`), whereas `spec/task.md:169` and `prior-override.json:8` compare it directly against `1 / (B - 1)` (a conditional share among in-alphabet value errors).
- **Additional `prior-override.json` study design trap (`p_prior` calibration):**
  When `B = 10` and `p_prior = 0.5`, the remaining `50%` of training problems draw `10` symbols from the `240`-byte pool. For any single ASCII digit `'d'`, `P(non-prior draw assigns 'd' to a non-canonical rank) = (9 / 240) * 0.5 = 0.01875`, vs `0.50` canonical from the prior arm — so `'d'` STILL has its canonical value **`96.4%`** of the time marginally, and **`> 99.999%`** of the time conditional on all prompt symbols being in `'0'..'9'`! Sweeping `p_prior in {0.0, 0.5, 0.9, 1.0}` misses the entire phase transition; include small values (`0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0`) or a `symbol_pool = HEX[:10]` control arm, and fix `eval_ood_bases = ""` on `p_prior = 1.0` runs (or document that `p_prior = 1.0` leaves `230/240` `SymbolSet.ALL` token coordinates completely untrained).
- **Recommended fix before running `prior-override`:**
  1. Compare predictions against **both** the full canonical-arithmetic reference `reference_add(SymbolSet.HEX[:B], a_clipped_or_canonical, b)` (true canonical-prior computation when all operands lie in `HEX[:B]`, as they always do on `permuted`) and glyph-only unembedding intrusion (`HEX[expected_value]`), or log canonical-oracle agreement directly as a separate metric alongside `prior_intrusion`.
  2. Either sample derangements (`all(a != c for a, c in zip(alphabet, canonical))`) on `permuted` so every rank has `1 / (B - 1)` wrong-glyph prior baseline, or document `(B - 1)! / (B! - 1)` and compare `prior_intrusion / (prior_intrusion + procedural_error)`.

---

### [C-2] CRITICAL (`successor/output-corruption-eval` & Note 3 of `output-corruption-training`): Unwired corruption-eval probes, no saved `.pt` checkpoints, and 3 probe bugs

- **Where:**
  - `experiments/successor/train_and_evaluate.py:80-104, 167-224`
  - `experiments/successor/config.py:94-100, 422-459`
  - `experiments/successor/inputs.py:195-201` (`corrupt_output_tokens`)
  - `experiments/successor/variants/ar/evaluation.py:249-350` (`evaluate_output_corruption_ar`)
  - `experiments/successor/variants/cls/evaluation.py:338-460` (`evaluate_output_corruption_cls`)
- **Blocker 1 — Unwired probes & discarded model weights:**
  `evaluate_output_corruption_ar` and `evaluate_output_corruption_cls` have **zero non-test call sites** anywhere in `experiments/` or `yessir/`. `SuccessorConfig` exposes `--output-corruption-rate` and `--output-corruption-type` for **training only** (`run.py` builds clean eval splits), and `train_and_evaluate` neither calls the corruption probes, nor saves `model.state_dict()` to `out_dir`, nor returns `model`. Any run launched today via `./yessir.sh run` or Vertex AI discards its trained weights on exit and cannot be probed for `output-corruption-eval` or Note 3 of `output-corruption-training`.
- **Bug 2a (HIGH) — `OUT_OF_ALPHABET` samples dead vocabulary bytes from `SymbolSet.ALL` instead of `symbol_pool` (and crashes at `B = 240`):**
  In `corrupt_output_tokens` (`inputs.py:195-200`):
  ```python
  alphabet_set = set(alphabet_tokens)
  outside_pool = [s for s in SymbolSet.ALL if s not in alphabet_set]
  if not outside_pool:
      raise ValueError("OUT_OF_ALPHABET corruption requires alphabet size < 240 ...")
  ```
  When a model is trained with `symbol_set = "decimal"` (`10` bytes), `"hex"` (`16` bytes), or `symbol_pool_size = 16` (`B = 4`), `224` to `236` of the `236` bytes in `outside_pool` were **never seen anywhere in training**. Their Layer-0 `q_proj / k_proj / v_proj` input columns (`0..239`) received zero data gradient throughout training and decayed toward `0` under `AdamW(weight_decay = 0.01)`! Injecting those bytes confounds "symbol outside the current prompt's alphabet" with "dead, unlearned embedding coordinate" (`94.9%–100%` of injected tokens). And at `B = 240`, `outside_pool` is empty and raises `ValueError`.
  Pass `symbol_pool` into `corrupt_output_tokens` so `outside_pool = [s for s in symbol_pool if s not in alphabet_set]` (requiring `len(alphabet_tokens) < len(symbol_pool)`), or split `OUT_OF_ALPHABET_IN_POOL` vs `UNSEEN_SYMBOL`.
- **Bug 2b (MEDIUM) — Unseparated `rng = random.Random(seed)` collides Problem 0's sampling bits with Problem 0's corruption bits:**
  In `SuccessorArDataset` / `SuccessorClsDataset`, corruption uses `random.Random(f"{seed}:corrupt")`, domain-separated from `iter_problems(..., seed=seed)`. In `evaluate_output_corruption_{ar,cls}` (`ar/evaluation.py:293`, `cls/evaluation.py:390`), `rng = random.Random(seed)` (typed `seed: int = 0`). If a caller passes `seed = config.eval_seed` (`999`) to both `iter_problems(..., seed=999)` and `evaluate_output_corruption_*(..., seed=999)`, Problem 0's corruption `rng` replays the exact initial Mersenne Twister bits that generated Problem 0's `(alphabet, x)` (`75%` deterministic `corrupted_o_0 == x[0]` at `B = 4` empirically!). Widen `seed: int | str = 0` and initialise `random.Random(f"{seed}:corrupt_probe")`.
- **Bug 2c (MEDIUM) — Silent `include_offset: bool = False` default mismatch:**
  Both `evaluate_output_corruption_ar` and `evaluate_output_corruption_cls` default `include_offset: bool = False`. Calling them on an `include_offset = True` model without remembering `include_offset = True` silently strips `[OFFSET] [SEP]` from every prompt (`token_type_pe` will never raise, only collapse accuracy).
- **Study lever note:** `corrupt_positions` is a fixed `Sequence[int]` across all problems in one call; to sweep corruption *count* `m` independently of *recency* (`output-corruption-eval.json` Note 2), either average across calls over `itertools.combinations(range(L - 1), m)` or support per-problem random `m`-subsets.

---

### [C-3] CRITICAL (`addition/length-interpolation`): Unimplemented interior length-gap training & `interp_len` split, plus 3 implementation traps

- **Where:** `studies/addition/length-interpolation.json:1-13`, `experiments/addition/config.py:124-126, 286-308, 412-456`, `experiments/addition/inputs.py:385-555`, `web/src/lib/splits.ts:10-16`
- **Current status:** Correctly flagged in `length-interpolation.json` Note 4: `AdditionConfig` currently supports only a single contiguous `[min_length, max_length]` interval (`L_a, L_b ~ Uniform(min_length..max_length)`), with no `length_ranges` / `exclude_min_length..exclude_max_length` / `eval_interp_lengths` support.
- **Conceptual framing to document in `length-interpolation.json`:**
  Suppose training uses `L_a, L_b in [1, 8] U [13, 20]` and `interp_len` evaluates `L_a, L_b in [9, 12]`. Because training problems with `L = 13..20` **already traverse every column index `k = 0..20`**, every sinusoidal `position_id = 0..20` (`cls`, `step_fork`, `step_ar`), every multi-digit base-`B` address `addr(0)..addr(20)`, and every non-terminal carry/sum computation at `k = 9..12` **are seen densely during training**! What training *never* observes in `[9, 12]` is:
  1. `OPERAND_A` / `OPERAND_B` prompt lengths `9..12` (affecting causal-mask prefix length in NoPE variants `ar`, `step_ar`, `addressed_step_ar`), and
  2. **Halting (`FLAG_FINISHED` / `[EOS]`) at terminal step `K in {8..12}`** (`max(L_a, L_b) in 9..12`).
  Thus `length-interpolation` specifically isolates **compositional halting / operand-end detection** at unseen intermediate stopping columns, cleanly dual to `length-extrapolation` (which tests unseen column positions/addresses `k > 20`).
- **Three concrete traps to avoid when implementing `length-interpolation`:**
  1. **Asymmetric `(L_a, L_b)` contamination:** In training `[1, 8] U [13, 20]`, draw `L_a` and `L_b` from the union (note that `(L_a = 5, L_b = 15)` still has `max(L_a, L_b) = 15 in [13, 20]`, so halting at `K in 8..11` remains `100%` held out!). Conversely, in `interp_len`, **both** `L_a` and `L_b` must lie in `[9, 12]` (otherwise `(L_a = 10, L_b = 18)` has `max = 18` and tests in-domain halting!).
  2. **`include_alphabet = False` silent length clamping (`inputs.py:451-452`):** `eff_min_length = max(min_length, base)` clamps `B = 10` problems to `L >= 10`. On `[1, 8] U [13, 20]` with `include_alphabet = False` and `B = 10`, clamping `[1, 8]` up to `10` would **silently leak `B = 10` training problems straight into the held-out `[9, 12]` gap**! Filter valid ranges per base `[r for r in ranges if r.max >= base]` (clamping only `r.min = max(r.min, base)` when `max(r.min, base) <= r.max`), and raise `ValueError` if no range survives.
  3. **Domain-separated split seed & UI registration:** Give `interp_len` its own seed `f"{eval_seed}:interp_len"` (never reusing `:id` or `:extrap_len`), add `"interp_len"` to `EvalSplitName`, and verify `web/src/lib/splits.ts` keeps `"interp_len"` as a top-level split (it will, since `"interp_len"` does not match `/_base\d+_/`).

---

### [H-1] HIGH (`addition/carry-chain-injection` & all `addition` studies): One-sided carry-chain injection creates a `99.45%–99.97%` local `B - 1` shortcut, `(B - 1):1` trigger skew, and lacks a carry-ripple eval split/metric

- **Where:** `experiments/addition/inputs.py:460-469`, `experiments/addition/config.py:128-145, 412-456`, `experiments/addition/evaluation.py:220-236`
- **Flaw 1 — `100%` triggered `B - 1` runs (`0%` un-triggered `B - 1` foils):**
  When `sample_problem` injects a carry chain (`inputs.py:461-469`), it *always* forces column `i` to generate a carry (`a_vals[i] + b_vals[i] >= B`) and columns `i + 1 .. i + m` to satisfy `a_vals[j] + b_vals[j] == B - 1`:
  - Under natural uniform digits (`p_chain = 0.0`, `B = 10`), `v_a + v_b == 9` occurs with probability `1 / B = 0.10`, so a `3`-column run of `9`s occurs naturally with probability `~10^-3`, and an un-triggered `9`-run (`c = 0 => o_j = s_9, c_{j+1} = s_0`, e.g. `9992 + 0007 = 9999`) is slightly *more* common than a triggered one (`P(c_k = s_1 | 3-col run of B-1) = 34.7%` empirically across `200,000` `B = 10, L = 1..20` problems).
  - Under **`p_chain = 0.25`** (the default for both training AND `eval_p_chain`!), `P(c_k = s_1 | 3-col run of B-1)` jumps to **`99.45%`**!
  - Under **`p_chain = 1.0`**, `P(c_k = s_1 | 3-col run of B-1)` reaches **`99.97%`**!
  In parallel/single-step variants (`cls` or `step_fork`) — or at limited depth — a model does **not** need `O(L)` global carry-lookahead back to column `0` to ace injected chains: attending locally to `2–3` neighbouring columns `[k - 2, k]` and predicting `c_k = s_1, o_k = s_0` whenever `a_j + b_j == B - 1` locally achieves **`> 99.4%` accuracy** on long `B - 1` chains while failing completely on un-triggered `9992 + 0007 = 9999`!
  - **Fix:** Inject `50%` triggered chains (`a_i + b_i >= B`) and `50%` un-triggered `B - 1` foil chains (`a_i + b_i <= B - 2`, forcing `c_{i+1} = s_0` so `o_j = s_{B-1}, c_{j+1} = s_0` across all `m` columns!).
- **Flaw 2 — `(B - 1):1` skew on trigger-column operand pairs:**
  `inputs.py:464-465` samples:
  ```python
  a_vals[i] = rng.randint(1, base - 1)
  b_vals[i] = rng.randint(base - a_vals[i], base - 1)
  ```
  `P(a_i = v_a, b_i = v_b) = 1 / ((B - 1) * v_a)`, which is **not** uniform over the `B * (B - 1) / 2` carry-generating pairs: in base `10`, `(a_i = 1, b_i = 9)` is sampled **`9x` (`(B - 1)x`) more often** than `(a_i = 9, b_i = 1)` (`11.14%` vs `1.19%` empirically). Sample uniformly from the `B * (B - 1) / 2` pairs (e.g. draw `(u, v)` uniformly from `B^2` until `u + v >= B`, or triangular inverse-CDF).
- **Flaw 3 — Dilution of `id` eval split & `carry_accuracy`:**
  With `eval_p_chain = 0.25`, `~9.75%` of `L = 1..20` problems have `min(L_a, L_b) == 1` (`n_shared < 2`, skipping injection), so `~77.4%` of `id` problems are non-injected, and `EvalMetrics.carry_accuracy` (`evaluation.py:222`) pools *every* step with `c_k != s_0 or c_{k+1} != s_0` (`42.5%–72.5%` of all steps even at `p_chain = 0.0` are trivial 1-column carries!). Add a dedicated `carry_chain` eval split (`p_chain = 1.0` with `50/50` triggered vs foil chains, `min_length >= 4`) or log accuracy conditioned on ripple distance `>= 3`.

---

### [H-2] HIGH (`successor/residual-scratchpad-size`): `d_scratch = 0` still leaves `14` (`ar` / `cls nope`) vs `26` (`cls token_type_*`) permanently-zero input coordinates, plus `2.2x–2.4x` parameter scaling

- **Where:** `yessir/embedding.py:27-30, 131-156`, `yessir/vocab.py:16-44`, `experiments/successor/inputs.py:32-40, 313-366`, `studies/successor/residual-scratchpad-size.json:5-9`
- **Finding 1 — Hidden zero-input scratchpad coordinates inside `0..255` and `256..271`:**
  Note 3 of `residual-scratchpad-size.json` sets `symbol_set = all, symbol_pool_size = null, fixed_d_model = false` specifically so that *"unused symbol coordinates do not act as free zero-input scratchpad dimensions"* at `d_scratch = 0`.
  However, even when all `240` symbol bytes `0x00..0xEF` are active:
  - In `ar` and `cls (nope)` (`d_model = 256` at `d_scratch = 0`), the only non-symbol `input_ids` that ever appear in unpadded positions are `BOS (242)` and `SEP (240)` (`PAD (241)` is masked out by `key_padding_mask` / `lengths`, and `EOS (243)` is a label only). Coordinates **`{241, 243..255}` (`14` dimensions!)** are strictly `0.0` at every real token position at Layer 0 input — algebraically **indistinguishable** from `d_scratch = 14`!
  - In `cls (token_type_pe)` (`d_model = 304` at `d_scratch = 0`) and `cls (token_type_nope)` (`d_model = 272`), `TokenType` only uses `0..3` (`SPECIAL, ALPHABET, INPUT, OUTPUT`, or `0..4` when `include_offset = True`) inside the `16`-class `F.one_hot(token_type_ids, num_classes=16)` slice (`256..271`). Coordinates **`260..271` (`12` extra dimensions, or `11` with `include_offset = True`)** are ALSO strictly `0.0` at every position — giving `cls (token_type_*)` **`26` free zero-input scratchpad dimensions** at nominal `d_scratch = 0` vs **`14`** in `cls (nope)` and `ar`!
  Notice that `14` and `26` are **comparable to or larger than** the swept points `d_scratch = 8` and `d_scratch = 16` in Note 2!
- **Finding 2 — Coupled `d_head` (`32 -> 64`) and parameter count (`2.19x–2.40x`) growth:**
  Sweeping `d_scratch = 0 -> 256` with `fixed_d_model = false, n_layers = 6, n_heads = 8, d_ff = 1376`:
  - `ar` / `cls (nope)`: `d_model` grows `256 -> 512`, `d_head` doubles **`32 -> 64`**, parameters grow **`7,921,152 -> 18,978,816`** (`2.40x` in `ar`) and **`8,052,480 -> 19,241,472`** (`2.39x` in `cls nope`).
  - `cls (token_type_pe)`: `d_model` grows `304 -> 560`, `d_head` grows **`38 -> 70`**, parameters grow **`9,760,368 -> 21,690,480`** (`2.22x`).
  Document the exact effective zero-coordinate floor (`14 + d_scratch` vs `26 + d_scratch`) in `residual-scratchpad-size.json`, and include a fixed-`d_model = 512` control arm if you want to separate residual-stream dimensionality / `d_head` / parameter count from zero-initialised subspace width.

---

### [H-3] HIGH (`successor/memorisation-vs-in-context`): Constructive refutation of the `B + 1 <= n_heads` 1-layer expressivity floor on `B`-symbol pools, plus `62%–99.8%` train/eval overlap at `L = 4`

- **Where:** `studies/successor/memorisation-vs-in-context.json:5-10`, `yessir/embedding.py:85-156`, `yessir/blocks.py:51-73, 336-425`, `experiments/successor/inputs.py:446-455`
- **Finding 1 — Note 4's `B + 1 <= n_heads` capacity-floor claim is mathematically false on `decimal` (`B = 10`) and `hex` (`B = 16`):**
  Note 4 states:
  > *"With n_heads = 8, a 1-layer token_type_pe (or 2-layer NoPE) transformer can only solve permuted alphabets via a multi-head + single-MLP table when B + 1 <= n_heads (fetching x_k and every prompt slot into separate heads at once); use decimal (B = 10) or hex (B = 16) so that shortcut is capacity-blocked and genuine induction is required."*
  Two errors here:
  1. Even a naive one-slot-per-head table needs **`B` heads, not `B + 1`**, because cyclic `+1` over `B` distinct symbols is determined by `B - 1` slots (`s_0 .. s_{B-2}` determine `s_{B-1}` as the unique remaining symbol of the fixed `B`-symbol set!).
  2. Much more importantly, **a single attention head has `d_head = 64 >= B`**, and on a fixed `B`-symbol pool (`SymbolSet.DECIMAL` or `SymbolSet.HEX`), all `B` byte embeddings `{e_{c_0}, ..., e_{c_{B-1}}}` are **mutually orthogonal unit vectors**! Therefore **only `2` heads** are needed in Layer 1 of `token_type_pe` (or Layer 2 of NoPE):
     - **Head 0** attends by `position_id = k` on `INPUT` to read `u = e_{x_k}` into coordinates `0..B-1` of the scratchpad.
     - **Head 1** attends across `ALPHABET` (`position_ids = 0..B-1`) with distinct fixed rank logits `beta_0 < beta_1 < ... < beta_{B-1}`, producing softmax weights `alpha_r = exp(beta_r) / sum_j exp(beta_j)` and writing `h = sum_{r=0}^{B-1} alpha_r e_{s_r}` into coordinates `B..2B-1` of the scratchpad! Because `{e_{s_r}}` are orthonormal, coordinate `c` of `h` equals `alpha_{rank(c)}` — **losslessly encoding the entire permutation `pi` in one head**, with a **permutation-invariant `RMSNorm` norm** (`||u||^2 + ||h||^2 = 1 + sum_r alpha_r^2 = const`)!
     - **Single `SwiGLU` FFN (`d_ff = 1376`):** For each ordered pair `(a, b)` of distinct pool symbols (`B * (B - 1) = 90` pairs at `B = 10`; `240` pairs at `B = 16`), `4` SwiGLU units implement a bump detector on `(h_b - alpha_1 h_a)` gated by `u_a == 1` (plus `B` wrap-around units for `h_a == alpha_{B-1}` and `h_b == alpha_0`) and write `e_b` directly to the output! Total hidden units required: `4 * B * (B - 1) + 2 * B = 380 <= 1376` (`B = 10`) or `992 <= 1376` (`B = 16`)!
  Consequently, if `n_layers = 1` (`token_type_pe`) fails on `B = 10` or `B = 16` with `symbol_set = decimal/hex`, that is an **optimisation / sample-complexity failure**, NOT a hard expressivity floor — whereas on `symbol_set = all` (`240`-byte pool, `d_head = 64 < 240`, `minimum-depth.json`), `1`-layer `token_type_pe` genuinely hits the capacity bottleneck. Reword Note 4 accordingly (or add a `symbol_set = all` permuted arm).
- **Finding 2 — `L = 4` (`Note 3`) still suffers `62.3%–99.8%` verbatim train/eval overlap in fixed-order mode (`resample_alphabet = false`):**
  With `resample_alphabet = false`, there is only **1** alphabet, so total distinct inputs is `B^L`:
  - `B = 10, L = 4`: `10^4 = 10,000` strings. Over `max_steps = 5,000` at `batch_size = 32` (`160,000` draws), `1 - (1 - 10^-4)^160000 = 99.99999%` of the entire problem space is memorised verbatim during training (`100%` of `eval` was trained on!). Even at `max_steps = 300` (`9,600` draws), **`61.7%`** of eval problems were seen verbatim!
  - `B = 16, L = 4`: `16^4 = 65,536` strings -> **`91.3%`** overlap at `5,000` steps (`160,000` draws)!
  - **Fix:** Use **`x_length >= 7`** for `B = 10` (`10^7`: `1.6%` overlap at `160k` draws) and **`x_length >= 6`** for `B = 16` (`16^6 = 1.68 * 10^7`: `0.95%` overlap at `160k` draws) so fixed-order mode tests compositional per-position rule lookup rather than whole-sequence memorisation.

---

### [H-4] HIGH (`within-batch-diversity`, `variants-comparison`, `addition/in-domain`): Wall-clock `elapsed_sec` includes asymmetric evaluation rollouts, and `successor` `iter_problems` re-validates all 240 pool bytes on every problem

- **Where:**
  - `yessir/metrics.py:27-43` (`MetricsLogger`)
  - `experiments/successor/train_and_evaluate.py:89-90, 150-218`
  - `experiments/addition/train_and_evaluate.py:118-120, 182-264`
  - `experiments/successor/inputs.py:451` -> `yessir/alphabet.py:87-93`
- **Issue 1 — Unpaused wall-clock timer across asymmetric `evaluate_fn` rollouts:**
  `MetricsLogger` computes `time.monotonic() - self._start_time` without pausing during periodic `evaluate_fn(...)` calls, and neither `train.jsonl` nor `eval.json` records a pure `train_elapsed_sec` field.
  - In `successor/variants-comparison.json`, Note 2 explicitly claims *"backbone FLOPs and periodic rollout overhead are matched"*. In reality, `evaluate_ar` (`ar/evaluation.py:120`) executes **`L + 1` sequential forward passes** per batch chunk (`o_0 .. o_{L-1}` plus `[EOS]`), whereas `evaluate_cls` (`cls/evaluation.py:163`) executes **`L` forward passes** (`+33.3%` extra eval forward passes for `ar` at default `L = 3`, plus `P + L` vs `P + L - 1` training length).
  - In `addition`, `evaluate_ar` and `evaluate_addressed_ar` run **1 continuous `KVCache` rollout** over all `2K + 3` / `4K + 5` tokens, whereas `evaluate_step_ar` (`step_ar/evaluation.py:187-237`) and `evaluate_addressed_step_ar` (`addressed_step_ar/evaluation.py:249-313`) re-encode a fresh growing sequence from scratch at **every column `k = 0 .. K`** (`3 * 41 = 123` uncached forward passes per chunk on `extrap_len`, `O(K^2)` total prefill work!). Comparing `elapsed_sec` across `addition` variants measures evaluator implementation overhead, not just training speed.
- **Issue 2 — `8x` redundant per-problem Python pool validation in `successor` (`within-batch-diversity`):**
  In `experiments/successor/inputs.py:432, 451`:
  ```python
  validated_pool = resolve_symbol_pool(sizes_tuple, x_length, symbols)
  ...
  while True:
      size = rng.choice(sizes_tuple)
      alphabet = create_alphabet(validated_pool, sample_size=size, rng=rng)
  ```
  `validated_pool` was *already* validated once before the `while True:` loop, yet calling `create_alphabet(validated_pool, ...)` inside the loop re-runs `pool = list(symbols)`, `240` `isinstance(symbol, int) / symbol not in SYMBOL_RANGE` checks, and `len(set(pool))` on **every single yielded problem**! In `within-batch-diversity` (`L = 8`), `random_step` (`batch_size = 72`) calls `iter_problems` **`8x` more times per step** (`72` vs `9` in `single_pass`), running on Python's background prefetch thread while holding the GIL (`tuple(rng.sample(validated_pool, size))` skips `100%` of that redundant validation while keeping the **exact** same RNG draw sequence!).

---

### [H-5] HIGH (`successor` `alphabet-size`, `fixed-alphabet-size-ood-offset`, `fixed-offset-ood-alphabet-size`): Pooled `num_eval_problems = 100` starves OOD slices and `wrap_around_accuracy`, single-split `eval.json` drops `wrap_around_accuracy`, and `n = B - 1` wrap semantics invert

- **Where:**
  - `experiments/successor/spec/task.md:122` (`200` problems) vs `experiments/successor/config.py:142` (`num_eval_problems: int = 100`)
  - `experiments/successor/config.py:422-459` (`eval_splits`)
  - `experiments/successor/train_and_evaluate.py:114, 185-202, 220-222`
  - `experiments/successor/evaluation.py:165` (`is_wrap = (alphabet.index(x_k) + offset) >= base`)
- **Bug 1 — `wrap_around_accuracy` is completely omitted from `eval.json` and `eval_splits.json` on single-split runs (`alphabet-size.json`):**
  In `experiments/successor/train_and_evaluate.py:211-222`:
  - `eval.json` writes only `_HEADLINE_KEYS` (`exact_match, step_accuracy, symbol_accuracy, halt_accuracy, out_of_alphabet, wrong_in_alphabet, premature_halt` — **excluding `wrap_around_accuracy`!**).
  - `eval_splits.json` (which uses `metrics.to_dict()`, including `wrap_around_accuracy`) is gated behind `if has_ood_splits:` (`len(eval_entries) > 1`)!
  - In `studies/successor/alphabet-size.json`, every run has a single `alphabet_sizes = "{B}"` and **no OOD splits** (`has_ood_splits == False`). Therefore **`wrap_around_accuracy` — explicitly named in `alphabet-size.json` Note 2 as one of the study's three key diagnostic curves — is absent from `eval.json`, absent from `eval_splits.json` (not written at all), and invisible in `web/`** (retrievable only by manually parsing `id_wrap_around_accuracy` out of `eval.jsonl`)!
  - Also note: in `alphabet-size.json`, at `B = 2, x_length = 3` (`resample_alphabet = true`, `240`-byte pool), `P(wrap)` is fine (`50%`), **except** if anyone runs `B = 2` on a `2`-symbol pool (`2^3 = 8` strings total); and at **`B = 240, x_length = 3, num_eval_problems = 100`**, expected wrap-around steps across the entire `id` split is `300 / 240 = 1.25` (**`28.6%` probability that `id_wrap_around_accuracy` is `null`!**).
- **Bug 2 — Pooled `num_eval_problems = 100` starves `ood_offset_n{n}` and `ood_alphabet_size_b{B}`:**
  Unlike `addition` (which creates a separate `EvalSplit` of `num_eval_problems` for each OOD base `ood_base{b}`), `successor` pools all `K` OOD offsets (`fixed-alphabet-size-ood-offset`) or all `K` OOD alphabet sizes (`fixed-offset-ood-alphabet-size`) into a **single** `num_eval_problems = 100` split and post-hoc groups problems that happened to land on each `n` or `B`:
  - On `fixed-alphabet-size-ood-offset` (`B = 32`, `8` train offsets, `24` OOD offsets) at default `num_eval_problems = 100, L = 3`: each `ood_offset_n{n}` slice averages **`4.17` problems** (`29.3%` chance that at least one OOD offset gets **`0` problems** and is silently omitted from `eval_splits.json`! And for `n = 1` or `2`, expected wrap steps is `0.39`–`0.78`, so `wrap_around_accuracy` is `null` **`45%–68%`** of the time!).
  - On `fixed-offset-ood-alphabet-size` (`eval_ood_alphabet_sizes = "6,12,24,48,96,128"`, `n = 1, L = 3, num_eval_problems = 100`): `ood_alphabet_size_b128` averages `16.7` problems (`50` steps), so expected wrap steps is **`50 / 128 = 0.39`** (**`67.7%` probability of `null`!**).
  - Also note the **spec mismatch**: `experiments/successor/spec/task.md:122` states `200` problems per evaluation split, whereas `SuccessorConfig.num_eval_problems` (`config.py:142`) defaults to `100`. For OOD studies, either evaluate `num_eval_problems` *per OOD value* (matching `addition`) or set `num_eval_problems >= 2000`.
- **Caveat 3 — `is_wrap` semantics at `offset == 0` and `offset == B - 1` (`-1` predecessor shift):**
  `is_wrap = (rank(x_k) + offset) >= B` (`evaluation.py:165`):
  - At `offset == 0` (identity): `rank(x_k) + 0 < B` always, so `wrap_around_accuracy` is deterministically `None`.
  - At `offset == B - 1` (`-1` predecessor shift in `fixed-alphabet-size-ood-offset.json` Note 2): `rank(x_k) + (B - 1) >= B` holds for **every interior left shift `s_1 .. s_{B-1}`** (`(B - 1) / B` of all tokens!) and is **`False`** on the actual left-boundary wrap `s_0 -> s_{B-1}` (`0 + B - 1 < B`)! Keep that algebra in mind when interpreting `wrap_around_accuracy` on `ood_offset_n{B-1}`.

---

## 3. Medium & Low Code, Spec, and Web UI Findings

### [M-1] `EvalMetrics.carry_accuracy` (`addition`) is joint `(o_k, c_{k+1})` step accuracy on carry-active columns, not marginal `c_{k+1}` accuracy
- **Where:** `experiments/addition/evaluation.py:217-236`, `experiments/addition/spec/task.md:148`, `studies/addition/step-order.json:7`
- **Detail:** `digit_accuracy` checks marginal `pred.sum_digit == ref.sum_digit` (`line 216`), whereas `carry_accuracy` checks `step_ok` (`pred.sum_digit == ref.sum_digit and pred.carry_out == ref.carry_out`, `lines 217-226`) on carry-active columns (`c_k != s_0 or c_{k+1} != s_0`). That matches `spec/task.md:148` literally (*"Step accuracy restricted to columns with a non-zero carry"*), **but** in `step-order.json` (`carry_first` vs `sum_first`), a model that predicts `c_{k+1}` `100%` accurately while missing `o_k` gets **`carry_accuracy = 0.0`**, which is easy to misread as "failed to compute carries". Either add `carry_out_accuracy` (marginal `c_{k+1}`) or state explicitly when analysing `step-order` that `carry_accuracy` is joint `(o_k, c_{k+1})` accuracy.

### [M-2] `addition/length-extrapolation.json` Note 2 contains an impossible `(B, max_length)` recommendation and understates `k = 20` / `addressed_step_ar` caveats
- **Where:** `studies/addition/length-extrapolation.json:8-10`, `experiments/addition/inputs.py:132-160`, `experiments/addition/variants/addressed_step_ar/evaluation.py:303-312`
- **Details:**
  1. **Mathematical impossibility in Note 2:** Note 2 suggests *"either pick `(B, max_length)` with no width transition inside `[max_length + 1, eval_extrap_max_length]` ... or evaluate per-length slices below and above `B^2`"*. For **any** base `B >= 2` and **any** `max_length >= 1`, the highest training column `K_train = max_length` has `d`-digit base-`B` addresses (`B^{d-1} <= max_length < B^d`), so the next address-width transition `B^d` satisfies `B^d <= B * max_length`. Whenever `eval_extrap_max_length >= 2 * max_length` (such as default `20 -> 40`), `[max_length + 1, eval_extrap_max_length]` is **guaranteed** to cross `B^d` (`B = 2` crosses `32`; `B = 4` crosses `64`? Wait: for `B = 4, max_length = 20`, `4^2 = 16 <= 20 < 64 = 4^3`—so `width = 3` is stable on `[21, 40]`, **EXCEPT** the MSD digit `addr[2]` only ever took value `s_1` (`16..20`) during training and transitions to **unseen MSD digit `s_2` at `k = 32 = 2 * 16 <= 40`**! In general, for EVERY `B >= 2` and EVERY `max_length`, `k_transition = (floor(max_length / B^{d-1}) + 1) * B^{d-1} <= max_length + B^{d-1} <= 2 * max_length`, so either a new address width or an unseen MSD digit value *always* occurs inside `[max_length + 1, 2 * max_length]`!).
  2. **Overflow-only `k = max_length` exposure affects `B = 2` and `B = 4`, not just `B = 10`:** At `max_length = 20`, column `k = 20` is reached in training *only* on final carry-out (`a_{20} = b_{20} = s_0, c_{20} = s_1 => o_{20} = s_1, c_{21} = s_0, halt = True`): in `B = 2` (`20 = 10100_2`), `B = 4` (`20 = 110_4`), and `B = 10` (`20 = 20_10`), `addr(20)` was associated `100%` of the time in training with `o = s_1, c_out = s_0, halt = True`, whereas on `extrap_len` (`L > 20`) column `20` has arbitrary operands and `halt = False`.
  3. **`address_accuracy` is `None` in `addressed_step_ar`:** Note 2 discusses address extrapolation across `addressed_ar` and `addressed_step_ar`, but in `addressed_step_ar` the harness supplies `[IDX] addr(k)` (`track_addresses = False`, so `address_accuracy` is `None`; only `addressed_ar` emits and scores predicted addresses).

### [M-3] `addition/base-interpolation` & `base-extrapolation` address-slot and `include_alphabet=False` caveats
- **Where:** `studies/addition/base-interpolation.json`, `studies/addition/base-extrapolation.json`, `experiments/addition/spec/variants/addressed_ar.md:107-116`, `experiments/addition/inputs.py:451-452`
- **Details:**
  1. **Unseen base-3 address digit values on `ood_base3` (`base-interpolation`):** With default `bases = "2,4,8,10"` and `max_length = 20`:
     - In training: `B = 2` has `3..5`-digit addresses using `{s_0, s_1}`; `B = 4` has `3`-digit addresses up to `20 = (0, 1, 1)_4` (so `addr[1] in {s_0, s_1}` and `addr[2] == s_1`, **never `s_2`**!); `B = 8, 10` have at most `2`-digit addresses (`20 = (4, 2)_8 = (0, 2)_{10}`).
     - On `ood_base3` (`L = 1..20`): columns `k = 15..17` (`(0, 2, 1)_3 .. (2, 2, 1)_3`) place **`s_2` at `addr[1]` in a 3-digit address**, and columns `k = 18..20` (`(0, 0, 2)_3 .. (2, 0, 2)_3`) place **`s_2` at `addr[2]`** — neither combination ever occurred in `{2, 4, 8, 10}` training! This affects `43.75%` of `ood_base3` problems (`max(L_a, L_b) >= 16`) and is undocumented in `addressed_ar.md:107-116`.
  2. **`include_alphabet = False` skews training lengths by base (`base-extrapolation`):** Because `eff_min_length = max(min_length, base)` (`inputs.py:451`), training with `bases = "2,3,4,6,8,10", min_length = 1, max_length = 20, include_alphabet = False` draws `B = 2` lengths from `2..20` (`mean = 11.0`) vs `B = 10` lengths from `10..20` (`mean = 15.0`), correlating larger bases with longer prompts unless `min_length >= max(all_train_and_eval_bases)` (e.g. `min_length = 20, max_length = 25` when `eval_ood_bases` reaches `20`).
  3. **Prompt length `L = 2` with `2`-digit addresses (`base-extrapolation`):** Training on `{2, 3, 4}` (`max_length = 20`) only ever sees `2`-digit addresses when operand length `L >= B >= 2` (`k >= 2`), and on `ood_base{12,16,20}`, `~22%` of problems have `max(L_a, L_b) <= 11` (all `1`-digit addresses, seen cleanly). Wait — the reverse holds if training *only* on large bases `{12, 14, 16}` (`max_length = 10`, `1`-digit addresses only) and extrapolating to `ood_base2` (`5`-digit addresses!). Keeping small bases (`2, 4`) in `bases` avoids unseen address widths on larger OOD bases.

### [M-4] `successor/minimum-depth` & `variants-comparison`: `ar` vs `cls (nope)` changes 4 things simultaneously, not just the output head matrix
- **Where:** `studies/successor/minimum-depth.json:10`, `studies/successor/variants-comparison.json:7-10`, `yessir/heads.py:49, 79-82`, `yessir/training.py:486-550`
- **Verified exact numbers (`d_model = 512, n_heads = 8, d_ff = 1376`):**
  1. **Parameters & final normalisation:** At every depth `n_layers in {1, 2, 3, 4, 6}`, `cls (nope)` has **`+262,656` extra trainable parameters** over `ar` (`3,425,792` vs `3,163,136` at `L = 1`; `19,241,472` vs `18,978,816` at `L = 6`), consisting of `2 * 512 * 256 = 262,144` head projection weights **plus `512` learnable `RMSNorm(gain=True)` weights** (`SubspaceLMHead` uses gain-free `RMSNorm(gain=False)` and starts at step 0 with a strong identity self-copy logit on `input_ids[b, t]`).
  2. **Halting target & sequence length:** `cls` feeds length `P + L - 1` and predicts `(o_k, flag_k)` via two separate heads at `L` positions; `ar` feeds length `P + L` and must predict `(o_0, ..., o_{L-1}, [EOS])` on the **single** `0..255` symbol subspace across `L + 1` positions.
  3. **Summed 2-head loss vs averaged single-head loss (`~2x` step-0 gradient norm):** `parallel_classification_cross_entropy` **sums** `loss_symbol + loss_flag` (verified step-0 loss `11.1585`, gradient norm **`3.1753`**, immediately clipped by `max_grad_norm = 1.0`!), whereas `next_token_cross_entropy` **averages** across `L + 1` tokens (verified step-0 loss `5.6500`, gradient norm **`0.9037`**, unclipped at step 0!).
  4. **Depth-floor recommendation (`minimum-depth.json` Note 2):** Prefer `B >= 8` (such as default `B = 32`) rather than `B = 3` so `B > n_heads = 8` blocks gathering all `B` alphabet tokens into separate heads in Layer 2 of `token_type_nope` without relying solely on `d_head = 64 < 240` and `d_ff = 1376`.

### [M-5] Live bugs in `web/` (`ConfigBuilder.tsx`, `studies.ts`, `splits.ts`, `charts.tsx`)
- **Where:**
  - `web/src/components/ConfigBuilder.tsx:112-135, 160-174, 238-251, 399, 479`
  - `web/src/lib/studies.ts:25-42`
  - `web/src/lib/splits.ts:10-16` & `web/src/pages/[experiment]/runs/[run]/index.astro:58`
  - `web/src/components/charts.tsx:326, 567-578`
- **Verified UI bugs:**
  1. **Every `successor ar` config is permanently marked Invalid (`NaN`) in `ConfigBuilder.tsx`:** `successorChecks()` (`lines 115-128`) evaluates `Number(values.d_position)` (`NaN` because `SuccessorArConfig` has no `d_position` field!) and `String(values.embedding_mode)`, producing `dModel = NaN`, firing `"d_model (NaN) must be divisible by n_heads (8)"`, and **disabling the Copy command button** for `successor ar`!
  2. **Switching variants in `ConfigBuilder.tsx` clobbers target-variant defaults (`lines 238-251`):** `selectVariant()` copies every shared field from `values`, even untouched defaults from the previous variant! Clicking `cls` -> `ar` (or `cls` -> `addressed_ar` in `addition`) copies `d_scratch = 208` over `256` (silently shrinking `d_model` from `512` to `464`!), and clicking `cls` -> `addressed_step_ar` copies `embedding_mode = "token_type_pe"` over `"nope"`.
  3. **Missing config validations in `ConfigBuilder.tsx`:** `validateConfig()` (`line 172`) runs **zero** cross-field checks for `"addition"`, and `successorChecks()` omits `d_position >= 4` / `d_position == 32` (`fixed_d_model`), `!resample_alphabet && symbol_pool_size !== null`, `alphabet_sizes` / `offsets` / `eval_ood_*`, and `output_corruption_rate == 0 && output_corruption_type != "wrong_in_alphabet"`; clearing an optional `str` field writes `""` instead of `null` (`line 399`).
  4. **`sweptSetting()` (`studies.ts:26, 33-42`) breaks `seed-stability` and multi-condition sweeps, and `SweepChart` sorts mixed `null`/numeric `symbol_pool_size` lexicographically (`charts.tsx:568-571`):**
     - `IGNORED_FOR_SWEEP = new Set(["seed", "eval_seed"])` prevents `addition/seed-stability` (`kind: "sweep"`) from ever rendering a `SweepChart` or `"sweeps seed"` label.
     - Varying `(embedding_mode, n_layers)` in `minimum-depth` or `(embedding_mode, d_scratch)` in `residual-scratchpad-size` inside one study gives `varying.length > 1`, returning `null` and hiding `SweepChart`.
     - In `symbol-pool-size`, mixing `symbol_pool_size = 4, 8, 16, 32, 64, 128` with `null` (`240`) causes `points.every((p) => p.numeric !== null)` to be `false`, sorting x-ticks alphabetically as `128, 16, 32, 4, 64, 8, null`!
  5. **`topLevelSplits()` (`splits.ts:13`) and `slicesOf()` (`runs/[run]/index.astro:58`) ignore `successor` OOD slices:** Both regexes match only `/_base\d+_/`, so `successor`'s `ood_alphabet_size_b{B}` and `ood_offset_n{n}` keys are treated as top-level splits rather than expandable per-slice breakdowns, and `EvalChart` (`charts.tsx:326`) silently truncates past `SERIES_SLOTS = 8` series (dropping `17` of `25` curves on `fixed-alphabet-size-ood-offset`!).

### [M-6] Study detail pages (`web/`) and `eval.json` report only the final training step, hiding mid-training OOD peaks vs overtraining decay
- **Where:** `experiments/addition/train_and_evaluate.py:251-276`, `experiments/successor/train_and_evaluate.py:210-222`, `web/src/pages/[experiment]/studies/[slug]/index.astro:31-60`
- **Detail:** `eval.jsonl` records every periodic checkpoint, whereas `eval.json` (and every Study table / `SweepChart` / `StudiesList` bar in `web/`) reads **only the final step**. Several study notes (`seed-stability` Note 3, `base-interpolation` Note 3, `length-extrapolation`) explicitly highlight non-monotonic OOD trajectories that peak mid-training and decay under overtraining; inspecting only `eval.json` or the Study page table can invert rankings between two variants or seeds unless peak vs final metrics from `eval.jsonl` are checked.

### [L-1] Low-severity edge-case code bugs (`addition` & `successor`)
1. **`_parse_addressed_ar_rollout` corrupted-`Q_0` misattribution (`experiments/addition/variants/addressed_ar/evaluation.py:187-207, 260-264`):** When `use_query_tokens = True`, if the final generated block (`k = K`) has a valid `[IDX] + addr(K)` header and full `4`-token body `[non_query_byte, v_0, QUERY_CARRY, v_1]` followed by `[EOS]`, `first_query_idx` skips the corrupted `Q_0` and lands on `Q_1` (`i == 3`). Because `len(block) - first_query_idx == 2 < 4` and `terminated_with_eos` is `True`, `truncated_query_body_eos` fires falsely — setting `address_ok = False`, `halt_ok = False`, and overwriting `sum_digit = EOS, carry_out = EOS` (reproduced empirically: `address_accuracy` drops on a valid address header). Fix: check `len(block) >= 1 + expected_addr_len + body_len` before treating `first_query_idx > expected_addr_len` as an address-length or truncation error.
2. **`addressed_step_ar` standalone helpers default to `TOKEN_TYPE_PE` while `AdditionAddressedStepArConfig` defaults to `NOPE` (`experiments/addition/variants/addressed_step_ar/{inputs.py:39, generation.py:44, evaluation.py:55}` vs `experiments/addition/config.py:617`):** `run_addition_addressed_step_ar` passes `config.embedding_mode` explicitly, so CLI runs work, **but** calling `rollout_addressed_step_ar(model, ...)` or `evaluate_addressed_step_ar(model, ...)` in a notebook/test on a default `AdditionAddressedStepArConfig` model without `embedding_mode=EmbeddingMode.NOPE` raises `ValueError: token_type_ids must be None when use_token_type=False`.
3. **Standalone `SuccessorArDataset` / `SuccessorClsDataset` CLIs silently ignore `output_corruption_type` when `output_corruption_rate == 0.0` (`experiments/successor/variants/{ar,cls}/dataset.py:68-87`):** `SuccessorConfig.__post_init__` (`config.py:283-289`) raises `ValueError` to prevent accidental no-op configs, whereas constructing `Successor{Ar,Cls}Dataset(output_corruption_rate=0.0, output_corruption_type=...)` directly or via `python -m experiments.successor.variants.ar.dataset --output-corruption-type out_of_alphabet` silently produces uncorrupted examples.

---

## 4. Per-Study Pre-Run Checklists & Note Refinements (All 20 Studies)

### A. `addition` Studies (9)

1. **`addition/in-domain`** (`READY WITH CAVEATS`)
   - **Pre-run controls:** Remember `step_ar` and `step_fork` draw **1 column step per dataset item** (`batch_size = 32` -> `32` column steps/step), whereas `cls`, `ar`, and `addressed_ar` supervise all `K + 1` columns (`~14.7` columns/problem -> `~470` column steps/step at `batch_size = 32`!). Either match total supervised column steps via `max_steps` / `batch_size`, or plot accuracy against `tokens` (from `train.jsonl`) as well as optimizer `step`.
   - **Caveats:** Do not compare `elapsed_sec` across variants without subtracting `evaluate_step_ar` / `evaluate_addressed_step_ar` rollout time **[H-4]**; interpret `carry_accuracy` as joint `(o_k, c_{k+1})` accuracy **[M-1]**.

2. **`addition/carry-chain-injection`** (`READY WITH CAVEATS`)
   - **Recommended before running:** Add `50%` un-triggered `B - 1` foil chains (`a_i + b_i <= B - 2`) alongside triggered chains, fix the `(B - 1):1` `(a_i, b_i)` skew, and add a dedicated `carry_chain` eval split (`p_chain = 1.0`, `min_length >= 4`) **[H-1]**. If running as-is, test trained models on manual un-triggered `9992 + 0007` foils before claiming true `O(L)` carry propagation.

3. **`addition/step-order`** (`READY WITH CAVEATS`)
   - **Pre-run controls:** Keep `p_prior = 0.0` unless **[C-1]** is fixed first (`prior_intrusion` shifts `3.1x` between `sum_first` and `carry_first` on identical predictions!). Remember `step_fork` and `cls` emit `(o_k, c_{k+1})` in parallel (`step_order` is absent from `AdditionClsConfig` and `AdditionStepForkConfig` by design; Note 2 accurately lists the 4 sequential variants `step_ar, ar, addressed_step_ar, addressed_ar`). Report `digit_accuracy` alongside `step_accuracy` because `carry_accuracy` is joint `(o_k, c_{k+1})` **[M-1]**.

4. **`addition/prior-override`** (**`BLOCKED`**)
   - **Unblock steps:** Fix `_classify_value_mismatch` (or add a full canonical-arithmetic oracle match metric), fix or document the `(B - 1)! / (B! - 1)` vs `1 / (B - 1)` non-derangement baseline and conditional denominator **[C-1]**, sweep fine-grained low `p_prior` values (`0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0`), and set `eval_ood_bases = ""` on `p_prior = 1.0` runs (or separate `symbol_pool = HEX[:10]` from `SymbolSet.ALL`).

5. **`addition/base-interpolation`** (`READY WITH CAVEATS`)
   - **Pre-run controls:** Keep `p_prior = 0.0`. Note in analysis (and `addressed_ar.md`) that on `bases = "2,4,8,10", max_length = 20`, `ood_base3` tests unseen base-3 3-digit address combinations (`s_2` at `addr[1]` and `addr[2]` on `k = 15..20`) in `addressed_ar` / `addressed_step_ar` **[M-3]**, whereas training on `bases = "2,4,6,8,10"` makes `addr[1] = s_2` in-domain (`20 = (2, 3)_6` is 2-digit, wait: `B = 5` has `20 = (0, 4)_5`, still 2-digit! Only `max_length >= 24` in `B = 4` gives `24 = (0, 2, 1)_4` and `32 = (0, 0, 2)_4`, making all `ood_base3` `L <= 20` 3-digit address slots `100%` in-domain!). Inspect `eval.jsonl` peak vs final OOD accuracy **[M-6]**.

6. **`addition/base-extrapolation`** (`READY WITH CAVEATS`)
   - **Pre-run controls:** Keep `p_prior = 0.0`. Include small bases (`2, 4`) in `bases` so multi-digit addresses are trained. When testing `include_alphabet = false` (`addressed_ar` / `addressed_step_ar`), ensure `max_length >= max(eval_ood_bases)` (`config.py:302-308` enforces this) and ideally set `min_length >= max(eval_ood_bases)` across both `include_alphabet = true` and `false` arms so base-dependent clamping (`max(min_length, B)`) does not confound operand-length distributions **[M-3]**.

7. **`addition/length-interpolation`** (**`BLOCKED`**)
   - **Unblock steps:** Implement multi-interval length sampling + `interp_len` eval split following the 3 safeguards in **[C-3]** (both `L_a, L_b` inside gap on `interp_len`; per-base range filtering under `include_alphabet = false`; domain-separated `f"{eval_seed}:interp_len"` seed), and clarify in `length-interpolation.json` that interior length gaps isolate halting/operand-length interpolation rather than unseen column positions or addresses.

8. **`addition/length-extrapolation`** (`READY WITH CAVEATS`)
   - **Note revisions & controls:** Revise Note 2 of `length-extrapolation.json` (`>= 2x` extrapolation spans always cross either an address-width boundary or an unseen MSD digit value; `k = 20` overflow-only training exposure applies to `B = 2, 4, 10`; `address_accuracy` is `addressed_ar`-only) **[M-2]**. Consider adding per-length bucket metrics (e.g. `21..31` vs `32..40`) or higher `num_eval_problems` (`>= 500`) to pinpoint exact breakdown columns.

9. **`addition/seed-stability`** (`READY WITH CAVEATS`)
   - **Pre-run controls:** Fix `IGNORED_FOR_SWEEP` in `web/src/lib/studies.ts` if you want `SweepChart` on `seed-stability` **[M-5]**; check `eval.jsonl` trajectories rather than only final-step `eval.json` **[M-6]**; on `p_prior > 0` runs, avoid `p_prior = 1.0` + `eval_ood_bases` (`230` untrained embeddings) and fix **[C-1]** if reporting `prior_intrusion` variance across seeds.

---

### B. `successor` Studies (11)

10. **`successor/alphabet-size`** (`READY WITH CAVEATS`)
    - **Must fix/control:** Always write `eval_splits.json` (or include `wrap_around_accuracy` in `eval.json` `_HEADLINE_KEYS`) so `wrap_around_accuracy` is saved on single-split runs **[H-5]**! Increase `num_eval_problems` from `100` to **`>= 1000`** (or raise `x_length >= 8`) so `B = 128, 240` have `>= 25–30` wrap-around steps instead of `1.25` (`28.6%` `null` rate).

11. **`successor/symbol-pool-size`** (`READY WITH CAVEATS`)
    - **Pre-run controls:** For the fixed-order control (`resample_alphabet = false` with `symbol_pool_size = null`, which config validation requires), or small-pool runs (`symbol_pool_size = B = 4` or `8`), increase **`x_length >= 8`** (at `L = 3, B = 4`, `4^3 = 64` problems when `pool = 4`, giving `100%` train/eval memorisation overlap!). Note `SweepChart` lexicographic sorting if mixing `null` (`240`) with numeric `symbol_pool_size` values (`use symbol_pool_size = 240` explicitly instead of `null` so all sweep x-values are numeric!) **[M-5]**.

12. **`successor/memorisation-vs-in-context`** (`READY WITH CAVEATS`)
    - **Note revisions & controls:** Revise Note 4 (`B = 10` and `B = 16` on `decimal`/`hex` pools are **not** expressivity-blocked at 1 layer `token_type_pe` / 2 layers NoPE because 2 heads + `<= 992` SwiGLU units encode the entire permutation; add a `symbol_set = all` arm if testing true capacity blocking) **[H-3]**. Increase **`x_length` from `4` to `>= 7`** (`B = 10`) or **`>= 6`** (`B = 16`) to eliminate `62%–99.8%` fixed-order train/eval overlap **[H-3]**. Keep `max_steps` fixed across compared arms (or fix `eval_every` and compare at matched step checkpoints) so cosine LR decay does not shift.

13. **`successor/minimum-depth`** (`READY WITH CAVEATS`)
    - **Note revisions & controls:** Use `B >= 8` (e.g. default `B = 32`) and `L >= 3` (`symbol_set = all, symbol_pool_size = null`). Revise Note 4 to note the `+262,656` parameters, `RMSNorm(gain=True)` vs `gain=False`, `P + L` (`[EOS]`) vs `P + L - 1` (`2`-head summed loss, `3.18` vs `0.90` step-0 grad norm) differences between `cls (nope)` and `ar` **[M-4]**. Remember `SuccessorArConfig` uses `d_scratch = 256` (no `fixed_d_model` field) to achieve `d_model = 512`.

14. **`successor/residual-scratchpad-size`** (`READY WITH CAVEATS`)
    - **Note revisions & controls:** Document in `residual-scratchpad-size.json` that `d_scratch = 0` on the `240`-byte pool still leaves **`14`** zero-input coordinates in `ar` / `cls (nope)` and **`26`** in `cls (token_type_*)`, and that `fixed_d_model = false` scales `d_head` (`32 -> 64`) and parameters (`2.2x–2.4x`) alongside `d_scratch` **[H-2]**.

15. **`successor/within-batch-diversity`** (`READY WITH CAVEATS`)
    - **Recommended before running:** Replace `create_alphabet(validated_pool, sample_size=size, rng=rng)` inside `iter_problems`'s hot loop (`successor/inputs.py:451`) with `tuple(rng.sample(validated_pool, size))` (identical RNG sequence, eliminates `8x` per-step 240-byte re-validation skew) and record pure `train_elapsed_sec` excluding `evaluate_cls` **[H-4]**. Prefer `x_length = 8` (`12.5%` terminal share) over `x_length = 3` (`33.3%` terminal share).

16. **`successor/variants-comparison`** (`READY WITH CAVEATS`)
    - **Note revisions & controls:** Revise Note 2 (`evaluate_ar` runs `L + 1` forward passes vs `L` in `evaluate_cls`, and `elapsed_sec` includes eval time **[H-4]**; `cls` has `+262,656` head/norm parameters and `~2x` step-0 pre-clipping grad norm **[M-4]**). Fix `ConfigBuilder.tsx` `ar` `NaN` validation bug if generating commands from the browser UI **[M-5]**.

17. **`successor/fixed-offset-ood-alphabet-size`** (`READY WITH CAVEATS`)
    - **Pre-run controls:** Increase `num_eval_problems` to **`>= 1000–2000`** (or make `eval_splits` allocate `num_eval_problems` per OOD `B` rather than pooling `100` total) so large-`B` slices (`B = 96, 128`) have reliable `wrap_around_accuracy` **[H-5]**. Update `web/src/lib/splits.ts` to fold `ood_alphabet_size_b{B}` slices **[M-5]**.

18. **`successor/fixed-alphabet-size-ood-offset`** (`READY WITH CAVEATS`)
    - **Pre-run controls:** Increase `num_eval_problems` to **`>= 2400`** (`~100` problems per OOD offset at `B = 32`, instead of `~4.2` with `29%` missing-slice probability!) **[H-5]**. Account for `is_wrap` (`rank(x_k) + n >= B`) firing on `(B - 1) / B` interior positions at `n = B - 1` (`-1` shift) and `None` at `n = 0`. Update `web/src/lib/splits.ts` and `EvalChart` `SERIES_SLOTS = 8` **[M-5]**.

19. **`successor/output-corruption-eval`** (**`BLOCKED`**)
    - **Unblock steps:** Wire `evaluate_output_corruption_{ar,cls}` into `train_and_evaluate` (or save `model.pt` checkpoints + standalone eval CLI), restrict `OUT_OF_ALPHABET` to `symbol_pool \ alphabet`, domain-separate `rng = random.Random(f"{seed}:corrupt_probe")`, pass `include_offset = config.include_offset`, and support random `m`-position subsets to decouple count from recency **[C-2]**.

20. **`successor/output-corruption-training`** (`READY WITH CAVEATS` for clean eval; **Note 3 `BLOCKED`**)
    - **Pre-run controls:** Clean-eval runs (`Note 1 & Note 2` on `symbol_set = all, symbol_pool_size = null, B < 240`) work end-to-end today! However, **Note 3** (evaluating corrupted-trained vs baseline models under test-time corruption probes) is **`BLOCKED`** until **[C-2]** is wired up, and `OUT_OF_ALPHABET` training corruption should only be used with `symbol_set = all, symbol_pool_size = null, B < 240` until `corrupt_output_tokens` respects `symbol_pool` **[C-2]**.

---

## 5. Genuine Test Coverage Gaps

The test suite (`442` non-convergence tests + `8` convergence tests across `yessir/tests/`, `experiments/addition/tests/`, and `experiments/successor/tests/`) is unusually thorough — including unit tests for `evaluate_ar`, `evaluate_cls`, `greedy_generate_*`, `parse_prompt_prefix`, `SuccessorClsDataset(RANDOM_STEP)`, and `evaluate_output_corruption_*` in `experiments/successor/tests/test_evaluation_and_generation.py` and `test_successor_dataset.py`. The specific gaps where bugs slipped through are:

1. **Canonical-arithmetic fallback test on `prior_intrusion` (`experiments/addition/tests/test_evaluation.py`):** Existing `test_prior_intrusion_on_permuted_canonical_sum_and_carry` (`lines 108-136`) tests `HEX[expected_value]` (`'0' + '3'` -> permuted `1 + 2 = 3` -> `'3'`), where permuted arithmetic + canonical glyph happens to coincide with `0 + 3 = 3`! Adding a test with `a = '3', b = '4'` on a permuted base-10 alphabet where `val_perm('3') + val_perm('4') != 7` immediately exposes **[C-1]**.
2. **`corrupt_output_tokens(OUT_OF_ALPHABET)` with restricted `symbol_pool` and `B = 240`, plus `evaluate_output_corruption_*` with `include_offset = True` and matching `eval_seed` (`experiments/successor/tests/test_inputs.py`, `test_evaluation_and_generation.py`):** No test passes `symbol_set = DECIMAL` or `B = 240` into `OUT_OF_ALPHABET`, nor tests `evaluate_output_corruption_{ar,cls}` with `include_offset = True` or checks independence from `iter_problems(seed=seed)` **[C-2]**.
3. **End-to-end runner test for single-split `wrap_around_accuracy` persistence (`experiments/successor/tests/test_run.py`):** `test_run.py` asserts `eval_splits.json` on OOD runs, missing that single-split runs drop `wrap_around_accuracy` from `eval.json` and skip `eval_splits.json` **[H-5]**.
4. **Corrupted-`Q_0` / valid-`Q_1` final-block test in `_parse_addressed_ar_rollout` (`experiments/addition/tests/test_addressed_ar.py`):** Tests cover truncated query bodies and wrong `Q_0` on non-EOS blocks, missing the `[non_query, v_0, QUERY_CARRY, v_1, EOS]` interaction **[L-1]**.
5. **Frontend unit tests for `web/` (`ConfigBuilder.tsx`, `studies.ts`, `splits.ts`):** `web/` has no automated test suite, allowing the `successor ar` `NaN` validation bug, variant-switch `d_scratch` clobbering, `seed` sweep exclusion, and `ood_offset_n{n}` / `ood_alphabet_size_b{B}` split-folding omissions to ship unnoticed **[M-5]**.

---

## 6. Verified Clean (What You Can Stand Behind With Confidence)

Every one of the following invariants was traced line-by-line and verified clean:
- **Reference oracles (`addition/reference.py`, `successor/reference.py`):** Exact base-`B` LSD-first carry ripple (including terminal overflow `k = max(L_a, L_b)`) and cyclic `(rank(x_k) + offset) % B` lookup with strict duplicate/membership validation.
- **`SubspaceEmbedding` (`yessir/embedding.py`):** Parameter-free unit-norm symbol (`256`-d), `token_type` (`16`-d), and analytic `float32` sinusoidal (`_SINUSOIDAL_BASE = 256.0`, norm `1.0` for every even `d_position >= 2`) orthogonal slices, with strict runtime checks preventing silent `None` / non-`None` mismatches.
- **Causal, right-padded, and mid-sequence left-padded attention & `KVCache` (`yessir/blocks.py`, `yessir/batch.py`):** `build_causal_attention_mask` (`(causal & key_padding_mask) | diag`) prevents both future-token leakage and padding-key contamination while keeping all-pad rows `NaN`-free (`diag`), including `addressed_step_ar`'s variable-width mid-sequence left-padded `[IDX] addr(k)` query tails.
- **Loss masking, precision, and gradient accumulation (`yessir/training.py`):** Prompt and padding positions are strictly masked with `IGNORE_INDEX = -100`; logits upcast to `float32` before `F.cross_entropy`; `RMSNorm` computes mean-square in `float32`; `grad_accum_steps > 1` weights micro-batches by exact active target counts (`valid_count / total_targets`, identical to one full-batch step); `build_optimizer` puts `RMSNorm` gains (`ndim < 2`) in the `weight_decay = 0.0` group; single-thread CUDA prefetching preserves deterministic dataset draw order.
- **Closed-loop autoregressive evaluation & strict `exact_match` across all 8 variant evaluators:** Every evaluator (`addition`: `cls, step_fork, step_ar, ar, addressed_step_ar, addressed_ar`; `successor`: `ar, cls`) calls `model.eval()` under `torch.no_grad()`, strips target outputs from prompts, feeds back **model-predicted** carries/outputs/addresses (never ground truth, outside `addition`'s explicitly labelled `oracle_step_accuracy` diagnostic), enforces `EOS` / `FLAG_FINISHED` halting (`ar` requires `len == L + 1` ending in `EOS`; premature/missing halt fails `exact_match`), and satisfies exact 5-way (`addition`) and 4-way (`successor`) partition-of-unity across outcomes.
- **Train/eval seed & split separation (`addition/config.py`, `successor/config.py`):** `seed == eval_seed` raises `ValueError`; every eval split uses a distinct domain-separated string seed (`f"{eval_seed}:id"`, `:permuted`, `:ood_base{b}`, `:extrap_len`, `:ood_alphabet_size`, `:ood_offset`); `symbol_pool` prefix slicing is deterministic and identical across train and eval.

---

## 7. Environment Note Observed During Audit

- `.venv-linux/bin/pytest` currently has a stale script shebang (`Failed to spawn: pytest: No such file or directory`), whereas `.venv-linux/bin/python` is healthy (`./yessir.sh uv run python -m pytest` runs all `442` non-convergence tests cleanly in `54s`, and `./yessir.sh check` passes `ruff` + `ty`). In keeping with `AGENTS.md` (never recreate or delete venvs unasked), `.venv-linux` was left untouched.
