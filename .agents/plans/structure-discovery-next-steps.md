# Plan: Structure Discovery — Next Steps & Open Directions

Status: Paused after initial standalone prototype (`experiments/structure_discovery/`, uncommitted). See [`.agents/analysis/2026-12-14-unsupervised-structure-discovery.md`](../analysis/2026-12-14-unsupervised-structure-discovery.md) for full findings to date.

---

## 1. Fix Softmax `1 / n` Dilution in `DualContextSplitter` (OOD Length Extrapolation)

**Problem:** On `OOD-extrap` (`addition` `L = 9..12`, `successor` `L = 12`), local structure extrapolates cleanly (`interleaved` `98.2%`, `addition` carries `97.4%`, `[EOS]` `100%`), while global `[SEP]_{2,3}` detection degrades (`100% -> 53%`) because softmax averages `#SEP / n` shrink with sequence length (`2 / 45 < 1 / 15`).

**Experiments to try:**
1. **Enable `use_ssmax=True` (`yessir/blocks.py`)** inside `_CausalRoPEBlock` to see whether `log(n)` attention sharpening reduces `[SEP]` dilution on `OOD-extrap`.
2. **Length-invariant counting channel / unnormalised cumulative sum:** Test adding a lightweight gated/unnormalised prefix-sum path alongside softmax attention in `_CausalContextEncoder` (or testing explicit `n`-invariant delimiter ratio heads like `1 / (1 + #SEP)`), then re-run `--variable-lengths` on `successor` and `addition` and check `cluster 2` (`[SEP]_{2,3}`) purity on `OOD-extrap`.
3. **Sharpen `regime_blocks` (`73.4%` purity):** Test more `split_steps` (`800`–`1200`) or a slightly wider `d_model = 128` splitter to see whether `regime_blocks` climbs from `73%` toward `> 90%`.

---

## 2. Bridge Discovered Tree Structure to Stage 2 Solvers (`successor` / `addition`)

**Goal:** Test the original two-stage hypothesis—whether feeding an unsupervised `MDLStructureTree`'s discovered structure into a 6-layer `ar` `Transformer` breaks the `10.4%` chance plateau on `equipped-crawdad` (pure `+2`, `B = 10`, `pool = 10`, `corrupt = 0.9`) and `fluent-baboon` (multi-base + multi-offset).

**Concrete steps:**
1. **Run-level section & rank derivation (`metrics.py` / `tree.py`):**
   - Because MDL groups statistically identical spans (`offset`, `input`, `output` in `successor`, or `operand_a`, `operand_b`, `sum_digit` in `addition`) into one type-level leaf separated by `[SEP]` leaves, add a generic, task-agnostic **contiguous-run helper** on top of any leaf sequence:
     - `run_id`: increments whenever consecutive tokens change leaf (or counts occurrences of each leaf: e.g. 1st run of `draws` = `offset`, 2nd = `input`, 3rd = `output`).
     - `rank_in_run`: resets to `0, 1, 2, …` at the start of each contiguous run (and compare against plain `within_group_ranks`, which works for non-contiguous groups like `addition`'s interleaved carries).
2. **Prefix-consistent tree training for autoregressive rollout:**
   - Currently `grow_mdl_tree` trains on complete `[EOS]`-terminated traces, which makes truncated prefixes during step-by-step generation (`[BOS] ... o_0 .. o_{k-1}` without `[EOS]`) OOD for `bwd_enc`.
   - Train the precursor tree on **random prefixes** (matching generation steps `k = 0 .. L`) so the two-step autoregressive loop (`generate token -> re-annotate prefix with frozen tree -> repeat`) has `100%` train/rollout parity.
   - *(Alternative to compare: a forward-only causal tree for output tokens that preserves KV-cache compatibility.)*
3. **Controlled Stage 2 A/B on `equipped-crawdad` (`ar`, pure `+2`):**
   - Precursor: grow and save a frozen `MDLStructureTree` unsupervised on raw `successor` streams.
   - Stage 2: keep `0..255` frozen one-hot `input_ids` intact, feed `(leaf_id / run_id, sinusoidal rank)` from the frozen tree into the remaining embedding slices (replacing hand-coded `token_type_ids` and `position_ids`), and train the exact 6-layer `Transformer` on `equipped-crawdad` (`seed = 123`) against the `10.4%` random-init baseline.
   - If `equipped-crawdad` solves to `100%` EM, test the same pipeline on `fluent-baboon` (`B = 8,10,12`, `offsets = 0,1,2,4,5,7`, `pool = 14`, `corrupt = 0.9`) and compare against `major-poodle` (`ar + RoPE`) and `precise-bat` (`cls token_type_pe`).

---

## 3. Within-Group Rank Inside the Predictor (v2 — Cross-Section Alignment)

- Currently `LeafCrossPredictor` only uses per-leaf unigrams and left/right byte histograms (`C_left`, `C_right`), so it cannot score cross-section positional dependencies (`x_k -> o_k`, `a_k + b_k -> o_k`).
- Expose `within_group_ranks` / `rank_in_run` to a lightweight rank-aligned copy term in `LeafCrossPredictor` so MDL itself has a compression incentive to separate `input` from `output` (and `operand_a` from `operand_b`) purely from the full trace.

---

## 4. Repo Hygiene & Integration (When Ready to Ship)

- Keep `experiments/structure_discovery/` standalone until its CLI/config interface stabilises; only wire into `experiments/__main__.py` and `experiments/web_export.py` if it becomes a first-class experiment in the results browser.
- Add a lightweight checkpoint save/load helper on `MDLStructureTree` (`save_tree` / `load_tree` via `torch.save` of splitter `state_dict`s + metadata) once Stage 2 integration begins.
- Mark any slower tree-growth unit tests or add dedicated `@pytest.mark.convergence` tests if full `./yessir.sh test` runtime grows too long on CPU.
