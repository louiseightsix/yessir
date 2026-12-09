# Circuit Visualisation Plan

Plan for inspecting, visualising, and causally verifying the circuits learned by trained `yessir` models — starting with the existing `successor` checkpoints, iterating via a standalone viewer, and plugging the settled views into `web/` via a shared `circuit.json` artefact.

---

## 1. Goals and Design Principles

1. **Start with existing `successor` checkpoints.** `results/successor/` already contains 13 saved `model.pt` checkpoints (including converged `ar` and `cls` runs plus collapsed controls). `results/addition/` currently has 0 saved checkpoints because `save_checkpoint` is not yet wired into `experiments/addition/`.
2. **`circuit.json` as the stable contract.** `web/` is a static Astro site that reads JSON files from `results/<experiment>/<run>/` at build/dev time without importing `torch`. Producing a clean, self-contained `circuit.json` from Python means:
   - we can iterate rapidly with a standalone HTML viewer to discover which visualisations are genuinely informative;
   - when we plug into `web/`, the analysis code and artefact format carry over unchanged.
3. **Zero changes to training or production inference.** Tracing and patching run in a read-only inspection path over an already-loaded `Transformer`; `yessir/model.py` and `yessir/blocks.py` keep their fast fused `F.scaled_dot_product_attention` path untouched.
4. **No premature shared abstractions.** Keep Piece 1–3 code inside `experiments/successor/` while only `successor` uses it. Promote the generic `Transformer` tracer and patcher to `yessir/` only when `experiments/addition/` also adopts it (Piece 4b).
5. **Small, reviewable pieces.** Each piece below is self-contained, tested, and stopped for review before the next begins.

---

## 2. Existing Checkpoints Available Today (`results/successor/`)

These saved checkpoints (`B = 10`, `L = 8`, `symbol_pool_size = 32`, `offsets = "1"`, `n_layers = 6`, `n_heads = 8`, `d_model = 512`) provide an immediate multi-way comparison:

| Run | Variant & Mode | Outcome | Why it is interesting |
| :--- | :--- | :--- | :--- |
| `2026-12-01-72c6a28-vocal-yeti` | `ar` (`nope`, `SubspaceLMHead`) | 100.0% EM | Clean converged pure-LM circuit (`input_ids` only) |
| `2026-12-01-de16dd8-true-doe` | `cls` (`nope`, `ParallelClassificationHead`) | 85.0% EM / 97.9% step / 100% halt | Converged untied two-head circuit without PE or token types |
| `2026-12-01-7292b78-smart-doe` | `cls` (`token_type_pe`, `pool = 10`) | 0.5% EM / 36.7% step (5k steps) | Partially trained with PE; already formed `q -> x_k` head `L1H5` |
| `2026-12-01-7292b78-kind-snake` | `cls` (`token_type_pe`, `pool = 32`) | 0.0% EM / 9.7% step | Token-type shortcut attention collapse contrast |

---

## 3. Why `yessir`'s Architecture Makes Tracing Exact

Every `Transformer` in `yessir/model.py` has four properties that simplify mechanistic interpretability:

- **Orthogonal input subspaces (`SubspaceEmbedding`)**: the initial residual stream is concatenated from disjoint slices `symbol[0:256]`, optional `token_type[+16]`, optional `position[+d_position]`, and zero-initialised `scratch[+d_scratch]`. Every linear weight matrix (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `gate_proj`, `up_proj`, `down_proj`) can be partitioned cleanly along these slice boundaries.
- **Bias-free linear layers**: all attention projections, SwiGLU projections, and `ParallelClassificationHead` heads have `bias=False`, so each attention head's contribution to the residual stream is an exact additive term (`attn_out_h @ out_proj_h.T`), with `sum_h(head_out_h) == attn(norm(x))` up to floating-point precision.
- **Pre-LN residual stream**: `x_final = x_emb + sum_l(sum_h(head_out_{l,h}) + ffn_out_l)`.
- **Exact additive Direct Logit Attribution (DLA)**: both `SubspaceLMHead` (gain-free `RMSNorm` then slice `:256`) and `ParallelClassificationHead` (`RMSNorm` with gain then linear heads) are linear in `x_final` once the scalar RMS denominator `s = rsqrt(mean(x_final^2) + eps)` at each token position is held fixed from the full forward pass. Applying that fixed scale `s` to each residual component (`x_emb`, every `head_out_{l,h}`, and every `ffn_out_l`) gives exact additive logit contributions whose sum equals the model's exact final logits.

---

## 4. Implementation Pieces

### Piece 1 — Activation Tracer, Level 1 & 2 Analysis, and `circuit.json` CLI

**Files to add:**
- `experiments/successor/circuit.py` — traced forward pass, metrics, `circuit.json` builder, and CLI (`python -m experiments.successor.circuit --run-dir <dir> [--out ...]`)
- `experiments/successor/tests/test_circuit.py` — unit & numerical-parity tests

**Core mechanics:**
1. **Model loading**: reuse `load_successor_model_from_run_dir` from `experiments/successor/evaluate_corruption.py`.
2. **Traced forward pass (`trace_forward`)**: walks `model.embedding`, each `TransformerBlock` (`attn_norm`, explicit `q/k/v` matmul + causal softmax matching `F.scaled_dot_product_attention`, per-head output decomposition via reshaped `out_proj.weight`, `ffn_norm`, `ffn`), and `model.head` under `torch.no_grad()`. Records:
   - `attn_weights`: `(n_layers, B, n_heads, T, T)`
   - `head_outputs`: `(n_layers, B, T, n_heads, d_model)`
   - `ffn_outputs`: `(n_layers, B, T, d_model)`
   - `residual_states`: `(2 * n_layers + 1, B, T, d_model)` (post-embedding, post-attn, post-ffn for each layer)
   - `final_rms_inv`: `(B, T, 1)` exact reciprocal RMS scale at `model.head.norm`
   - `logits`: final head logits matching `model.forward(...)`
3. **Forced teacher-forced sequences on ID problems**: sample `num_problems` (default `64`, deterministic seed from `config.eval_seed`) ID problems via `iter_problems`, build the full reference sequence (`o_0 .. o_{L-1}`), and evaluate every supervised query position in a single batched pass (`P - 1 + k` for `k = 0 .. L - 1`, plus `P - 1 + L` for `[EOS]` in `ar`).
4. **Semantic target bucketing (Level 1 — head-role matrix)**:
   For each query position `k` (predicting `o_k = s_{(i + n) mod B}` from `x_k = s_i`) and for the `[EOS]` query in `ar`, classify every key position `<= query_pos` into mutually exclusive semantic roles:
   - `bos` (`[BOS]`)
   - `sep` (`[SEP]` delimiters, optionally split into `sep_post_alpha`, `sep_post_input`, or grouped with `sep_post_offset`)
   - `alpha_match` (position of `s_i == x_k` in alphabet)
   - `alpha_target` (position of `s_{(i + n) mod B} == o_k` in alphabet; coincides with `alpha_0` on wrap-around when `n = 1`, and with `alpha_match` only if `n = 0` — handle `n = 0` explicitly)
   - `alpha_other` (all remaining alphabet symbols)
   - `offset` (`s_n` when `include_offset = True`)
   - `x_curr` (current input token `x_k`)
   - `x_prev` (immediately preceding input token `x_{k-1}`, when `k > 0`)
   - `x_other` (other input tokens)
   - `out_prev` (immediately preceding output `o_{k-1}`, i.e. self-attention at `k >= 1`)
   - `out_other` (earlier outputs `o_0 .. o_{k-2}`)

   Aggregate mean attention weight per `(layer, head, semantic_role)` across three step slices:
   - `interior` (`rank(x_k) + n < B`)
   - `wrap_around` (`rank(x_k) + n >= B`)
   - `halt` (`k == L` predicting `[EOS]` in `ar`; `k == L - 1` predicting `FLAG_FINISHED` in `cls`)
   - plus `all_symbol_steps` (`k = 0 .. L - 1`)

   This immediately separates positional-indexing heads (`x_curr`), induction/lookup heads (`alpha_match` / `alpha_target`), wrap-around heads, and halting heads.

5. **Direct Logit Attribution (Level 2a)**:
   Using the exact fixed final RMS scale, compute mean logit contribution of every component (`emb`, and `(layer, head)` + `(layer, ffn)` for all layers) on:
   - **Symbol margin (alphabet)**: `logit(o_k) - max_{s in alphabet \ {o_k}} logit(s)` (split by `interior` vs `wrap_around`)
   - **Symbol logit (correct minus mean alphabet)**: `logit(o_k) - mean_{s in alphabet} logit(s)` (less sensitive to a single runner-up)
   - **Halt margin**:
     - `ar`: `logit([EOS]) - max_{s in alphabet} logit(s)` at `k == L` (halt) vs `k < L` (continue)
     - `cls`: `logit_head1(FLAG_FINISHED) - logit_head1(FLAG_CONTINUE)` at `k == L - 1` (halt) vs `k < L - 1` (continue)

6. **Subspace read/write energy (Level 2b — unique to `yessir`)**:
   Using `SubspaceEmbedding`'s active slice boundaries (`symbol`, `token_type` if enabled, `position` if `d_position > 0`, `scratch` if `d_scratch > 0`):
   - **Static weight norms**: Frobenius norm fraction of each slice in `q_proj`, `k_proj`, `v_proj`, `out_proj` per `(layer, head)` and `gate_proj`, `up_proj`, `down_proj` per `(layer, ffn)`.
   - **Activation norms**: mean L2 norm fraction written into each slice by every `(layer, head)` and `(layer, ffn)` on the sampled batch.

7. **Logit lens & showcase examples (Level 2c)**:
   Select 2–3 deterministic showcase problems from the ID stream (at least one containing multiple wrap-around steps, plus if the model makes any errors on the batch — e.g. `true-doe` at 85% EM — include one failure case!). For each showcase problem, store:
   - Token labels (`[BOS]`, printable/hex glyph labels, `[SEP]`, section tags, semantic roles per query step)
   - Full `(n_layers, n_heads, T, T)` attention weights (rounded to 4 decimal places to keep `circuit.json` compact, ~150–300 KB)
   - Per-step logit lens across all `2 * n_layers + 1` residual checkpoints: top-5 predicted tokens + probabilities, plus exact probability of `o_k`, `x_k`, and halt token at every sub-layer.

8. **Schema (`circuit.json`, `schema_version: 1`)**:
   ```json
   {
     "schema_version": 1,
     "experiment": "successor",
     "variant": "ar",
     "run_name": "2026-12-01-72c6a28-vocal-yeti",
     "model": {
       "n_layers": 6,
       "n_heads": 8,
       "d_model": 512,
       "d_ff": 1376,
       "head_type": "subspace_lm",
       "subspaces": { "symbol": [0, 256], "scratch": [256, 512] }
     },
     "analysis": { "num_problems": 64, "seed": 999, "teacher_forced_step_accuracy": 1.0 },
     "head_roles": { "roles": [...], "slices": { "interior": ..., "wrap_around": ..., "halt": ... } },
     "dla": { "slices": { "interior": ..., "wrap_around": ..., "halt": ... } },
     "subspace_flow": { "weights": ..., "activations": ... },
     "examples": [ { "tokens": [...], "steps": [...], "logit_lens": [...], "attn": [...] } ]
   }
   ```

9. **Verification (Piece 1 tests)**:
   - `trace_forward` logits match `model.forward` within `1e-5` (float32) across both `ar` (`SubspaceLMHead`) and `cls` (`ParallelClassificationHead`, all three `EmbeddingMode`s, and `include_offset=True`).
   - Exact DLA additivity check: `emb_dla + sum(head_dla) + sum(ffn_dla) == exact_final_margin` within `1e-4`.
   - Attention role buckets sum to `1.0` per `(layer, head)` for every valid query step.
   - End-to-end smoke run on `vocal-yeti` and `true-doe`, plus `./yessir.sh check` and `./yessir.sh test`.

---

### Piece 2 — Standalone Self-Contained HTML Viewer

**Files to add:**
- `experiments/successor/render_circuit.py` — CLI (`python -m experiments.successor.render_circuit circuit_a.json [circuit_b.json] --out report.html`) that embeds the JSON payload(s) into a single static HTML file with inline CSS/JS/SVG (zero npm/external CDN dependencies).

**Views in the standalone viewer:**
1. **Header & run summary**: run name, variant, embedding mode, subspace layout bar, teacher-forced accuracy, and optional side-by-side diff toggle when two `circuit.json` files are passed (e.g. `vocal-yeti` vs `true-doe`, or `vocal-yeti` vs `kind-snake`).
2. **Layer x Head overview grid (`6 x 8` + FFN column)**:
   - Colour mode selector: *Direct Logit Attribution (interior / wrap-around / halt)*, *Attention to semantic role (`x_curr`, `alpha_match`, `alpha_target`, `out_prev`, `sep`, ...)*, *Subspace write fraction (`symbol` vs `scratch`)*.
   - Clicking any `(layer, head)` cell focuses it in the inspector panel below.
3. **Interactive token-to-token attention inspector** (for the selected head & showcase problem):
   - Matrix view `(query x key)` with section colour bands (`ALPHABET`, `INPUT`, `OUTPUT`, `SPECIAL`) and hover tooltips showing exact token glyphs, semantic roles, and attention weight.
   - Query-step spotlight: clicking step `k` highlights `x_k`, `alphabet[i]`, `alphabet[i+n]`, and `o_k` on the sequence ribbon.
4. **Logit Lens depth strip**:
   - Rows = `emb`, `L0 attn`, `L0 ffn`, ..., `L5 attn`, `L5 ffn`; columns = output steps `k = 0 .. L - 1` (+ halt).
   - Shows top-1 predicted symbol, colour-coded by `P(o_k)`, with hover breakdown of top-5 probabilities — letting you watch the answer crystallise through depth (and spot exactly which layer fails on `true-doe`'s 15% error cases).
5. **Subspace wiring chart**:
   - Per-layer stacked bars showing which subspaces (`symbol`, `token_type`, `position`, `scratch`) each head/FFN reads (`Q`, `K`, `V`) and writes (`O`, `FFN`).

**Review milestone:** inspect the generated HTML reports for `vocal-yeti`, `true-doe`, and `kind-snake` together, check what we actually learn about the circuits, and prune/adjust any views that are noisy before moving on.

---

### Piece 3 — Causal Circuit Discovery (Ablation & Path Patching)

Attention and DLA identify *candidates*; Piece 3 proves *causality* and extracts a minimal directed circuit graph.

**Files to add / extend:**
- `experiments/successor/circuit_causal.py` (or extend `experiments/successor/circuit.py`) + unit tests
- Extend `circuit.json` (`schema_version: 2`, additive `"causal"` field) and add a Circuit DAG panel to `render_circuit.py`.

**Interventions tailored to `successor`:**
1. **Counterfactual pair generators** (built cleanly from `SuccessorProblem` without breaking prompt validity):
   - **Input-token swap (`swap_xk`)**: identical alphabet and `x_{!= k}`, replace only `x_k` with another interior symbol from the same alphabet. Isolates the circuit reading `x_k` and looking up its successor.
   - **Target-symbol swap (`swap_target`)**: swap `s_{(i+n) mod B}` with another unused alphabet symbol at its alphabet slot (keeping `x_k` and `s_i` fixed). Isolates the copying / associative-recall pathway vs positional indexing.
   - **Boundary flip (`interior_vs_wrap`)**: replace `x_k` with `s_{B-1}` (wrap) vs an interior symbol (same `k`, same alphabet). Isolates the wrap-around circuit specifically.
   - **Output-prefix corruption (`corrupt_out_prev`)**: reuses `OutputCorruptionType` from `experiments/successor/inputs.py` to test whether any head causally depends on `o_{<k}` identity vs purely position.
2. **Component activation patching**:
   - Run clean and corrupt batches, patch each single `(layer, head)` or `(layer, ffn)` output at a time from clean into corrupt, and record normalised logit recovery `(patched - corrupt) / (clean - corrupt)`.
3. **Minimal circuit pruning & faithfulness check**:
   - Rank components by causal effect (or greedy iterative pruning), mean-ablate all heads outside the candidate subset across the ID eval batch, and report `(num_kept_heads / 48, ablated_step_accuracy, ablated_exact_match)`.
4. **Pairwise path patching (`(L1, H1) -> (L2, H2)` via `Q`, `K`, `V`)**:
   - Only run among the causally active subset (typically ~6–14 heads, so very fast) to measure Q-composition, K-composition, and V-composition edges.
   - Store the resulting directed graph (`nodes` with roles & patching scores, `edges` with channel `Q`/`K`/`V`/`direct` and strength) in `circuit.json["causal"]` and render it as a layered SVG DAG in the viewer.

---

### Piece 4 — Web UI Integration (`web/`) and Path to `addition`

#### 4a. Plugging into `web/`
Once the `circuit.json` schema and visualisations have settled on real runs:
1. **Data loader (`web/src/lib/data.ts`)**:
   - Add an optional `hasCircuit: boolean` flag on `RunData` (lightweight check for `circuit.json` in `results/<experiment>/<run>/`) and a `loadRunCircuit(experiment, runName)` helper so index/study pages stay fast and only run detail pages load the full JSON.
   - Add TypeScript types in `web/src/lib/circuit.ts` mirroring `circuit.json` (+ unit tests).
2. **Interactive React components (`web/src/components/circuit/`)**:
   - Port the settled views from Piece 2 & 3 into clean, styled components matching `web/`'s existing theme (`charts.tsx`, `controls.tsx`):
     - `CircuitExplorer.tsx` (top-level tabbed container: Overview Grid, Attention Inspector, Logit Lens, Subspace Flow, Causal DAG)
     - `HeadGrid.tsx`, `AttentionMatrix.tsx`, `LogitLens.tsx`, `SubspaceFlow.tsx`, `CircuitDag.tsx`
3. **Pages**:
   - Add a **Circuit** section/link on `web/src/pages/[experiment]/runs/[run].astro` whenever `circuit.json` exists (or a dedicated sub-route `web/src/pages/[experiment]/runs/[run]/circuit.astro` so the main run page stays light and fast).
   - Optional: side-by-side comparison mode between two runs in the same experiment (e.g. comparing `ar` vs `cls`, or healthy vs collapsed).

#### 4b. Extending to `experiments/addition/` (later follow-up)
Once the workflow is proven on `successor`:
1. Add `save_checkpoint` (and optionally periodic checkpoint saving at peak OOD steps) to `experiments/addition/config.py` and `experiments/addition/train_and_evaluate.py`.
2. Promote the model-level tracing and patching core (`trace_forward`, subspace norm breakdown, DLA, activation/path patching) from `experiments/successor/` to `yessir/circuit.py` once both experiments share it.
3. Add addition-specific semantic target taggers (`a_k`, `b_k`, `carry_in`, `alphabet[rank]`, `o_{<k}`, `[IDX]` column addresses, `[S]`/`[C]`/`[F]` query tokens) and `d_scratch` representation-geometry probes (PCA of digit rank `0..B-1`, `nope` column counter `k = 0..39`, and shared carry direction across bases).

---

## 5. Open Decisions Before Starting Piece 1

1. **Where should generated `circuit.json` files live by default?**
   - Inside `results/successor/<run>/circuit.json` (so `web/` automatically discovers them, just like `eval_corruption.json` / `eval_splits.json`), or written only when `--out` is passed? (Recommend: print/write to `--out` when given, defaulting to `<run-dir>/circuit.json` with a note on keeping file size ~200 KB.)
2. **Scope of Piece 1**: start with the 4 Level 1–2 analyses above (`head_roles`, `dla`, `subspace_flow`, `logit_lens` + showcase `attn`), or trim/expand anything?
3. **Showcase error selection**: for runs below 100% EM (like `true-doe` at 85% EM), automatically include 1 failing example alongside 2 passing examples so we can visually diagnose *where* the remaining 15% errors happen?
