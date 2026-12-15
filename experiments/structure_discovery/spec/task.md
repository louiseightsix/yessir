# Structure Discovery — Benchmark Distributions, Dual-Context MDL Tree & Metrics

This experiment probes whether a single unsupervised algorithm can discover latent token groups (and within-group rank) directly from raw, unlabelled token streams, without being told whether the organising cue is delimiters, periodic alternation, local regime shifts, or unordered bag co-occurrence.

## 1. Unlabelled Stream Distributions (`datasets.py`)

Each dataset yields `StructureExample(tokens, group_labels, group_names)` where `tokens` is a sequence of byte ids in `0..255` (`yessir.vocab`). `group_labels` and `group_names` are strictly for post-hoc evaluation and are never passed to training or inference.

| Dataset (`DatasetName`) | Organising cue | Delimiters | Sequence structure | Ground-truth eval groups |
| :--- | :--- | :--- | :--- | :--- |
| `white_noise` | None (negative control) | None | Length `T` (default `16`) i.i.d. uniform draws from `pool_size` bytes (`0..19`) | `noise` (`1` group) |
| `shuffled_bag` | Unordered co-occurrence / slot competition | None | `2` disjoint byte sets of size `10`; draw `5` distinct symbols from each and randomly shuffle all `10` items | `group_0`, `group_1` |
| `shuffled_bag_3` | Multi-group unordered co-occurrence | None | `3` disjoint byte sets of size `10` (`0..9`, `10..19`, `20..29`); draw `5` distinct symbols from each and randomly shuffle all `15` items | `group_0`, `group_1`, `group_2` |
| `interleaved` | Periodic alternation + overlapping distributions | None | `n_pairs` (`8`) alternating pairs `[a_0, b_0, a_1, b_1, …]` where `a_k ~ Uniform(0..9)` and `b_k ~ Uniform(0..1)` (overlapping byte vocabularies, non-contiguous groups) | `stream_a`, `stream_b` |
| `regime_blocks` | Local in-context distributional coherence | None | `num_groups` (`2`) contiguous blocks of variable lengths (`4..10` each), each drawn from a freshly resampled disjoint `4`-symbol subset of `0..23` per example | `regime_0`, `regime_1`, … |
| `successor` | Delimiters + resampled alphabet + section transitions | `[BOS]`, `[SEP]`, `[EOS]` | Full `successor` traces `[BOS] s_0..s_{B-1} [SEP] s_n [SEP] x_0..x_{L-1} [SEP] o_0..o_{L-1} [EOS]` with `B in {8, 10, 12}`, `offsets in {0, 1, 2, 4, 5, 7}`, `L = 8`, `pool = 14`, resampled alphabets | `bos`, `sep`, `eos`, `alphabet`, `offset`, `input`, `output` |
| `successor_prefix` | Autoregressive prefix stream (`equipped-crawdad` layout) | `[BOS]`, `[SEP]` | Random generation prefixes `[BOS] s_0..s_9 [SEP] x_0..x_7 [SEP] o_0..o_{k-1}` (`k ~ Uniform(0..8)`, `B = 10`, `offset = 2`, `pool = 20` so `pool > B`, `corrupt = 0.9`, no `[EOS]`), evaluated zero-shot on clean `pool = 10` prefixes (`L = 8` and `OOD-extrap L = 12`) | `bos`, `sep`, `alphabet`, `input`, `output` |
| `addition` | Delimiters + resampled alphabet + interleaved `(sum, carry)` trace | `[BOS]`, `[SEP]`, `[EOS]` | Full `addition` `ar` traces `[BOS] s_0..s_{B-1} [SEP] a [SEP] b [SEP] o_0 c_1 o_1 c_2 … [EOS]` with `B in {4, 6, 8, 10}`, operand lengths `3..8`, `pool = 14`, resampled alphabets | `bos`, `sep`, `eos`, `alphabet`, `operand_a`, `operand_b`, `sum_digit`, `carry` |

## 2. Linear Per-Leaf Cross-Predictor (`predictor.py`)

`LeafCrossPredictor` operates on unmasked sequences (`SequenceBatch`) and predicts every token `x_t` (`t = 0 .. T - 1`) in parallel from a single unified leaf assignment `q_t` (`(B, T, M)`) that is strictly blind to `x_t`, plus raw leave-one-out left (`< t`) and right (`> t`) byte histograms (`RawContextHistograms`):

```text
logits[t, v] = sum_m q[t, m] * (
    U[m, v]
    + w_lp[m] * c_left_pres[t, v]  + w_lf[m] * c_left_freq[t, v]
    + w_rp[m] * c_right_pres[t, v] + w_rf[m] * c_right_freq[t, v]
)
```

For fixed `q_t`, the predictor has only `260 * M` parameters and is convex. Held-out compression is averaged per independent sequence (`per_sequence_mean_bits`) so paired z-scores reflect independent sequence-level variance.

## 3. Parallel Forward/Backward Context Encoders + Unified MDL Tree (`tree.py`, `cli.py`)

`grow_mdl_tree` builds a greedy top-down binary hierarchy with no fixed `K` and no tunable rate penalty `beta`:

1. At each candidate split of leaf `L`, `DualContextSplitter` runs two parallel 2-layer causal RoPE encoders over raw `input_ids` (`fwd_enc` seeing `0..j`, `bwd_enc` seeing `j..length-1`), shifts `h_fwd` right by 1 (`h_left[t] = h_fwd[t - 1]`) and `h_bwd` left by 1 (`h_right[t] = h_bwd[t + 1]`), and feeds `[h_left[t], h_right[t], parent_q[t]]` into one per-position segmentation MLP producing a single unified split logit `s_t`.
2. Because neither encoder reads `parent_q` and the segmentation MLP never mixes across positions, `q_t` depends strictly on `(x_{<t}, x_{>t})` at every tree depth—preventing both white-noise self-leakage and `[MASK]`-pointer shortcuts while eliminating `fwd`/`bwd` disagreement.
3. After joint soft-gated training (`tau: 1.0 -> 0.25`, using fresh online streaming batches when `train_stream` is supplied) with Linde–Buzo–Gray warm-starting from the parent leaf, the splitter is frozen, hard (`0 / 1`) leaves are computed, and a fresh `LeafCrossPredictor` is refitted on the fixed hard leaves.
4. Exact BIC-adjusted MDL stopping: adding one leaf introduces `k_leaf = (active_vocab_size - 1) + 4` effective parameters in `LeafCrossPredictor`, costing `bic_cost_bits = (k_leaf / 2) * log2(N_val_tokens) / N_val_tokens` bits/token (`leaf_bic_cost_bits`). A split is accepted iff both children are non-degenerate, `net_gain = gain_bits - bic_cost_bits > 0`, and paired per-sequence `net_z = net_gain / paired_se >= min_z_score` (default `3.0`).
5. Zero-shot OOD length/size evaluation (`sample_ood_splits`, `--variable-lengths`): frozen trees are evaluated without refitting on unseen interpolation (`OOD-interp`, held-out sizes/bases strictly inside the training range) and extrapolation (`OOD-extrap`, strictly beyond max training size/length) splits. Passing `--variable-lengths` varies `items_per_group in (3, 4, 6)` on `shuffled_bag` / `shuffled_bag_3` (holding out `5` for `OOD-interp` and testing `7` for `OOD-extrap`) and `x_length in (4, 6, 8, 10)` on `successor` (holding out `B in (9, 11), L in (5, 7, 9)` for `OOD-interp` and testing `B in (7, 9, 14), L = 12` for `OOD-extrap`), while `addition` evaluates both `OOD-interp` (`bases=(5, 7, 9), L=3..8`) and `OOD-extrap` (`bases=(5, 7, 12), L=9..12`).

## 4. Post-Hoc Evaluation Metrics (`metrics.py`)

- **`adjusted_rand_index`**: Hubert–Arabie Adjusted Rand Index (`1.0` for identical partitions up to relabelling; `0.0` at chance).
- **`v_measure`**: returns `(homogeneity, completeness, v_measure)` (Rosenberg & Hirschberg, 2007).
- **`leaf_purity`**: token-weighted majority-class fraction across discovered clusters.
- **`within_group_ranks`**: cumulative count `pos(t) = count_{j < t}(label[j] == label[t])` within each discovered group.
- **`delimiter_scoped_positions` / `delimiter_scoped_structure_from_leaf_ids` / `MDLStructureTree.encode_structure`**: records each leaf's held-out validation entropy (`leaf_bits`), identifies near-zero-entropy leaves (`leaf_bits < 0.1` bits) as structural delimiters without hardcoding special tokens, partitions sequences into delimiter-scoped chunks (`chunk_ids = cumsum(is_delimiter)`), assigns canonical `(chunk_id, leaf_id)` group ids (`scoped_group_ids = chunk_id * num_leaves + leaf_id`), and squashes each `(chunk_id, leaf_id)` group's sparse or contiguous occurrences into `within_group_positions` (`0, 1, 2, ...` in original sequence order).
- **`contiguous_run_ids_and_ranks` / `contiguous_runs_from_leaf_ids`**: segments any leaf sequence into contiguous runs (incrementing `run_id` and resetting `run_rank = 0` whenever consecutive tokens change leaf).
- **`save_tree` / `load_tree`**: persists and reloads frozen `MDLStructureTree` checkpoints (including `leaf_bits`) for downstream Stage 2 use.
- **`format_cluster_table`**: human-readable breakdown of every discovered cluster showing size, purity, and ground-truth group composition.

## 5. Stage 2 Bridge Into `successor` (`stage2_successor.py`)

`stage2_successor.py` runs a controlled A/B on the exact `equipped-crawdad` task (`B = 10`, `offset = 2`, `x_length = 8`, `pool = 10`, `corrupt = 0.9`, 6-layer `d_model = 512` `SubspaceLMHead` causal `Transformer`, `18,978,816` backbone parameters) comparing four `--bridge` modes:

- **`scoped_rope`**: frozen structural encoder's `scoped_group_ids` in `SubspaceEmbedding` (`token_type_ids`) + `within_group_positions` passed directly into per-layer RoPE (`apply_rope`), making `o_{k-1} -> x_k` a constant `-1` relative rotation at every sequence length.
- **`scoped_pe`**: frozen structural encoder's `(scoped_group_ids, within_group_positions)` passed directly into `SubspaceEmbedding` (unsupervised drop-in for `token_type_pe`).
- **`tree_residual`**: frozen tree's raw concatenated penultimate hidden states (`MDLStructureTree.encode_tree_residual`, unit-normalised) packed directly alongside `0..255` one-hot bytes with zero adapter and no explicit counting/position encoding.
- **`none`**: plain `ar NoPE` baseline.

Training samples random prefixes (`k ~ Uniform(0..L)`) and takes next-token cross-entropy strictly at the final prefix token `lengths[b] - 1` (zero future-token leakage through `bwd_enc`, 100% train/rollout parity), evaluating free-running greedy rollouts on both ID (`L = 8`) and OOD length (`L = 12`) via `experiments.successor.evaluation.MetricAccumulator`.
