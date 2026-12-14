# Structure Discovery — Benchmark Distributions, Two-Way Causal MDL Tree & Metrics

This experiment probes whether a single unsupervised algorithm can discover latent token groups (and within-group rank) directly from raw, unlabelled token streams, without being told whether the organising cue is delimiters, periodic alternation, local regime shifts, or unordered bag co-occurrence.

## 1. Unlabelled Stream Distributions (`datasets.py`)

Each dataset yields `StructureExample(tokens, group_labels, group_names)` where `tokens` is a sequence of byte ids in `0..255` (`yessir.vocab`). `group_labels` and `group_names` are strictly for post-hoc evaluation and are never passed to training or inference.

| Dataset (`DatasetName`) | Organising cue | Delimiters | Sequence structure | Ground-truth eval groups |
| :--- | :--- | :--- | :--- | :--- |
| `white_noise` | None (negative control) | None | Length `T` (default `16`) i.i.d. uniform draws from `pool_size` bytes (`0..19`) | `noise` (`1` group) |
| `shuffled_bag` | Unordered co-occurrence / slot competition | None | `num_groups` (default `2`) disjoint byte sets of size `group_vocab_size` (`10`); draw `items_per_group` (`5`) distinct symbols from each and randomly shuffle all items | `group_0`, `group_1`, … |
| `interleaved` | Periodic alternation + overlapping distributions | None | `n_pairs` (`8`) alternating pairs `[a_0, b_0, a_1, b_1, …]` where `a_k ~ Uniform(0..9)` and `b_k ~ Uniform(0..1)` (overlapping byte vocabularies, non-contiguous groups) | `stream_a`, `stream_b` |
| `regime_blocks` | Local in-context distributional coherence | None | `num_groups` (`2`) contiguous blocks of variable lengths (`4..10` each), each drawn from a freshly resampled disjoint `4`-symbol subset of `0..23` per example | `regime_0`, `regime_1`, … |
| `successor` | Delimiters + resampled alphabet + section transitions | `[BOS]`, `[SEP]`, `[EOS]` | Full `successor` traces `[BOS] s_0..s_{B-1} [SEP] s_n [SEP] x_0..x_{L-1} [SEP] o_0..o_{L-1} [EOS]` with `B in {8, 10, 12}`, `offsets in {0, 1, 2, 4, 5, 7}`, `L = 8`, `pool = 14`, resampled alphabets | `bos`, `sep`, `eos`, `alphabet`, `offset`, `input`, `output` |

## 2. Two-Way Causal Bottlenecked Cross-Predictor (`predictor.py`)

To prevent both white-noise self-leakage and `[MASK]`-pointer shortcuts, `DualCausalCrossPredictor` operates on **unmasked** sequences (`SequenceBatch`) and predicts every token `x_t` (`t = 0 .. T - 1`) in parallel using strictly `< t` leaves from a forward causal stream (`fwd_leaf_probs`) and strictly `> t` leaves from a backward causal stream (`bwd_leaf_probs`):

- `q_left[t] = fwd_leaf_probs[t - 1]` (with slot `M` indicating `<START>` at `t == 0`),
- `q_right[t] = bwd_leaf_probs[t + 1]` (with slot `M` indicating `<END>` at `t == length - 1`),
- `N_m^{(-t)} = sum_{j < t} fwd_q[j, m] + sum_{j > t} bwd_q[j, m]`, and
- `C_m^{(-t)}(v) = sum_{j < t} fwd_q[j, m] * 1[x_j == v] + sum_{j > t} bwd_q[j, m] * 1[x_j == v]`, exposed as smooth presence `1 - exp(-2 * count)` and empirical frequency `count / N_m^{(-t)}`.

Because `fwd` never sees `>= t` and `bwd` never sees `<= t`, `x_t` is mathematically absent from all inputs to its own logit vector. Sharing leaf slot indices `m` across both sums encourages `fwd` and `bwd` to align on the same semantic groups. Held-out compression is averaged per independent sequence (`per_sequence_mean_bits`) so paired z-scores reflect independent sequence-level variance.

## 3. Greedy Top-Down Binary MDL Tree (`tree.py`, `cli.py`)

`grow_mdl_tree` discovers a hierarchy of token groups without a fixed cluster count `K` or tunable rate penalty `beta`:

1. Starts with a single root leaf (`M = 1`) and scores held-out sequence-averaged bits/token via `fit_predictor_on_fixed_leaves`.
2. For each active leaf `L`, trains a `DualCausalSplitter` (two independent 2-layer causal RoPE Transformers—one forward `k <= q`, one backward `k >= q`—reusing `RMSNorm`, `SwiGLUFeedForward`, and `apply_rope` from `yessir.blocks`) jointly with `DualCausalCrossPredictor` using annealed soft sigmoid gating (`tau: 1.0 -> 0.25`) on unmasked training sequences. The forward and backward leaf streams remain strictly separate across all tree depths so deeper splits never leak across directions.
3. Freezes the candidate splitter, applies hard (`0 / 1`) leaf routing on training and validation sequences, and refits a fresh `DualCausalCrossPredictor` so parent (`M` leaves) and candidate (`M + 1` leaves) are compared identically on the same validation sequences.
4. Accepts the split iff both children are non-degenerate and paired per-sequence held-out compression strictly improves (`z_score >= min_z_score`, default `3.0`). At evaluation time, combined leaf assignments sum `logits_fwd + logits_bwd` at each tree node so every token uses full left and right context.

## 4. Post-Hoc Evaluation Metrics (`metrics.py`)

Because unsupervised group ids are arbitrary up to permutation (and hierarchical trees can be inspected at any depth), evaluation uses permutation-invariant partition metrics:

- **`adjusted_rand_index`**: Hubert–Arabie Adjusted Rand Index (`1.0` for identical partitions up to relabelling; `0.0` at chance).
- **`v_measure`**: returns `(homogeneity, completeness, v_measure)` (Rosenberg & Hirschberg, 2007). Homogeneity checks whether each discovered cluster contains a single ground-truth group; completeness checks whether each ground-truth group stays intact rather than over-splitting.
- **`leaf_purity`**: token-weighted majority-class fraction across discovered clusters.
- **`within_group_ranks`**: cumulative count `rank(t) = count_{j < t}(label[j] == label[t])` within each discovered group (applies uniformly to contiguous sections, interleaved streams, and mixed-up lists).
- **`format_cluster_table`**: human-readable breakdown of every discovered cluster showing size, purity, and ground-truth group composition.
