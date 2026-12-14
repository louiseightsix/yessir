# Structure Discovery — Benchmark Distributions, Bottlenecked Predictor & Metrics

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

## 2. Bottlenecked Leave-One-Out Cross-Predictor (`predictor.py`)

To score any candidate partition of tokens into `M` leaves without self-leakage or raw-context bypasses:

1. One random target position `t` per sequence is replaced with `StructureToken.MASK` (`0xF8`, in `EXPERIMENT_SPECIAL_RANGE`), producing `masked_input_ids` and holding out `target_tokens[b] = x_t`.
2. `BottleneckedCrossPredictor` predicts byte logits `(B, 256)` for `x_t` using **only** visible-token (`j != t`) leaf assignments:
   - `q_{t-1}` and `q_{t+1}` (`(B, M + 1)` each): immediate left and right leaf probabilities, with slot `M` indicating start/end of sequence,
   - leave-one-out per-leaf counts `N_m^{(-t)}` (normalised fraction and `log1p`), and
   - leave-one-out per-leaf symbol histograms `C_m^{(-t)}(v)` (`j != t`), exposed as smooth presence `1 - exp(-2 * count)` and empirical frequency `count / N_m^{(-t)}`.
   *(An optional `include_curr_leaf=True` flag can also include `q_t`; it defaults to `False` so the predictor never relies on a leaf guess at the masked position itself.)*
3. Position `t` and all padded positions are strictly zeroed out before forming `N_m^{(-t)}` and `C_m^{(-t)}`, so `x_t` never influences its own logits. Compression is measured in held-out cross-entropy **bits** (`nll_bits`).

## 3. Post-Hoc Evaluation Metrics (`metrics.py`)

Because unsupervised group ids are arbitrary up to permutation (and hierarchical trees can be inspected at any depth), evaluation uses permutation-invariant partition metrics:

- **`adjusted_rand_index`**: Hubert–Arabie Adjusted Rand Index (`1.0` for identical partitions up to relabelling; `0.0` at chance).
- **`v_measure`**: returns `(homogeneity, completeness, v_measure)` (Rosenberg & Hirschberg, 2007). Homogeneity checks whether each discovered cluster contains a single ground-truth group; completeness checks whether each ground-truth group stays intact rather than over-splitting.
- **`leaf_purity`**: token-weighted majority-class fraction across discovered clusters.
- **`within_group_ranks`**: cumulative count `rank(t) = count_{j < t}(label[j] == label[t])` within each discovered group (applies uniformly to contiguous sections, interleaved streams, and mixed-up lists).
- **`format_cluster_table`**: human-readable breakdown of every discovered cluster showing size, purity, and ground-truth group composition.
