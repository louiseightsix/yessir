# Unsupervised Structure Discovery via Dual-Context Hierarchical MDL

Date: 2026-12-14

Experimental write-up for `experiments/structure_discovery/`, investigating whether a single unsupervised architecture and Minimum Description Length (MDL) tree-growing algorithm can discover latent token groups (and within-group rank) across contrasting unlabelled stream distributions—without fixing a cluster count `K`, tuning a rate penalty `beta`, or disclosing the organising cue in advance.

---

## 1. Motivation & Benchmark Suite

In `experiments/successor/` (`2026-12-14-successor-circuits-and-shortcuts.md`), `ar` (`NoPE`, raw `input_ids`) stalls at chance on pure `+2` (`equipped-crawdad`) and multi-base + multi-offset (`fluent-baboon`), whereas `cls` (`token_type_pe`, which receives hand-coded section ids and within-section positions) reaches `100.0%` EM (`novel-mink`) and `77.25%` step accuracy (`precise-bat`).

Rather than pretraining a single supervised `[SEP]` parser, we framed **unsupervised structure discovery** as its own standalone problem: given raw, unlabelled token sequences where all grouping information is statistically present in the stream, can one algorithm discover what cues matter (delimiters, periodic alternation, local regime shifts, or unordered bag co-occurrence) and output per-token `(group, within_group_rank)`?

Seven benchmark distributions (`experiments/structure_discovery/datasets.py`, with post-hoc eval-only labels):

| Dataset | Organising cue | Delimiters | Sequence layout | Ground-truth eval groups |
| :--- | :--- | :--- | :--- | :--- |
| `white_noise` | None (negative control) | None | Length `16`, i.i.d. uniform from `0..19` | `noise` (`1`) |
| `shuffled_bag` | Unordered slot competition | None | `5` distinct from `0..9` + `5` distinct from `10..19`, randomly shuffled | `group_0`, `group_1` (`2`) |
| `shuffled_bag_3` | Multi-group unordered co-occurrence | None | `5` distinct each from `0..9`, `10..19`, `20..29`, randomly shuffled | `group_0..2` (`3`) |
| `interleaved` | Periodic alternation + overlapping bytes | None | `8` alternating pairs `[a_0, b_0, ...]`, `a_k ~ U(0..9)`, `b_k ~ U(0..1)` | `stream_a`, `stream_b` (`2`) |
| `regime_blocks` | Local in-context distributional coherence | None | `2` contiguous variable blocks (`4..10`), each drawn from a freshly resampled disjoint `4`-byte subset of `0..23` | `regime_0`, `regime_1` (`2`) |
| `successor` | Delimiters + resampled alphabet + section transitions | `[BOS]`, `[SEP]`, `[EOS]` | `[BOS] alphabet [SEP] s_n [SEP] x [SEP] o [EOS]` (`B in {8,10,12}`, `L = 8`, `pool = 14`) | `bos`, `sep`, `eos`, `alphabet`, `offset`, `input`, `output` (`7`) |
| `addition` | Delimiters + variable `B, L_a, L_b` + interleaved `(sum, carry)` | `[BOS]`, `[SEP]`, `[EOS]` | `[BOS] alphabet [SEP] a [SEP] b [SEP] o_0 c_1 ... [EOS]` (`B in {4,6,8,10}`, `L in 3..8`, `pool = 14`) | `bos`, `sep`, `eos`, `alphabet`, `operand_a`, `operand_b`, `sum_digit`, `carry` (`8`) |

---

## 2. Three Architectural Iterations & Shortcuts Uncovered

All runs below were executed on macOS Apple Silicon (`mps`) with `d_model = 64`, `n_heads = 4`, `n_layers = 2`, `d_ff = 176`.

### Iteration 1 — Bidirectional `[MASK]`-based splitter: the `[MASK]`-pointer shortcut

Masking 1 target position `t` per sequence (`x_t -> [MASK]`) and passing `masked_input_ids` to a 2-layer bidirectional RoPE splitter guaranteed zero leakage on `white_noise` (`1` leaf, `z = -5.72`), **but introduced a query-pointer shortcut**:

- `BinarySplitter` conditioned every token `j != t`'s leaf assignment on *where `[MASK]` sat* (using leaves as a dynamic attention mask centred on `[MASK]`).
- On `regime_blocks`, `Leaf 1` held `34.1%` of tokens during masked validation (`+0.4225` bits, `z = +16.24`), then collapsed to **`1.4%`** (`295 / 21,114`, `ARI = 0.0004`) when evaluated unmasked.
- On `successor`, `Leaf 1` held `28.0%` masked (`3.4691 -> 1.9976` bits, `z = +34.65`, matching the 7-leaf oracle with only 2 leaves), then collapsed to **`6.3%`** (`{bos, eos}`, `ARI = 0.0781`) unmasked.
- On `shuffled_bag`, the splitter internally solved which group was short by 1 and achieved `2.6911` bits (`4` leaves) with unmasked `ARI = 0.0150`.
- Only `interleaved` partially held (`90.1%` purity, `ARI = 0.6424`), via a static raw-byte split (`{0x00, 0x01}` vs. `{0x02..0x09}`).

### Iteration 2 — Two independent causal splitters (`fwd` + `bwd`): misalignment & 2-hop saddles

Removing `[MASK]` completely by running two separate causal RoPE splitters (`q_fwd` seeing `<= j`, `q_bwd` seeing `>= j`) and predicting `x_t` from `< t` (`fwd`) and `> t` (`bwd`) leaf sums eliminated the `[MASK]`-pointer shortcut completely, while surfacing three classic unsupervised-optimisation failure modes:

1. **`fwd`/`bwd` misalignment (`successor`):** Depth 1 achieved `+0.8176` bits (`z = +139.86`) with `100%` separation of `{alphabet, sep, bos}` from `{offset, input, output, eos}` in the combined output, **but `fwd` and `bwd` learned two different valid splits** (`fwd ARI = 0.1094`, `bwd ARI = 0.5486`, `agree = 53.0%`). `fwd` split `{bos, sep}` (`~12.5%`) vs. all symbols (`~87.5%`), whereas `bwd` split `{bos, alphabet, sep}` (`~44%`) vs. `{offset, input, output, eos}` (`~56%`). Because `alphabet` lived in opposite leaves across the two directions, Depth 2 jammed.
2. **2-hop joint-SGD saddle & gate collapse (`shuffled_bag`, `regime_blocks`):** Even though oracle leaves compressed `shuffled_bag` by `+0.83` bits and `regime_blocks` by `+0.62` bits under the exact same predictor, joint SGD from random init missed both (`shuffled_bag`: `z = +0.83`, `fwd/bwd = 52.3%`; `regime_blocks`: collapsed to `99.2% / 0.8%` to recover the `M = 1` whole-sequence copy baseline).
3. **1-hop surface shortcut (`interleaved`):** `token_emb` split raw bytes `{0x00}`, `{0x01}`, `{0x02..0x09}` (`3` leaves, `89.7%` purity, `+0.4496` bits) instead of 2-hop RoPE parity.

### Iteration 3 — Parallel `fwd` + `bwd` feature extractors -> unified shifted segmentation (`DualContextSplitter` + `LeafCrossPredictor`)

Separating **directional context extraction** from **unified segmentation** solved all three failures simultaneously:

- Two parallel 2-layer causal RoPE encoders (`fwd_enc` seeing `0..j`, `bwd_enc` seeing `j..L-1`) read raw unmasked `input_ids` only (never `parent_q`).
- Features are shifted away from `t`: `h_left[t] = h_fwd[t - 1]` (`< t`) and `h_right[t] = h_bwd[t + 1]` (`> t`), concatenated with `parent_q[t]` and passed to a single strictly per-position segmentation MLP producing one unified split logit `s_t`. By induction across tree depths, `q_t` depends strictly on `(x_{<t}, x_{>t})`—preventing both self-leakage and `[MASK]`-pointing while guaranteeing one unified partition.
- `LeafCrossPredictor` (`260 * M` parameters, convex for fixed `q_t`) predicts `x_t` linearly from `q_t` combined with raw leave-one-out `< t` and `> t` byte histograms (`c_left_pres`, `c_left_freq`, `c_right_pres`, `c_right_freq`).
- Three training/stopping ingredients completed the design:
  1. **Linde–Buzo–Gray warm-starting:** child leaves `(L_0, L_1)` initialise from the fitted parent leaf parameters `+/- N(0, 0.05)`, avoiding `0% / 100%` rich-get-richer collapse on step 0.
  2. **Online streaming (`train_stream`):** fixed `800`-example training lists allowed the `~190k`-parameter splitter to memorise `regime_blocks` and `white_noise` (`-0.18` and `-0.21` validation bits); streaming fresh sequences on every mini-batch eliminated memorisation and unlocked `regime_blocks`.
  3. **Exact Schwarz BIC parameter-cost stopping:** adding one leaf adds `k_leaf = (active_vocab_size - 1) + 4` effective parameters, costing `bic_cost_bits = (k_leaf / 2) * log2(N_val_tokens) / N_val_tokens` bits/token. Requiring `net_gain = gain_bits - bic_cost_bits > 0` and paired per-sequence `net_z >= 3.0` stopped `addition` cleanly at `7` leaves (instead of running to `max_leaves = 16` on `+0.003`-bit micro-splits).

---

## 3. Empirical Results (Iteration 3 — Online Streaming + Exact BIC)

### 3.1 Default benchmark runs (ID and zero-shot OOD)

| Dataset | `bic_cost` | Leaves | Held-out bits (`root -> final`) | ID ARI / V / Purity | OOD (`extrap`) ARI / V / Purity |
| :--- | ---: | :---: | :--- | :--- | :--- |
| `white_noise` | `0.0158` | **`1`** | `4.3298 -> 4.3298` (`+0.0000`) | `1.0000` / `1.0000` / `100.0%` | — |
| `shuffled_bag` | `0.0241` | **`2`** | `3.4703 -> 2.6515` (`+0.8188`) | `0.9728` / `0.9433` / **`99.3%`** | `0.4025` / `0.3179` / `81.7%` (`7`/grp) |
| `shuffled_bag_3` | `0.0241` | **`3`** | `4.0122 -> 2.7313` (`+1.2809`) | `0.9516` / `0.9146` / **`98.4%`** | `0.4834` / `0.4127` / `79.7%` (`7`/grp) |
| `interleaved` | `0.0090` | **`2`** | `2.7655 -> 2.2177` (`+0.5478`) | `0.9312` / `0.8901` / **`98.2%`** | **`0.9312` / `0.8901` / `98.2%`** (`2x` len) |
| `regime_blocks` | `0.0209` | **`2`** | `3.6564 -> 3.6073` (`+0.0490`) | `0.2194` / `0.1652` / `73.4%` | `0.1542` / `0.1639` / `69.6%` (`12..18`) |
| `successor` | `0.0074` | **`7`** | `3.9656 -> 2.6374` (`+1.3281`) | `0.5332` / **`0.7490`** / `70.9%` | `0.3160` / `0.4652` / `57.2%` (`B=7,9,14; L=12`) |
| `addition` | `0.0066` | **`7`** | `3.5222 -> 2.1062` (`+1.4160`) | `0.4084` / **`0.6998`** / `63.5%` | `0.2284` / `0.4216` / `51.8%` (`B=5,7,12; L=9..12`) |

Key qualitative discoveries on `successor` and `addition` (ID):
- **`successor` (`7` leaves):** `100.0%` `[BOS]` (`600/600`), `100.0%` `[EOS]` (`600/600`), `99.8%` `[SEP]_{2,3}` (`1,200/1,203`), `100.0%` clean `{offset, input, output}` (`10,200/10,200`, zero alphabet/delimiter leakage), and `100.0%` pure `alphabet` leaves (`5,838` tokens across two position sub-leaves, plus `[SEP]_1` + tail alphabet).
- **`addition` (`7` leaves):** `100.0%` `[EOS]` (`600/600`), `99.6%` `[SEP]_{2,3}` (`1,200/1,205`), **`99.5%` pure interleaved `carry` leaves** (`3,850` carries cleanly separated from adjacent `sum_digit` tokens with zero delimiters between them and resampled alphabets), `99.9%` pure `alphabet` leaf, and `{operand_a, operand_b, sum_digit}` cleanly grouped.

### 3.2 Controlled `--variable-lengths` OOD ablation (`ID` vs. `OOD-interp` vs. `OOD-extrap`)

To separate **fixed-length memorisation** from **genuine length extrapolation**, we varied `items_per_group in (3, 4, 6)` on `shuffled_bag` / `shuffled_bag_3` (holding out `5` for `OOD-interp`, testing `7` for `OOD-extrap`) and `x_length in (4, 6, 8, 10)` on `successor` (holding out `B in {9, 11}, L in {5, 7, 9}` for `OOD-interp`, testing `B in {7, 9, 14}, L = 12` for `OOD-extrap`), and evaluated `addition` on both `OOD-interp` (`B in {5, 7, 9}, L = 3..8`) and `OOD-extrap` (`B in {5, 7, 12}, L = 9..12`):

| Dataset | Prev `OOD-extrap` (fixed train) | `ID` (var train) | `OOD-interp` (unseen in-range) | `OOD-extrap` (beyond max len) |
| :--- | :--- | :--- | :--- | :--- |
| `shuffled_bag` (`2` leaves) | `81.7%` (`ARI 0.403`) | `96.6%` (`ARI 0.869`) | **`92.8%`** (`ARI 0.733`) | **`92.0%`** (`ARI 0.706`) |
| `shuffled_bag_3` (`4` leaves) | `79.7%` (`ARI 0.483`) | `93.0%` (`ARI 0.784`) | **`92.7%`** (`ARI 0.777`) | **`88.7%`** (`ARI 0.682`) |
| `successor` (`7` leaves) | `57.2%` (`V 0.465`) | `69.0%` (`V 0.638`) | **`69.3%`** (`V 0.655`) | `62.0%` (`V 0.497`) |
| `addition` (`8` leaves) | `51.8%` (`V 0.422`) | `62.7%` (`V 0.672`) | **`62.5%`** (`V 0.671`) | `54.7%` (`V 0.507`) |

---

## 4. Key Mechanistic Conclusions

1. **Fixed-count memorisation caused the bag OOD gap:** Varying `items_per_group in (3, 4, 6)` lifted `OOD-extrap` (`7`) purity from `81.7% -> 92.0%` (`ARI 0.403 -> 0.706`) on `shuffled_bag` and `79.7% -> 88.7%` (`ARI 0.483 -> 0.682`) on `shuffled_bag_3`, nearly matching `OOD-interp`.
2. **Zero interpolation gap on unseen bases and unseen in-range lengths:** `addition` `OOD-interp` (`B = 5, 7, 9`) matched ID within `0.001` (`V = 0.6714` vs. `0.6724`, `100.0%` `[SEP]_{2,3}`, `100.0%` `[EOS]`, `99.7%` carries); `successor` `OOD-interp` (`B = 9, 11; L = 5, 7, 9`) matched/exceeded ID (`V = 0.6550` vs. `0.6383`, `99.2%` `[SEP]_{2,3}`, `100.0%` `[SEP]_1`, `100.0%` `[EOS]`).
3. **Local structure extrapolates cleanly; global `[SEP]` counting hits softmax `1 / n` dilution:**
   - On `interleaved` (`2x` length `32`), purity and ARI were identical to 4 decimal places (`98.2%`, `ARI = 0.9312`).
   - On `addition` `OOD-extrap` (`L = 9..12`, `B = 5, 7, 12`), `[EOS]` stayed `100.0%` (`600/600`), `alphabet` leaves stayed `99.9–100.0%`, and interleaved `carry` leaves stayed **`97.4%` pure** (`4,841 / 4,970`).
   - The **only** cluster that broke on `OOD-extrap` was `[SEP]_{2,3}` (`cluster 2`: `100.0% -> 53.1%` on `addition`, with `1,782` `operand_a` tokens misfiring as `[SEP]`; similarly `1,218` `input` tokens on `successor`). Because `DualContextSplitter` is strictly blind to `x_t`, detecting `[SEP]_2` between two statistically identical digit sections (`operand_a` and `operand_b`) relies on counting whether only `2` `[SEP]` tokens are visible in `x_{<t} ∪ x_{>t}` instead of `3`. Under standard softmax attention, `#SEP` is diluted by sequence length (`#SEP / n`): at OOD length `~45`, `2 / 45 = 0.044` falls below ID's `1 / 15 = 0.067`, causing interior operand tokens to misfire as a missing `[SEP]`—the exact same `1 / n` softmax dilution mechanism seen in `game-parrot` at OOD `B = 14`.
4. **Type-level vs. instance-level MDL boundary:** Under raw byte-level cross-prediction without positional alignment, MDL cleanly discovers every **statistically distinct role** (`[BOS]`, `[EOS]`, `[SEP]_1`, `[SEP]_{2,3}`, `alphabet`, `carry`, and `{draws/operands/sum}`), while rightly keeping statistically identical spans (`operand_a` & `operand_b`, or `offset`, `input`, & `output`) in a single type-level leaf. Separating identical-type spans into distinct sections requires either contiguous run-indexing on top of the discovered leaves (e.g. run #1 = `offset`, run #2 = `input`, run #3 = `output`) or exposing within-group rank to the predictor so cross-section alignment (`x_k -> o_k`) saves bits.
