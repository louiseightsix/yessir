# Successor Circuits, Shortcuts, and the `+1` vs. `+2` Learnability Split

Date: 2026-12-14

Mechanistic analysis and follow-up experiments on `experiments/successor/`, tracing how trained `ar` (`NoPE`) and `cls` (`token_type_pe`) transformers solve cyclic `+1` and `+2` successor lookup, which shortcuts they exploit, and where gradient descent stalls.

---

## 1. Runs Analysed

All runs share the default 6-layer, 8-head, `d_model = 512`, `d_ff = 1376` Pre-LN causal `Transformer` (`18,978,816` trainable parameters on `ar`; `19,241,472` on `cls`), `x_length = 8`, `symbol_set = all`, `resample_alphabet = True`, `batch_size = 64`, AdamW (`lr = 3e-4`, `weight_decay = 0.1`, `betas = (0.9, 0.95)`).

| Run | Variant / mode | `B` (train) | `B` (OOD) | `offsets` | `pool` | `corrupt` | Steps | Seed | ID EM | ID step | ID wrap | OOD EM / step | Final loss |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `2026-12-01-72c6a28-vocal-yeti` | `ar` (`nope`) | `10` | — | `1` | `32` | `0.0` | `10k` | `42` | `100.0%` | `100.0%` | `100.0%` | — | `0.0000` |
| `2026-12-14-afd93ed-game-parrot` | `ar` (`nope`) | `6,8,10,12` | `7,9,14` | `1` | `32` | `0.0` | `20k` | `42` | `100.0%` | `100.0%` | `100.0%` | `99.8%` / `99.98%` (`b7,b9: 100%`; `b14: 99.4%`) | `0.0000` |
| `2026-12-14-afd93ed-sweeping-elephant` | `ar` (`nope`) | `6,8,10,12` | `7,9,14` | `2` | `32` | `0.0` | `20k` | `42` | `0.0%` | `12.4%` | `12.8%` | `0.0%` / `12.0%` (`halt: 100%`) | `1.9515` |
| `2026-12-14-c811146-included-heron` | `ar` (`nope`) | `10` | — | `2` | `10` | `0.0` | `20k` | `42` | `0.0%` | `11.6%` | `12.8%` | — *(32.0% TF; 66.3% on repeats)* | `1.4110` |
| `2026-12-14-c811146-rested-titmouse` | `cls` (`token_type_pe`) | `10` | — | `2` | `10` | `0.0` | `20k` | `42` | `0.0%` | `20.2%` | `15.5%` | — *(28.0% TF; 22% at `k=0`)* | `0.8310` |
| `2026-12-14-c811146-equipped-crawdad` | `ar` (`nope`) | `10` | — | `2` | `10` | `0.9` | `40k` | `123` | `0.0%` | `10.4%` | `11.0%` | — *(dead flat at chance)* | `2.0548` |
| `2026-12-14-c811146-novel-mink` | `cls` (`token_type_pe`) | `10` | — | `2` | `10` | `0.9` | `40k` | `123` | `100.0%` | `100.0%` | `100.0%` | — *(100% EM by step 18k)* | `0.0000` |

All runs reached `100.0%` `halt_accuracy` (including on all OOD alphabet sizes `B = 7, 9, 14`).

---

## 2. How `ar` (`NoPE`) Solves Fixed `+1`: `vocal-yeti`

Prompt layout (`B = 10`, `L = 8`, length `29` teacher-forced):

```text
pos:  0     1 .. 10      11     12 .. 19     20     21 .. 28
tok: [BOS]  s_0..s_9   [SEP]    x_0..x_7   [SEP]    o_0..o_7
```

`ar` receives `input_ids` only (frozen one-hot in dims `0..255`, zeros in `256..511`), with no `token_type_ids` and no `position_ids`. The only symmetry breaker entering Layer 0 is the causal mask.

### Layer 0: Implicit position/section counting and workspace allocation

- **Uniform prefix averaging (`Attn`):** All 8 heads keep `Q · K` nearly flat, attending with weight `~1 / (t + 1)` over `0 .. t` (e.g. `0.44–0.56` at `pos 1`, `0.30–0.39` at `pos 2`, `0.13–0.17` at `pos 6`, `0.08` at `pos 11`, `0.05` at `pos 20`).
- **Delimiter beacons (`OV` norms):** Measured from Layer 0 weights after `RMSNorm` scaling (`sqrt(512)`):
  - Symbols `0..31`: mean `||OV|| = 8.57` (`5.67` shared direction + `6.42` per-symbol unique direction; pairwise cosine similarity `0.420`).
  - `[BOS]` (`242`): `||OV|| = 18.13` (~2x a symbol).
  - `[SEP]` (`240`): `||OV|| = 72.10` (~8.4x a symbol).
  Because `[BOS]` appears once at `pos 0`, every token receives `(1 / (t + 1)) * OV([BOS])` (encoding exact global position `t`) and `(#SEP / (t + 1)) * OV([SEP])` (where `#SEP` is `0` in alphabet, `1` in `x`, `2` in `o`). Even though both separators are the exact same `[SEP]` token, comparing `#SEP / (t + 1)` against `1 / (t + 1)` from `[BOS]` uniquely identifies section and position.
- **Unused-byte hijacking:** Because `symbol_pool_size = 32`, dims `32..239` (208 dims) never appear as inputs or targets. Layer 0 (Attn + FFN combined, mean L2 `14.39`) treats `32..239` and the explicit scratchpad `256..511` identically as a single 464-d free workspace while protecting active symbol dims `0..31`:
  - Active symbols (`0..31`, 32d): `2.1%` of write energy (`rms/dim = 0.37`)
  - Unused bytes (`32..239`, 208d): `37.7%` (`rms/dim = 0.61`)
  - Special tokens (`240..255`, 16d, 13 unused): `6.3%` (`rms/dim = 0.90`)
  - Explicit scratchpad (`256..511`, 256d): `53.9%` (`rms/dim = 0.66`)
- **Section-selective handling of `0..31` by Layer 0 FFN:**
  - After Layer 0 attention, a symbol token's own one-hot dim is nearly unchanged (`+0.84` alphabet, `+1.07` input, `+1.09` output).
  - After Layer 0 FFN:
    - **Alphabet (`s_0..s_9`):** own dim preserved at `+1.04` (needed for self-suppression and copying in Layer 1).
    - **Input (`x_0..x_7`):** own dim pushed to `-0.25`, while `x_k`'s symbol identity is copied and amplified into the 464-d scratch space so it survives Layer 1 `RMSNorm`. Swapping only `x_0` (`0x05 -> 0x01`) produces `||diff|| = 1.41` at embedding, `1.57` after L0 attn, and `9.10` after L0 FFN (`5.77` in `32..239`, `6.63` in `256..511`, `1.34` in `0..31`).
    - **Output (`o_0..o_7`):** own dim pushed negative to `-0.57`, actively cancelling `SubspaceLMHead`'s initial self-copy bias.

### Layer 1: Parallel `+1` lookup at `x_k` via "prefix soup + self-suppression"

Rather than output positions fetching `x_k` first, **every input token `x_k` (`pos 12..19`) solves its own `+1` lookup in parallel during Layer 1** (`L1H7`, `L1H3`), without any previous-token head in Layer 0.

Because Layer 0 uniformly averages `OV(tok_0 .. tok_p)` into the scratch space, symbol `s_i` is absent before `pos i + 1`, enters at `pos i + 1` with weight `1 / (i + 2)`, and decays monotonically (`1 / (i + 3) > 1 / (i + 4) > ...`) thereafter. In `L1H7` and `L1H3`:
- `Q` at `x_k` reads almost entirely from scratch (`||q|| = 11.88`: `11.62` from `32..511`, `0.57` from `0..31`).
- `K` at alphabet token `s_p` combines two opposing terms: a **positive** match on `s_i` in the Layer 0 prefix average (`k_rest`) and a **negative** self-suppression penalty on `s_i`'s untouched `+1.04` one-hot in `0..31` (`k_act`).

Measured `L1H7` logits for `x_2 = 0x01` (`s_2`, at `pos 3`, target `s_3` at `pos 4`):
- `pos 1..2` (`s_0, s_1`, before match): `k_rest = +6.67, +6.30` (`prob = 0.000`)
- `pos 3` (`s_2`, match itself): `k_rest = +20.70`, `k_act = -3.53` -> total `+17.17` (`prob = 0.010`)
- **`pos 4` (`s_3`, target `+1`):** `k_rest = +20.09`, `k_act = +1.63` -> total **`+21.72` (`prob = 0.922`)**
- `pos 5..10` (`s_4..s_9`, further right): `k_rest` decays `+17.91 -> +15.68 -> +14.32 -> +12.44 -> +11.48 -> +10.29`

**Wrap-around (`s_9 -> s_0`) falls out automatically:** In `L1H3` at `x_3 = 0x13` (`s_9`, `pos 10`), `s_0` (`pos 1`, right after `[BOS]`) has a built-in fallback score (`+9.82`), while `pos 10` gets knocked down by its own self-suppression penalty (`k_rest = +9.18`, `k_act = -5.20` -> `+3.98`), giving `s_0` **`96.5%` attention**.

Layer 1 `OV` + FFN write `o_k` directly into each `x_k` slot (top `0..31` coordinate after L1 FFN: `0x01 = +2.98` at `pos 12`, `0x1c = +3.58` at `pos 14`, `0x1b = +2.18` at `pos 15`).

### Layer 2: Fixed absolute-position copy (`x_k -> output`)

Five heads (`L2H0, L2H3, L2H5, L2H6, L2H7`) match `pos 20 + k -> pos 12 + k` at `93%–100%` attention (`L2H6`: `99.4%–100.0%` across all 8 steps) purely by NoPE position, ignoring `o_{k-1}`'s symbol identity:
- Corrupting `o_0` (`pos 21`) from `0x01 -> 0x19` leaves `L2H5/6/7` attention to `x_1` (`pos 13`) unchanged (`1.0000`, `1.0000`, `0.9992`) and leaves the prediction unchanged.
- `L2 Attn` (`+5.72` mean symbol-margin DLA) and `L2 FFN` (`+4.53` DLA) copy and boost `o_k` straight into `0..31` (~`89%` softmax probability already after Layer 2).

### Layers 3–5: Scratchpad garbage collection and constant-position `[EOS]`

- Attention in Layers 3–5 is largely idle (`-0.33`, `-0.02`, `+0.01` symbol-margin DLA); FFNs polish `o_k` (`+3.44`, `+0.86`, `+1.13`).
- Because `SubspaceLMHead` applies gain-free `RMSNorm` and slices `r[:256] / rms(r)`, the final FFN (`L5 FFN`) acts as a **scratchpad garbage collector**: on symbol step `pos 22`, `||r||` drops in half (`43.0 -> 19.6`, `rms 1.90 -> 0.86`), more than doubling the target logit (`+8.06 -> +18.72`, `92.2% -> 100.0%`).
- At `pos 28` (`[EOS]`), `L2H6` still attends `100%` to `x_7`, and `o_7` leads through `L5 Attn` (`[EOS]` logit `+2.16`, `2.4%`); **`L5 FFN` alone** contributes `+19.41` halt-margin DLA, blasting `[EOS]` to `+19.46` (`100.0%`) by recognising constant `pos = 28`.

---

## 3. Variable Alphabet Size (`B = 6,8,10,12`, OOD `B = 7,9,14`, `pool = 32`)

### `+1`: `game-parrot` — `B`-invariant indexing works, `+1` lookup still uses prefix soup

- **Performance:** `100.0%` ID, `100.0%` OOD `B = 7`, `100.0%` OOD `B = 9`, `99.4%` EM (`99.93%` step_acc, `100.0%` halt, `100.0%` wrap) on extrapolated OOD `B = 14`. Broke off the `~1/B` saddle around steps `3,000–4,000` (`15.9% -> 85.3%` step_acc), reaching `95.8%` EM by step `6,000`.
- **Circuit change vs. `vocal-yeti`:** Variable `B` forces the model to use **all 6 layers** to compute `B`-invariant relative positions:
  - **Layer 0:** Same uniform-ish prefix average with `[BOS]` (`||OV|| = 21.1`) and `[SEP]` (`69.0`) beacons vs. symbols (`9.0`).
  - **Layer 1:** Splits into **6 lookup heads** (`L1H0–3, 6–7`, `x_k -> s_{i+1}`, `L1H1/7 = 82%` on target, writing `o_k` into `x_k`'s scratchpad) and **2 `[SEP]_1` anchor heads** (`L1H4, L1H5 = 100%` on `[SEP]_1` from both `x_k` and output queries, reading `B + 1`).
  - **Layers 2–4:** Anchor onto section boundaries (`L2H2, L2H4 = 100%` on `[SEP]_1` from `x_k` and `88%` on `[SEP]_2` from output queries) to compute `B`-invariant `local_k` (`0/8` logit-lens accuracy through Layer 4).
  - **Layer 5:** The `x_curr` copy moves from Layer 2 to **Layer 5** (`L5H2, L5H6 = 100%` on `x_k` identically at `B = 6`, `B = 12`, and unseen `B = 14`), jumping logit-lens `0/8 -> 8/8`, followed by `L5 FFN` scratchpad cleanup and `B`-invariant `[EOS]` (`+2.9 -> +21.4` at `pos 24, 30, 32`).
- **Smoking gun on OOD `B = 14`:** Across `500` problems (`4,000` steps), there are `0` indexing/halting errors and only **`3` total step errors** — **all 3 are `rank = 12` (`target = rank 13`) prematurely predicting `rank = 0` (`s_0`)**. At `B = 14, rank = 12`, `s_13` (`pos 14`) dilutes `x_k` in Layer 0's prefix soup to `1 / 15` (thinner than the worst training case `1 / 13` at `B = 12`), occasionally dipping below `s_0`'s fallback score. This confirms `game-parrot` still relies on the prefix-soup `+1` shortcut.

### `+2`: `sweeping-elephant` — Frozen on the `{s_{B-1}, [SEP]_1}` whole-alphabet bag trap

- **Performance:** `0.0%` EM, `12.4%` ID step_acc, `12.0%` OOD step_acc (`15.4%` on `B=7`, `12.8%` on `B=9`, `7.9%` on `B=14` — all `~1/B`), `100.0%` OOD halt_acc, flat at `loss = 1.9515` for all 20k steps.
- **Output distribution (`B = 10`, 800 steps):** `98.35%` of probability mass sits on the `B` in-context alphabet symbols (`1.65%` outside); `shift +0` (`x_k` itself) dipped slightly to `8.82%`, while shifts `+1` through `+9` are completely flat (`9.90%–10.01%`; `+2` target is `9.95%`).
- **Why `+2` has no 1-hop prefix-soup gradient:** Softmax picks the *maximum*, never the second-largest concentration. Eliminating `s_i` itself (`own_letter == s_i`) makes `s_{i+1}` (`1 / (i + 3)`) the maximum, leaving `s_{i+2}` (`1 / (i + 4)`) strictly behind `s_{i+1}` because `x_k` does not know the symbol identity of `s_{i+1}`.
- **Why Layer 1 collapsed completely:** Layer 0 maps the 32 symbols into mutually perpendicular scratch vectors (`cosine sim = 0.029`, `||OV|| = 29.06` in `32..511`). Uniform averaging at `s_{B-1}` and `[SEP]_1` sums `v(s_0) + ... + v(s_{B-1})` with every alphabet symbol appearing exactly once and zero repeats — creating a rotated multi-hot **unordered set** of the alphabet (erasing symbol order because addition is commutative and tokens enter Layer 0 untagged).
  - Driven by the immediate `ln(32) -> ln(B)` filtering gradient (amplified to full `+/-lr` updates by AdamW's `m / sqrt(v)` normalisation), **all 8 Layer 1 heads saturated `98–100%` onto `{s_{B-1}, [SEP]_1}`**: `L1H0/1/3/7` onto `s_{B-1}` (`pos B`) and `L1H2/4/5/6` onto `[SEP]_1` (`pos B + 1`), leaving **`0.00` attention on `s_0 .. s_{B-2}`** and starving the ordered alphabet of gradients.

---

## 4. Isolating Pure `+2` (`B = 10`, `symbol_pool_size = 10` — Zero Filtering Prize)

Setting `symbol_pool_size = B = 10` eliminates the `ln(pool) -> ln(B)` filtering prize completely (`0.00` nats) while preserving `10! = 3.6M` random alphabets per problem.

### Discovery of the teacher-forcing repeat shortcut (`corrupt = 0.0`, 20k steps)

- **`included-heron` (`ar NoPE`):** Free-running rollout stalled at `11.6%` (`0.0%` EM), yet **train loss dropped `2.07 -> 1.41`** and **teacher-forced accuracy hit `32.0%`**:
  - `k = 0` (no previous outputs): **`12%`** (pure chance)
  - Repeat `x_k` (seen earlier in `x_<k`): **`66.3%`** (`311/469`)
  - First-seen `x_k`: `17.8%` (partially eliminating already-emitted `o_j` via bijection)
  Because `x_0..x_7` samples 8 elements with replacement from 10 symbols (~30% repeats), `ar` ignored the alphabet and learned a 1-hop teacher-forcing `(x_j == x_k) -> copy o_j` shortcut that collapses during free-running rollout.
- **`rested-titmouse` (`cls token_type_pe`):** Partially diverted into the same repeat shortcut (`46.7%` TF on repeats), yet **did begin genuine `+2` lookup**: **`22%` at `k = 0`** (with zero prior outputs), `20.2%` free-running rollout (climbing from `10.2%` at step `12k` to `20.2%` at `20k` with loss still falling `0.90 -> 0.83`).

### Blocking the repeat shortcut (`output_corruption_rate = 0.9`, `seed = 123`, 40k steps)

At `B = 10`, `output_corruption_rate = 0.9` with `wrong_in_alphabet` leaves true `o_j` intact `10%` of the time and replaces it with each of the 9 other alphabet symbols `10%` of the time — giving **exact `1 / 10` uniform noise (`0.000` bits of mutual information with `true o_j`)** while keeping real alphabet symbols in-distribution for free-running evaluation.

- **`equipped-crawdad` (`ar NoPE`, 40k steps):** **Dead flat at pure chance for all 40,000 steps** (`10.4%` step_acc, `loss = 2.0548 ≈ ln(10) * 8/9 = 2.047`). Confirms that even with *both* shortcuts closed (`pool == B` and `corrupt = 0.9`), `ar` (`NoPE`) hits a genuine 2-hop optimisation desert on pure `+2`.
- **`novel-mink` (`cls token_type_pe`, 40k steps):** Snapped sharply to **`100.0%` EM by step `18,000`** (`11.0%` at `5k` -> `15.2%` at `10k` -> `50.8%` step_acc at `12k` -> `97.6%` EM / `99.6%` step_acc at `14k` -> `100.0%` EM, `100.0%` step_acc, `100.0%` halt, `100.0%` wrap from `18k` to `40k`, final loss `0.0000`).

---

## 5. How `novel-mink` (`cls token_type_pe`) Actually Solves `+2`

`novel-mink` did **not** learn modular rank arithmetic `(i + 2) mod B`. Instead, explicit `position_ids` enabled a **9-entry induction table (by hijacking `[SEP]_1` as a virtual 11th alphabet entry) + 1 default fallback (`s_1`)**:

```text
Layer 0 (all in parallel):
  - Output queries -> x_k:   L0H5 (94%), L0H2 (83%) copy x_k onto output pos via coupled position_ids
  - Alphabet -2 shift:       L0H6 (91%) copies s_{j-2} onto s_j (j = 2..9) as its induction key
  - Hijacked [SEP]_1 slot:   At pos 11 ([SEP]_1), L0H6 -> s_8 (90%) writes key=s_8,
                             and L0H5 -> s_0 (97%) / L0H2 -> s_0 (92%) writes value=s_0!

Resulting 9-entry table in {s_2..s_9, [SEP]_1}:
  pos 3..10 (s_2..s_9):  key = s_0..s_7  ->  value = s_2..s_9
  pos 11    ([SEP]_1):   key = s_8       ->  value = s_0

Layers 1-4:
  - Pre-load s_1 as a default fallback (+5.09 cumulative DLA on rank=9 vs +0.21 interior, +0.40 rank=8)

Layer 5:
  - L5H1 / L5H4 / L5H5 run one unified induction rule:
      - Interior (s_0..s_7): match s_2..s_9 at 92% / 93% / 90%  (L5 attn DLA = +5.27)
      - Wrap 1   (s_8->s_0): match [SEP]_1  at 95% / 95% / 92%  (L5 attn DLA = +4.95)
      - Wrap 2   (s_9->s_1): no match in table (diffuse on BOS/x_0; L5H1/4/5 DLA = +0.01),
                             so the pre-loaded s_1 default wins automatically!
  - L5 FFN boosts target logits to 100.0% (+13.76 interior, +13.37 rank=8, +9.44 rank=9)
```

### Limits of `novel-mink`'s circuit

- **Fixed `+2` with variable `B`:** The circuit pattern can in principle stretch to variable `B` at fixed `+2` (since `[SEP]_1` always sits 2 steps after `s_{B-2}`, `s_0`/`s_1` are always at positions `0`/`1`, and `s_{B-1}` is always the single leftover symbol), though `novel-mink` itself trained only at `B = 10`.
- **Breaks at `+3`+ and variable in-context offsets:** At `+3`, 3 wrap-around symbols (`s_{B-3}..s_{B-1}`) exceed the single `[SEP]_1` slot + 1 default fallback. Under **variable in-context offsets (`include_offset = True`) with held-out OOD offsets**, a static Layer 0 `-n` shift head and single-slot delimiter hijack are completely impossible — finally forcing genuine `(rank(x_k) + rank(s_n)) mod B` computation.

---

## 6. Summary of Shortcuts Identified and Implications

| Shortcut / Trap | Where observed | Mechanism | What closes it |
| :--- | :--- | :--- | :--- |
| Fixed absolute-position copy & `[EOS]` | `vocal-yeti` | Layer 2 pairs `20+k -> 12+k`; `L5 FFN` fires on `pos = 28` | Variable `B` (`alphabet_sizes`, verified in `game-parrot`) and variable `L` |
| Unused-byte scratchpad hijacking | `vocal-yeti`, `sweeping-elephant` | `pool = 32` leaves 208 dead byte dims (`32..239`) used as extra scratch | Full 240-byte pool (`symbol_pool_size = None`) |
| `+1` Layer 0 prefix-soup + `s_0` fallback | `vocal-yeti`, `game-parrot` | `1/(p+1)` decay + `0..31` self-penalty peaks at `s_{i+1}`; fails on `B = 14` (`1/15`) and `+2` | `offsets >= 2` or in-context variable `offsets` |
| `{s_{B-1}, [SEP]_1}` whole-alphabet bag collapse | `sweeping-elephant` | Perpendicular L0 `OV` sums `{s_0..s_{B-1}}` at `s_{B-1}`/`[SEP]_1`; AdamW saturates all 8 L1 heads on `ln(pool) -> ln(B)` | `pool == B` (diagnostic), QK-Norm / attention dropout, or multi-offset data (`1,2,...`) |
| Teacher-forced repeat / bijection copying | `included-heron`, `rested-titmouse` | Copies `o_j` when `x_k == x_j` (and eliminates used `o_j`) during teacher forcing; collapses at rollout | `output_corruption_rate = (B - 1) / B` (e.g. `0.9` at `B = 10`, verified in `novel-mink`) |
| `[SEP]_1` virtual wrap-around entry + `s_1` default | `novel-mink` | Static L0 `-2` shift + `[SEP]_1` stores `(s_8 -> s_0)` + default `s_1` for `s_9` | `offsets >= 3` or variable in-context `offsets` with held-out OOD offsets |

### Candidate Next Experiments (Using Clean, General Levers)

1. **Variable in-context offsets with held-out OOD offsets** (`include_offset = True`, e.g. `B = 10` or `16`, `pool == B`, `output_corruption_rate = (B - 1) / B`, train on `1,2,4,5,...` and eval OOD on `3,...`): blocks every shortcut above (`+1` prefix soup, `[SEP]_1` hijack, repeat copying, pool-filtering collapse) and directly tests whether `cls` (`token_type_pe`) or `ar` (`NoPE`, bootstrapped by having `+1` in the offset mix!) can learn genuine `(rank(x_k) + rank(s_n)) mod B` arithmetic.
2. **General architectural levers for `ar` on `+2` + variable `B` + `pool > B`:** Test **RoPE** (pure 1D relative position at Layer 0 without task-specific section coupling or `token_type_ids`) and **QK-Norm / attention dropout** (preventing early AdamW saturation onto `{s_{B-1}, [SEP]_1}` or `ALPHABET`).
