# Addition — Addressed Full-Trace Autoregressive Variant (`addressed_ar`)

The `addressed_ar` variant (`experiments/addition/variants/addressed_ar/`) frames [the `addition` task](../task.md) as pure language-model full-trace autoregressive next-token prediction through `SubspaceLMHead` (`input_ids` only, with `token_type_ids=None` and `position_ids=None`), where every operand digit and every trace step is paired with its **explicit column index written as a base-`B` numeral in the prompt's own alphabet**. Passing `--use-rope` (`use_rope=True` on `AdditionConfig`, default `False`) enables standard 1D RoPE inside attention while remaining strictly `input_ids`-only.

Why explicit in-sequence column addresses:
- In [`ar`](ar.md), pure language-model generation (`input_ids` only) has no side-channel `position_ids`, so aligning column `k` relies on counting tokens from `[SEP]` under causal masking (where attention softmax weights dilute over long sequences).
- Writing each digit's column index `j` directly in `input_ids` in base `B` allows the model to increment its own column counter `[IDX] addr(k)` in the trace and retrieve `a_k` and `b_k` by content-based address matching (`addr(j) == addr(k)`), without any external harness or side-channel metadata.

### Base-`B` column addresses (`addr(j, alphabet)`)

Pairing each digit with its column index in the sequence is what Zhou et al. (2023, "What Algorithms Can Transformers Learn? A Study in Length Generalization") call **index hints**; here each hint is written as a base-`B` numeral in the prompt's own alphabet.

For any non-negative column index `j >= 0` and ordered alphabet `alphabet = [s_0, ..., s_{B-1}]` of base `B = len(alphabet)`:
- `addr(0, alphabet) = (s_0,)`.
- For `j > 0`, `addr(j, alphabet)` is the non-empty tuple of base-`B` digits of `j` in least-significant-first (`LSD -> MSD`) order:
  - For `0 <= j < B`, `addr(j, alphabet) = (s_j,)` (a single symbol).
  - For `B <= j < B^2`, `addr(j, alphabet) = (s_{j % B}, s_{j // B})` (e.g. column `24` in base 10 has `addr(24) = ('4', '2')`; column `5` in base 2 has `addr(5) = (s_1, s_0, s_1)`).

**Length-extrapolation (`extrap_len`) address-slot coverage**: when trained at default `max_length = 20` (operand addresses `0..19`, plus overflow address `20` on `K = 20`) and evaluated on `extrap_len` (`L = 21..40`), every default base `B` in `{2, 4, 8, 10, 12}` encounters previously unseen address widths or MSD digit slots (`eval_splits.json` records `extrap_len_base{b}` and `address_accuracy` to separate them):
- `B = 2`: introduces 6-bit addresses on `32..40` (training reaches at most 5-bit `16..20`, where the `2^3` bit inside 5-bit addresses only ever saw `s_0`).
- `B = 4`: training reaches 3-digit base-4 addresses only on `16..20` (`100_4 .. 110_4`), where the `4^2` MSD slot only ever saw `s_1` and the `4^1` middle slot only saw `{s_0, s_1}`; `extrap_len` introduces `{s_2, s_3}` in `4^1` (`24..31`) and `s_2` in `4^2` (`32..40`).
- `B = 8`: 2-digit addresses on `24..40` (`30_8 .. 50_8`) introduce unseen `8^1` MSD symbols `s_3, s_4, s_5`.
- `B = 10`: `20` (`s_2` in `10^1`) is seen during training only on overflow column `k = 20` (never on operand digits), while `30..40` introduce completely unseen MSDs `s_3, s_4`.
- `B = 12` *(when included in `bases`)*: `24..40` introduce completely unseen `12^1` MSDs `s_2, s_3`.

**Base-interpolation (`ood_base3`) address-slot coverage**: when trained on default `bases = "2,4,8,10"` with `max_length = 20`, training sees 3-digit addresses only in `B = 2` (using `{s_0, s_1}`) and `B = 4` (`16..20`, i.e. `(s_0, s_0, s_1) .. (s_0, s_1, s_1)`, where `addr[1]` takes only `{s_0, s_1}` and `addr[2]` takes only `s_1`). On `ood_base3` (`L = 1..20`), columns `k = 15..17` (`(s_0, s_2, s_1) .. (s_2, s_2, s_1)`) place `s_2` at `addr[1]` in a 3-digit address and columns `k = 18..20` (`(s_0, s_0, s_2) .. (s_2, s_0, s_2)`) place `s_2` at `addr[2]`—combinations never seen in `{2, 4, 8, 10}` training, affecting ~43.75% of `ood_base3` problems (`max(L_a, L_b) >= 16`).

### Variant parameters

1. **`step_order: StepOrder`** (`StepOrder.SUM_FIRST` default, or `StepOrder.CARRY_FIRST`):
   - `SUM_FIRST` (`"sum_first"`): each column `k` emits `o_k` before `c_{k+1}`.
   - `CARRY_FIRST` (`"carry_first"`): each column `k` emits `c_{k+1}` before `o_k`.
2. **`use_query_tokens: bool`** (`False` default):
   - `False`: each column `k` in the trace emits `[IDX] addr(k) o_k c_{k+1}` (or `[IDX] addr(k) c_{k+1} o_k` under `carry_first`).
   - `True`: each value token in the trace is preceded by its query token (`[S]` for `o_k`, `[C]` for `c_{k+1}`): `[IDX] addr(k) [S] o_k [C] c_{k+1}` under `sum_first`, or `[IDX] addr(k) [C] c_{k+1} [S] o_k` under `carry_first`.
3. **`include_alphabet: bool`** (`True` default):
   - `True`: includes the explicit `s_0 ... s_{B-1} [SEP]` alphabet section after `[BOS]`.
   - `False` *(zero-preamble mode)*: omits `s_0 ... s_{B-1} [SEP]` from the prompt and clamps each sampled problem's minimum operand length to `eff_min = max(min_length, B)` so every symbol `s_0, ..., s_{B-1}` appears in ascending order as the single-digit column addresses `addr(0) .. addr(B - 1)` of the operands (for length-matched comparisons against `include_alphabet=True`, set `min_length >= max_base` and `max_length > max_base`).
4. **`use_value_token: bool`** (`False` default):
   - `False`: operand entries are `[IDX] addr(j) a_j` / `[IDX] addr(j) b_j`, and trace entries without query tokens are `[IDX] addr(k) o_k c_{k+1}` (or `c_{k+1} o_k`).
   - `True`: inserts `[VAL]` (`AdditionToken.VAL = 0xFC`) immediately after `addr(j)` in operand entries (`[IDX] addr(j) [VAL] a_j`, `[IDX] addr(j) [VAL] b_j`) so each value digit is unambiguously separated from variable-width addresses under causal masking. In the trace, `[VAL]` is inserted when `use_query_tokens=False` (`[IDX] addr(k) [VAL] o_k c_{k+1}` or `[IDX] addr(k) [VAL] c_{k+1} o_k`); when `use_query_tokens=True`, `[S]` / `[C]` already close `addr(k)` so no redundant `[VAL]` is inserted in the trace.
5. **`permute_operands: bool`** (`False` default):
   - `False`: operand entries inside `a` and `b` appear in ascending column order `j = 0 .. L - 1`.
   - `True`: independently shuffles the `[IDX] addr(j) ...` entries inside `a` and inside `b` per problem (in both training and evaluation, while the trace remains ascending `k = 0 .. K`), preventing sequential-order shortcuts and forcing content-based address lookup. Requires `include_alphabet=True`.
6. **`max_address_width: int | None`** (`None` default):
   - `None`: column addresses start at `0` (`addr(0) .. addr(K)`), and the prompt ends at the third `[SEP]`.
   - `W >= 2` (requires `include_alphabet=True` and `min_base**W > eval_extrap_max_length` when `eval_extrap_max_length` is set, or `> max_length` otherwise): samples a random starting `address_offset` per problem uniformly across base-`B` address widths `1..W` (with `25%` rollover-band sampling across `B**w - 1 -> B**w` boundaries and strict `offset + max_col <= B**W - 1` so training never leaks into width `W + 1`). Requiring `min_base**W > eval_extrap_max_length` guarantees `extrap_len` (evaluated at `offset = 0`) stays purely within seen widths `1..W` across all bases, cleanly isolating sequence-length extrapolation from the `extrap_addr_width` split (`L = 1..max_length` at unseen width `W + 1`). To identify the starting column even under permuted operands, the prompt ends with `[IDX] addr(offset)` (masked from loss; `address_accuracy` scores model-generated addresses `k >= 1`).

After column `K`, the trace terminates with `[EOS]`.

## 1. Sequence Layout

Major sections (`alphabet`, `a`, `b`, and the output `trace`) are separated by `[SEP]`, matching [`ar`](ar.md). Within `a`, `b`, and `trace`, each column entry begins with `[IDX]` (`AdditionToken.IDX = 0xFB`, in `vocab.EXPERIMENT_SPECIAL_RANGE` alongside the query tokens) followed by its base-`B` address `addr(j)` and value token(s), so multi-digit addresses (`j >= B`) are unambiguously delimited in `input_ids` (`token_type_ids=None`, `position_ids=None`):

```
Prefix:
  [BOS]  s_0 ... s_{B-1}
  [SEP]  [IDX] addr(0) a_0  [IDX] addr(1) a_1 ... [IDX] addr(L_a-1) a_{L_a-1}
  [SEP]  [IDX] addr(0) b_0  [IDX] addr(1) b_1 ... [IDX] addr(L_b-1) b_{L_b-1}
  [SEP]

Trace (sum_first):
  [IDX] addr(0) o_0 c_1  [IDX] addr(1) o_1 c_2 ... [IDX] addr(K) o_K c_{K+1}

Trace (carry_first):
  [IDX] addr(0) c_1 o_0  [IDX] addr(1) c_2 o_1 ... [IDX] addr(K) c_{K+1} o_K
```

## 2. Examples

**Example 1 (`alphabet = ['0'..'9']`, `a = ['7', '8', '9']` (`987`), `b = ['5', '2']` (`25`) -> `output = ['2', '1', '0', '1']` (`1012`)):**

```
in:                  [BOS] 0 1 2 3 4 5 6 7 8 9 [SEP] [IDX] 0 7 [IDX] 1 8 [IDX] 2 9 [SEP] [IDX] 0 5 [IDX] 1 2 [SEP]
out (sum_first):     [IDX] 0 2 1  [IDX] 1 1 1  [IDX] 2 0 1  [IDX] 3 1 0  [EOS]
out (carry_first):   [IDX] 0 1 2  [IDX] 1 1 1  [IDX] 2 1 0  [IDX] 3 0 1  [EOS]
```

**Example 2 (`alphabet = ['q', '#', '7']` (`B = 3`: `q = 0`, `# = 1`, `7 = 2`), `a = ['7', '#']` (`5`), `b = ['#']` (`1`) -> `output = ['q', '7']` (`6`)):**

```
in:                  [BOS] q # 7 [SEP] [IDX] q 7 [IDX] # # [SEP] [IDX] q # [SEP]
out (sum_first):     [IDX] q q #  [IDX] # 7 q  [EOS]
out (carry_first):   [IDX] q # q  [IDX] # q 7  [EOS]
```

## 3. Training

Let `P` be the length of the addressed problem prefix ending at the third `[SEP]`, let `trace` be the concatenation of the `K + 1` column entries (`[IDX] addr(k) o_k c_{k+1}` or `[IDX] addr(k) c_{k+1} o_k` when `use_query_tokens=False`, and `[IDX] addr(k) [S] o_k [C] c_{k+1}` or `[IDX] addr(k) [C] c_{k+1} [S] o_k` when `use_query_tokens=True`), and let `targets = (*trace, EOS)`. During training, `build_addressed_ar_labelled_example` constructs teacher-forced sequence labels:

- `example` appends `trace` to the addressed problem prefix (length `P + len(trace)`).
- `labels` is pre-shifted (`(IGNORE_INDEX,) * (P - 1) + targets`, length `P + len(trace)`), supervising every trace token (`[IDX]`, `addr(k)`, optional `[S]` / `[C]`, `o_k`, `c_{k+1}`) and the terminating `[EOS]` in a single forward pass via `SubspaceLMHead` + `next_token_cross_entropy`, while masking earlier prompt positions and right-padding with `IGNORE_INDEX = -100`.

## 4. Inference

At inference time, `rollout_addressed_ar` runs free-running greedy generation: starting after the third `[SEP]`, it appends `argmax` tokens from `SubspaceLMHead` one by one until `[EOS]` (or the maximum well-formed trace length for `max(L_a, L_b) + 1` columns is reached) and parses each `[IDX] addr(k) ...` segment into column predictions.

## 5. Evaluation Metrics (`evaluate_addressed_ar`)

`evaluate_addressed_ar` runs batched KV-cached free-running greedy rollout from each problem's addressed prompt until `[EOS]` or the maximum well-formed trace length for `max(L_a, L_b) + 1` columns, segments the emitted stream on `[IDX]` into per-column `StepPrediction`s (`pred_o[k]`, `pred_c[k]`, `address_ok`, `syntax_ok`, `halt_ok`), and computes the rollout metrics, `address_accuracy`, single-pass teacher-forced `oracle_step_accuracy`, and 4-way first-error taxonomy defined in [`task.md` §3](../task.md#3-evaluation-metrics-experimentsadditionevaluationpy):

- **`exact_match`** *(per problem)*: fraction of problems whose free-running rollout (including all `[IDX]` markers, `addr(k)` tokens, optional `[S]` / `[C]` tokens, `o_k`, `c_{k+1}`, and the final `[EOS]`) equals `targets`.
- **`step_accuracy`** *(per column step `k` in `0 .. K`, `K + 1` steps per problem)*: fraction of the `K + 1` reference column steps across all evaluated problems where segment `k` was reached with `syntax_ok` (`[IDX] + addr(k)` matches and any `[S]` / `[C]` query tokens match) and both `pred_o[k] == o_k` and `pred_c[k] == c_{k+1}`.
- **`oracle_step_accuracy`** *(per column step `k` in `0 .. K`)*: fraction of the `K + 1` reference column steps where `syntax_ok` (`[IDX] + addr(k)` and optional `[S]` / `[C]`), `pred_o[k] == o_k`, and `pred_c[k] == c_{k+1}` hold under a single-pass teacher-forced forward pass on the ground-truth trace.
- **`address_accuracy`** *(per column step `k` in `0 .. K`)*: fraction of the `K + 1` reference column steps where segment `k` of the rollout begins with `[IDX]` and emits the exact base-`B` address `addr(k, alphabet)`.
- **`digit_accuracy`** *(per column step `k` in `0 .. K`, `K + 1` steps per problem)*: fraction of the `K + 1` reference column steps where segment `k` has `syntax_ok` and `pred_o[k] == o_k`.
- **`carry_accuracy`** *(per carry-active column step)*: fraction of reference column steps with `c_k != s_0` or `c_{k+1} != s_0` where segment `k` has `syntax_ok` and both `pred_o[k] == o_k` and `pred_c[k] == c_{k+1}`.
- **`halt_accuracy`** *(per problem)*: fraction of problems where the rollout halts at the exact right column `K`—completing `K + 1` full segments without premature `[EOS]`, opening every column `0 .. K` with `[IDX]`, and emitting `[EOS]` immediately after column `K`.
