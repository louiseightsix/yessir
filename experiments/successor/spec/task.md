# Successor — Task Specification

This experiment is a minimal rule-following task used to test and verify the shared `yessir` machinery end to end.

Both variants share a causal decoder-only transformer trained on online synthetically sampled problem streams, and share the task definition, prompt layout, and evaluation metrics below:
- [`variants/ar.md`](variants/ar.md): pure language-model autoregressive next-token prediction (`SubspaceLMHead`, parameter-free readout of the 256-d token subspace; `input_ids` only—no side-channel `token_type_ids` or `position_ids`).
- [`variants/cls.md`](variants/cls.md): step-harnessed parallel per-step classification (`ParallelClassificationHead`, two untied 256-way linear heads driven by an external decoding loop that supplies optional per-step `token_type_ids` / `position_ids` and stops on `heads[1]`; supports `token_type_pe`, `token_type_nope`, and `nope` embedding modes).

## 1. Task: In-Context Cyclic Successor Lookup (`experiments/successor/reference.py`)

Each problem instance supplies an ordered alphabet in the prompt (an in-context lookup table, not few-shot demonstrations) and asks for the cyclic `+n` successor of each symbol in an input sequence:

1. **Alphabet** (`alphabet = [s_0, s_1, ..., s_{B-1}]`, default `alphabet_size = 4`): an ordered list of `B >= 2` distinct byte symbols drawn from the 240-byte symbol pool (`0x00`–`0xEF`; bytes `0xF0`–`0xFF` are reserved for special tokens so all symbols and special tokens fit in a single 256-token byte vocabulary). The position `i` of a symbol `s_i` in the alphabet defines its rank (`0` to `B - 1`).
2. **Offset** (`n`, `0 <= n < B`, default `n = 1`): the cyclic shift applied to every element of `x`. Two modes are supported:
   - **Fixed offset (`include_offset = False`, default)**: `n` is constant for the entire run (`offsets = "1"` by default) and is not printed in the prompt.
   - **In-context offset (`include_offset = True`)**: `n` is supplied per problem in the prompt as the symbol `s_n = alphabet[n]`, using the same rank convention as [`addition`](../../addition/spec/task.md) (`val(s_n) = n`, so `s_0` means `+0` identity copy, `s_1` means `+1` successor, `s_2` means `+2`, ..., and `s_{B-1}` means `-1` predecessor).
3. **Input sequence** (`x = [x_0, x_1, ..., x_{L-1}]`, default `x_length = 3`): a sequence of `L >= 1` symbols drawn from `alphabet`.

At each position `k` in `0 .. L - 1`, where the input symbol is `x_k = s_i`, the ground-truth transition (`reference_step`) defines:

- **Successor symbol (`o_k`)**: `s_{(i + n) mod B}` (for `n >= 1`, wrapping around from `s_{B-n} .. s_{B-1}` to `s_0 .. s_{n-1}`).
- **Halting (`flag_k`)**: `FLAG_CONTINUE` for `k < L - 1` and `FLAG_FINISHED` at the final step `k == L - 1`. How halting is represented in the model's output depends on the variant (emitting `[EOS]` after `o_{L-1}` in [`ar`](variants/ar.md), or predicting `flag_k` on a dedicated head in [`cls`](variants/cls.md)).

A natural circuit for this task combines positional indexing (attending to `x_k` at position `k` of the input—using explicit `position_ids` in `token_type_pe`, or inferring position from the causal mask in `nope` and `token_type_nope`) with associative recall and modular shift over the prompt's alphabet:
- **Interior symbols (`i + n < B`)**: at `n = 1`, locating `x_k = s_i` in the alphabet and copying the token immediately after it (`s_{i+1}`) follows the standard 1-hop induction-head pattern. At `n >= 2` (or dynamic in-context `n`), the model must bridge an `n`-step offset in the alphabet.
- **Wrap-around (`i + n >= B`)**: at `n = 1`, only `s_{B-1}` wraps (followed by `[SEP]`), which admits a single boundary fallback to `s_0` (or, at fixed `B`, hardcoding position `B - 1 -> 0`). At `n >= 2`, `n` distinct symbols (`s_{B-n} .. s_{B-1}`) must route to `n` distinct start-of-alphabet targets (`s_0 .. s_{n-1}`). Varying `B` across problems (and testing unseen `B`) prevents hardcoding `B - n` in weights and forces dynamic boundary-relative indexing; varying `n` in context (`include_offset = True`) with held-out `n` or unseen `B` further tests whether the model computes `(rank(x_k) + rank(s_n)) mod B` rather than memorising a static `B`-entry permutation or `B x B` table.

### Examples

- **Example 1 (`n = 1`, `include_offset = False`)**: `alphabet = ['0', '1', '2', '3']`, `x = ['1', '3', '0']` -> `o = ['2', '0', '1']` (`'1' -> '2'`, `'3' -> '0'` wrapping around, `'0' -> '1'`).
- **Example 2 (`n = 1`, `include_offset = False`)**: `alphabet = ['q', '#', '7']`, `x = ['#', '7', 'q', '7']` -> `o = ['7', 'q', '#', 'q']` (`'#' -> '7'`, `'7' -> 'q'` wrapping around, `'q' -> '#'`, `'7' -> 'q'` wrapping around).
- **Example 3 (`n = 2`, `include_offset = True`, `s_n = '2'`)**: `alphabet = ['0', '1', '2', '3', '4']`, `offset = '2'`, `x = ['1', '3', '4']` -> `o = ['3', '0', '1']` (`'1' -> '3'`, `'3' -> '0'` wrapping around, `'4' -> '1'` wrapping around).

### Alphabets & Offsets (`yessir.alphabet`, `SuccessorConfig`)

If every problem uses the same fixed alphabet (e.g. `'0', '1', '2', '3'`), a model can ignore the prompt's alphabet section altogether and memorise static token-to-token transitions (`'0' -> '1'`, `'1' -> '2'`, ...) in its weights. Randomising the alphabet order from problem to problem makes static memorisation impossible for `B >= 3` and forces the model to look up `x_k` in context (at the `B = 2` boundary, `[a, b]` and `[b, a]` define the same swap `a <-> b`, so a restricted 2-symbol pool still permits static swap memorisation while sampling from a larger symbol pool tests unordered 2-symbol partner lookup rather than alphabet order).

Alphabets are constructed from `symbol_pool` (`symbol_set.resolve()[:symbol_pool_size]` when `symbol_pool_size` in `2 .. len(symbol_set)` is set, or the full `symbol_set.resolve()` when `symbol_pool_size = None`) using `create_alphabet(symbol_pool, *, sample_size=None, rng=None)` and controlled in `SuccessorConfig` by `symbol_set`, `symbol_pool_size`, and `resample_alphabet`:
- **Random symbols** (`symbol_set=all`, `symbol_pool_size=None`, `resample_alphabet=True`): `create_alphabet(SymbolSet.ALL, sample_size=B, rng=rng)` — `B` distinct bytes sampled uniformly without replacement in random order from the 240-byte symbol pool (`0x00`–`0xEF`; setting an integer `symbol_pool_size` slices `SymbolSet.ALL[:symbol_pool_size]`). Prevents both transition memorisation and overfitting to a small fixed set of token embeddings.
- **Canonical order** (`symbol_set=decimal` or `hex`, `resample_alphabet=False`): `create_alphabet(SymbolSet.DECIMAL[:B])` or `create_alphabet(SymbolSet.HEX[:B])` — conventional ASCII characters in fixed order (`'0'`–`'9'` (`DECIMAL`) or `'0'`–`'9'`, `'A'`–`'F'` (`HEX`)), where static memorisation is possible.
- **Canonical permuted** (`symbol_set=decimal` or `hex`, `symbol_pool_size=B`, `resample_alphabet=True`): `create_alphabet(SymbolSet.DECIMAL[:B], sample_size=B, rng=rng)` — the same `B` canonical glyphs shuffled into a random order per problem, isolating whether a model relies on in-context lookup vs. memorised glyph order. (Leaving `symbol_pool_size=None` when `B < len(symbol_set)` instead samples from the full 10- or 16-glyph pool rather than matching the `B`-glyph vocabulary of `resample_alphabet=False`.)

Variable alphabet-size and `+n` offset distributions are controlled by five additive fields on `SuccessorConfig` (whose defaults preserve exact backwards compatibility with single-alphabet-size `+1` runs):
- **`alphabet_sizes`** (`str | None`, default `None`): optional comma-separated list of distinct training alphabet sizes `>= 2` (e.g. `"5,6,8,10"`). When `None`, every problem uses `(alphabet_size,)` (default `4`). When set, `alphabet_size` must remain at its default `4` and every size must be `<= len(symbol_pool)`. Each problem samples `B` uniformly from the training alphabet sizes.
- **`offsets`** (`str`, default `"1"`): training offsets `n`, given as a comma-separated list of distinct non-negative integers (e.g. `"1"`, `"2"`, `"1,2,4,5"`) or a per-alphabet-size shorthand: `"all"` (`0 .. B - 1`) or `"nonzero"` (`1 .. B - 1`). Explicit integer lists must satisfy `0 <= n < min(training alphabet sizes)`. Each problem samples `n` uniformly from the valid offsets for its alphabet size `B`.
- **`include_offset`** (`bool`, default `False`): whether to include `[SEP] s_n` in the prompt. Must be `True` whenever `offsets` specifies more than one offset (including `"all"` / `"nonzero"`) or `eval_ood_offsets` is set; when `False`, `offsets` must be a single integer and `eval_ood_offsets` must be `None`.
- **`eval_ood_alphabet_sizes`** (`str | None`, default `None`): optional comma-separated list of unseen evaluation alphabet sizes `>= 2` (disjoint from training alphabet sizes, `<= len(symbol_pool)`, and `> max(offsets)` when `offsets` is an explicit list), evaluated zero-shot under the training offset distribution.
- **`eval_ood_offsets`** (`str | None`, default `None`): optional comma-separated list of unseen evaluation offsets `>= 0` (disjoint from training `offsets`, `< min(training alphabet sizes)`, requiring `include_offset = True` and explicit training `offsets`), evaluated zero-shot under the training alphabet-size distribution.

## 2. Shared Sequence Layout & Embedding Modes (`experiments/successor/inputs.py`)

Both [`ar`](variants/ar.md) and [`cls`](variants/cls.md) share the same input sequence format (`build_example`). Given `alphabet`, optional `offset` (`s_n` when `include_offset = True`), `x`, and any output tokens `o_0, ..., o_{k-1}` emitted so far, let `P` be the prompt prefix length (`P = B + L + 3` when `include_offset = False`; `P = B + L + 5` when `include_offset = True`):

**Default (`include_offset = False`, `P = B + L + 3`):**
```
[BOS]  s_0 ... s_{B-1}  [SEP]  x_0 ... x_{L-1}  [SEP]  o_0 ... o_{k-1}
```

**In-context offset (`include_offset = True`, `P = B + L + 5`):**
```
[BOS]  s_0 ... s_{B-1}  [SEP]  s_n  [SEP]  x_0 ... x_{L-1}  [SEP]  o_0 ... o_{k-1}
```

Each position has a token in `input_ids`, and (depending on `EmbeddingMode`) optional entries in `token_type_ids` and `position_ids`. Token type ids mark which section a token belongs to (like BERT's segment ids).

| Section | `input_ids` | `token_type_ids` | `position_ids` |
| :--- | :--- | :--- | :--- |
| Start marker | `[BOS]` | `TokenType.SPECIAL` (`0`) | `0` |
| Alphabet | `s_0, ..., s_{B-1}` | `TokenType.ALPHABET` (`1`) | `0, 1, ..., B - 1` |
| Delimiter | `[SEP]` | `TokenType.SPECIAL` (`0`) | `0` |
| Offset *(only if `include_offset = True`)* | `s_n` | `TokenType.OFFSET` (`4`) | `0` |
| Delimiter *(only if `include_offset = True`)* | `[SEP]` | `TokenType.SPECIAL` (`0`) | `0` |
| Input `x` | `x_0, ..., x_{L-1}` | `TokenType.INPUT` (`2`) | `0, 1, ..., L - 1` |
| Delimiter | `[SEP]` | `TokenType.SPECIAL` (`0`) | `0` |
| Output | `o_0, ..., o_{k-1}` | `TokenType.OUTPUT` (`3`) | `1, 2, ..., k` |

Output `position_ids` start at `1` (`o_0` at `1`, `o_{k-1}` at `k`) while the preceding `[SEP]` sits at `position_id = 0`. Consequently, at every step `k` in `0 .. L - 1`, the query token that predicts `o_k` (`[SEP]` at `k == 0`, `o_{k-1}` at `k >= 1`) has `position_id = k`—matching the `position_id = k` of `x_k` in `TokenType.INPUT` with zero offset (position coupling), regardless of whether `include_offset` is enabled.

See [`variants/ar.md`](variants/ar.md) and [`variants/cls.md`](variants/cls.md) for how each variant constructs training targets and runs greedy generation over this sequence.

### Embedding modes (`EmbeddingMode`, harnessed `cls` variant)

In `SubspaceEmbedding`, token identities (`256`-d one-hot), `token_type_ids` (`16`-d one-hot), `position_ids` (parameter-free unit-norm sinusoidal positional encodings, `d_position`-d), and a zero-initialised residual-stream scratchpad (`d_scratch`-d orthogonal channels, not chain-of-thought tokens) occupy orthogonal slices of `d_model`.

Because [`ar`](variants/ar.md) is a pure language-model variant where the generation loop only appends predicted tokens and checks for `[EOS]`, `ar` operates strictly on `input_ids` (`use_token_type=False, d_position=0`, with configurable `d_scratch` defaulting to `256 -> d_model=512`). In the step-harnessed [`cls`](variants/cls.md) variant (`d_position=32`, `d_scratch=208` by default, with `fixed_d_model=True` reallocating any dropped `token_type` or `position` slices into `effective_d_scratch` so `d_model=512` stays constant across modes unless `fixed_d_model=False`), `SuccessorClsConfig` exposes `EmbeddingMode` across three ablations:

- **`token_type_pe`**: attaches both `token_type_ids` and section-coupled sinusoidal `position_ids`.
- **`token_type_nope`**: attaches `token_type_ids` only (`position_ids=None`).
- **`nope`**: attaches neither (`token_type_ids=None`, `position_ids=None`; Kazemnejad et al., 2023).

Both variants also support optional 1D Rotary Position Embeddings (`--use-rope` / `use_rope=True` on `SuccessorConfig`, default `False`; requires an even `d_head = d_model // n_heads`), applying standard relative 1D RoPE inside attention without adding side-channel `token_type_ids` or `position_ids`. In `cls`, `use_rope=True` is permitted with `nope` and `token_type_nope` and rejected with `token_type_pe` (to avoid mixing global 1D RoPE with section-resetting sinusoidal PE).

### Output-Token Corruption (Training & Evaluation Probe)

Because ground-truth `o_k = s_{(rank(x_k) + n) mod B}` does not depend on earlier output tokens `o_{<k}`, corrupting earlier output tokens in `input_ids` isolates whether a model relies on output-token identities (or `[SEP]` delimiter shortcuts) rather than pure positional/section indexing:

- **Training corruption (`output_corruption_rate` in `0.0..1.0`, default `0.0`; `output_corruption_type`, default `wrong_in_alphabet`)**: when `output_corruption_rate > 0` (requiring `x_length >= 2`), each teacher-forced output token fed as input (`o_0 .. o_{L-1}` in `ar`; `o_0 .. o_{L-2}` in `cls` `single_pass` or `o_0 .. o_{k-1}` in `cls` `random_step`) has its `input_ids` entry independently replaced with probability `output_corruption_rate` according to `output_corruption_type`:
  - **`wrong_in_alphabet`**: uniform symbol from `alphabet \ {o_j}`.
  - **`out_of_alphabet`**: uniform symbol byte from `symbol_pool \ alphabet` (scoped to the run's active `symbol_pool` so restricted-pool runs do not inject untrained dead bytes; requires all training alphabet sizes `< len(symbol_pool)`).
  - **`sep`**: `[SEP]`.
  Target `labels` and any `TokenType.OUTPUT` / `position_ids` entries remain unchanged, and standard periodic evaluation still runs uncorrupted greedy rollout.
- **Evaluation corruption probe**: on a converged model at step `k` (`1 <= k < L`), constructs the clean forced prefix `output = (o_0, ..., o_{k-1})`, mutates `input_ids` at chosen fixed output positions `corrupt_positions` (`< k`) or `num_corrupt_positions` randomly sampled distinct positions in `0 .. k - 1` using one of the three corruption types above (preserving `TokenType.OUTPUT` / `position_ids` and using the run's `symbol_pool` and `include_offset`), and scores step-`k` accuracy directly at query index `P - 1 + k` without premature halting.
  - **Inline final probe (`SuccessorConfig`)**: setting `eval_output_corruption_types` (CSV of corruption types; requires `x_length >= 2` and `max(train_sizes) < len(symbol_pool)` when `out_of_alphabet` is included) with optional mutually exclusive `eval_output_corruption_positions` (CSV of indices `< x_length - 1`, defaulting to `(0,)`) or `eval_output_corruption_count` (`1 <= m <= x_length - 1`) runs the configured probes on `id` problems at step `k = x_length - 1` after training and writes `eval_corruption.json` without altering `eval.json`.
  - **Checkpoint saving & post-hoc probing (`save_checkpoint`, `experiments/successor/evaluate_corruption.py`)**: setting `save_checkpoint = True` writes `model.pt` (`model.state_dict()`) to `out_dir` at the end of training so saved runs can be probed post-hoc across arbitrary `(type, step_k, positions / count)` grids via `python -m experiments.successor.evaluate_corruption --run-dir <dir> --types ... [--positions ... | --count ...]`.

## 3. Evaluation Metrics & Splits (`experiments/successor/evaluation.py`)

Evaluation over a set of problems runs **free-running greedy rollout** (with `KVCache` acceleration, feeding the model's own predicted outputs forward and stopping per problem on `FLAG_FINISHED` in `cls` or `[EOS]` in `ar`) and reports four metrics in `0.0..1.0` (`EvalMetrics`, `eval.json`, `eval.jsonl`, and `eval_splits.json`):

- **`exact_match`** *(per problem)*: fraction of problems where the model's unassisted greedy rollout matches every output symbol and halting decision (`(o_0, ..., o_{L-1}, [EOS])` in `ar`; `((o_0, FLAG_CONTINUE), ..., (o_{L-1}, FLAG_FINISHED))` in `cls`).
- **`step_accuracy`** *(per input step `k` in `0 .. L - 1`, `L` steps per problem)*: fraction of the `L` reference steps across all evaluated problems where step `k` was reached before halting and the predicted symbol matches `o_k`. Steps missed after a premature halt count as incorrect against the `L` denominator.
- **`halt_accuracy`** *(per problem)*: fraction of problems with exact halting predictions across all steps—no premature halt before `o_{L-1}` and halting immediately after `o_{L-1}` (in `ar`, `L` non-`[EOS]` tokens followed by `[EOS]`; in `cls`, rollout continues up to `L` steps on any 256-vocab flag byte `!= FLAG_FINISHED`, while `halt_accuracy` and `exact_match` require exact `FLAG_CONTINUE` on every `k < L - 1` and `FLAG_FINISHED` on `k == L - 1`). Scoring halting per problem rather than per step avoids class-imbalance inflation (where a model that never halts would otherwise score near `1 - 1 / L`).
- **`wrap_around_accuracy`** *(per wrap-around input step `rank(x_k) + n >= B`)*: fraction of wrap-around reference steps across all evaluated problems where step `k` was reached before halting and the predicted symbol matches `o_k`, or `None` if the split contains no wrap-around steps. Persisted in `eval.json` (for `id` and every OOD parent split), `eval.jsonl`, and `eval_splits.json`.

### Evaluation splits

Every run evaluates the in-distribution **`id`** split (`num_eval_problems` problems, default `200`, using the training alphabet sizes and training offsets, seeded from `eval_seed`) and always writes `eval.json`, `eval.jsonl`, and `eval_splits.json` (including on single-split `id`-only runs). When OOD evaluation settings are configured, additional splits are evaluated on the same periodic schedule and logged alongside `id` in `eval.jsonl`, `eval.json`, and `eval_splits.json` (mirroring [`addition`](../../addition/spec/task.md)):
- **`ood_alphabet_size`** *(when `eval_ood_alphabet_sizes` is set)*: unseen alphabet sizes evaluated with the training offset distribution, allocating exactly `num_eval_problems` problems per OOD alphabet size `B` (each from a deterministic domain-separated seed `f"{eval_seed}:eval:ood_alphabet_size:b{B}"`, giving `len(eval_ood_alphabet_sizes) * num_eval_problems` problems total). The parent `ood_alphabet_size` split is the exact micro-average across all per-size slices (`ood_alphabet_size_b{B}` in `eval_splits.json` and `eval.jsonl`'s `splits`).
- **`ood_offset`** *(when `eval_ood_offsets` is set)*: unseen offsets evaluated with the training alphabet-size distribution, allocating exactly `num_eval_problems` problems per OOD offset `n` (each from a deterministic domain-separated seed `f"{eval_seed}:eval:ood_offset:n{n}"`, giving `len(eval_ood_offsets) * num_eval_problems` problems total). The parent `ood_offset` split is the exact micro-average across all per-offset slices (`ood_offset_n{n}` in `eval_splits.json` and `eval.jsonl`'s `splits`).

When neither `eval_ood_alphabet_sizes` nor `eval_ood_offsets` is set, `eval.json`, `eval.jsonl`, and `eval_splits.json` report only the `id` split.

### Scope & split caveats

- **Fixed-length evaluation and constant halting**: each `successor` run trains and evaluates on a single fixed input length `x_length = L`. Consequently, halting is a constant function of output step count in both `ar` and `cls` (`halt_accuracy` reaches `100%` before symbol lookup converges), and zero-shot OOD length extrapolation (`extrap_len`), variable-length halting, and OOD permuted-alphabet transfer are instead evaluated in [`addition`](../../addition/spec/task.md).
- **Small-universe train/eval overlap**: with the default 240-byte symbol pool (`resample_alphabet=True`, `B = 4`, `L = 3`), the problem space (`P(240, B) * B^L > 2 * 10^11`) makes accidental overlap between training and the `num_eval_problems = 200` `id` split negligible. Under restricted regimes—such as fixed canonical order (`resample_alphabet=False`, total universe `B^L`, e.g. `4^3 = 64` problems) or small `symbol_pool_size = B` (`B! * B^L`, e.g. `16` problems at `B = 2, L = 3`)—evaluation overlaps substantially with seen training instances.
