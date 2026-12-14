# Successor — Autoregressive Variant (`ar`)

The `ar` variant (`experiments/successor/variants/ar/`) frames [the `successor` task](../task.md) as pure language-model autoregressive next-token prediction through `SubspaceLMHead` (parameter-free readout of the 256-d token subspace; `input_ids` only, with `token_type_ids=None` and `position_ids=None` so the decoding loop passes zero side-channel metadata and only checks `next_tok == [EOS]`). Passing `--use-rope` (`use_rope=True` on `SuccessorConfig`, default `False`) enables standard 1D RoPE inside attention so `ar` can be compared with relative 1D positions while remaining strictly `input_ids`-only.

For an input `x` of length `L`, the complete ground-truth output sequence has length `L + 1`: the `L` successor symbols `o_0, ..., o_{L-1}` followed by `[EOS]`.

## 1. Examples

**Example 1 (`n = 1`, `include_offset = False`, `alphabet = ['0', '1', '2', '3']`, `x = ['1', '3', '0']` -> `o = ['2', '0', '1']`):**

```
in:   [BOS] 0 1 2 3 [SEP] 1 3 0 [SEP]
out:  2 0 1 [EOS]
```

**Example 2 (`n = 1`, `include_offset = False`, `alphabet = ['q', '#', '7']`, `x = ['#', '7', 'q', '7']` -> `o = ['7', 'q', '#', 'q']`):**

```
in:   [BOS] q # 7 [SEP] # 7 q 7 [SEP]
out:  7 q # q [EOS]
```

**Example 3 (`n = 2`, `include_offset = True`, `alphabet = ['0', '1', '2', '3', '4']`, `offset = '2'`, `x = ['1', '3', '4']` -> `o = ['3', '0', '1']`):**

```
in:   [BOS] 0 1 2 3 4 [SEP] 2 [SEP] 1 3 4 [SEP]
out:  3 0 1 [EOS]
```

## 2. Training

Using the shared sequence layout ([`task.md` §2](../task.md#2-shared-sequence-layout--embedding-modes-experimentssuccessorinputspy)), let `P` be the prompt prefix length (`B + L + 3` or `B + L + 5`) and `targets = (o_0, ..., o_{L-1}, [EOS])` be the ground-truth target sequence of length `L + 1`. During training, `build_ar_labelled_example` constructs teacher-forced per-position labels:

- `example` is `Example(input_ids=prefix + (o_0, ..., o_{L-1}))` (length `P + L`, with `token_type_ids=None` and `position_ids=None`). When `output_corruption_rate > 0` ([`task.md` §2](../task.md#output-token-corruption-training--evaluation-probe)), each token in `(o_0, ..., o_{L-1})` in `example.input_ids` is independently corrupted per `output_corruption_type`, while `labels` stays uncorrupted.
- `labels` is pre-shifted (`(IGNORE_INDEX,) * (P - 1) + targets`, length `P + L`), so `SubspaceLMHead` + `next_token_cross_entropy` apply unshifted per-position cross-entropy in a single forward pass from index `P - 1` (the final `[SEP]` of the prefix, predicting `o_0`) through index `P + L - 1` (`o_{L-1}`, predicting `[EOS]`), supervising `L + 1` positions per problem while masking earlier prompt positions and right-padding with `IGNORE_INDEX = -100`.

## 3. Inference

At inference time, `greedy_generate_ar` runs free-running greedy generation: starting with `output = ()` after the final `[SEP]` of the prefix, it appends `argmax` tokens from `SubspaceLMHead` directly to `input_ids` one by one (up to `L + 1` tokens) and stops as soon as `[EOS]` is emitted.

## 4. Evaluation Metrics (`evaluate_ar`)

`evaluate_ar` runs batched KV-cached free-running greedy rollout from each problem's prompt prefix up to `L + 1` tokens, stopping per problem as soon as `[EOS]` is emitted (`emitted`, matching `greedy_generate_ar`):

- **`exact_match`** *(per problem)*: fraction of problems where `emitted` equals `(o_0, ..., o_{L-1}, [EOS])`.
- **`step_accuracy`** *(per input step `k` in `0 .. L - 1`, `L` steps per problem)*: fraction of the `L` reference symbol steps across all evaluated problems where step `k` was reached before `[EOS]` and `emitted[k] == o_k`.
- **`halt_accuracy`** *(per problem)*: fraction of problems where the rollout halts at the exact right step—emitting `L` non-`[EOS]` tokens followed immediately by `emitted[L] == [EOS]`.
- **`wrap_around_accuracy`** *(per wrap-around input step `rank(x_k) + n >= B`)*: fraction of wrap-around reference steps across all evaluated problems where step `k` was reached before `[EOS]` and `emitted[k] == o_k`, or `None` if the split contains no wrap-around steps.
