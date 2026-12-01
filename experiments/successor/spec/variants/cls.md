# Successor — Parallel Classification Variant (`cls`)

The `cls` variant (`experiments/successor/variants/cls/`) frames [the `successor` task](../task.md) as per-step parallel classification through `ParallelClassificationHead` (supporting the `token_type_pe`, `token_type_nope`, and `nope` embedding modes in [`task.md` §2](../task.md#embedding-modes-embeddingmode-harnessed-cls-variant)).

At each step `k` (`0 <= k < L`) with previous outputs `o_0, ..., o_{k-1}`, `ParallelClassificationHead.heads[0..1]` apply two untied learned linear projections onto the 256-byte vocabulary (`d_model -> 256`) at the query position for step `k` to predict `(o_k, flag_k)` in parallel:
- `heads[0]` predicts the successor symbol `o_k`.
- `heads[1]` predicts the halting flag `flag_k` (`FLAG_CONTINUE` for `k < L - 1`, `FLAG_FINISHED` for `k == L - 1`).

## 1. Examples

**Example 1 (`n = 1`, `include_offset = False`, `alphabet = ['0', '1', '2', '3']`, `x = ['1', '3', '0']` -> `o = ['2', '0', '1']`):**

```
k = 0:  in:  [BOS] 0 1 2 3 [SEP] 1 3 0 [SEP]
        out: ('2', [FLAG_CONTINUE])

k = 1:  in:  [BOS] 0 1 2 3 [SEP] 1 3 0 [SEP] 2
        out: ('0', [FLAG_CONTINUE])

k = 2:  in:  [BOS] 0 1 2 3 [SEP] 1 3 0 [SEP] 2 0
        out: ('1', [FLAG_FINISHED])
```

**Example 2 (`n = 1`, `include_offset = False`, `alphabet = ['q', '#', '7']`, `x = ['#', '7', 'q', '7']` -> `o = ['7', 'q', '#', 'q']`):**

```
k = 0:  in:  [BOS] q # 7 [SEP] # 7 q 7 [SEP]
        out: ('7', [FLAG_CONTINUE])

k = 1:  in:  [BOS] q # 7 [SEP] # 7 q 7 [SEP] 7
        out: ('q', [FLAG_CONTINUE])

k = 2:  in:  [BOS] q # 7 [SEP] # 7 q 7 [SEP] 7 q
        out: ('#', [FLAG_CONTINUE])

k = 3:  in:  [BOS] q # 7 [SEP] # 7 q 7 [SEP] 7 q #
        out: ('q', [FLAG_FINISHED])
```

**Example 3 (`n = 2`, `include_offset = True`, `alphabet = ['0', '1', '2', '3', '4']`, `offset = '2'`, `x = ['1', '3', '4']` -> `o = ['3', '0', '1']`):**

```
k = 0:  in:  [BOS] 0 1 2 3 4 [SEP] 2 [SEP] 1 3 4 [SEP]
        out: ('3', [FLAG_CONTINUE])

k = 1:  in:  [BOS] 0 1 2 3 4 [SEP] 2 [SEP] 1 3 4 [SEP] 3
        out: ('0', [FLAG_CONTINUE])

k = 2:  in:  [BOS] 0 1 2 3 4 [SEP] 2 [SEP] 1 3 4 [SEP] 3 0
        out: ('1', [FLAG_FINISHED])
```

## 2. Training

Using the shared sequence layout ([`task.md` §2](../task.md#2-shared-sequence-layout--embedding-modes-experimentssuccessorinputspy)), let `P` be the prompt prefix length (`B + L + 3` or `B + L + 5`). Training examples use teacher-forced prefixes according to `ClsSupervision` (`supervision`):

- **`single_pass` (default, `build_cls_labelled_example`)**: the model reads the full teacher-forced sequence `build_example(alphabet, x, output=(o_0, ..., o_{L-2}), offset=...)` (`prefix + (o_0, ..., o_{L-2})`, length `P + L - 1`) in a single forward pass, masking prompt indices `0 .. P - 2` and any right-padding (e.g. when `alphabet_sizes` mixes different `B` values in a batch) with `(IGNORE_INDEX, IGNORE_INDEX)` so `heads[0..1]` supervise the `L` query positions `P - 1, ..., P + L - 2` (`2 * L` targets per problem):
  - At `k == 0`, the query sits at index `P - 1` (the final `[SEP]` of the prefix, at `position_id = 0` under `token_type_pe`) and predicts `(o_0, flag_0)`.
  - At `k >= 1`, the query sits at index `P - 1 + k` (`o_{k-1}`, at `position_id = k` under `token_type_pe`) and predicts `(o_k, flag_k)`.
  Because the attention mask is causal, the hidden state at the query for step `k` sees the exact same prefix as the step-`k` input in the examples above, giving the same `L` predictions as `L` separate forward passes.
- **`random_step` (`build_cls_step_labelled_example`)**: emits one randomly sampled single-step example `k` (`0 <= k < L`) per problem of length `P + k`, reading the final unpadded position `P + k - 1` to predict `(o_k, flag_k)` (`1` supervised position, `2` targets per problem) so every row in a mini-batch comes from an independent problem instance.

When `output_corruption_rate > 0` ([`task.md` §2](../task.md#output-token-corruption-training--evaluation-probe)), each output token fed into `example.input_ids` (`o_0 .. o_{L-2}` in `single_pass`; `o_0 .. o_{k-1}` in `random_step`) is independently corrupted per `output_corruption_type`, leaving `token_type_ids`, `position_ids`, and `labels` unchanged.

## 3. Inference

At inference time, `greedy_generate_cls` runs free-running greedy generation: starting with `output = ()` at `k = 0`, it reads `(o_k, flag_k) = (argmax(heads[0]), argmax(heads[1]))` at the final token, appends `o_k` to `output`, and stops as soon as `flag_k == FLAG_FINISHED` (continuing on any other predicted flag byte up to `L` steps).

## 4. Evaluation Metrics (`evaluate_cls`)

`evaluate_cls` runs batched KV-cached free-running greedy rollout from each problem's prompt prefix, feeding predicted `o_k` tokens forward and stopping per problem as soon as `pred_flag[k] == FLAG_FINISHED` or `L` steps have been emitted (`emitted_steps`, matching `greedy_generate_cls`):

- **`exact_match`** *(per problem)*: fraction of problems where `emitted_steps` has length `L` and every step `k` in `0 .. L - 1` predicts both `pred_o[k] == o_k` and `pred_flag[k] == flag_k`.
- **`step_accuracy`** *(per input step `k` in `0 .. L - 1`, `L` steps per problem)*: fraction of the `L` reference steps across all evaluated problems where step `k` was reached (`k < len(emitted_steps)`) and `pred_o[k] == o_k`. Because rollout stops immediately on `FLAG_FINISHED`, post-halt steps `k + 1 .. L - 1` after a premature halt at step `k` receive zero credit; note that at the premature halt step `k` itself, `cls` still emits `(pred_o[k], FLAG_FINISHED)` on separate heads (stopping *after* step `k`), whereas emitting `[EOS]` at index `k` in [`ar`](ar.md) occupies the symbol slot and stops *before* `o_k`.
- **`halt_accuracy`** *(per problem)*: fraction of problems where the rollout halts at the exact right step—`len(emitted_steps) == L`, `pred_flag[k] == FLAG_CONTINUE` for every `k < L - 1`, and `pred_flag[L - 1] == FLAG_FINISHED`.
- **`wrap_around_accuracy`** *(per wrap-around input step `rank(x_k) + n >= B`)*: fraction of wrap-around reference steps across all evaluated problems where step `k` was reached (`k < len(emitted_steps)`) and `pred_o[k] == o_k`, or `None` if the split contains no wrap-around steps.
