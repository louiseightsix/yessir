# Shared Inputs — Vocabulary, Alphabets & Batching

This specification covers the shared token representation, alphabet construction, example/label contracts, and batch collation in `yessir` (`vocab.py`, `special_tokens.py`, `alphabet.py`, `example.py`, `dataset.py`, `batch.py`).

## 1. Byte Vocabulary & Section Types (`yessir/vocab.py`, `yessir/special_tokens.py`)

Every token is a single byte held as an `int` in `0..255` (`VOCAB_SIZE = 256`), so a token and its vocabulary ID are the same object (no separate tokeniser or string lookup table). The 256 byte values are partitioned into three contiguous ranges:

```
  0x00                     0xEF  0xF0            0xF7  0xF8            0xFF
 +-----------------------------+---------------------+---------------------+
 |         Symbol pool         |   Shared special    | Experiment special  |
 |         (240 bytes)         |      (8 bytes)      |      (8 bytes)      |
 +-----------------------------+---------------------+---------------------+
                                \------------- Special tokens -------------/
```

- **Symbol pool (`SYMBOL_RANGE = 0x00..0xEF`, 240 bytes)**: candidate non-special byte tokens from which problem alphabets are built.
- **Shared special tokens (`SHARED_SPECIAL_RANGE = 0xF0..0xF7`, 8 bytes, `SpecialToken`)**:
  - `SEP = 0xF0` (`[SEP]`): section delimiter inside prompts.
  - `PAD = 0xF1` (`[PAD]`): sequence padding token in batched inputs.
  - `BOS = 0xF2` (`[BOS]`): beginning-of-sequence marker.
  - `EOS = 0xF3` (`[EOS]`): end-of-sequence marker for autoregressive generation.
  - `FLAG_CONTINUE = 0xF5` (`[FLAG_CONTINUE]`): step-halting flag indicating further steps remain.
  - `FLAG_FINISHED = 0xF6` (`[FLAG_FINISHED]`): step-halting flag indicating the final step.
  - (`0xF4` and `0xF7` are currently unassigned.)
- **Experiment special tokens (`EXPERIMENT_SPECIAL_RANGE = 0xF8..0xFF`, 8 bytes)**: reserved for task-specific control or query markers defined by an individual experiment.

Alongside `input_ids`, experiments may tag each token position with a section identifier `TokenTypeId` in `0..15` (`MAX_TOKEN_TYPES = 16`, analogous to BERT segment IDs), where each experiment defines its own `IntEnum` over `0..15`.

## 2. Symbol Pools & Alphabets (`yessir/alphabet.py`)

An **alphabet** is an ordered tuple `(s_0, s_1, ..., s_{B-1})` of `B >= 2` distinct byte IDs from `SYMBOL_RANGE` where position `i` defines the symbol's rank or value `i` (`0 .. B - 1`).

`SymbolSet` (`SymbolSetName`) provides three named base pools:
- **`all`**: all `240` bytes in `SYMBOL_RANGE` (`0x00`–`0xEF`).
- **`decimal`**: ASCII `'0'`–`'9'` (`10` bytes).
- **`hex`**: ASCII `'0'`–`'9'`, `'A'`–`'F'` (`16` bytes).

`resolve_symbol_pool_slice(symbol_set, symbol_pool_size)` optionally restricts a base pool to its first `symbol_pool_size` bytes (`2 <= symbol_pool_size <= len(pool)`), holding model `vocab_size = 256` fixed while varying how many distinct byte IDs appear in the data distribution.

`create_alphabet(symbols, *, sample_size=None, rng=None)` builds a problem's alphabet from a validated symbol pool:
- `sample_size=None, rng=None`: returns `symbols` deterministically in canonical order.
- `sample_size=None, rng=<Random>`: returns a uniform random permutation of all `symbols`.
- `sample_size=B, rng=<Random>`: samples `B` distinct symbols uniformly without replacement in random order (`sample_size` without an explicit `rng` raises `ValueError` so random draws are always reproducibly seeded).

## 3. Examples & Supervision Labels (`yessir/example.py`, `yessir/dataset.py`)

`Example` represents one unbatched model input of length `T >= 1`:
- **`input_ids`**: `tuple[int, ...]` of length `T` with entries in `0..255`.
- **`token_type_ids`**: optional `tuple[int, ...]` of length `T` with entries in `0..15`, or `None` when section embeddings are disabled.
- **`position_ids`**: optional `tuple[int, ...]` of length `T` with non-negative integer positions, or `None`. **Unlike Hugging Face** (where `position_ids=None` auto-generates `0, 1, ..., T - 1`), here `position_ids=None` means **NoPE**—no positional coordinates are passed to the model.

Streaming datasets (`IterableDataset`) yield `LabelledExample(example, labels)` items using `IGNORE_INDEX = -100` to mask unsupervised positions:
- **Per-position language modelling (`SubspaceLMHead`)**: `labels` is a 1D `T`-tuple of pre-shifted target byte IDs (`0..255` or `IGNORE_INDEX`), where `labels[t]` is already the target predicted from hidden state `t` (no internal label shift inside the loss).
- **Per-position parallel classification (`ParallelClassificationHead`, `lengths=None`)**: `labels` is a `T`-tuple of `H`-tuples (`H` = number of heads), using `(IGNORE_INDEX,) * H` at prompt and padding positions.
- **Single-step parallel classification (`ParallelClassificationHead`, `lengths` passed)**: `labels` is a 1D `H`-tuple `(y_0, ..., y_{H-1})` supervised at the sequence's final unpadded position `T - 1`.

## 4. Right-Padded vs. Left-Padded Batching (`yessir/batch.py`)

Within a batch, all `Example`s must consistently either provide or omit `token_type_ids`, and consistently either provide or omit `position_ids`. Two collation layouts are used depending on whether the model runs parallel training or batched incremental decoding:

- **Right-padded `Batch` (`collate`, `collate_labelled` — training & single-step forward passes)**:
  - `input_ids` `(batch_size, max_len)` is right-padded with `SpecialToken.PAD`; `token_type_ids` and `position_ids` (if present) are right-padded with `0` so embedding lookups stay in bounds; `lengths` `(batch_size,)` records each row's unpadded length; per-position `labels` are right-padded with `IGNORE_INDEX`.
  - **Why no attention padding mask is needed**: `[BOS]` stays at index `0` for every row, and under a causal mask real tokens at `0 .. length - 1` cannot attend forward to positions `>= length`, so trailing `PAD` tokens have zero effect on real hidden states (while heads and losses ignore positions `>= length` via `lengths - 1` or `IGNORE_INDEX`).
- **Left-padded `LeftPaddedBatch` (`collate_left_padded` — batched `KVCache` generation)**:
  - Leading `PAD` slots (`0 .. max_len - length - 1`) align every sequence's final prompt token at column `max_len - 1` so next-token rollout steps advance in lockstep across variable-length prompts.
  - Carries a boolean `key_padding_mask` `(batch_size, max_len)` (`True` = real token, `False` = leading `PAD`) so real queries never attend to leading `PAD` keys.
