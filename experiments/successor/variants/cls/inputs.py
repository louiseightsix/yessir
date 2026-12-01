"""Parallel classification label construction (`build_cls_labelled_example`, `build_cls_step_labelled_example`) for the `cls` variant of `successor`."""

import math
import random

from experiments.successor.inputs import (
    EmbeddingMode,
    OutputCorruptionType,
    build_example,
    corrupt_output_tokens,
    validate_problem,
)
from experiments.successor.reference import reference_step
from yessir.alphabet import SymbolSet
from yessir.dataset import IGNORE_INDEX, LabelledExample
from yessir.vocab import TokenSequence


def build_cls_labelled_example(
    alphabet: TokenSequence,
    x: TokenSequence,
    *,
    offset: int = 1,
    include_offset: bool = False,
    embedding_mode: EmbeddingMode = EmbeddingMode.TOKEN_TYPE_PE,
    output_corruption_rate: float = 0.0,
    output_corruption_type: OutputCorruptionType = OutputCorruptionType.WRONG_IN_ALPHABET,
    symbol_pool: TokenSequence = SymbolSet.ALL,
    rng: random.Random | None = None,
) -> LabelledExample:
    """Build a single-pass teacher-forced `LabelledExample` for `(alphabet, x, offset)`.

    For a prompt prefix of length `P` (`B + L + 3` when `include_offset=False`,
    `B + L + 5` when `include_offset=True`) and `L` step targets
    `steps = ((o_0, flag_0), ..., (o_{L-1}, flag_{L-1}))`
    (`experiments/successor/spec/variants/cls.md` §2):
    - `example` is `build_example(alphabet, x, output=(o_0, ..., o_{L-2}), offset=...)`
      (length `P + L - 1`). When `output_corruption_rate > 0`, each token in
      `(o_0, ..., o_{L-2})` in `example.input_ids` is independently corrupted
      according to `output_corruption_type`, leaving `token_type_ids`,
      `position_ids`, and `labels` unchanged.
    - `labels` has `((IGNORE_INDEX, IGNORE_INDEX),) * (P - 1) + steps` (length
      `P + L - 1`), so `ParallelClassificationHead` (`lengths=None`) +
      `parallel_classification_cross_entropy` supervise `heads[0..1]` at every
      query position `P - 1 .. P + L - 2` (the final `[SEP]` of the prefix at
      `position_id = 0` for `k == 0`, and `o_{k-1}` at `position_id = k` for
      `k >= 1`) in a single forward pass, while masking earlier prompt positions
      with `IGNORE_INDEX = -100`.
    """
    alphabet_tokens, x_tokens = validate_problem(alphabet, x)
    corruption_type = OutputCorruptionType(output_corruption_type)
    if not math.isfinite(output_corruption_rate) or not (
        0.0 <= output_corruption_rate <= 1.0
    ):
        raise ValueError(
            f"output_corruption_rate must be in 0.0..1.0 and finite, got {output_corruption_rate}"
        )
    steps = tuple(
        (o_k, int(flag_k))
        for o_k, flag_k in (
            reference_step(alphabet_tokens, x_tokens, k, offset=offset)
            for k in range(len(x_tokens))
        )
    )
    clean_output = tuple(o_k for o_k, _ in steps[:-1])
    if output_corruption_rate > 0.0:
        if len(x_tokens) < 2:
            raise ValueError(
                f"len(x) must be >= 2 when output_corruption_rate > 0, got {len(x_tokens)}"
            )
        if rng is None:
            raise ValueError("rng must be provided when output_corruption_rate > 0")
        input_output = corrupt_output_tokens(
            clean_output,
            alphabet_tokens,
            corruption_type=corruption_type,
            symbol_pool=symbol_pool,
            rate=output_corruption_rate,
            rng=rng,
        )
    else:
        input_output = clean_output
    example = build_example(
        alphabet_tokens,
        x_tokens,
        output=input_output,
        offset=offset if include_offset else None,
        embedding_mode=embedding_mode,
    )
    ignored_prefix = ((IGNORE_INDEX, IGNORE_INDEX),) * (len(example) - len(steps))
    return LabelledExample(example=example, labels=ignored_prefix + steps)


def build_cls_step_labelled_example(
    alphabet: TokenSequence,
    x: TokenSequence,
    k: int,
    *,
    offset: int = 1,
    include_offset: bool = False,
    embedding_mode: EmbeddingMode = EmbeddingMode.TOKEN_TYPE_PE,
    output_corruption_rate: float = 0.0,
    output_corruption_type: OutputCorruptionType = OutputCorruptionType.WRONG_IN_ALPHABET,
    symbol_pool: TokenSequence = SymbolSet.ALL,
    rng: random.Random | None = None,
) -> LabelledExample:
    """Build a single-step `LabelledExample` for step `k` (`0 <= k < len(x)`).

    Used by the `random_step` supervision mode
    (`studies/successor/within-batch-diversity.json`):
    - `example` is `build_example(alphabet, x, output=(o_0, ..., o_{k-1}), offset=...)`
      (ending at the step-`k` query token at index `lengths - 1`). When
      `output_corruption_rate > 0`, each token in `(o_0, ..., o_{k-1})` in
      `example.input_ids` is independently corrupted, leaving `token_type_ids`,
      `position_ids`, and `labels` unchanged.
    - `labels` is the 1D per-head tuple `(o_k, int(flag_k))`.
    """
    alphabet_tokens, x_tokens = validate_problem(alphabet, x)
    corruption_type = OutputCorruptionType(output_corruption_type)
    if not math.isfinite(output_corruption_rate) or not (
        0.0 <= output_corruption_rate <= 1.0
    ):
        raise ValueError(
            f"output_corruption_rate must be in 0.0..1.0 and finite, got {output_corruption_rate}"
        )
    o_k, flag_k = reference_step(alphabet_tokens, x_tokens, k, offset=offset)
    clean_output = tuple(
        reference_step(alphabet_tokens, x_tokens, j, offset=offset)[0] for j in range(k)
    )
    if output_corruption_rate > 0.0:
        if len(x_tokens) < 2:
            raise ValueError(
                f"len(x) must be >= 2 when output_corruption_rate > 0, got {len(x_tokens)}"
            )
        if rng is None:
            raise ValueError("rng must be provided when output_corruption_rate > 0")
        input_output = corrupt_output_tokens(
            clean_output,
            alphabet_tokens,
            corruption_type=corruption_type,
            symbol_pool=symbol_pool,
            rate=output_corruption_rate,
            rng=rng,
        )
    else:
        input_output = clean_output
    example = build_example(
        alphabet_tokens,
        x_tokens,
        output=input_output,
        offset=offset if include_offset else None,
        embedding_mode=embedding_mode,
    )
    return LabelledExample(example=example, labels=(o_k, int(flag_k)))
