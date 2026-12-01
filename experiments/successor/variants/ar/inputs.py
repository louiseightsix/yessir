"""Autoregressive per-position label construction (`build_ar_labelled_example`) for the `ar` variant of `successor`."""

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
from yessir.special_tokens import SpecialToken
from yessir.vocab import TokenSequence


def build_ar_labelled_example(
    alphabet: TokenSequence,
    x: TokenSequence,
    *,
    offset: int = 1,
    include_offset: bool = False,
    output_corruption_rate: float = 0.0,
    output_corruption_type: OutputCorruptionType = OutputCorruptionType.WRONG_IN_ALPHABET,
    symbol_pool: TokenSequence = SymbolSet.ALL,
    rng: random.Random | None = None,
) -> LabelledExample:
    """Build a pure-LM (`input_ids`-only) teacher-forced next-token `LabelledExample` for `(alphabet, x, offset)`.

    For a prompt prefix of length `P` (`B + L + 3` when `include_offset=False`,
    `B + L + 5` when `include_offset=True`) and ground-truth targets
    `targets = (o_0, ..., o_{L-1}, EOS)` of length `L + 1`
    (`experiments/successor/spec/variants/ar.md` §2):
    - `example` is `Example(input_ids=prefix + (o_0, ..., o_{L-1}))` (length `P + L`,
      with `token_type_ids=None` and `position_ids=None`). When `output_corruption_rate > 0`,
      each token in `(o_0, ..., o_{L-1})` in `example.input_ids` is independently corrupted
      according to `output_corruption_type`, leaving `labels` uncorrupted.
    - `labels` is `(IGNORE_INDEX,) * (P - 1) + targets` (length `P + L`), so
      `SubspaceLMHead` + `next_token_cross_entropy` supervise predictions from
      index `P - 1` (the final `[SEP]` of the prefix, predicting `o_0`) through
      `o_{L-1}` (predicting `EOS`), while masking earlier prompt positions with
      `IGNORE_INDEX = -100`.
    """
    alphabet_tokens, x_tokens = validate_problem(alphabet, x)
    corruption_type = OutputCorruptionType(output_corruption_type)
    if not math.isfinite(output_corruption_rate) or not (
        0.0 <= output_corruption_rate <= 1.0
    ):
        raise ValueError(
            f"output_corruption_rate must be in 0.0..1.0 and finite, got {output_corruption_rate}"
        )
    clean_output = tuple(
        reference_step(alphabet_tokens, x_tokens, k, offset=offset)[0]
        for k in range(len(x_tokens))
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
    targets = (*clean_output, int(SpecialToken.EOS))
    example = build_example(
        alphabet_tokens,
        x_tokens,
        output=input_output,
        offset=offset if include_offset else None,
        embedding_mode=EmbeddingMode.NOPE,
    )
    labels = (IGNORE_INDEX,) * (len(example) - len(targets)) + targets
    return LabelledExample(example=example, labels=labels)
