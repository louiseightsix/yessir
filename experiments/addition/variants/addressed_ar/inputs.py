"""Pure-LM (`input_ids`-only) input sequence and full-trace label construction (`build_addressed_ar_trace_tokens`, `build_addressed_ar_example`, `build_addressed_ar_labelled_example`) for the `addressed_ar` variant of `addition`."""

from collections.abc import Sequence

from experiments.addition.inputs import (
    AdditionToken,
    StepOrder,
    build_addressed_prefix_tokens,
    encode_address,
    pack_step_order,
    step_query_tokens,
)
from experiments.addition.reference import ColumnStep, reference_add
from yessir.dataset import IGNORE_INDEX, LabelledExample
from yessir.example import Example
from yessir.special_tokens import SpecialToken
from yessir.vocab import Token, TokenSequence


def build_addressed_ar_trace_tokens(
    steps: Sequence[ColumnStep],
    alphabet: TokenSequence,
    *,
    step_order: StepOrder = StepOrder.SUM_FIRST,
    use_query_tokens: bool = False,
    use_value_token: bool = False,
    address_offset: int = 0,
    prompt_start_address: bool = False,
) -> tuple[Token, ...]:
    """Build the ground-truth addressed trace tokens across `k = 0 .. K` (excluding trailing `[EOS]`).

    When `prompt_start_address=True`, column `0`'s `[IDX] addr(address_offset)`
    header is placed at the end of the prompt rather than in the supervised
    trace, so the trace starts directly at column `0`'s body and emits
    `[IDX] addr(address_offset + k)` from column `1` onward.
    """
    alphabet_tokens = tuple(alphabet)
    if (
        isinstance(address_offset, bool)
        or not isinstance(address_offset, int)
        or address_offset < 0
    ):
        raise ValueError(
            f"address_offset must be a non-negative int, got {address_offset!r}"
        )
    order = StepOrder(step_order)
    q_0, q_1, _ = step_query_tokens(order)
    idx_tok = int(AdditionToken.IDX)
    val_tok = int(AdditionToken.VAL)
    trace_uses_val = use_value_token and not use_query_tokens
    trace: list[Token] = []

    for k, step in enumerate(steps):
        if not (prompt_start_address and k == 0):
            addr_k = encode_address(address_offset + k, alphabet_tokens)
            trace.append(idx_tok)
            trace.extend(addr_k)
        t_0, t_1 = pack_step_order(step.sum_digit, step.carry_out, order)
        if use_query_tokens:
            trace.extend((int(q_0), t_0, int(q_1), t_1))
        elif trace_uses_val:
            trace.extend((val_tok, t_0, t_1))
        else:
            trace.extend((t_0, t_1))

    return tuple(trace)


def build_addressed_ar_example(
    alphabet: TokenSequence,
    a: TokenSequence,
    b: TokenSequence,
    trace: TokenSequence = (),
    *,
    include_alphabet: bool = True,
    use_value_token: bool = False,
    a_order: Sequence[int] | None = None,
    b_order: Sequence[int] | None = None,
    address_offset: int = 0,
    prompt_start_address: bool = False,
    validate: bool = True,
) -> Example:
    """Build a pure-LM (`input_ids`-only) `addressed_ar` `Example` appending `trace` tokens to the addressed prefix."""
    input_ids, _, _ = build_addressed_prefix_tokens(
        alphabet,
        a,
        b,
        include_alphabet=include_alphabet,
        use_value_token=use_value_token,
        a_order=a_order,
        b_order=b_order,
        address_offset=address_offset,
        validate=validate,
    )
    if prompt_start_address:
        input_ids.append(int(AdditionToken.IDX))
        input_ids.extend(encode_address(address_offset, alphabet))
    input_ids.extend(int(raw_tok) for raw_tok in trace)
    return Example(input_ids=tuple(input_ids))


def build_addressed_ar_labelled_example(
    alphabet: TokenSequence,
    a: TokenSequence,
    b: TokenSequence,
    *,
    steps: Sequence[ColumnStep] | None = None,
    step_order: StepOrder = StepOrder.SUM_FIRST,
    use_query_tokens: bool = False,
    include_alphabet: bool = True,
    use_value_token: bool = False,
    a_order: Sequence[int] | None = None,
    b_order: Sequence[int] | None = None,
    address_offset: int = 0,
    prompt_start_address: bool = False,
    validate: bool = True,
) -> LabelledExample:
    """Build the full-trace teacher-forced `LabelledExample` for `(alphabet, a, b)` (`spec/variants/addressed_ar.md` §3).

    Appends `trace` to the addressed problem prefix of length `P` and assigns
    pre-shifted `labels = (IGNORE_INDEX,) * (P - 1) + (*trace, EOS)` with no
    side-channel `token_type_ids` or `position_ids`.
    """
    oracle_steps = tuple(steps) if steps is not None else reference_add(alphabet, a, b)
    order = StepOrder(step_order)
    trace = build_addressed_ar_trace_tokens(
        oracle_steps,
        alphabet,
        step_order=order,
        use_query_tokens=use_query_tokens,
        use_value_token=use_value_token,
        address_offset=address_offset,
        prompt_start_address=prompt_start_address,
    )
    example = build_addressed_ar_example(
        alphabet,
        a,
        b,
        trace,
        include_alphabet=include_alphabet,
        use_value_token=use_value_token,
        a_order=a_order,
        b_order=b_order,
        address_offset=address_offset,
        prompt_start_address=prompt_start_address,
        validate=validate,
    )
    prefix_len = len(example) - len(trace)
    labels = (IGNORE_INDEX,) * (prefix_len - 1) + (*trace, int(SpecialToken.EOS))
    return LabelledExample(example=example, labels=labels)
