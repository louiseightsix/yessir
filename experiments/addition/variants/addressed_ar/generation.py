"""Free-running greedy generation (`rollout_addressed_ar`) and `[IDX]`-segment parsing (`parse_addressed_ar_trace`) for the `addressed_ar` variant of `addition`."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from experiments.addition.inputs import (
    AdditionToken,
    StepOrder,
    encode_address,
    step_query_tokens,
    unpack_step_order,
    validate_problem,
)
from experiments.addition.variants.addressed_ar.inputs import (
    build_addressed_ar_example,
)
from yessir.batch import collate
from yessir.model import Transformer
from yessir.special_tokens import SpecialToken
from yessir.training import autocast_context
from yessir.vocab import SYMBOL_RANGE, Token, TokenSequence


@dataclass(frozen=True)
class AddressedTraceStep:
    """One parsed `[IDX] addr(k) ...` column entry from an `addressed_ar` trace."""

    address: tuple[Token, ...]
    sum_digit: Token
    carry_out: Token


def parse_addressed_ar_trace(
    emitted: Sequence[Token],
    *,
    step_order: StepOrder = StepOrder.SUM_FIRST,
    use_query_tokens: bool = False,
    use_value_token: bool = False,
    start_address: Sequence[Token] | None = None,
) -> tuple[list[AddressedTraceStep], bool]:
    """Parse an emitted `addressed_ar` token stream (`[IDX] addr(k) ... [EOS]`) into column predictions.

    Returns `(steps, is_well_formed)`, where `is_well_formed` is `True` iff `emitted`
    terminates at a single trailing `[EOS]` preceded by one or more well-formed
    `[IDX] addr(k) ...` segments. When `start_address` is given (matching
    `prompt_start_address=True`), prepends `[IDX] + start_address` to `emitted`
    before segmenting.
    """
    order = StepOrder(step_order)
    q_0, q_1, _ = step_query_tokens(order)
    idx_tok = int(AdditionToken.IDX)
    val_tok = int(AdditionToken.VAL)
    eos = int(SpecialToken.EOS)
    trace_uses_val = use_value_token and not use_query_tokens
    body_len = 4 if use_query_tokens else (3 if trace_uses_val else 2)

    tokens = [int(t) for t in emitted]
    if not tokens or tokens[-1] != eos or eos in tokens[:-1]:
        halted_cleanly = False
        body_tokens = tokens[: tokens.index(eos)] if eos in tokens else tokens
    else:
        halted_cleanly = True
        body_tokens = tokens[:-1]

    def _parse_body(body: Sequence[int]) -> tuple[Token, Token] | None:
        if use_query_tokens:
            pred_q0, pred_t0, pred_q1, pred_t1 = body
            if pred_q0 != int(q_0) or pred_q1 != int(q_1):
                return None
        elif trace_uses_val:
            pred_val, pred_t0, pred_t1 = body
            if pred_val != val_tok:
                return None
        else:
            pred_t0, pred_t1 = body
        if pred_t0 not in SYMBOL_RANGE or pred_t1 not in SYMBOL_RANGE:
            return None
        return unpack_step_order(pred_t0, pred_t1, order)

    parsed: list[AddressedTraceStep] = []
    if start_address is not None:
        start_addr = tuple(int(t) for t in start_address)
        if not start_addr or any(tok not in SYMBOL_RANGE for tok in start_addr):
            return [], False
        if not body_tokens:
            return [], False
        first_idx = next(
            (i for i, tok in enumerate(body_tokens) if tok == idx_tok), None
        )
        col0_body = body_tokens if first_idx is None else body_tokens[:first_idx]
        if len(col0_body) != body_len:
            return [], False
        col0_vals = _parse_body(col0_body)
        if col0_vals is None:
            return [], False
        parsed.append(
            AddressedTraceStep(
                address=start_addr, sum_digit=col0_vals[0], carry_out=col0_vals[1]
            )
        )
        rest_tokens = [] if first_idx is None else body_tokens[first_idx:]
    else:
        if not body_tokens or body_tokens[0] != idx_tok:
            return [], False
        rest_tokens = body_tokens

    segments: list[list[int]] = []
    for tok in rest_tokens:
        if tok == idx_tok:
            segments.append([])
        else:
            segments[-1].append(tok)

    for seg in segments:
        if len(seg) < 1 + body_len:
            return parsed, False
        addr = tuple(seg[:-body_len])
        if any(tok not in SYMBOL_RANGE for tok in addr):
            return parsed, False
        vals = _parse_body(seg[-body_len:])
        if vals is None:
            return parsed, False
        parsed.append(
            AddressedTraceStep(address=addr, sum_digit=vals[0], carry_out=vals[1])
        )

    return parsed, halted_cleanly


@torch.no_grad()
def rollout_addressed_ar(
    model: Transformer,
    alphabet: TokenSequence,
    a: TokenSequence,
    b: TokenSequence,
    *,
    step_order: StepOrder = StepOrder.SUM_FIRST,
    use_query_tokens: bool = False,
    include_alphabet: bool = True,
    use_value_token: bool = False,
    a_order: Sequence[int] | None = None,
    b_order: Sequence[int] | None = None,
    address_offset: int = 0,
    prompt_start_address: bool = False,
    dtype: str | torch.dtype | None = None,
) -> list[Token]:
    """Run free-running greedy `addressed_ar` generation on `(alphabet, a, b)` until `[EOS]` or length cap.

    Starts with an empty trace after the third `[SEP]` (or after the prompt-supplied
    `[IDX] addr(address_offset)` header when `prompt_start_address=True`), appends
    greedy `argmax` tokens from `SubspaceLMHead` up to the maximum well-formed
    target length for `max(len(a), len(b)) + 1` addressed columns plus `[EOS]`
    (`spec/variants/addressed_ar.md` §4), and stops as soon as `SpecialToken.EOS`
    is emitted (including `EOS` as the final element of the returned list when emitted).
    """
    alphabet_tokens, a_tokens, b_tokens = validate_problem(
        alphabet, a, b, include_alphabet=include_alphabet
    )
    _ = StepOrder(step_order)
    trace_uses_val = use_value_token and not use_query_tokens
    body_len = 4 if use_query_tokens else (3 if trace_uses_val else 2)
    max_columns = max(len(a_tokens), len(b_tokens)) + 1
    start_header_len = (
        1 + len(encode_address(address_offset, alphabet_tokens))
        if prompt_start_address
        else 0
    )
    max_tokens = (
        sum(
            1 + len(encode_address(address_offset + k, alphabet_tokens)) + body_len
            for k in range(max_columns)
        )
        - start_header_len
        + 1
    )

    device = model.device
    amp_ctx = autocast_context(device, dtype)
    model.eval()
    trace: list[Token] = []
    emitted: list[Token] = []

    with amp_ctx:
        for _ in range(max_tokens):
            example = build_addressed_ar_example(
                alphabet_tokens,
                a_tokens,
                b_tokens,
                trace,
                include_alphabet=include_alphabet,
                use_value_token=use_value_token,
                a_order=a_order,
                b_order=b_order,
                address_offset=address_offset,
                prompt_start_address=prompt_start_address,
            )
            batch = collate([example]).to(device)
            logits = model(batch.input_ids, batch.lengths)
            if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
                raise ValueError(
                    "rollout_addressed_ar requires a Transformer with SubspaceLMHead"
                )
            next_tok = int(logits[0, -1, :].argmax(dim=-1).item())
            emitted.append(next_tok)
            if next_tok == SpecialToken.EOS:
                break
            trace.append(next_tok)

    return emitted
