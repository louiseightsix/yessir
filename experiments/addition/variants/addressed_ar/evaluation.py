"""Free-running rollout evaluation (`evaluate_addressed_ar`) for the `addressed_ar` variant of `addition`."""

import itertools
import random
from collections.abc import Iterable, Sequence

import torch

from experiments.addition.evaluation import (
    EvalMetrics,
    StepPrediction,
    is_permuted_canonical_alphabet,
    score_predictions,
)
from experiments.addition.inputs import (
    AdditionProblem,
    AdditionToken,
    StepOrder,
    encode_address,
    sample_address_offset,
    sample_operand_orders,
    step_query_tokens,
    unpack_step_order,
)
from experiments.addition.reference import ColumnStep, reference_add
from experiments.addition.variants.addressed_ar.inputs import (
    build_addressed_ar_example,
    build_addressed_ar_trace_tokens,
)
from yessir.alphabet import SymbolSet
from yessir.batch import collate, collate_left_padded
from yessir.example import Example
from yessir.model import Transformer
from yessir.special_tokens import SpecialToken
from yessir.training import autocast_context
from yessir.vocab import Token

# Caps per-chunk KV-cache / teacher-forced token allocation (`chunk_len * max_seq_len <= 65_536`)
# so default `eval_batch_size = 64` on `B = 2, L = 40` (`911` tokens -> `58,304`) runs
# unsplit while large `eval_batch_size` values (`256`–`512`) sub-chunk safely.
MAX_EVAL_CHUNK_TOKENS = 65_536


def _eval_operand_orders_for_problem(
    prob: AdditionProblem,
    *,
    permute_operands: bool,
    permute_seed: int | str,
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """Derive deterministic, batch-size-invariant `(a_order, b_order)` for one evaluated problem."""
    if not permute_operands:
        return None, None
    rng = random.Random(
        f"{permute_seed}:permute_operands:{prob.alphabet}:{prob.a}:{prob.b}"
    )
    return sample_operand_orders(len(prob.a), len(prob.b), rng)


def _eval_address_offset_for_problem(
    prob: AdditionProblem,
    *,
    address_width_range: tuple[int, int] | None,
    offset_seed: int | str,
) -> int:
    """Derive deterministic, batch-size-invariant `address_offset` for one evaluated problem."""
    if address_width_range is None:
        return 0
    min_w, max_w = address_width_range
    rng = random.Random(
        f"{offset_seed}:address_offset:{min_w}:{max_w}:{prob.alphabet}:{prob.a}:{prob.b}"
    )
    return sample_address_offset(
        len(prob.alphabet),
        max(len(prob.a), len(prob.b)),
        min_width=min_w,
        max_width=max_w,
        rng=rng,
        p_boundary=0.25 if min_w < max_w else 0.0,
    )


@torch.no_grad()
def _rollout_addressed_ar_chunk(
    model: Transformer,
    problems_chunk: Sequence[AdditionProblem],
    max_tokens_chunk: Sequence[int],
    *,
    include_alphabet: bool,
    use_value_token: bool = False,
    orders_chunk: Sequence[tuple[tuple[int, ...] | None, tuple[int, ...] | None]]
    | None = None,
    offsets_chunk: Sequence[int] | None = None,
    prompt_start_address: bool = False,
    device: torch.device,
) -> list[list[int]]:
    """Run batched pure-LM (`input_ids`-only) greedy rollout on `problems_chunk` using `KVCache`."""
    eos = int(SpecialToken.EOS)
    pad = int(SpecialToken.PAD)
    chunk_size = len(problems_chunk)
    resolved_orders = (
        orders_chunk if orders_chunk is not None else [(None, None)] * chunk_size
    )
    resolved_offsets = offsets_chunk if offsets_chunk is not None else [0] * chunk_size
    emitted: list[list[int]] = [[] for _ in range(chunk_size)]
    done: list[bool] = [False] * chunk_size

    if isinstance(model, Transformer):
        prefix_examples = [
            build_addressed_ar_example(
                prob.alphabet,
                prob.a,
                prob.b,
                (),
                include_alphabet=include_alphabet,
                use_value_token=use_value_token,
                a_order=a_ord,
                b_order=b_ord,
                address_offset=offset,
                prompt_start_address=prompt_start_address,
            )
            for prob, (a_ord, b_ord), offset in zip(
                problems_chunk, resolved_orders, resolved_offsets, strict=True
            )
        ]
        prefill = collate_left_padded(prefix_examples).to(device)
        kv_cache = model.init_kv_cache(
            int(prefill.input_ids.size(1)) + max(max_tokens_chunk)
        )
        logits = model(
            prefill.input_ids,
            key_padding_mask=prefill.key_padding_mask,
            kv_cache=kv_cache,
        )
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
            raise ValueError(
                "evaluate_addressed_ar requires a Transformer with SubspaceLMHead"
            )

        next_tokens = logits[:, -1, :].argmax(dim=-1).tolist()
        for b_idx, tok in enumerate(next_tokens):
            emitted[b_idx].append(tok)
            if tok == eos or len(emitted[b_idx]) >= max_tokens_chunk[b_idx]:
                done[b_idx] = True

        while not all(done):
            step_ids = torch.tensor(
                [
                    [pad if done[b_idx] else emitted[b_idx][-1]]
                    for b_idx in range(chunk_size)
                ],
                dtype=torch.long,
                device=device,
            )
            logits = model(step_ids, kv_cache=kv_cache)
            assert isinstance(logits, torch.Tensor)
            next_tokens = logits[:, -1, :].argmax(dim=-1).tolist()
            for b_idx, tok in enumerate(next_tokens):
                if not done[b_idx]:
                    emitted[b_idx].append(tok)
                    if tok == eos or len(emitted[b_idx]) >= max_tokens_chunk[b_idx]:
                        done[b_idx] = True
        return emitted

    while not all(done):
        active = [b_idx for b_idx, is_done in enumerate(done) if not is_done]
        step_examples = [
            build_addressed_ar_example(
                problems_chunk[b_idx].alphabet,
                problems_chunk[b_idx].a,
                problems_chunk[b_idx].b,
                emitted[b_idx],
                include_alphabet=include_alphabet,
                use_value_token=use_value_token,
                a_order=resolved_orders[b_idx][0],
                b_order=resolved_orders[b_idx][1],
                address_offset=resolved_offsets[b_idx],
                prompt_start_address=prompt_start_address,
            )
            for b_idx in active
        ]
        batch = collate(step_examples).to(device)
        logits = model(batch.input_ids, batch.lengths)
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
            raise ValueError(
                "evaluate_addressed_ar requires a Transformer with SubspaceLMHead"
            )
        row_indices = torch.arange(len(active), device=device)
        next_tokens = logits[row_indices, batch.lengths - 1].argmax(dim=-1).tolist()
        for b_idx, tok in zip(active, next_tokens, strict=True):
            emitted[b_idx].append(tok)
            if tok == eos or len(emitted[b_idx]) >= max_tokens_chunk[b_idx]:
                done[b_idx] = True
    return emitted


def _parse_addressed_ar_rollout(
    emitted: Sequence[int],
    alphabet: Sequence[int],
    *,
    num_steps: int,
    step_order: StepOrder,
    use_query_tokens: bool,
    use_value_token: bool = False,
    address_offset: int = 0,
    prompt_start_address: bool = False,
) -> tuple[StepPrediction, ...]:
    """Segment emitted `addressed_ar` tokens on `[IDX]` into `StepPrediction`s."""
    idx_tok = int(AdditionToken.IDX)
    val_tok = int(AdditionToken.VAL)
    eos = int(SpecialToken.EOS)
    trace_uses_val = use_value_token and not use_query_tokens
    body_len = 4 if use_query_tokens else (3 if trace_uses_val else 2)
    q_0, q_1, _ = step_query_tokens(step_order)

    ended_with_eos = bool(emitted and emitted[-1] == eos)
    stream = list(emitted[:-1]) if ended_with_eos else list(emitted)
    if not stream and not (prompt_start_address and ended_with_eos):
        return ()

    def _parse_premature_body(rem: Sequence[int]) -> tuple[bool, Token, Token]:
        if not use_query_tokens and not trace_uses_val:
            pred_t0 = rem[0] if len(rem) >= 1 else eos
            return True, *unpack_step_order(pred_t0, eos, step_order)
        if trace_uses_val:
            if len(rem) == 1 and rem[0] == val_tok:
                return True, *unpack_step_order(eos, eos, step_order)
            if len(rem) == 2 and rem[0] == val_tok:
                return True, *unpack_step_order(rem[1], eos, step_order)
            pred_t0 = rem[1] if len(rem) >= 2 else eos
            return False, *unpack_step_order(pred_t0, eos, step_order)
        if len(rem) == 1 and rem[0] == int(q_0):
            return True, *unpack_step_order(eos, eos, step_order)
        if len(rem) == 3:
            syntax_ok_rem = (rem[0] == int(q_0)) and (rem[2] == int(q_1))
            return syntax_ok_rem, *unpack_step_order(rem[1], eos, step_order)
        pred_t0 = rem[1] if len(rem) >= 2 else eos
        return False, *unpack_step_order(pred_t0, eos, step_order)

    def _unpack_full_body(body: Sequence[int]) -> tuple[bool, Token, Token]:
        if use_query_tokens:
            pred_q0, pred_t0, pred_q1, pred_t1 = body
            queries_ok_val = (pred_q0 == int(q_0)) and (pred_q1 == int(q_1))
        elif trace_uses_val:
            pred_val, pred_t0, pred_t1 = body
            queries_ok_val = pred_val == val_tok
        else:
            pred_t0, pred_t1 = body
            queries_ok_val = True
        return queries_ok_val, *unpack_step_order(pred_t0, pred_t1, step_order)

    step_preds: list[StepPrediction] = []
    last_k = num_steps - 1
    canonical_alphabet = (
        SymbolSet.HEX[: len(alphabet)]
        if is_permuted_canonical_alphabet(alphabet)
        else None
    )

    if prompt_start_address:
        first_idx = next((i for i, tok in enumerate(stream) if tok == idx_tok), None)
        col0_body = stream if first_idx is None else stream[:first_idx]
        rest_stream = [] if first_idx is None else stream[first_idx:]
    else:
        col0_body = None
        rest_stream = stream

    segments: list[tuple[bool, list[int]]] = []
    for tok in rest_stream:
        if tok == idx_tok:
            segments.append((True, []))
        elif not segments:
            segments.append((False, [tok]))
        else:
            segments[-1][1].append(tok)

    num_segments = len(segments) + (1 if prompt_start_address else 0)

    if col0_body is not None:
        is_last_seg = len(segments) == 0
        if is_last_seg and not ended_with_eos and len(col0_body) > body_len:
            col0_body = col0_body[:body_len]
        col0_full = len(col0_body) == body_len
        col0_premature_eos = (
            is_last_seg and ended_with_eos and len(col0_body) < body_len
        )
        if 0 < last_k:
            col0_halt_ok = col0_full and len(segments) > 0 and segments[0][0]
        elif 0 == last_k:
            col0_halt_ok = col0_full and (num_segments == num_steps) and ended_with_eos
        else:
            col0_halt_ok = False
        if col0_full:
            col0_syntax_ok, col0_o, col0_c = _unpack_full_body(col0_body)
        elif col0_premature_eos:
            col0_syntax_ok, col0_o, col0_c = _parse_premature_body(col0_body)
        else:
            col0_syntax_ok, col0_o, col0_c = False, eos, eos
        step_preds.append(
            StepPrediction(
                sum_digit=col0_o,
                carry_out=col0_c,
                syntax_ok=col0_syntax_ok,
                halt_ok=col0_halt_ok,
                address_ok=None,
                canonical_address_ok=None,
            )
        )

    seg_k_offset = 1 if prompt_start_address else 0
    for seg_i, (starts_with_idx, raw_seg) in enumerate(segments):
        k = seg_i + seg_k_offset
        is_last_seg = seg_i == len(segments) - 1
        expected_addr = (
            encode_address(address_offset + k, alphabet) if k < num_steps else None
        )
        canonical_addr = (
            encode_address(address_offset + k, canonical_alphabet)
            if canonical_alphabet is not None and k < num_steps
            else None
        )
        seg_tokens = raw_seg
        if (
            is_last_seg
            and not ended_with_eos
            and starts_with_idx
            and expected_addr is not None
            and len(seg_tokens) > len(expected_addr) + body_len
            and tuple(seg_tokens[: len(expected_addr)]) == expected_addr
        ):
            # Rollout hit `max_tokens` without emitting `[EOS]` after completing
            # column `k`; trim trailing overrun tokens (`halt_ok` is already `False`).
            seg_tokens = seg_tokens[: len(expected_addr) + body_len]

        valid_header_premature_eos = (
            is_last_seg
            and ended_with_eos
            and starts_with_idx
            and expected_addr is not None
            and len(expected_addr) <= len(seg_tokens) < len(expected_addr) + body_len
            and tuple(seg_tokens[: len(expected_addr)]) == expected_addr
        )
        first_query_idx = next(
            (
                i
                for i, tok in enumerate(seg_tokens)
                if i >= 1 and tok in (int(q_0), int(q_1))
            ),
            None,
        )
        corrupted_q0_full_body = (
            use_query_tokens
            and starts_with_idx
            and expected_addr is not None
            and len(seg_tokens) == len(expected_addr) + body_len
            and tuple(seg_tokens[: len(expected_addr)]) == expected_addr
            and first_query_idx == len(expected_addr) + 2
            and seg_tokens[first_query_idx] == int(q_1)
        )
        truncated_query_body_eos = (
            use_query_tokens
            and is_last_seg
            and ended_with_eos
            and starts_with_idx
            and not corrupted_q0_full_body
            and first_query_idx is not None
            and (len(seg_tokens) - first_query_idx) < body_len
        )
        first_val_idx = (
            next(
                (i for i, tok in enumerate(seg_tokens) if i >= 1 and tok == val_tok),
                None,
            )
            if trace_uses_val
            else None
        )
        corrupted_val_full_body = (
            trace_uses_val
            and starts_with_idx
            and expected_addr is not None
            and len(seg_tokens) == len(expected_addr) + body_len
            and tuple(seg_tokens[: len(expected_addr)]) == expected_addr
            and seg_tokens[len(expected_addr)] != val_tok
        )
        truncated_val_body_eos = (
            trace_uses_val
            and is_last_seg
            and ended_with_eos
            and starts_with_idx
            and not corrupted_val_full_body
            and first_val_idx is not None
            and (len(seg_tokens) - first_val_idx) < body_len
        )
        has_full_entry = (
            len(seg_tokens) >= 1 + body_len
            and not valid_header_premature_eos
            and not truncated_query_body_eos
            and not truncated_val_body_eos
        )
        if k < last_k:
            halt_ok = (
                starts_with_idx
                and has_full_entry
                and (seg_i + 1 < len(segments))
                and segments[seg_i + 1][0]
            )
        elif k == last_k:
            halt_ok = (
                starts_with_idx
                and has_full_entry
                and (num_segments == num_steps)
                and ended_with_eos
            )
        else:
            halt_ok = False

        if has_full_entry:
            pred_addr = tuple(seg_tokens[:-body_len])
            body = seg_tokens[-body_len:]
            address_ok = bool(
                starts_with_idx
                and expected_addr is not None
                and pred_addr == expected_addr
            )
            queries_ok, pred_o, pred_c = _unpack_full_body(body)
            syntax_ok = address_ok and queries_ok
            canonical_address_ok = bool(
                starts_with_idx
                and queries_ok
                and not address_ok
                and canonical_addr is not None
                and pred_addr == canonical_addr
            )
        elif valid_header_premature_eos:
            assert expected_addr is not None
            # Valid `[IDX] + addr(k)` header followed by premature `[EOS]` inside body.
            address_ok = True
            canonical_address_ok = False
            syntax_ok, pred_o, pred_c = _parse_premature_body(
                seg_tokens[len(expected_addr) :]
            )
        else:
            address_ok = False
            syntax_ok = False
            canonical_address_ok = False
            pred_o, pred_c = eos, eos

        step_preds.append(
            StepPrediction(
                sum_digit=pred_o,
                carry_out=pred_c,
                syntax_ok=syntax_ok,
                halt_ok=halt_ok,
                address_ok=address_ok,
                canonical_address_ok=canonical_address_ok,
            )
        )

    return tuple(step_preds)


def _compute_addressed_ar_oracle_counts(
    model: Transformer,
    problems: Sequence[AdditionProblem],
    oracle_steps: Sequence[tuple[ColumnStep, ...]],
    *,
    batch_size: int,
    step_order: StepOrder,
    use_query_tokens: bool,
    include_alphabet: bool,
    use_value_token: bool = False,
    orders: Sequence[tuple[tuple[int, ...] | None, tuple[int, ...] | None]]
    | None = None,
    offsets: Sequence[int] | None = None,
    prompt_start_address: bool = False,
    device: torch.device,
) -> list[int]:
    """Return per-problem teacher-forced column match counts across all `K + 1` columns."""
    idx_tok = int(AdditionToken.IDX)
    val_tok = int(AdditionToken.VAL)
    q_0, q_1, _ = step_query_tokens(step_order)
    trace_uses_val = use_value_token and not use_query_tokens
    body_len = 4 if use_query_tokens else (3 if trace_uses_val else 2)
    resolved_orders = orders if orders is not None else [(None, None)] * len(problems)
    resolved_offsets = offsets if offsets is not None else [0] * len(problems)

    examples: list[Example] = []
    num_targets_list: list[int] = []
    for prob, steps, (a_ord, b_ord), offset in zip(
        problems, oracle_steps, resolved_orders, resolved_offsets, strict=True
    ):
        trace = build_addressed_ar_trace_tokens(
            steps,
            prob.alphabet,
            step_order=step_order,
            use_query_tokens=use_query_tokens,
            use_value_token=use_value_token,
            address_offset=offset,
            prompt_start_address=prompt_start_address,
        )
        examples.append(
            build_addressed_ar_example(
                prob.alphabet,
                prob.a,
                prob.b,
                trace,
                include_alphabet=include_alphabet,
                use_value_token=use_value_token,
                a_order=a_ord,
                b_order=b_ord,
                address_offset=offset,
                prompt_start_address=prompt_start_address,
            )
        )
        num_targets_list.append(len(trace) + 1)

    oracle_ok_per_problem: list[int] = []
    for start in range(0, len(examples), batch_size):
        outer_ex = examples[start : start + batch_size]
        max_len = max(len(ex) for ex in outer_ex)
        sub_size = max(1, min(len(outer_ex), MAX_EVAL_CHUNK_TOKENS // max(1, max_len)))
        for sub in range(0, len(outer_ex), sub_size):
            s = start + sub
            e = min(start + len(outer_ex), s + sub_size)
            chunk = examples[s:e]
            probs_chunk = problems[s:e]
            steps_chunk = oracle_steps[s:e]
            targets_chunk = num_targets_list[s:e]
            offsets_chunk = resolved_offsets[s:e]
            batch = collate(chunk).to(device)
            logits = model(batch.input_ids, batch.lengths)
            assert isinstance(logits, torch.Tensor)
            argmax_ids = logits.argmax(dim=-1)
            for b_idx, (prob, steps, num_targets, offset) in enumerate(
                zip(
                    probs_chunk,
                    steps_chunk,
                    targets_chunk,
                    offsets_chunk,
                    strict=True,
                )
            ):
                n = int(batch.lengths[b_idx].item())
                preds = argmax_ids[b_idx, n - num_targets : n].tolist()
                col_offset = 0
                prob_ok = 0
                for k, step in enumerate(steps):
                    if prompt_start_address and k == 0:
                        body = preds[col_offset : col_offset + body_len]
                        col_offset += body_len
                        header_ok = True
                    else:
                        addr_k = encode_address(offset + k, prob.alphabet)
                        addr_len = len(addr_k)
                        entry_len = 1 + addr_len + body_len
                        col_slice = preds[col_offset : col_offset + entry_len]
                        col_offset += entry_len
                        header_ok = (col_slice[0] == idx_tok) and (
                            tuple(col_slice[1 : 1 + addr_len]) == addr_k
                        )
                        body = col_slice[1 + addr_len :]
                    if use_query_tokens:
                        pred_q0, pred_t0, pred_q1, pred_t1 = body
                        syntax_ok = (
                            header_ok
                            and (pred_q0 == int(q_0))
                            and (pred_q1 == int(q_1))
                        )
                    elif trace_uses_val:
                        pred_val, pred_t0, pred_t1 = body
                        syntax_ok = header_ok and (pred_val == val_tok)
                    else:
                        pred_t0, pred_t1 = body
                        syntax_ok = header_ok
                    pred_o, pred_c = unpack_step_order(pred_t0, pred_t1, step_order)
                    if (
                        syntax_ok
                        and (pred_o == step.sum_digit)
                        and (pred_c == step.carry_out)
                    ):
                        prob_ok += 1
                oracle_ok_per_problem.append(prob_ok)

    return oracle_ok_per_problem


@torch.no_grad()
def evaluate_addressed_ar(
    model: Transformer,
    problems: Iterable[AdditionProblem],
    *,
    num_problems: int,
    batch_size: int = 64,
    step_order: StepOrder = StepOrder.SUM_FIRST,
    use_query_tokens: bool = False,
    include_alphabet: bool = True,
    use_value_token: bool = False,
    permute_operands: bool = False,
    permute_seed: int | str = 0,
    address_width_range: tuple[int, int] | None = None,
    prompt_start_address: bool = False,
    offset_seed: int | str = 0,
    per_base_metrics: dict[int, EvalMetrics] | None = None,
    dtype: str | torch.dtype | None = None,
) -> EvalMetrics:
    """Evaluate `model` via KV-cached free-running rollout across `num_problems` `addressed_ar` problems.

    Decodes each problem autoregressively (`input_ids` only) from its addressed
    prompt until `SpecialToken.EOS` or the maximum well-formed trace length for
    `max(L_a, L_b) + 1` columns (`spec/variants/addressed_ar.md` §4–§5), segments
    `[IDX] addr(k) ...` entries into `StepPrediction`s (recording per-step
    `address_accuracy` alongside `syntax_ok`-gated `step_accuracy`), and records
    single-pass teacher-forced `oracle_step_accuracy`.
    """
    if num_problems < 1:
        raise ValueError(f"num_problems must be >= 1, got {num_problems}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if permute_operands and not include_alphabet:
        raise ValueError(
            "permute_operands=True requires include_alphabet=True "
            "(zero-preamble mode relies on addr(0)..addr(B-1) appearing in ascending order)"
        )
    if address_width_range is not None and not include_alphabet:
        raise ValueError(
            "address_width_range requires include_alphabet=True "
            "(zero-preamble mode relies on addr(0)..addr(B-1) appearing at the start)"
        )
    order = StepOrder(step_order)
    trace_uses_val = use_value_token and not use_query_tokens
    body_len = 4 if use_query_tokens else (3 if trace_uses_val else 2)

    device = model.device
    amp_ctx = autocast_context(device, dtype)

    problem_list = list(itertools.islice(problems, num_problems))
    if len(problem_list) < num_problems:
        raise ValueError(
            f"problems stream exhausted early: needed {num_problems}, got {len(problem_list)}"
        )

    orders_all = [
        _eval_operand_orders_for_problem(
            prob, permute_operands=permute_operands, permute_seed=permute_seed
        )
        for prob in problem_list
    ]
    offsets_all = [
        _eval_address_offset_for_problem(
            prob, address_width_range=address_width_range, offset_seed=offset_seed
        )
        for prob in problem_list
    ]
    oracle_steps = [
        reference_add(prob.alphabet, prob.a, prob.b) for prob in problem_list
    ]
    max_tokens_all = [
        sum(
            1 + len(encode_address(offset + k, prob.alphabet)) + body_len
            for k in range(max(len(prob.a), len(prob.b)) + 1)
        )
        - (
            1 + len(encode_address(offset, prob.alphabet))
            if prompt_start_address
            else 0
        )
        + 1
        for prob, offset in zip(problem_list, offsets_all, strict=True)
    ]

    prefix_lens_all = [
        len(
            build_addressed_ar_example(
                prob.alphabet,
                prob.a,
                prob.b,
                (),
                include_alphabet=include_alphabet,
                use_value_token=use_value_token,
                a_order=a_ord,
                b_order=b_ord,
                address_offset=offset,
                prompt_start_address=prompt_start_address,
            )
        )
        for prob, (a_ord, b_ord), offset in zip(
            problem_list, orders_all, offsets_all, strict=True
        )
    ]

    model.eval()
    emitted_per_problem: list[list[int]] = []

    with amp_ctx:
        for start in range(0, num_problems, batch_size):
            outer_end = min(num_problems, start + batch_size)
            max_total_len = max(
                prefix_lens_all[i] + max_tokens_all[i] for i in range(start, outer_end)
            )
            sub_size = max(
                1,
                min(outer_end - start, MAX_EVAL_CHUNK_TOKENS // max(1, max_total_len)),
            )
            for sub in range(start, outer_end, sub_size):
                sub_end = min(outer_end, sub + sub_size)
                emitted_per_problem.extend(
                    _rollout_addressed_ar_chunk(
                        model,
                        problem_list[sub:sub_end],
                        max_tokens_all[sub:sub_end],
                        include_alphabet=include_alphabet,
                        use_value_token=use_value_token,
                        orders_chunk=orders_all[sub:sub_end],
                        offsets_chunk=offsets_all[sub:sub_end],
                        prompt_start_address=prompt_start_address,
                        device=device,
                    )
                )

        oracle_ok_counts = _compute_addressed_ar_oracle_counts(
            model,
            problem_list,
            oracle_steps,
            batch_size=batch_size,
            step_order=order,
            use_query_tokens=use_query_tokens,
            include_alphabet=include_alphabet,
            use_value_token=use_value_token,
            orders=orders_all,
            offsets=offsets_all,
            prompt_start_address=prompt_start_address,
            device=device,
        )

    evaluated: list[
        tuple[AdditionProblem, tuple[ColumnStep, ...], tuple[StepPrediction, ...]]
    ] = [
        (
            prob,
            steps,
            _parse_addressed_ar_rollout(
                emitted,
                prob.alphabet,
                num_steps=len(steps),
                step_order=order,
                use_query_tokens=use_query_tokens,
                use_value_token=use_value_token,
                address_offset=offset,
                prompt_start_address=prompt_start_address,
            ),
        )
        for prob, steps, emitted, offset in zip(
            problem_list, oracle_steps, emitted_per_problem, offsets_all, strict=True
        )
    ]

    return score_predictions(
        evaluated,
        step_order=order,
        oracle_ok_per_problem=oracle_ok_counts,
        track_addresses=True,
        skip_first_address=prompt_start_address,
        per_base_metrics=per_base_metrics,
    )
