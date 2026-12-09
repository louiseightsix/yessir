"""Shared evaluation metrics (`EvalMetrics`), 4-way first-error taxonomy (`FirstErrorType`), and variant-agnostic scoring (`StepPrediction`, `classify_first_error`, `score_predictions`) for `addition`."""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from enum import StrEnum, unique

from experiments.addition.inputs import AdditionProblem, StepOrder
from experiments.addition.reference import ColumnStep, reference_add
from yessir.alphabet import SymbolSet
from yessir.vocab import Token


@unique
class FirstErrorType(StrEnum):
    """Mutually exclusive categories for the earliest prediction failure on a problem (`spec/task.md` §3)."""

    OUT_OF_ALPHABET = "out_of_alphabet"
    PRIOR_INTRUSION = "prior_intrusion"
    PROCEDURAL_ERROR = "procedural_error"
    SYNTAX_MALFORMATION = "syntax_malformation"


@dataclass(frozen=True)
class StepPrediction:
    """Greedy predictions extracted for column `k` of one problem (`spec/task.md` §3).

    Separating `syntax_ok` (intra-column structural/address/query tokens such as
    `[IDX]`, `addr(k)`, `[S]`, `[C]`), `halt_ok` (column `k`'s halting or
    step-continuation control token and absence of premature `[EOS]`),
    `address_ok` (`[IDX] + addr(k)` match in `addressed_ar`), and
    `canonical_address_ok` (in `addressed_ar`, True when `syntax_ok` failed
    solely because the predicted address equalled the canonical base-`B`
    address `encode_address(k, SymbolSet.HEX[:B])`) lets all six variants feed
    the exact same `score_predictions` aggregator.
    """

    sum_digit: Token
    carry_out: Token
    syntax_ok: bool = True
    halt_ok: bool = True
    address_ok: bool | None = None
    canonical_address_ok: bool | None = None


@dataclass(frozen=True, kw_only=True)
class EvalMetrics:
    """Evaluation metrics and 4-way first-error rates over `addition` problems (`spec/task.md` §3).

    All primary metrics are computed from unassisted free-running greedy rollout;
    `oracle_step_accuracy` records single-step teacher-forced column accuracy as a
    diagnostic in `eval_splits.json` / `eval.jsonl`.

    `digit_accuracy` is marginal `o_k` accuracy across all reference column steps,
    `carry_out_accuracy` is marginal `c_{k+1}` accuracy across all reference column
    steps, and `carry_accuracy` is joint `(o_k, c_{k+1})` step accuracy restricted
    to carry-active columns (`c_k != s_0` or `c_{k+1} != s_0`).

    First-error rates use the total number of evaluated problems as their
    denominator (rather than failed problems only) so they remain well-defined
    when `exact_match == 1.0`, stay comparable across `num_eval_problems`, render
    as `0.0..1.0` bars in `web/`, and partition all evaluated problems:
    `exact_match + out_of_alphabet + prior_intrusion + procedural_error + syntax_malformation == 1.0`.
    """

    exact_match: float
    step_accuracy: float
    oracle_step_accuracy: float
    digit_accuracy: float
    carry_out_accuracy: float
    carry_accuracy: float | None
    ripple_carry_accuracy: float | None = None
    halt_accuracy: float
    address_accuracy: float | None
    out_of_alphabet: float
    prior_intrusion: float
    procedural_error: float
    syntax_malformation: float

    def to_dict(self, *, prefix: str = "") -> dict[str, float | None]:
        """Serialise metrics to a flat JSON-ready dict (with `exact_match` first for `web/`)."""
        # Fields come out in declaration order, so `exact_match` stays first and
        # a newly added field cannot be left out.
        return {
            f"{prefix}{field.name}": getattr(self, field.name) for field in fields(self)
        }


def is_canonical_symbol_set(alphabet: Sequence[Token]) -> bool:
    """Return True if `alphabet` consists of the canonical numeral glyphs `SymbolSet.HEX[:B]`."""
    base = len(alphabet)
    if base > len(SymbolSet.HEX):
        return False
    return set(alphabet) == set(SymbolSet.HEX[:base])


def is_permuted_canonical_alphabet(alphabet: Sequence[Token]) -> bool:
    """Return True if `alphabet` is a non-ascending permutation of `SymbolSet.HEX[:B]`."""
    if not is_canonical_symbol_set(alphabet):
        return False
    return tuple(alphabet) != tuple(SymbolSet.HEX[: len(alphabet)])


def _classify_value_mismatch(
    pred_token: Token,
    alphabet_set: set[Token],
    *,
    canonical_token: Token | None,
) -> FirstErrorType:
    """Classify a wrong sum or carry prediction (`pred_token != expected_token`)."""
    if pred_token not in alphabet_set:
        return FirstErrorType.OUT_OF_ALPHABET

    if canonical_token is not None and pred_token == canonical_token:
        return FirstErrorType.PRIOR_INTRUSION

    return FirstErrorType.PROCEDURAL_ERROR


def classify_first_error(
    problem: AdditionProblem,
    steps: Sequence[ColumnStep],
    predictions: Sequence[StepPrediction],
    *,
    step_order: StepOrder = StepOrder.SUM_FIRST,
) -> FirstErrorType | None:
    """Return the `FirstErrorType` at the earliest failing column `k`, or `None` on exact match.

    Within each column `k` (`0 <= k <= K`), checks follow the deterministic order
    of `spec/task.md` §3:
    1. Supervised trace structure/address/query tokens (`pred.syntax_ok`); on a
       permuted canonical alphabet, an `addressed_ar` entry whose only syntax
       failure is emitting the canonical base-`B` address (`pred.address_ok is False`
       and `pred.canonical_address_ok is True`) is classified as `PRIOR_INTRUSION`.
    2. Value tokens `(o_k, c_{k+1})` in `step_order` (`sum_first` or `carry_first`),
       checking mismatches on permuted canonical alphabets against the canonical
       base-`B` arithmetic oracle `reference_add(SymbolSet.HEX[:B], problem.a, problem.b)`.
    3. Halting / step-continuation prediction (`pred.halt_ok`).
    """
    alphabet = problem.alphabet
    if not alphabet:
        raise ValueError("alphabet must not be empty")
    if not steps:
        raise ValueError("steps must contain at least 1 ColumnStep")

    alphabet_set = set(alphabet)
    permuted_canonical = is_permuted_canonical_alphabet(alphabet)
    canonical_steps: tuple[ColumnStep, ...] | None = (
        reference_add(SymbolSet.HEX[: len(alphabet)], problem.a, problem.b)
        if permuted_canonical
        else None
    )

    for k, (step, pred) in enumerate(zip(steps, predictions, strict=False)):
        if not pred.syntax_ok:
            if (
                permuted_canonical
                and pred.address_ok is False
                and pred.canonical_address_ok is True
            ):
                return FirstErrorType.PRIOR_INTRUSION
            return FirstErrorType.SYNTAX_MALFORMATION

        canon_step = (
            canonical_steps[k]
            if canonical_steps is not None and k < len(canonical_steps)
            else None
        )
        value_pairs = (
            (
                (
                    pred.sum_digit,
                    step.sum_digit,
                    canon_step.sum_digit if canon_step is not None else None,
                ),
                (
                    pred.carry_out,
                    step.carry_out,
                    canon_step.carry_out if canon_step is not None else None,
                ),
            )
            if step_order == StepOrder.SUM_FIRST
            else (
                (
                    pred.carry_out,
                    step.carry_out,
                    canon_step.carry_out if canon_step is not None else None,
                ),
                (
                    pred.sum_digit,
                    step.sum_digit,
                    canon_step.sum_digit if canon_step is not None else None,
                ),
            )
        )
        for pred_val, exp_val, canon_val in value_pairs:
            if pred_val != exp_val:
                return _classify_value_mismatch(
                    pred_val,
                    alphabet_set,
                    canonical_token=canon_val,
                )

        if not pred.halt_ok:
            return FirstErrorType.SYNTAX_MALFORMATION

    if len(predictions) != len(steps):
        return FirstErrorType.SYNTAX_MALFORMATION

    return None


def score_predictions(
    evaluated_problems: Sequence[
        tuple[AdditionProblem, Sequence[ColumnStep], Sequence[StepPrediction]]
    ],
    *,
    step_order: StepOrder = StepOrder.SUM_FIRST,
    oracle_step_accuracy: float | None = None,
    oracle_ok_per_problem: Sequence[int] | None = None,
    track_addresses: bool = False,
    skip_first_address: bool = False,
    per_base_metrics: dict[int, EvalMetrics] | None = None,
) -> EvalMetrics:
    """Compute `EvalMetrics` over `(problem, steps, predictions)` tuples.

    `predictions` holds the variable-length sequence of `StepPrediction`s emitted
    by free-running rollout: columns missed after a premature halt (`len(preds) < K + 1`)
    count as missed steps against the `K + 1` reference denominator, and over-running
    past `K` (`len(preds) > K + 1`) fails `halt_accuracy` and `exact_match`.

    When `per_base_metrics` is supplied, it is populated in sorted base order with
    the `EvalMetrics` slice for each distinct `B = len(problem.alphabet)` present in
    `evaluated_problems` (without running any additional model forward passes).
    """
    num_problems = len(evaluated_problems)
    if num_problems < 1:
        raise ValueError("evaluated_problems must contain at least 1 problem")
    if oracle_ok_per_problem is not None:
        if oracle_step_accuracy is not None:
            raise ValueError(
                "pass at most one of oracle_step_accuracy and oracle_ok_per_problem"
            )
        if len(oracle_ok_per_problem) != num_problems:
            raise ValueError(
                f"oracle_ok_per_problem length ({len(oracle_ok_per_problem)}) "
                f"must equal len(evaluated_problems) ({num_problems})"
            )

    em_count = 0
    halt_ok_count = 0
    total_steps = 0
    step_ok_count = 0
    digit_ok_count = 0
    carry_out_ok_count = 0
    carry_active_steps = 0
    carry_ok_count = 0
    ripple_carry_steps = 0
    ripple_carry_ok_count = 0
    address_steps = 0
    address_ok_count = 0
    error_counts: dict[FirstErrorType, int] = dict.fromkeys(FirstErrorType, 0)

    for problem, steps, preds in evaluated_problems:
        # Classify first: it also checks that this problem's `alphabet` and `steps`
        # are non-empty before any of its steps are counted.
        first_err = classify_first_error(problem, steps, preds, step_order=step_order)
        if first_err is None:
            em_count += 1
        else:
            error_counts[first_err] += 1

        s_0 = problem.alphabet[0]
        base = len(problem.alphabet)
        rank = {sym: idx for idx, sym in enumerate(problem.alphabet)}
        propagate_run = 0
        for k, step in enumerate(steps):
            total_steps += 1
            is_carry_active = (step.carry_in != s_0) or (step.carry_out != s_0)
            if is_carry_active:
                carry_active_steps += 1

            # Track consecutive `v_a + v_b == B - 1` propagation columns
            # preceded by a trigger/foil column `i >= 0` (`k >= 1` only; at an
            # overflow column `K`, missing digits give `0 + 0 != B - 1`).
            if k >= 1:
                v_a = rank[problem.a[k]] if k < len(problem.a) else 0
                v_b = rank[problem.b[k]] if k < len(problem.b) else 0
                if v_a + v_b == base - 1:
                    propagate_run += 1
                else:
                    propagate_run = 0
            is_ripple_carry = propagate_run >= 3
            if is_ripple_carry:
                ripple_carry_steps += 1
            score_this_address = track_addresses and not (skip_first_address and k == 0)
            if score_this_address:
                address_steps += 1

            if k < len(preds):
                pred = preds[k]
                digit_ok = pred.syntax_ok and (pred.sum_digit == step.sum_digit)
                carry_out_ok = pred.syntax_ok and (pred.carry_out == step.carry_out)
                both_ok = digit_ok and carry_out_ok
                if digit_ok:
                    digit_ok_count += 1
                if carry_out_ok:
                    carry_out_ok_count += 1
                if both_ok:
                    step_ok_count += 1
                if is_carry_active and both_ok:
                    carry_ok_count += 1
                if is_ripple_carry and both_ok:
                    ripple_carry_ok_count += 1
                if score_this_address and pred.address_ok is True:
                    address_ok_count += 1

        if len(preds) == len(steps) and all(p.halt_ok for p in preds):
            halt_ok_count += 1

    rollout_step_acc = step_ok_count / total_steps
    resolved_oracle_acc = (
        sum(oracle_ok_per_problem) / total_steps
        if oracle_ok_per_problem is not None
        else (
            rollout_step_acc if oracle_step_accuracy is None else oracle_step_accuracy
        )
    )

    if per_base_metrics is not None:
        per_base_metrics.clear()
        indices_by_base: dict[int, list[int]] = {}
        for idx, (problem, _, _) in enumerate(evaluated_problems):
            indices_by_base.setdefault(len(problem.alphabet), []).append(idx)
        for base in sorted(indices_by_base):
            idxs = indices_by_base[base]
            sub_problems = [evaluated_problems[idx] for idx in idxs]
            sub_oracle = (
                [oracle_ok_per_problem[idx] for idx in idxs]
                if oracle_ok_per_problem is not None
                else None
            )
            per_base_metrics[base] = score_predictions(
                sub_problems,
                step_order=step_order,
                oracle_step_accuracy=(
                    oracle_step_accuracy if sub_oracle is None else None
                ),
                oracle_ok_per_problem=sub_oracle,
                track_addresses=track_addresses,
                skip_first_address=skip_first_address,
            )

    return EvalMetrics(
        exact_match=em_count / num_problems,
        step_accuracy=rollout_step_acc,
        oracle_step_accuracy=resolved_oracle_acc,
        digit_accuracy=digit_ok_count / total_steps,
        carry_out_accuracy=carry_out_ok_count / total_steps,
        carry_accuracy=(
            carry_ok_count / carry_active_steps if carry_active_steps > 0 else None
        ),
        ripple_carry_accuracy=(
            ripple_carry_ok_count / ripple_carry_steps
            if ripple_carry_steps > 0
            else None
        ),
        halt_accuracy=halt_ok_count / num_problems,
        address_accuracy=(
            address_ok_count / address_steps
            if (track_addresses and address_steps > 0)
            else None
        ),
        out_of_alphabet=error_counts[FirstErrorType.OUT_OF_ALPHABET] / num_problems,
        prior_intrusion=error_counts[FirstErrorType.PRIOR_INTRUSION] / num_problems,
        procedural_error=error_counts[FirstErrorType.PROCEDURAL_ERROR] / num_problems,
        syntax_malformation=error_counts[FirstErrorType.SYNTAX_MALFORMATION]
        / num_problems,
    )
