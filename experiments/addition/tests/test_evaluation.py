"""Unit tests for `addition` shared evaluation metrics and 4-way error taxonomy (`evaluation.py`)."""

import itertools

import pytest

from experiments.addition.evaluation import (
    EvalMetrics,
    FirstErrorType,
    StepPrediction,
    classify_first_error,
    is_canonical_symbol_set,
    is_permuted_canonical_alphabet,
    score_predictions,
)
from experiments.addition.inputs import (
    AdditionProblem,
    AdditionToken,
    StepOrder,
    iter_problems,
)
from experiments.addition.reference import ColumnStep, reference_add
from yessir.alphabet import SymbolSet


def _prob(alphabet: bytes, a: bytes, b: bytes) -> AdditionProblem:
    return AdditionProblem(alphabet=tuple(alphabet), a=tuple(a), b=tuple(b))


def _perfect_preds(steps: tuple[ColumnStep, ...]) -> tuple[StepPrediction, ...]:
    return tuple(
        StepPrediction(sum_digit=s.sum_digit, carry_out=s.carry_out) for s in steps
    )


def test_perfect_predictions_score_100_percent_and_zero_errors():
    prob = _prob(SymbolSet.DECIMAL, b"789", b"52")
    steps = reference_add(prob.alphabet, prob.a, prob.b)  # 4 steps, all carry-active
    metrics = score_predictions([(prob, steps, _perfect_preds(steps))])

    assert metrics == EvalMetrics(
        exact_match=1.0,
        step_accuracy=1.0,
        oracle_step_accuracy=1.0,
        digit_accuracy=1.0,
        carry_out_accuracy=1.0,
        carry_accuracy=1.0,
        ripple_carry_accuracy=None,
        halt_accuracy=1.0,
        address_accuracy=None,
        out_of_alphabet=0.0,
        prior_intrusion=0.0,
        procedural_error=0.0,
        syntax_malformation=0.0,
    )
    # First key of `to_dict()` is `exact_match` (drives `headlineMetric` in `web/`).
    as_dict = metrics.to_dict()
    assert next(iter(as_dict)) == "exact_match"
    assert as_dict == {
        "exact_match": 1.0,
        "step_accuracy": 1.0,
        "oracle_step_accuracy": 1.0,
        "digit_accuracy": 1.0,
        "carry_out_accuracy": 1.0,
        "carry_accuracy": 1.0,
        "ripple_carry_accuracy": None,
        "halt_accuracy": 1.0,
        "address_accuracy": None,
        "out_of_alphabet": 0.0,
        "prior_intrusion": 0.0,
        "procedural_error": 0.0,
        "syntax_malformation": 0.0,
    }
    assert metrics.to_dict(prefix="ood_base3_")["ood_base3_exact_match"] == 1.0


def test_carry_accuracy_is_none_when_no_column_has_nonzero_carry():
    # 12 ('21') + 34 ('43') = 46 ('64'): c_k == '0' and c_{k+1} == '0' on both steps.
    prob = _prob(SymbolSet.DECIMAL, b"21", b"43")
    steps = reference_add(prob.alphabet, prob.a, prob.b)
    metrics = score_predictions([(prob, steps, _perfect_preds(steps))])

    assert metrics.exact_match == 1.0
    assert metrics.carry_out_accuracy == 1.0
    assert metrics.carry_accuracy is None
    assert metrics.ripple_carry_accuracy is None


def test_ripple_carry_accuracy_triggered_foil_short_runs_and_edge_cases():
    # 1. Short 1- and 2-column `B - 1` runs (and `k = 0` itself) do NOT count -> `None`.
    short_triggered = _prob(
        SymbolSet.DECIMAL, b"599", b"600"
    )  # runs: 0, 1, 2, overflow 0
    short_triggered_steps = reference_add(
        short_triggered.alphabet, short_triggered.a, short_triggered.b
    )
    all_nines_len3 = _prob(
        SymbolSet.DECIMAL, b"999", b"000"
    )  # k=0 ignored -> runs: 0, 1, 2
    all_nines_len3_steps = reference_add(
        all_nines_len3.alphabet, all_nines_len3.a, all_nines_len3.b
    )
    m_short = score_predictions(
        [
            (
                short_triggered,
                short_triggered_steps,
                _perfect_preds(short_triggered_steps),
            ),
            (
                all_nines_len3,
                all_nines_len3_steps,
                _perfect_preds(all_nines_len3_steps),
            ),
        ]
    )
    assert m_short.ripple_carry_accuracy is None

    # 2. Triggered 4-column `B - 1` chain (`a = '59999', b = '60000'`, 6 steps including overflow):
    # `k = 0` trigger, `k = 1..4` have runs 1, 2, 3, 4; overflow `k = 5` has `0 + 0 != 9`.
    # Only `k = 3` and `k = 4` are ripple-carry columns (`2` steps).
    trig_prob = _prob(SymbolSet.DECIMAL, b"59999", b"60000")
    trig_steps = reference_add(trig_prob.alphabet, trig_prob.a, trig_prob.b)
    assert len(trig_steps) == 6

    # Failing k=1, k=2, and overflow k=5 while passing k=3, k=4 still gives 1.0 ripple_carry_accuracy.
    wrong_non_ripple = list(_perfect_preds(trig_steps))
    for k in (1, 2, 5):
        wrong_non_ripple[k] = StepPrediction(sum_digit=ord("8"), carry_out=ord("0"))
    m_trig_pass = score_predictions([(trig_prob, trig_steps, wrong_non_ripple)])
    assert m_trig_pass.ripple_carry_accuracy == 1.0

    # Failing k=3 (carry mismatch) while passing k=4 gives 0.5 ripple_carry_accuracy.
    half_ripple = list(_perfect_preds(trig_steps))
    half_ripple[3] = StepPrediction(
        sum_digit=trig_steps[3].sum_digit, carry_out=ord("0")
    )
    m_trig_half = score_predictions([(trig_prob, trig_steps, half_ripple)])
    assert m_trig_half.ripple_carry_accuracy == pytest.approx(0.5)

    # Syntax failure on k=4 also counts as incorrect on ripple_carry_accuracy.
    syn_ripple = list(_perfect_preds(trig_steps))
    syn_ripple[4] = StepPrediction(
        sum_digit=trig_steps[4].sum_digit,
        carry_out=trig_steps[4].carry_out,
        syntax_ok=False,
    )
    assert score_predictions(
        [(trig_prob, trig_steps, syn_ripple)]
    ).ripple_carry_accuracy == pytest.approx(0.5)

    # Premature halt before k=3 misses both ripple columns -> 0.0.
    m_trunc = score_predictions(
        [(trig_prob, trig_steps, _perfect_preds(trig_steps[:2]))]
    )
    assert m_trunc.ripple_carry_accuracy == 0.0

    # 3. Un-triggered `B - 1` foil (`a = '2999', b = '3000'`, 4 steps, zero carries):
    # `k = 0` foil (`2 + 3 = 5`), `k = 1..3` have runs 1, 2, 3 -> `k = 3` is counted!
    foil_prob = _prob(SymbolSet.DECIMAL, b"2999", b"3000")
    foil_steps = reference_add(foil_prob.alphabet, foil_prob.a, foil_prob.b)
    assert len(foil_steps) == 4
    m_foil_ok = score_predictions([(foil_prob, foil_steps, _perfect_preds(foil_steps))])
    assert m_foil_ok.carry_accuracy is None
    assert m_foil_ok.ripple_carry_accuracy == 1.0

    foil_wrong_k3 = list(_perfect_preds(foil_steps))
    foil_wrong_k3[3] = StepPrediction(sum_digit=ord("0"), carry_out=ord("1"))
    m_foil_bad = score_predictions([(foil_prob, foil_steps, foil_wrong_k3)])
    assert m_foil_bad.ripple_carry_accuracy == 0.0

    # 4. Binary (`B = 2`) triggered chain + decimal foil pooled with `per_base_metrics`:
    # `a = '1010', b = '1101'` -> k=0: 1+1=2 (trigger), k=1..3: 0+1, 1+0, 0+1 (runs 1, 2, 3), k=4 overflow.
    bin_prob = _prob(b"01", b"1010", b"1101")
    bin_steps = reference_add(bin_prob.alphabet, bin_prob.a, bin_prob.b)
    per_base: dict[int, EvalMetrics] = {}
    pooled = score_predictions(
        [
            (bin_prob, bin_steps, _perfect_preds(bin_steps)),  # 1/1 ripple step
            (foil_prob, foil_steps, foil_wrong_k3),  # 0/1 ripple step
        ],
        per_base_metrics=per_base,
    )
    assert pooled.ripple_carry_accuracy == pytest.approx(0.5)
    assert per_base[2].ripple_carry_accuracy == 1.0
    assert per_base[10].ripple_carry_accuracy == 0.0


def test_step_digit_carry_and_halt_accuracies_distinguish_partial_errors():
    # 987 ('789') + 25 ('52') = 1012 ('2101') across k = 0, 1, 2, 3 (all 4 steps carry-active).
    prob = _prob(SymbolSet.DECIMAL, b"789", b"52")
    steps = reference_add(prob.alphabet, prob.a, prob.b)
    perfect = list(_perfect_preds(steps))

    # Problem 1: k=0 has right sum digit ('2') but wrong carry ('0' instead of '1');
    # k=1..3 match; halting is right.
    p1_preds = list(perfect)
    p1_preds[0] = StepPrediction(sum_digit=ord("2"), carry_out=ord("0"), halt_ok=True)

    # Problem 2: all digits & carries right, but premature halt on k=0 (`halt_ok=False`).
    p2_preds = list(perfect)
    p2_preds[0] = StepPrediction(
        sum_digit=steps[0].sum_digit,
        carry_out=steps[0].carry_out,
        halt_ok=False,
    )

    metrics = score_predictions([(prob, steps, p1_preds), (prob, steps, p2_preds)])

    # Neither problem achieved exact_match (2 failed problems: 1 procedural, 1 syntax).
    assert metrics.exact_match == 0.0
    # 8 steps total: digit_ok on all 8/8; carry_out_ok and step_ok on 7/8; all 8 are carry-active.
    assert metrics.digit_accuracy == 1.0
    assert metrics.carry_out_accuracy == pytest.approx(7 / 8)
    assert metrics.step_accuracy == pytest.approx(7 / 8)
    assert metrics.carry_accuracy == pytest.approx(7 / 8)
    # Halt accuracy: Problem 1 halted properly, Problem 2 did not -> 1/2.
    assert metrics.halt_accuracy == 0.5
    assert metrics.procedural_error == 0.5
    assert metrics.syntax_malformation == 0.5
    assert metrics.out_of_alphabet == 0.0
    assert metrics.prior_intrusion == 0.0


def test_carry_out_accuracy_marginal_vs_joint_carry_accuracy():
    """Marginal `carry_out_accuracy` tracks `c_{k+1}` independently of `o_k` and zero-carry steps."""
    # 987 ('789') + 25 ('52') = 1012 ('2101'): 4 steps, all carry-active.
    prob = _prob(SymbolSet.DECIMAL, b"789", b"52")
    steps = reference_add(prob.alphabet, prob.a, prob.b)

    # 100% accurate c_{k+1}, wrong o_k on every column -> carry_out_accuracy=1.0, digit/step/carry=0.0.
    right_carry_wrong_sum = tuple(
        StepPrediction(
            sum_digit=ord("9") if s.sum_digit != ord("9") else ord("8"),
            carry_out=s.carry_out,
        )
        for s in steps
    )
    m_carry_only = score_predictions([(prob, steps, right_carry_wrong_sum)])
    assert m_carry_only.carry_out_accuracy == 1.0
    assert m_carry_only.digit_accuracy == 0.0
    assert m_carry_only.step_accuracy == 0.0
    assert m_carry_only.carry_accuracy == 0.0
    assert m_carry_only.exact_match == 0.0

    # Zero-carry problem (12 + 34 = 46): wrong c_{k+1} on k=0 still lowers carry_out_accuracy
    # even though carry_accuracy is None.
    no_carry_prob = _prob(SymbolSet.DECIMAL, b"21", b"43")
    no_carry_steps = reference_add(
        no_carry_prob.alphabet, no_carry_prob.a, no_carry_prob.b
    )
    half_carry_preds = [
        StepPrediction(sum_digit=no_carry_steps[0].sum_digit, carry_out=ord("1")),
        StepPrediction(
            sum_digit=no_carry_steps[1].sum_digit,
            carry_out=no_carry_steps[1].carry_out,
        ),
    ]
    m_no_carry = score_predictions([(no_carry_prob, no_carry_steps, half_carry_preds)])
    assert m_no_carry.digit_accuracy == 1.0
    assert m_no_carry.carry_out_accuracy == pytest.approx(0.5)
    assert m_no_carry.step_accuracy == pytest.approx(0.5)
    assert m_no_carry.carry_accuracy is None


def test_prior_intrusion_detects_true_canonical_arithmetic_sum_and_carry():
    """Canonical-arithmetic fallback (`'3' + '4' = '7'`) is classified as `PRIOR_INTRUSION`."""
    # Base 10 derangement (`'7'=0, '3'=1, '0'=2, '9'=3, '4'=4, '1'=5, ...`):
    # Permuted `'3' + '4'`: 1 + 4 = 5 -> o_0 = '1', c_1 = '7' (HEX[5] would be '5').
    # Canonical `'3' + '4'`: 3 + 4 = 7 -> o_0 = '7', c_1 = '0'.
    prob = _prob(b"7309418265", b"3", b"4")
    steps = reference_add(prob.alphabet, prob.a, prob.b)
    assert (steps[0].sum_digit, steps[0].carry_out) == (ord("1"), ord("7"))

    # Predicting canonical sum '7' (and canonical carry '0') -> PRIOR_INTRUSION in both orders.
    canon_pred = (StepPrediction(sum_digit=ord("7"), carry_out=ord("0")),)
    assert (
        classify_first_error(prob, steps, canon_pred, step_order=StepOrder.SUM_FIRST)
        == FirstErrorType.PRIOR_INTRUSION
    )
    assert (
        classify_first_error(prob, steps, canon_pred, step_order=StepOrder.CARRY_FIRST)
        == FirstErrorType.PRIOR_INTRUSION
    )

    # Predicting glyph-only HEX[5] = '5' (NOT canonical arithmetic '7') -> PROCEDURAL_ERROR.
    glyph_only = (StepPrediction(sum_digit=ord("5"), carry_out=ord("7")),)
    assert (
        classify_first_error(prob, steps, glyph_only, step_order=StepOrder.SUM_FIRST)
        == FirstErrorType.PROCEDURAL_ERROR
    )

    # Matching sum '1', predicting canonical carry '0' instead of '7' -> PRIOR_INTRUSION.
    carry_intrusion = (StepPrediction(sum_digit=ord("1"), carry_out=ord("0")),)
    assert (
        classify_first_error(prob, steps, carry_intrusion)
        == FirstErrorType.PRIOR_INTRUSION
    )

    # Matching sum '1', predicting non-canonical wrong carry '4' -> PROCEDURAL_ERROR.
    wrong_carry = (StepPrediction(sum_digit=ord("1"), carry_out=ord("4")),)
    assert (
        classify_first_error(prob, steps, wrong_carry)
        == FirstErrorType.PROCEDURAL_ERROR
    )


def test_prior_intrusion_unequal_operand_lengths_and_shorter_canonical_trace():
    """Verify unpadded canonical arithmetic on `len(a) != len(b)` and `k >= len(canon_steps)`."""
    # Base 4 derangement `'3021'` (`'3'=0, '0'=1, '2'=2, '1'=3`):
    # a = b"11" (len 2), b = b"1" (len 1).
    # k=0: permuted 3 + 3 = 6 -> o_0='2', c_1='0'; canonical 1 + 1 = 2 -> o_0='2', c_1='0' (exact match!).
    # k=1 (b ended, missing b_1 = 0 in canonical, NOT val_canon('3')=3!):
    #   permuted: 3 + 0 + 1 = 4 -> o_1='3', c_2='0', FLAG_CONTINUE
    #   canonical: 1 + 0 + 0 = 1 -> o_1='1', c_2='0', FLAG_FINISHED
    prob = _prob(b"3021", b"11", b"1")
    steps = reference_add(prob.alphabet, prob.a, prob.b)
    assert len(steps) == 3
    assert (steps[0].sum_digit, steps[0].carry_out) == (ord("2"), ord("0"))
    assert (steps[1].sum_digit, steps[1].carry_out) == (ord("3"), ord("0"))

    # At k=1, canonical unpadded prediction is o_1='1' -> PRIOR_INTRUSION.
    canon_k1 = (
        StepPrediction(sum_digit=ord("2"), carry_out=ord("0")),
        StepPrediction(sum_digit=ord("1"), carry_out=ord("0"), halt_ok=False),
    )
    assert classify_first_error(prob, steps, canon_k1) == FirstErrorType.PRIOR_INTRUSION

    # If b_1 had been wrongly padded with alphabet[0]='3', canonical would predict '0' (1+3=4%4=0).
    # Predicting '0' at k=1 must be PROCEDURAL_ERROR, not PRIOR_INTRUSION.
    wrong_padded_k1 = (
        StepPrediction(sum_digit=ord("2"), carry_out=ord("0")),
        StepPrediction(sum_digit=ord("0"), carry_out=ord("0")),
        StepPrediction(sum_digit=steps[2].sum_digit, carry_out=steps[2].carry_out),
    )
    assert (
        classify_first_error(prob, steps, wrong_padded_k1)
        == FirstErrorType.PROCEDURAL_ERROR
    )

    # Overflow column `k = 1` when canonical halted at `k = 0` (`len(canon_steps) == 1 < len(steps) == 2`):
    # a = b"1", b = b"1" on b"3021": permuted has 2 steps, canonical has 1 step.
    prob_short = _prob(b"3021", b"1", b"1")
    steps_short = reference_add(prob_short.alphabet, prob_short.a, prob_short.b)
    assert len(steps_short) == 2
    preds_k1_wrong = (
        StepPrediction(
            sum_digit=steps_short[0].sum_digit, carry_out=steps_short[0].carry_out
        ),
        StepPrediction(sum_digit=ord("1"), carry_out=steps_short[1].carry_out),
    )
    assert (
        classify_first_error(prob_short, steps_short, preds_k1_wrong)
        == FirstErrorType.PROCEDURAL_ERROR
    )


def test_prior_intrusion_canonical_oracle_on_deranged_permuted_splits():
    """A 100%-canonical-arithmetic oracle is classified as `PRIOR_INTRUSION` across bases and orders."""
    for base in (3, 4, 8, 10):
        canonical = tuple(SymbolSet.HEX[:base])
        problems = list(
            itertools.islice(
                iter_problems(
                    bases=(base,),
                    min_length=1,
                    max_length=6,
                    permuted_canonical=True,
                    seed=100 + base,
                ),
                100,
            )
        )
        for order in StepOrder:
            evaluated = []
            for prob in problems:
                steps = reference_add(prob.alphabet, prob.a, prob.b)
                canon_steps = reference_add(canonical, prob.a, prob.b)
                preds = tuple(
                    StepPrediction(
                        sum_digit=cs.sum_digit,
                        carry_out=cs.carry_out,
                        halt_ok=(k < len(steps) and cs.flag == steps[k].flag),
                    )
                    for k, cs in enumerate(canon_steps)
                )
                evaluated.append((prob, steps, preds))
            metrics = score_predictions(evaluated, step_order=order)
            assert metrics.prior_intrusion >= 0.98
            assert metrics.procedural_error == 0.0
            total = (
                metrics.exact_match
                + metrics.out_of_alphabet
                + metrics.prior_intrusion
                + metrics.procedural_error
                + metrics.syntax_malformation
            )
            assert total == pytest.approx(1.0)


def test_prior_intrusion_never_fires_on_non_canonical_or_ascending_canonical():
    # Random non-canonical alphabet containing '3' by chance: must classify as PROCEDURAL_ERROR, not PRIOR_INTRUSION.
    non_canon = _prob(b"q3#7", b"3", b"#")  # q=0, 3=1, #=2, 7=3 -> o_0='7', c_1='q'
    steps = reference_add(non_canon.alphabet, non_canon.a, non_canon.b)
    assert steps[0].sum_digit == ord("7")
    preds = (StepPrediction(sum_digit=ord("3"), carry_out=ord("q")),)
    assert (
        classify_first_error(non_canon, steps, preds) == FirstErrorType.PROCEDURAL_ERROR
    )

    # Ascending canonical alphabet: canonical_steps == steps, so any wrong in-alphabet digit is PROCEDURAL_ERROR.
    canon = _prob(b"0123", b"1", b"2")
    canon_steps = reference_add(canon.alphabet, canon.a, canon.b)
    canon_preds = (StepPrediction(sum_digit=ord("0"), carry_out=ord("0")),)
    assert (
        classify_first_error(canon, canon_steps, canon_preds)
        == FirstErrorType.PROCEDURAL_ERROR
    )


def test_emission_order_and_within_column_precedence():
    """Verify `syntax_ok` -> value tokens in `step_order` -> `halt_ok` precedence."""
    prob = _prob(b"0123", b"1", b"1")
    steps = reference_add(prob.alphabet, prob.a, prob.b)  # expected o_0='2', c_1='0'

    # Both o_0 (procedural: '3' in alphabet) and c_1 (out_of_alphabet: '9' not in alphabet) fail:
    both_bad = (StepPrediction(sum_digit=ord("3"), carry_out=ord("9")),)
    assert (
        classify_first_error(prob, steps, both_bad, step_order=StepOrder.SUM_FIRST)
        == FirstErrorType.PROCEDURAL_ERROR
    )
    assert (
        classify_first_error(prob, steps, both_bad, step_order=StepOrder.CARRY_FIRST)
        == FirstErrorType.OUT_OF_ALPHABET
    )

    # `syntax_ok=False` takes precedence over value errors in the same column;
    # value errors take precedence over `halt_ok=False` in the same column.
    syntax_and_val_bad = (
        StepPrediction(
            sum_digit=int(AdditionToken.QUERY_SUM),
            carry_out=ord("0"),
            syntax_ok=False,
        ),
    )
    assert (
        classify_first_error(prob, steps, syntax_and_val_bad)
        == FirstErrorType.SYNTAX_MALFORMATION
    )

    val_and_halt_bad = (
        StepPrediction(sum_digit=ord("9"), carry_out=ord("0"), halt_ok=False),
    )
    assert (
        classify_first_error(prob, steps, val_and_halt_bad)
        == FirstErrorType.OUT_OF_ALPHABET
    )

    # On a permuted canonical alphabet, `syntax_ok=False` caused solely by a canonical
    # address (`address_ok=False, canonical_address_ok=True`) is `PRIOR_INTRUSION`.
    perm_prob = _prob(b"2031", b"0", b"3")
    perm_steps = reference_add(perm_prob.alphabet, perm_prob.a, perm_prob.b)
    canon_addr_pred = (
        StepPrediction(
            sum_digit=ord("3"),
            carry_out=ord("0"),
            syntax_ok=False,
            address_ok=False,
            canonical_address_ok=True,
        ),
    )
    assert (
        classify_first_error(perm_prob, perm_steps, canon_addr_pred)
        == FirstErrorType.PRIOR_INTRUSION
    )
    # On an ascending canonical alphabet, `canonical_address_ok=True` never triggers PRIOR_INTRUSION.
    assert (
        classify_first_error(prob, steps, canon_addr_pred)
        == FirstErrorType.SYNTAX_MALFORMATION
    )


def test_earliest_failing_column_decides_the_first_error():
    """An error in an earlier column wins over any error in a later column."""
    prob = _prob(SymbolSet.DECIMAL, b"789", b"52")
    steps = reference_add(prob.alphabet, prob.a, prob.b)  # 4 columns
    perfect = _perfect_preds(steps)

    # Halt failure at k=0 (checked last within its column) still precedes an
    # out-of-alphabet sum digit at k=1.
    halt_then_value = list(perfect)
    halt_then_value[0] = StepPrediction(
        sum_digit=steps[0].sum_digit, carry_out=steps[0].carry_out, halt_ok=False
    )
    halt_then_value[1] = StepPrediction(
        sum_digit=ord("x"), carry_out=steps[1].carry_out
    )
    assert (
        classify_first_error(prob, steps, halt_then_value)
        == FirstErrorType.SYNTAX_MALFORMATION
    )

    # Out-of-alphabet sum digit at k=1 precedes a procedural error at k=2 and a
    # syntax failure at k=3.
    value_then_later = list(perfect)
    value_then_later[1] = StepPrediction(
        sum_digit=ord("x"), carry_out=steps[1].carry_out
    )
    value_then_later[2] = StepPrediction(
        sum_digit=ord("5"), carry_out=steps[2].carry_out
    )
    value_then_later[3] = StepPrediction(
        sum_digit=steps[3].sum_digit, carry_out=steps[3].carry_out, syntax_ok=False
    )
    assert (
        classify_first_error(prob, steps, value_then_later)
        == FirstErrorType.OUT_OF_ALPHABET
    )


def test_base_2_permuted_canonical_prior_intrusion_vs_procedural_error():
    """On base-2 `'10'`, `o_0` always differs from canonical, whereas `c_1` can match."""
    # a='1', b='0': permuted 0+1 -> o_0='0', c_1='1'; canonical 1+0 -> o_0='1', c_1='0'.
    prob_diff = _prob(b"10", b"1", b"0")
    steps_diff = reference_add(prob_diff.alphabet, prob_diff.a, prob_diff.b)
    assert (steps_diff[0].sum_digit, steps_diff[0].carry_out) == (ord("0"), ord("1"))

    wrong_predictions = [
        (sum_digit, carry_out)
        for sum_digit in prob_diff.alphabet
        for carry_out in prob_diff.alphabet
        if (sum_digit, carry_out) != (ord("0"), ord("1"))
    ]
    assert len(wrong_predictions) == 3
    for sum_digit, carry_out in wrong_predictions:
        preds = (StepPrediction(sum_digit=sum_digit, carry_out=carry_out),)
        assert (
            classify_first_error(prob_diff, steps_diff, preds)
            == FirstErrorType.PRIOR_INTRUSION
        )

    # a='1', b='1': permuted 0+0 -> o_0='1', c_1='1'; canonical 1+1 -> o_0='0', c_1='1'.
    # Under `carry_first`, predicting wrong c_1='0' does NOT match canonical carry '1' -> PROCEDURAL_ERROR.
    prob_same_carry = _prob(b"10", b"1", b"1")
    steps_same_carry = reference_add(
        prob_same_carry.alphabet, prob_same_carry.a, prob_same_carry.b
    )
    assert (
        classify_first_error(
            prob_same_carry,
            steps_same_carry,
            (StepPrediction(sum_digit=ord("1"), carry_out=ord("0")),),
            step_order=StepOrder.CARRY_FIRST,
        )
        == FirstErrorType.PROCEDURAL_ERROR
    )


def test_is_canonical_symbol_set_and_permuted_check():
    assert is_canonical_symbol_set(b"0123")
    assert is_canonical_symbol_set(b"2031")  # permuted
    assert is_canonical_symbol_set(SymbolSet.HEX)
    assert not is_canonical_symbol_set(b"q3#7")
    assert not is_canonical_symbol_set(b"0124")  # '4' is not in HEX[:4]
    # No canonical numerals exist beyond base 16.
    assert not is_canonical_symbol_set(bytes(range(0x30, 0x30 + 17)))

    assert not is_permuted_canonical_alphabet(b"0123")
    assert not is_permuted_canonical_alphabet(SymbolSet.HEX)
    assert is_permuted_canonical_alphabet(b"2031")
    assert is_permuted_canonical_alphabet(b"10")
    assert not is_permuted_canonical_alphabet(b"q3#7")


def test_partition_of_unity_across_mixed_outcomes():
    prob = _prob(
        b"2031", b"0", b"3"
    )  # permuted: o_0='1', c_1='2'; canonical: o_0='3', c_1='0'
    steps = reference_add(prob.alphabet, prob.a, prob.b)

    problems = [
        # 1. Exact match
        (prob, steps, _perfect_preds(steps)),
        # 2. Out of alphabet ('9')
        (prob, steps, (StepPrediction(sum_digit=ord("9"), carry_out=ord("2")),)),
        # 3. Prior intrusion ('3' == canonical o_0)
        (prob, steps, (StepPrediction(sum_digit=ord("3"), carry_out=ord("2")),)),
        # 4. Procedural error ('0' != canonical o_0)
        (prob, steps, (StepPrediction(sum_digit=ord("0"), carry_out=ord("2")),)),
        # 5. Syntax malformation (missing halt)
        (
            prob,
            steps,
            (StepPrediction(sum_digit=ord("1"), carry_out=ord("2"), halt_ok=False),),
        ),
    ]
    metrics = score_predictions(problems)
    total = (
        metrics.exact_match
        + metrics.out_of_alphabet
        + metrics.prior_intrusion
        + metrics.procedural_error
        + metrics.syntax_malformation
    )
    assert total == pytest.approx(1.0)
    assert metrics.exact_match == pytest.approx(0.2)
    assert metrics.out_of_alphabet == pytest.approx(0.2)
    assert metrics.prior_intrusion == pytest.approx(0.2)
    assert metrics.procedural_error == pytest.approx(0.2)
    assert metrics.syntax_malformation == pytest.approx(0.2)


def test_score_predictions_variable_length_rollout_and_oracle_diagnostic():
    # 987 ('789') + 25 ('52') = 1012 ('2101'): 4 carry-active reference columns (k = 0..3).
    prob = _prob(SymbolSet.DECIMAL, b"789", b"52")
    steps = reference_add(prob.alphabet, prob.a, prob.b)

    # 1. Premature halt after k = 0: missed columns k = 1..3 count as 0 against the K + 1 = 4 denominator.
    truncated = (
        StepPrediction(
            sum_digit=steps[0].sum_digit,
            carry_out=steps[0].carry_out,
            halt_ok=False,
            address_ok=True,
        ),
    )
    m_trunc = score_predictions(
        [(prob, steps, truncated)],
        oracle_step_accuracy=0.75,
        track_addresses=True,
    )
    assert m_trunc.exact_match == 0.0
    assert m_trunc.step_accuracy == pytest.approx(0.25)
    assert m_trunc.oracle_step_accuracy == pytest.approx(0.75)
    assert m_trunc.digit_accuracy == pytest.approx(0.25)
    assert m_trunc.carry_out_accuracy == pytest.approx(0.25)
    assert m_trunc.carry_accuracy == pytest.approx(0.25)
    assert m_trunc.address_accuracy == pytest.approx(0.25)
    assert m_trunc.halt_accuracy == 0.0
    assert m_trunc.syntax_malformation == 1.0

    # 2. Overrun past K (`len(preds) == 5 > 4`): fails exact_match and halt_accuracy with SYNTAX_MALFORMATION.
    overrun = (
        *_perfect_preds(steps[:-1]),
        StepPrediction(
            sum_digit=steps[-1].sum_digit,
            carry_out=steps[-1].carry_out,
            halt_ok=False,
        ),
        StepPrediction(sum_digit=ord("0"), carry_out=ord("0"), halt_ok=True),
    )
    m_over = score_predictions([(prob, steps, overrun)])
    assert m_over.exact_match == 0.0
    assert m_over.step_accuracy == 1.0
    assert m_over.carry_out_accuracy == 1.0
    assert m_over.halt_accuracy == 0.0
    assert m_over.syntax_malformation == 1.0

    # 3. Empty predictions (`()` when premature EOS occurs before column 0) -> SYNTAX_MALFORMATION.
    m_empty = score_predictions([(prob, steps, ())], track_addresses=True)
    assert m_empty.exact_match == 0.0
    assert m_empty.step_accuracy == 0.0
    assert m_empty.digit_accuracy == 0.0
    assert m_empty.carry_out_accuracy == 0.0
    assert m_empty.address_accuracy == 0.0
    assert m_empty.halt_accuracy == 0.0
    assert m_empty.syntax_malformation == 1.0

    # 4. `syntax_ok=False` gates `digit_accuracy`, `carry_out_accuracy`, `step_accuracy`, and `carry_accuracy` (`E-1`).
    bad_syntax = list(_perfect_preds(steps))
    bad_syntax[0] = StepPrediction(
        sum_digit=steps[0].sum_digit,
        carry_out=steps[0].carry_out,
        syntax_ok=False,
        address_ok=False,
    )
    bad_syntax[1] = StepPrediction(
        sum_digit=steps[1].sum_digit,
        carry_out=steps[1].carry_out,
        syntax_ok=False,
        address_ok=True,  # e.g. valid address, bad query token
    )
    for k in (2, 3):
        bad_syntax[k] = StepPrediction(
            sum_digit=steps[k].sum_digit,
            carry_out=steps[k].carry_out,
            syntax_ok=True,
            address_ok=True,
        )
    m_syn = score_predictions([(prob, steps, bad_syntax)], track_addresses=True)
    assert m_syn.exact_match == 0.0
    assert m_syn.digit_accuracy == pytest.approx(0.5)
    assert m_syn.carry_out_accuracy == pytest.approx(0.5)
    assert m_syn.step_accuracy == pytest.approx(0.5)
    assert m_syn.carry_accuracy == pytest.approx(0.5)
    assert m_syn.address_accuracy == pytest.approx(0.75)
    assert m_syn.syntax_malformation == 1.0


def test_score_predictions_per_base_metrics_and_oracle_counts():
    b2_prob = _prob(b"ab", b"b", b"b")  # 1 + 1 = 10_2 (2 steps: (a, b), (b, a))
    b2_steps = reference_add(b2_prob.alphabet, b2_prob.a, b2_prob.b)
    b4_prob = _prob(b"wxyz", b"x", b"y")  # 1 + 2 = 3_4 (1 step: (z, w))
    b4_steps = reference_add(b4_prob.alphabet, b4_prob.a, b4_prob.b)

    b2_wrong = [
        StepPrediction(sum_digit=ord("b"), carry_out=ord("a"), halt_ok=False),
        StepPrediction(sum_digit=ord("b"), carry_out=ord("a"), halt_ok=True),
    ]
    b4_right = _perfect_preds(b4_steps)

    per_base: dict[int, EvalMetrics] = {}
    pooled = score_predictions(
        [
            (b2_prob, b2_steps, b2_wrong),
            (b4_prob, b4_steps, b4_right),
        ],
        oracle_ok_per_problem=[1, 1],
        per_base_metrics=per_base,
    )
    assert list(per_base.keys()) == [2, 4]
    assert pooled.exact_match == pytest.approx(0.5)
    assert pooled.step_accuracy == pytest.approx(2 / 3)  # 1 of 2 on B=2, 1 of 1 on B=4
    assert pooled.carry_out_accuracy == pytest.approx(2 / 3)
    assert pooled.oracle_step_accuracy == pytest.approx(2 / 3)

    assert per_base[2].exact_match == 0.0
    assert per_base[2].step_accuracy == pytest.approx(0.5)
    assert per_base[2].carry_out_accuracy == pytest.approx(0.5)
    assert per_base[2].oracle_step_accuracy == pytest.approx(0.5)
    assert per_base[2].procedural_error == 1.0

    assert per_base[4].exact_match == 1.0
    assert per_base[4].step_accuracy == 1.0
    assert per_base[4].carry_out_accuracy == 1.0
    assert per_base[4].oracle_step_accuracy == 1.0

    # Verify per_base_metrics separates carry_out_accuracy from digit_accuracy and carry_accuracy.
    b2_carry_only = [
        StepPrediction(sum_digit=ord("b"), carry_out=b2_steps[0].carry_out),
        StepPrediction(sum_digit=ord("a"), carry_out=b2_steps[1].carry_out),
    ]
    b4_digit_only = [
        StepPrediction(sum_digit=b4_steps[0].sum_digit, carry_out=ord("x")),
    ]
    per_base_asym: dict[int, EvalMetrics] = {}
    pooled_asym = score_predictions(
        [
            (b2_prob, b2_steps, b2_carry_only),  # 2 steps: 0/2 digit, 2/2 carry_out
            (b4_prob, b4_steps, b4_digit_only),  # 1 step: 1/1 digit, 0/1 carry_out
        ],
        per_base_metrics=per_base_asym,
    )
    assert pooled_asym.digit_accuracy == pytest.approx(1 / 3)
    assert pooled_asym.carry_out_accuracy == pytest.approx(2 / 3)
    assert pooled_asym.step_accuracy == 0.0
    assert pooled_asym.carry_accuracy == 0.0
    assert per_base_asym[2].digit_accuracy == 0.0
    assert per_base_asym[2].carry_out_accuracy == 1.0
    assert per_base_asym[2].carry_accuracy == 0.0
    assert per_base_asym[4].digit_accuracy == 1.0
    assert per_base_asym[4].carry_out_accuracy == 0.0
    assert per_base_asym[4].carry_accuracy is None


def test_score_predictions_rejects_empty_inputs():
    prob = _prob(b"01", b"0", b"0")
    steps = reference_add(prob.alphabet, prob.a, prob.b)
    empty_alpha_prob = _prob(b"", b"0", b"0")
    with pytest.raises(ValueError, match="at least 1 problem"):
        score_predictions([])
    with pytest.raises(ValueError, match="at least 1 ColumnStep"):
        score_predictions([(prob, (), ())])
    with pytest.raises(ValueError, match="at least 1 ColumnStep"):
        classify_first_error(prob, (), ())
    with pytest.raises(ValueError, match="alphabet must not be empty"):
        score_predictions([(empty_alpha_prob, steps, _perfect_preds(steps))])
    with pytest.raises(ValueError, match="alphabet must not be empty"):
        classify_first_error(empty_alpha_prob, steps, _perfect_preds(steps))
