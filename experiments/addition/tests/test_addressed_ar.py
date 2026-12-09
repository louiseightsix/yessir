"""Tests for the full-trace `addressed_ar` variant (`inputs`, `dataset`, `evaluation`, `generation`)."""

import itertools
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch

from experiments.addition.inputs import (
    AdditionProblem,
    AdditionToken,
    StepOrder,
    encode_address,
    iter_problems,
    pack_step_order,
)
from experiments.addition.reference import reference_add
from experiments.addition.variants.addressed_ar.dataset import (
    AdditionAddressedArDataset,
)
from experiments.addition.variants.addressed_ar.dataset import (
    main as addressed_ar_dataset_main,
)
from experiments.addition.variants.addressed_ar.evaluation import evaluate_addressed_ar
from experiments.addition.variants.addressed_ar.generation import (
    AddressedTraceStep,
    parse_addressed_ar_trace,
    rollout_addressed_ar,
)
from experiments.addition.variants.addressed_ar.inputs import (
    build_addressed_ar_example,
    build_addressed_ar_labelled_example,
    build_addressed_ar_trace_tokens,
)
from yessir.dataset import IGNORE_INDEX
from yessir.example import Example
from yessir.heads import HeadType
from yessir.model import Transformer
from yessir.special_tokens import SpecialToken
from yessir.training import seed_everything
from yessir.vocab import VOCAB_SIZE, Token


class _ScriptedRolloutAddressedArModel:
    """Fake `SubspaceLMHead` model returning scripted next-token argmax at `lengths - 1`."""

    def __init__(self, scripted_tokens: Sequence[Token]) -> None:
        self._tokens = list(scripted_tokens)
        self._cursor = 0
        self.training = True
        self.device = torch.device("cpu")
        self.seen_examples: list[Example] = []

    def eval(self) -> "_ScriptedRolloutAddressedArModel":
        self.training = False
        return self

    def __call__(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert lengths is not None
        batch_size, seq_len = input_ids.shape
        logits = torch.zeros(batch_size, seq_len, VOCAB_SIZE)
        for b in range(batch_size):
            n = int(lengths[b].item())
            self.seen_examples.append(
                Example(
                    input_ids=tuple(input_ids[b, :n].tolist()),
                    token_type_ids=(
                        tuple(token_type_ids[b, :n].tolist())
                        if token_type_ids is not None
                        else None
                    ),
                    position_ids=(
                        tuple(position_ids[b, :n].tolist())
                        if position_ids is not None
                        else None
                    ),
                )
            )
            tok = self._tokens[self._cursor]
            self._cursor += 1
            logits[b, n - 1, tok] = 10.0
        return logits


class _ScriptedEvalAddressedArModel:
    """Stateless prefix-keyed fake `SubspaceLMHead` model for rollout + oracle `evaluate_addressed_ar` tests."""

    def __init__(
        self,
        problems: Sequence[AdditionProblem],
        scripted_targets: Sequence[Sequence[Token]],
        *,
        include_alphabet: bool = True,
        oracle_targets: Sequence[Sequence[Token]] | None = None,
    ) -> None:
        self._entries: list[
            tuple[tuple[int, ...], tuple[int, ...], list[int], list[int]]
        ] = []
        oracle_list = (
            [list(seq) for seq in oracle_targets]
            if oracle_targets is not None
            else [list(seq) for seq in scripted_targets]
        )
        for prob, roll_seq, ora_seq in zip(
            problems, scripted_targets, oracle_list, strict=True
        ):
            prefix = build_addressed_ar_example(
                prob.alphabet, prob.a, prob.b, include_alphabet=include_alphabet
            ).input_ids
            steps = reference_add(prob.alphabet, prob.a, prob.b)
            oracle_full_noq = prefix + build_addressed_ar_trace_tokens(
                steps, prob.alphabet, use_query_tokens=False
            )
            self._entries.append((prefix, oracle_full_noq, list(roll_seq), ora_seq))
        self._has_custom_oracle = oracle_targets is not None
        self.training = True
        self.device = torch.device("cpu")

    def eval(self) -> "_ScriptedEvalAddressedArModel":
        self.training = False
        return self

    def __call__(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert lengths is not None
        batch_size, seq_len = input_ids.shape
        logits = torch.zeros(batch_size, seq_len, VOCAB_SIZE)

        for b in range(batch_size):
            n = int(lengths[b].item())
            row = tuple(input_ids[b, :n].tolist())
            logits[b, :, int(SpecialToken.PAD)] = 50.0
            matched = next(
                entry for entry in self._entries if row[: len(entry[0])] == entry[0]
            )
            prefix, oracle_full_noq, roll_seq, ora_seq = matched
            seq = (
                ora_seq
                if (self._has_custom_oracle and row == oracle_full_noq)
                else roll_seq
            )
            start = len(prefix) - 1
            for idx, tok in enumerate(seq):
                if start + idx < n:
                    logits[b, start + idx, int(SpecialToken.PAD)] = 0.0
                    logits[b, start + idx, tok] = 100.0
        return logits


def test_addressed_ar_spec_example_1_all_modes_and_prefix_consistency():
    """Verify `spec/variants/addressed_ar.md` §1–§4 Example 1 (`987 + 25 = 1012`) across all 4 modes."""
    alphabet = b"0123456789"
    a = b"789"
    b = b"52"
    bos = int(SpecialToken.BOS)
    sep = int(SpecialToken.SEP)
    eos = int(SpecialToken.EOS)
    idx = int(AdditionToken.IDX)
    q_s = int(AdditionToken.QUERY_SUM)
    q_c = int(AdditionToken.QUERY_CARRY)

    prefix_ids = (
        bos,
        *alphabet,
        sep,
        idx,
        ord("0"),
        ord("7"),
        idx,
        ord("1"),
        ord("8"),
        idx,
        ord("2"),
        ord("9"),
        sep,
        idx,
        ord("0"),
        ord("5"),
        idx,
        ord("1"),
        ord("2"),
        sep,
    )
    p_len = len(prefix_ids)

    # 1. sum_first, use_query_tokens=False:
    # [IDX] 0 2 1  [IDX] 1 1 1  [IDX] 2 0 1  [IDX] 3 1 0  [EOS]
    sf_noq = build_addressed_ar_labelled_example(
        alphabet, a, b, step_order=StepOrder.SUM_FIRST, use_query_tokens=False
    )
    expected_sf_trace = (
        idx,
        ord("0"),
        ord("2"),
        ord("1"),
        idx,
        ord("1"),
        ord("1"),
        ord("1"),
        idx,
        ord("2"),
        ord("0"),
        ord("1"),
        idx,
        ord("3"),
        ord("1"),
        ord("0"),
    )
    assert sf_noq.example.input_ids == (*prefix_ids, *expected_sf_trace)
    assert sf_noq.example.token_type_ids is None
    assert sf_noq.example.position_ids is None
    assert sf_noq.labels == (IGNORE_INDEX,) * (p_len - 1) + (*expected_sf_trace, eos)

    # 2. carry_first, use_query_tokens=False:
    # [IDX] 0 1 2  [IDX] 1 1 1  [IDX] 2 1 0  [IDX] 3 0 1  [EOS]
    cf_noq = build_addressed_ar_labelled_example(
        alphabet, a, b, step_order=StepOrder.CARRY_FIRST, use_query_tokens=False
    )
    expected_cf_trace = (
        idx,
        ord("0"),
        ord("1"),
        ord("2"),
        idx,
        ord("1"),
        ord("1"),
        ord("1"),
        idx,
        ord("2"),
        ord("1"),
        ord("0"),
        idx,
        ord("3"),
        ord("0"),
        ord("1"),
    )
    assert cf_noq.example.input_ids == (*prefix_ids, *expected_cf_trace)
    assert cf_noq.example.token_type_ids is None
    assert cf_noq.example.position_ids is None
    assert cf_noq.labels == (IGNORE_INDEX,) * (p_len - 1) + (*expected_cf_trace, eos)

    # 3. sum_first, use_query_tokens=True
    sf_q = build_addressed_ar_labelled_example(
        alphabet, a, b, step_order=StepOrder.SUM_FIRST, use_query_tokens=True
    )
    expected_sf_q_trace = (
        idx,
        ord("0"),
        q_s,
        ord("2"),
        q_c,
        ord("1"),
        idx,
        ord("1"),
        q_s,
        ord("1"),
        q_c,
        ord("1"),
        idx,
        ord("2"),
        q_s,
        ord("0"),
        q_c,
        ord("1"),
        idx,
        ord("3"),
        q_s,
        ord("1"),
        q_c,
        ord("0"),
    )
    assert sf_q.example.input_ids == (*prefix_ids, *expected_sf_q_trace)
    assert sf_q.labels == (IGNORE_INDEX,) * (p_len - 1) + (*expected_sf_q_trace, eos)

    # 4. carry_first, use_query_tokens=True
    cf_q = build_addressed_ar_labelled_example(
        alphabet, a, b, step_order=StepOrder.CARRY_FIRST, use_query_tokens=True
    )
    expected_cf_q_trace = (
        idx,
        ord("0"),
        q_c,
        ord("1"),
        q_s,
        ord("2"),
        idx,
        ord("1"),
        q_c,
        ord("1"),
        q_s,
        ord("1"),
        idx,
        ord("2"),
        q_c,
        ord("1"),
        q_s,
        ord("0"),
        idx,
        ord("3"),
        q_c,
        ord("0"),
        q_s,
        ord("1"),
    )
    assert cf_q.example.input_ids == (*prefix_ids, *expected_cf_q_trace)
    assert cf_q.labels == (IGNORE_INDEX,) * (p_len - 1) + (*expected_cf_q_trace, eos)

    # Verify rollout's incremental prefixes match slices of the full teacher-forced Example!
    steps = reference_add(alphabet, a, b)
    for order in StepOrder:
        for use_q in (False, True):
            full = build_addressed_ar_labelled_example(
                alphabet, a, b, steps=steps, step_order=order, use_query_tokens=use_q
            )
            trace = build_addressed_ar_trace_tokens(
                steps, alphabet, step_order=order, use_query_tokens=use_q
            )
            for t_len in range(len(trace) + 1):
                partial = build_addressed_ar_example(alphabet, a, b, trace[:t_len])
                end = p_len + t_len
                assert partial.input_ids == full.example.input_ids[:end]
                assert partial.token_type_ids is None
                assert partial.position_ids is None


def test_addressed_ar_spec_example_2_zero_preamble_and_multidigit_addresses():
    """Verify `spec/variants/addressed_ar.md` §2 Example 2, `include_alphabet=False`, and multi-digit `addr(k)`."""
    alphabet = b"q#7"
    a = b"7#"
    b = b"#"
    idx = int(AdditionToken.IDX)
    eos = int(SpecialToken.EOS)

    sf = build_addressed_ar_labelled_example(
        alphabet, a, b, step_order=StepOrder.SUM_FIRST
    )
    assert sf.labels[-9:] == (
        idx,
        ord("q"),
        ord("q"),
        ord("#"),
        idx,
        ord("#"),
        ord("7"),
        ord("q"),
        eos,
    )

    cf = build_addressed_ar_labelled_example(
        alphabet, a, b, step_order=StepOrder.CARRY_FIRST
    )
    assert cf.labels[-9:] == (
        idx,
        ord("q"),
        ord("#"),
        ord("q"),
        idx,
        ord("#"),
        ord("q"),
        ord("7"),
        eos,
    )

    # Zero-preamble requires L_a, L_b >= B.
    with pytest.raises(ValueError, match="Zero-preamble mode"):
        build_addressed_ar_example(alphabet, a, b, include_alphabet=False)

    # Multi-digit base-2 column addresses (`k = 2 -> [a, b]`, `k = 3 -> [b, b]`) with zero-preamble:
    bin_alpha = b"ab"
    bin_a = b"bba"  # 3
    bin_b = b"bab"  # 5 -> sum = 8 (4 steps: k = 0..3)
    bin_steps = reference_add(bin_alpha, bin_a, bin_b)
    assert len(bin_steps) == 4
    full_bin = build_addressed_ar_labelled_example(
        bin_alpha,
        bin_a,
        bin_b,
        steps=bin_steps,
        step_order=StepOrder.CARRY_FIRST,
        use_query_tokens=True,
        include_alphabet=False,
    )
    assert full_bin.example.token_type_ids is None
    assert full_bin.example.position_ids is None

    bin_trace = build_addressed_ar_trace_tokens(
        bin_steps,
        bin_alpha,
        step_order=StepOrder.CARRY_FIRST,
        use_query_tokens=True,
    )
    bin_prefix_len = len(full_bin.example) - len(bin_trace)
    for t_len in range(len(bin_trace) + 1):
        partial = build_addressed_ar_example(
            bin_alpha,
            bin_a,
            bin_b,
            bin_trace[:t_len],
            include_alphabet=False,
        )
        end = bin_prefix_len + t_len
        assert partial.input_ids == full_bin.example.input_ids[:end]
        assert partial.token_type_ids is None
        assert partial.position_ids is None

    ex_nope = build_addressed_ar_example(alphabet, a, b, (idx, ord("q")))
    assert ex_nope.token_type_ids is None
    assert ex_nope.position_ids is None


def test_addition_addressed_ar_dataset_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    with pytest.raises(ValueError, match="include_alphabet=False"):
        AdditionAddressedArDataset(bases=(4,), max_length=3, include_alphabet=False)

    ds = AdditionAddressedArDataset(
        bases=(3,),
        min_length=1,
        max_length=4,
        step_order=StepOrder.CARRY_FIRST,
        use_query_tokens=True,
        include_alphabet=False,
        seed=11,
    )
    first_prob = next(
        iter_problems(
            bases=(3,), min_length=1, max_length=4, include_alphabet=False, seed=11
        )
    )
    expected = build_addressed_ar_labelled_example(
        first_prob.alphabet,
        first_prob.a,
        first_prob.b,
        step_order=StepOrder.CARRY_FIRST,
        use_query_tokens=True,
        include_alphabet=False,
    )
    assert next(iter(ds)) == expected

    dump_path = tmp_path / "addressed_ar_dump.jsonl"
    addressed_ar_dataset_main(
        [
            "--bases",
            "2",
            "3",
            "--min-length",
            "1",
            "--max-length",
            "4",
            "--step-order",
            "carry_first",
            "--use-query-tokens",
            "--no-include-alphabet",
            "--num-examples",
            "3",
            "--out",
            str(dump_path),
            "--print",
        ]
    )
    assert len(dump_path.read_text().splitlines()) == 3
    out = capsys.readouterr().out
    assert "Example 0:" in out


def test_rollout_and_parse_addressed_ar_trace():
    alphabet = b"ab"  # base 2: a=0, b=1
    a = b"bb"  # 3
    b = b"b"  # 1 -> sum = 4 = [a, a, b] (3 steps: k = 0, 1, 2; addr(2) = ('a', 'b'))
    steps = reference_add(alphabet, a, b)
    eos = int(SpecialToken.EOS)
    idx = int(AdditionToken.IDX)

    gold_trace = build_addressed_ar_trace_tokens(
        steps, alphabet, step_order=StepOrder.CARRY_FIRST, use_query_tokens=True
    )
    scripted = [*gold_trace, eos, ord("a")]
    model = _ScriptedRolloutAddressedArModel(scripted)
    emitted = rollout_addressed_ar(
        model,  # ty: ignore[invalid-argument-type]
        alphabet,
        a,
        b,
        step_order=StepOrder.CARRY_FIRST,
        use_query_tokens=True,
    )
    assert model.training is False
    assert emitted == [*gold_trace, eos]

    parsed, well_formed = parse_addressed_ar_trace(
        emitted, step_order=StepOrder.CARRY_FIRST, use_query_tokens=True
    )
    assert well_formed is True
    assert parsed == [
        AddressedTraceStep(
            address=encode_address(k, alphabet),
            sum_digit=st.sum_digit,
            carry_out=st.carry_out,
        )
        for k, st in enumerate(steps)
    ]

    # Premature EOS stops immediately and parses as malformed.
    early = _ScriptedRolloutAddressedArModel([eos, ord("a")])
    assert rollout_addressed_ar(early, alphabet, a, b) == [eos]  # ty: ignore[invalid-argument-type]
    assert parse_addressed_ar_trace([eos]) == ([], False)

    # Missing leading IDX or wrong query token or truncated segment parses as malformed.
    assert parse_addressed_ar_trace([ord("a"), ord("b"), eos]) == ([], False)
    assert parse_addressed_ar_trace([idx, ord("a"), eos]) == ([], False)
    assert parse_addressed_ar_trace(
        [
            idx,
            ord("a"),
            int(AdditionToken.QUERY_SUM),
            ord("a"),
            int(AdditionToken.QUERY_SUM),  # expected QUERY_CARRY
            ord("b"),
            eos,
        ],
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=True,
    ) == ([], False)

    # Control / special tokens inside address or value slots parse as malformed.
    assert parse_addressed_ar_trace(
        [
            idx,
            int(SpecialToken.SEP),
            int(SpecialToken.PAD),
            int(SpecialToken.BOS),
            eos,
        ]
    ) == ([], False)
    assert parse_addressed_ar_trace(
        [idx, ord("a"), ord("a"), int(AdditionToken.QUERY_FLAG), eos]
    ) == ([], False)
    assert parse_addressed_ar_trace(
        [
            idx,
            int(AdditionToken.QUERY_SUM),
            int(AdditionToken.QUERY_SUM),
            ord("a"),
            int(AdditionToken.QUERY_CARRY),
            ord("b"),
            eos,
        ],
        use_query_tokens=True,
    ) == ([], False)

    # Length cap when EOS is never emitted: for `max_columns = 3` in base 2 (`addr` lengths 1, 1, 2)
    # and `use_query_tokens=False` (`body_len = 2`), `max_tokens = (4 + 4 + 5) + 1 == 14`.
    never_noq = _ScriptedRolloutAddressedArModel([ord("a")] * 20)
    capped = rollout_addressed_ar(
        never_noq,  # ty: ignore[invalid-argument-type]
        alphabet,
        a,
        b,
        use_query_tokens=False,
    )
    assert len(capped) == 14
    assert parse_addressed_ar_trace(capped)[1] is False


@pytest.mark.parametrize("step_order", list(StepOrder))
@pytest.mark.parametrize("use_query_tokens", [False, True])
@pytest.mark.parametrize("include_alphabet", [True, False])
def test_evaluate_addressed_ar_all_modes_and_batch_size_invariance(
    step_order: StepOrder, use_query_tokens: bool, include_alphabet: bool
):
    problems = list(
        itertools.islice(
            iter_problems(
                bases=(2, 4),
                min_length=1,
                max_length=5,
                p_prior=1.0,
                include_alphabet=include_alphabet,
                seed=5,
            ),
            2,
        )
    )
    s0 = reference_add(problems[0].alphabet, problems[0].a, problems[0].b)
    s1 = reference_add(problems[1].alphabet, problems[1].a, problems[1].b)
    eos = int(SpecialToken.EOS)

    t0 = [
        *build_addressed_ar_trace_tokens(
            s0,
            problems[0].alphabet,
            step_order=step_order,
            use_query_tokens=use_query_tokens,
        ),
        eos,
    ]
    t1 = [
        *build_addressed_ar_trace_tokens(
            s1,
            problems[1].alphabet,
            step_order=step_order,
            use_query_tokens=use_query_tokens,
        ),
        eos,
    ]
    wrong_digit = (
        problems[1].alphabet[0]
        if s1[0].sum_digit != problems[1].alphabet[0]
        else problems[1].alphabet[1]
    )
    body_sum_offset = (
        (1 if step_order == StepOrder.SUM_FIRST else 3)
        if use_query_tokens
        else (0 if step_order == StepOrder.SUM_FIRST else 1)
    )
    t1[2 + body_sum_offset] = wrong_digit

    model = _ScriptedEvalAddressedArModel(
        problems, [t0, t1], include_alphabet=include_alphabet
    )
    m_b1 = evaluate_addressed_ar(
        model,  # ty: ignore[invalid-argument-type]
        problems,
        num_problems=2,
        batch_size=1,
        step_order=step_order,
        use_query_tokens=use_query_tokens,
        include_alphabet=include_alphabet,
    )
    m_b5 = evaluate_addressed_ar(
        model,  # ty: ignore[invalid-argument-type]
        problems,
        num_problems=2,
        batch_size=5,
        step_order=step_order,
        use_query_tokens=use_query_tokens,
        include_alphabet=include_alphabet,
    )
    assert m_b1 == m_b5
    assert m_b1.exact_match == pytest.approx(0.5)
    assert m_b1.halt_accuracy == pytest.approx(1.0)
    assert m_b1.address_accuracy == pytest.approx(1.0)
    total_steps = len(s0) + len(s1)
    assert m_b1.step_accuracy == pytest.approx((total_steps - 1) / total_steps)
    assert m_b1.oracle_step_accuracy == pytest.approx((total_steps - 1) / total_steps)


def test_evaluate_addressed_ar_address_idx_eos_and_step_order_taxonomy():
    prob = AdditionProblem(alphabet=tuple(b"q#7"), a=tuple(b"7"), b=tuple(b"#"))
    steps = reference_add(prob.alphabet, prob.a, prob.b)
    assert len(steps) == 2
    idx = int(AdditionToken.IDX)
    eos = int(SpecialToken.EOS)

    gold_noq = [
        *build_addressed_ar_trace_tokens(
            steps, prob.alphabet, step_order=StepOrder.SUM_FIRST, use_query_tokens=False
        ),
        eos,
    ]

    bad_addr = list(gold_noq)
    bad_addr[1] = ord("#")
    m_addr = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob], [bad_addr]),  # ty: ignore[invalid-argument-type]
        [prob],
        num_problems=1,
    )
    assert m_addr.exact_match == 0.0
    assert m_addr.address_accuracy == pytest.approx(0.5)
    assert m_addr.step_accuracy == pytest.approx(0.5)
    assert m_addr.oracle_step_accuracy == pytest.approx(0.5)
    assert m_addr.halt_accuracy == 1.0
    assert m_addr.syntax_malformation == 1.0

    bad_init_idx = list(gold_noq)
    bad_init_idx[0] = ord("q")
    m_init = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob], [bad_init_idx]),  # ty: ignore[invalid-argument-type]
        [prob],
        num_problems=1,
    )
    assert m_init.exact_match == 0.0
    assert m_init.address_accuracy == pytest.approx(0.5)
    assert m_init.step_accuracy == pytest.approx(0.5)
    assert m_init.halt_accuracy == 0.0
    assert m_init.syntax_malformation == 1.0

    # 1-column problem (`q + # = #`) missing initial `[IDX]` also scores `halt_accuracy == 0.0`.
    prob_1col = AdditionProblem(alphabet=tuple(b"q#7"), a=tuple(b"q"), b=tuple(b"#"))
    steps_1col = reference_add(prob_1col.alphabet, prob_1col.a, prob_1col.b)
    assert len(steps_1col) == 1
    bad_1col_idx = [
        ord("q"),
        *build_addressed_ar_trace_tokens(
            steps_1col,
            prob_1col.alphabet,
            step_order=StepOrder.SUM_FIRST,
            use_query_tokens=False,
        )[1:],
        eos,
    ]
    m_init_1col = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob_1col], [bad_1col_idx]),  # ty: ignore[invalid-argument-type]
        [prob_1col],
        num_problems=1,
    )
    assert m_init_1col.halt_accuracy == 0.0
    assert m_init_1col.syntax_malformation == 1.0

    bad_cont_idx = list(gold_noq)
    bad_cont_idx[4] = ord("q")
    m_cont = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob], [bad_cont_idx]),  # ty: ignore[invalid-argument-type]
        [prob],
        num_problems=1,
    )
    assert m_cont.exact_match == 0.0
    assert m_cont.address_accuracy == 0.0
    assert m_cont.step_accuracy == 0.0
    assert m_cont.halt_accuracy == 0.0
    assert m_cont.syntax_malformation == 1.0

    premature = list(gold_noq)
    premature[2] = eos
    m_prem = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob], [premature]),  # ty: ignore[invalid-argument-type]
        [prob],
        num_problems=1,
    )
    assert m_prem.address_accuracy == pytest.approx(0.5)
    assert m_prem.step_accuracy == 0.0
    assert m_prem.halt_accuracy == 0.0
    assert m_prem.out_of_alphabet == 1.0

    missing_eos = list(gold_noq)
    missing_eos[-1] = idx
    m_miss = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob], [missing_eos]),  # ty: ignore[invalid-argument-type]
        [prob],
        num_problems=1,
    )
    assert m_miss.exact_match == 0.0
    assert m_miss.address_accuracy == 1.0
    assert m_miss.step_accuracy == 1.0
    assert m_miss.halt_accuracy == 0.0
    assert m_miss.syntax_malformation == 1.0

    wrong_in_alpha = ord("7")
    out_of_alpha = 255
    for order, expected_proc, expected_ooa in (
        (StepOrder.SUM_FIRST, 1.0, 0.0),
        (StepOrder.CARRY_FIRST, 0.0, 1.0),
    ):
        seq = [
            idx,
            ord("q"),
            *pack_step_order(wrong_in_alpha, out_of_alpha, order),
            idx,
            ord("#"),
            *pack_step_order(steps[1].sum_digit, steps[1].carry_out, order),
            eos,
        ]
        m_ord = evaluate_addressed_ar(
            _ScriptedEvalAddressedArModel([prob], [seq]),  # ty: ignore[invalid-argument-type]
            [prob],
            num_problems=1,
            step_order=order,
        )
        assert m_ord.procedural_error == expected_proc
        assert m_ord.out_of_alphabet == expected_ooa

    # Wrong-width address on a non-final segment (`k = 2` followed by `[IDX]` on a
    # 4-step binary problem `111_2 + 100_2 = 1011_2`) and on a final segment where
    # the wrong 1-bit address (`'1'`) + `sum_2` (`'1'`) does not spell `addr(2) = b"01"`.
    bin_4step = AdditionProblem(alphabet=tuple(b"01"), a=tuple(b"111"), b=tuple(b"001"))
    steps_4 = reference_add(bin_4step.alphabet, bin_4step.a, bin_4step.b)
    assert len(steps_4) == 4
    wrong_width_nonfinal = [
        idx,
        ord("0"),
        steps_4[0].sum_digit,
        steps_4[0].carry_out,
        idx,
        ord("1"),
        steps_4[1].sum_digit,
        steps_4[1].carry_out,
        idx,
        ord("0"),  # 1-bit address instead of `b"01"`, followed by `[IDX]`
        steps_4[2].sum_digit,
        steps_4[2].carry_out,
        idx,
        ord("1"),
        ord("1"),
        steps_4[3].sum_digit,
        steps_4[3].carry_out,
        eos,
    ]
    m_width_mid = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([bin_4step], [wrong_width_nonfinal]),  # ty: ignore[invalid-argument-type]
        [bin_4step],
        num_problems=1,
    )
    assert m_width_mid.exact_match == 0.0
    assert m_width_mid.address_accuracy == pytest.approx(0.75)
    assert m_width_mid.step_accuracy == pytest.approx(0.75)
    assert m_width_mid.halt_accuracy == 1.0
    assert m_width_mid.syntax_malformation == 1.0

    bin_prob = AdditionProblem(alphabet=tuple(b"01"), a=tuple(b"101"), b=tuple(b"010"))
    bin_steps = reference_add(bin_prob.alphabet, bin_prob.a, bin_prob.b)
    wrong_width_final = [
        idx,
        ord("0"),
        bin_steps[0].sum_digit,
        bin_steps[0].carry_out,
        idx,
        ord("1"),
        bin_steps[1].sum_digit,
        bin_steps[1].carry_out,
        idx,
        ord("1"),  # 1-bit `'1'` (`('1', sum_2='1') != addr(2) = ('0', '1')`)
        bin_steps[2].sum_digit,
        bin_steps[2].carry_out,
        eos,
    ]
    m_width = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([bin_prob], [wrong_width_final]),  # ty: ignore[invalid-argument-type]
        [bin_prob],
        num_problems=1,
    )
    assert m_width.exact_match == 0.0
    assert m_width.address_accuracy == pytest.approx(2 / 3)
    assert m_width.step_accuracy == pytest.approx(2 / 3)
    assert m_width.halt_accuracy == 1.0
    assert m_width.syntax_malformation == 1.0

    # Causal-LM prefix collision at `k = 2` (`addr(2) = b"01"`): `[IDX, '0', '1', '0', EOS]`
    # starts with `[IDX] + addr(2)` and stops 1 token early (`o_2 = '0' != '1'`, missing `c_3`).
    prefix_collision = [*wrong_width_final[:-4], ord("0"), ord("1"), ord("0"), eos]
    m_coll = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([bin_prob], [prefix_collision]),  # ty: ignore[invalid-argument-type]
        [bin_prob],
        num_problems=1,
    )
    assert m_coll.exact_match == 0.0
    assert m_coll.address_accuracy == 1.0
    assert m_coll.halt_accuracy == 0.0
    assert m_coll.procedural_error == 1.0


def test_evaluate_addressed_ar_prior_intrusion_on_canonical_address_and_arithmetic():
    """Canonical `[IDX] '0'` addressing and canonical arithmetic on `permuted` both score `PRIOR_INTRUSION`."""
    idx = int(AdditionToken.IDX)
    eos = int(SpecialToken.EOS)
    q_s = int(AdditionToken.QUERY_SUM)
    q_c = int(AdditionToken.QUERY_CARRY)

    # Base-10 derangement: permuted `'3' + '4'` -> o_0='1', c_1='7', addr(0)='7'.
    # Canonical `'3' + '4'` -> o_0='7', c_1='0', addr(0)='0'.
    prob = AdditionProblem(alphabet=tuple(b"7309418265"), a=tuple(b"3"), b=tuple(b"4"))

    # 1. Full canonical trace (`[IDX] '0' '7' '0' [EOS]`): fails `address_ok` solely
    #    because of canonical address `'0'` -> `PRIOR_INTRUSION` (not `SYNTAX_MALFORMATION`),
    #    while `address_accuracy` and `step_accuracy` remain 0.0.
    canon_noq = [idx, ord("0"), ord("7"), ord("0"), eos]
    m_canon_noq = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob], [canon_noq]),  # ty: ignore[invalid-argument-type]
        [prob],
        num_problems=1,
        use_query_tokens=False,
    )
    assert m_canon_noq.exact_match == 0.0
    assert m_canon_noq.address_accuracy == 0.0
    assert m_canon_noq.step_accuracy == 0.0
    assert m_canon_noq.prior_intrusion == 1.0
    assert m_canon_noq.syntax_malformation == 0.0

    # 2. Same with `use_query_tokens=True` (`[IDX] '0' [S] '7' [C] '0' [EOS]`) -> `PRIOR_INTRUSION`.
    canon_q = [idx, ord("0"), q_s, ord("7"), q_c, ord("0"), eos]
    m_canon_q = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob], [canon_q]),  # ty: ignore[invalid-argument-type]
        [prob],
        num_problems=1,
        use_query_tokens=True,
    )
    assert m_canon_q.address_accuracy == 0.0
    assert m_canon_q.prior_intrusion == 1.0
    assert m_canon_q.syntax_malformation == 0.0

    # 3. Canonical address + swapped query tokens (`[IDX] '0' [C] '7' [S] '0' [EOS]`):
    #    query tokens are also malformed -> `SYNTAX_MALFORMATION`.
    bad_queries_q = [idx, ord("0"), q_c, ord("7"), q_s, ord("0"), eos]
    m_bad_q = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob], [bad_queries_q]),  # ty: ignore[invalid-argument-type]
        [prob],
        num_problems=1,
        use_query_tokens=True,
    )
    assert m_bad_q.syntax_malformation == 1.0
    assert m_bad_q.prior_intrusion == 0.0

    # 4. Non-canonical wrong address (`[IDX] '5' '1' '7' [EOS]`) -> `SYNTAX_MALFORMATION`.
    wrong_addr = [idx, ord("5"), ord("1"), ord("7"), eos]
    m_wrong_addr = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob], [wrong_addr]),  # ty: ignore[invalid-argument-type]
        [prob],
        num_problems=1,
    )
    assert m_wrong_addr.syntax_malformation == 1.0
    assert m_wrong_addr.prior_intrusion == 0.0

    # 5. Right permuted address `[IDX] '7'`, canonical arithmetic sum `'7'` -> `PRIOR_INTRUSION`.
    perm_addr_canon_val = [idx, ord("7"), ord("7"), ord("0"), eos]
    m_perm_addr = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob], [perm_addr_canon_val]),  # ty: ignore[invalid-argument-type]
        [prob],
        num_problems=1,
    )
    assert m_perm_addr.address_accuracy == 1.0
    assert m_perm_addr.prior_intrusion == 1.0
    assert m_perm_addr.procedural_error == 0.0

    # 6. Multi-digit canonical address at `k = 3` in base 3 (`alphabet = b"120"`):
    #    canonical `addr(3) = ('0', '1')` vs permuted `addr(3) = ('1', '2')`.
    prob_b3 = AdditionProblem(alphabet=tuple(b"120"), a=tuple(b"000"), b=tuple(b"000"))
    steps_b3 = reference_add(prob_b3.alphabet, prob_b3.a, prob_b3.b)
    assert len(steps_b3) == 4  # 222_3 + 222_3 = 1221_3 (4 steps: k = 0, 1, 2, 3)
    k0_to_2 = list(
        build_addressed_ar_trace_tokens(
            steps_b3[:3], prob_b3.alphabet, use_query_tokens=False
        )
    )
    canon_k3 = [
        *k0_to_2,
        idx,
        ord("0"),
        ord("1"),  # canonical base-3 addr(3)
        steps_b3[3].sum_digit,
        steps_b3[3].carry_out,
        eos,
    ]
    m_b3 = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob_b3], [canon_k3]),  # ty: ignore[invalid-argument-type]
        [prob_b3],
        num_problems=1,
    )
    assert m_b3.address_accuracy == pytest.approx(0.75)
    assert m_b3.prior_intrusion == 1.0
    assert m_b3.syntax_malformation == 0.0


def test_evaluate_addressed_ar_multidigit_premature_body_eos():
    """Verify multi-digit (`k >= B`) mid-body `[EOS]` handling across triggers 1–3 and query modes."""
    idx = int(AdditionToken.IDX)
    eos = int(SpecialToken.EOS)
    q_s = int(AdditionToken.QUERY_SUM)
    q_c = int(AdditionToken.QUERY_CARRY)

    # Triggers 1 & 2: `b"111" + b"1"` (`4` steps `k = 0..3`, `addr(3) = b"11"`).
    prob4 = AdditionProblem(alphabet=tuple(b"01"), a=tuple(b"111"), b=tuple(b"1"))
    steps4 = reference_add(prob4.alphabet, prob4.a, prob4.b)
    assert len(steps4) == 4

    # Trigger 1 (`use_query_tokens=False`): `[IDX, '1', '1', o_3, EOS]` (missing `c_4`).
    prefix_0_to_2_noq = list(
        build_addressed_ar_trace_tokens(
            steps4[:3], prob4.alphabet, use_query_tokens=False
        )
    )
    trig1 = [*prefix_0_to_2_noq, idx, ord("1"), ord("1"), steps4[3].sum_digit, eos]
    m1 = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob4], [trig1]),  # ty: ignore[invalid-argument-type]
        [prob4],
        num_problems=1,
        use_query_tokens=False,
    )
    assert m1.exact_match == 0.0
    assert m1.halt_accuracy == 0.0
    assert m1.address_accuracy == 1.0
    assert m1.digit_accuracy == 1.0
    assert m1.step_accuracy == pytest.approx(0.75)
    assert m1.out_of_alphabet == 1.0
    assert m1.syntax_malformation == 0.0

    # Trigger 2 (`use_query_tokens=True`): `[IDX, '1', '1', [S], o_3, [C], EOS]` (missing `c_4`).
    prefix_0_to_2_q = list(
        build_addressed_ar_trace_tokens(
            steps4[:3], prob4.alphabet, use_query_tokens=True
        )
    )
    trig2 = [
        *prefix_0_to_2_q,
        idx,
        ord("1"),
        ord("1"),
        q_s,
        steps4[3].sum_digit,
        q_c,
        eos,
    ]
    m2 = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob4], [trig2]),  # ty: ignore[invalid-argument-type]
        [prob4],
        num_problems=1,
        use_query_tokens=True,
    )
    assert m2.exact_match == 0.0
    assert m2.halt_accuracy == 0.0
    assert m2.address_accuracy == 1.0
    assert m2.digit_accuracy == 1.0
    assert m2.step_accuracy == pytest.approx(0.75)
    assert m2.out_of_alphabet == 1.0
    assert m2.syntax_malformation == 0.0

    # Wrong multi-digit address + mid-body `[EOS]` under `use_query_tokens=True`:
    # `[IDX, '0', '1', [S], o_3, [C], EOS]` must still report `halt_accuracy == 0.0`.
    wrong_addr_trunc_q = [
        *prefix_0_to_2_q,
        idx,
        ord("0"),
        ord("1"),
        q_s,
        steps4[3].sum_digit,
        q_c,
        eos,
    ]
    m_wrong_trunc = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob4], [wrong_addr_trunc_q]),  # ty: ignore[invalid-argument-type]
        [prob4],
        num_problems=1,
        use_query_tokens=True,
    )
    assert m_wrong_trunc.exact_match == 0.0
    assert m_wrong_trunc.halt_accuracy == 0.0
    assert m_wrong_trunc.address_accuracy == pytest.approx(0.75)
    assert m_wrong_trunc.digit_accuracy == pytest.approx(0.75)
    assert m_wrong_trunc.syntax_malformation == 1.0

    # Swapped query tokens in a full 4-token body (`[IDX, '1', '1', [C], o_3, [S], c_4, EOS]`)
    # still count as a full segment (`halt_accuracy == 1.0`, `address_accuracy == 1.0`).
    swapped_queries_full = [
        *prefix_0_to_2_q,
        idx,
        ord("1"),
        ord("1"),
        q_c,
        steps4[3].sum_digit,
        q_s,
        steps4[3].carry_out,
        eos,
    ]
    m_swapped = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob4], [swapped_queries_full]),  # ty: ignore[invalid-argument-type]
        [prob4],
        num_problems=1,
        use_query_tokens=True,
    )
    assert m_swapped.exact_match == 0.0
    assert m_swapped.halt_accuracy == 1.0
    assert m_swapped.address_accuracy == 1.0
    assert m_swapped.syntax_malformation == 1.0

    # Trigger 3 (`b"1111" + b"1"`, `5` steps `k = 0..4`, `addr(4) = b"001"`, zero body tokens):
    # `[IDX, '0', '0', '1', EOS]` must report `halt_accuracy == 0.0` and `address_accuracy == 1.0`.
    prob5 = AdditionProblem(alphabet=tuple(b"01"), a=tuple(b"1111"), b=tuple(b"1"))
    steps5 = reference_add(prob5.alphabet, prob5.a, prob5.b)
    assert len(steps5) == 5
    prefix_0_to_3_noq = list(
        build_addressed_ar_trace_tokens(
            steps5[:4], prob5.alphabet, use_query_tokens=False
        )
    )
    trig3 = [*prefix_0_to_3_noq, idx, ord("0"), ord("0"), ord("1"), eos]
    m3 = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob5], [trig3]),  # ty: ignore[invalid-argument-type]
        [prob5],
        num_problems=1,
        use_query_tokens=False,
    )
    assert m3.exact_match == 0.0
    assert m3.halt_accuracy == 0.0
    assert m3.address_accuracy == 1.0
    assert m3.digit_accuracy == pytest.approx(0.80)
    assert m3.step_accuracy == pytest.approx(0.80)
    assert m3.out_of_alphabet == 1.0
    assert m3.syntax_malformation == 0.0


def test_parse_addressed_ar_rollout_corrupted_q0_valid_q1_final_block():
    """Corrupted `Q_0` with valid `Q_1` in a full final block keeps valid address, halt, and values."""
    from experiments.addition.variants.addressed_ar.evaluation import (
        _parse_addressed_ar_rollout,
    )

    idx = int(AdditionToken.IDX)
    eos = int(SpecialToken.EOS)
    q_s = int(AdditionToken.QUERY_SUM)
    q_c = int(AdditionToken.QUERY_CARRY)

    # Multi-digit final address (`k = 3`, `addr(3) = b"11"` in base 2):
    # `[IDX] + addr(3) + [wrong_q0, v_0, QUERY_CARRY, v_1, EOS]`.
    prob4 = AdditionProblem(alphabet=tuple(b"01"), a=tuple(b"111"), b=tuple(b"1"))
    steps4 = reference_add(prob4.alphabet, prob4.a, prob4.b)
    assert len(steps4) == 4
    prefix_0_to_2 = list(
        build_addressed_ar_trace_tokens(
            steps4[:3],
            prob4.alphabet,
            step_order=StepOrder.SUM_FIRST,
            use_query_tokens=True,
        )
    )
    v_0 = steps4[3].sum_digit
    v_1 = steps4[3].carry_out
    corrupted_q0_rollout = [
        *prefix_0_to_2,
        idx,
        ord("1"),
        ord("1"),
        ord("x"),  # corrupted Q_0 (non-query byte)
        v_0,
        q_c,  # valid Q_1
        v_1,
        eos,
    ]
    parsed = _parse_addressed_ar_rollout(
        corrupted_q0_rollout,
        prob4.alphabet,
        num_steps=len(steps4),
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=True,
    )
    assert len(parsed) == 4
    final_pred = parsed[-1]
    assert final_pred.address_ok is True
    assert final_pred.syntax_ok is False
    assert final_pred.halt_ok is True
    assert final_pred.sum_digit == v_0
    assert final_pred.carry_out == v_1

    m = evaluate_addressed_ar(
        _ScriptedEvalAddressedArModel([prob4], [corrupted_q0_rollout]),  # ty: ignore[invalid-argument-type]
        [prob4],
        num_problems=1,
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=True,
    )
    assert m.exact_match == 0.0
    assert m.address_accuracy == 1.0
    assert m.halt_accuracy == 1.0
    assert m.digit_accuracy == pytest.approx(0.75)
    assert m.step_accuracy == pytest.approx(0.75)
    assert m.syntax_malformation == 1.0

    # Same check under `CARRY_FIRST` (`Q_0 = QUERY_CARRY`, `Q_1 = QUERY_SUM`).
    prefix_cf = list(
        build_addressed_ar_trace_tokens(
            steps4[:3],
            prob4.alphabet,
            step_order=StepOrder.CARRY_FIRST,
            use_query_tokens=True,
        )
    )
    corrupted_q0_cf = [
        *prefix_cf,
        idx,
        ord("1"),
        ord("1"),
        ord("x"),
        v_1,  # carry_out first
        q_s,  # valid Q_1
        v_0,  # sum_digit second
        eos,
    ]
    parsed_cf = _parse_addressed_ar_rollout(
        corrupted_q0_cf,
        prob4.alphabet,
        num_steps=len(steps4),
        step_order=StepOrder.CARRY_FIRST,
        use_query_tokens=True,
    )
    assert parsed_cf[-1].address_ok is True
    assert parsed_cf[-1].syntax_ok is False
    assert parsed_cf[-1].halt_ok is True
    assert parsed_cf[-1].sum_digit == v_0
    assert parsed_cf[-1].carry_out == v_1

    # Genuinely truncated query body (`[IDX] + addr(3) + [Q_0, v_0, EOS]`) and
    # wrong-length addresses (`addr_short` / `addr_long`) still behave as expected.
    truncated_q = [*prefix_0_to_2, idx, ord("1"), ord("1"), q_s, v_0, eos]
    parsed_trunc = _parse_addressed_ar_rollout(
        truncated_q,
        prob4.alphabet,
        num_steps=len(steps4),
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=True,
    )
    assert parsed_trunc[-1].address_ok is True
    assert parsed_trunc[-1].syntax_ok is False
    assert parsed_trunc[-1].halt_ok is False
    assert parsed_trunc[-1].sum_digit == v_0
    assert parsed_trunc[-1].carry_out == eos

    short_addr_q = [*prefix_0_to_2, idx, ord("1"), q_s, v_0, q_c, v_1, eos]
    parsed_short = _parse_addressed_ar_rollout(
        short_addr_q,
        prob4.alphabet,
        num_steps=len(steps4),
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=True,
    )
    assert parsed_short[-1].address_ok is False
    assert parsed_short[-1].syntax_ok is False
    assert parsed_short[-1].halt_ok is True

    long_addr_q = [
        *prefix_0_to_2,
        idx,
        ord("1"),
        ord("1"),
        ord("0"),
        q_s,
        v_0,
        q_c,
        v_1,
        eos,
    ]
    parsed_long = _parse_addressed_ar_rollout(
        long_addr_q,
        prob4.alphabet,
        num_steps=len(steps4),
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=True,
    )
    assert parsed_long[-1].address_ok is False
    assert parsed_long[-1].syntax_ok is False
    assert parsed_long[-1].halt_ok is True

    # Over-long wrong address sharing `addr(3)` as prefix + genuinely truncated query body:
    long_addr_trunc_q = [
        *prefix_0_to_2,
        idx,
        ord("1"),
        ord("1"),
        ord("0"),
        q_s,
        v_0,
        q_c,
        eos,
    ]
    parsed_long_trunc = _parse_addressed_ar_rollout(
        long_addr_trunc_q,
        prob4.alphabet,
        num_steps=len(steps4),
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=True,
    )
    assert parsed_long_trunc[-1].address_ok is False
    assert parsed_long_trunc[-1].syntax_ok is False
    assert parsed_long_trunc[-1].halt_ok is False

    # Two extra address digits sharing `addr(3)` prefix + truncated `[Q_0, v_0, EOS]`:
    long_addr_trunc_q0 = [
        *prefix_0_to_2,
        idx,
        ord("1"),
        ord("1"),
        ord("0"),
        ord("1"),
        q_s,
        v_0,
        eos,
    ]
    parsed_long_trunc_q0 = _parse_addressed_ar_rollout(
        long_addr_trunc_q0,
        prob4.alphabet,
        num_steps=len(steps4),
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=True,
    )
    assert parsed_long_trunc_q0[-1].address_ok is False
    assert parsed_long_trunc_q0[-1].syntax_ok is False
    assert parsed_long_trunc_q0[-1].halt_ok is False


def test_evaluate_and_rollout_addressed_ar_with_real_transformer_and_validation():
    seed_everything(0)
    model = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=24,
    )
    problems = list(
        itertools.islice(
            iter_problems(
                bases=(2, 3),
                min_length=1,
                max_length=4,
                include_alphabet=False,
                seed=77,
            ),
            4,
        )
    )
    m_b1 = evaluate_addressed_ar(
        model,
        problems,
        num_problems=4,
        batch_size=1,
        step_order=StepOrder.CARRY_FIRST,
        use_query_tokens=True,
        include_alphabet=False,
    )
    m_b3 = evaluate_addressed_ar(
        model,
        problems,
        num_problems=4,
        batch_size=3,
        step_order=StepOrder.CARRY_FIRST,
        use_query_tokens=True,
        include_alphabet=False,
    )
    assert m_b1 == m_b3
    assert 0.0 <= m_b3.exact_match <= 1.0
    assert 0.0 <= m_b3.step_accuracy <= 1.0
    assert 0.0 <= m_b3.oracle_step_accuracy <= 1.0
    assert m_b3.address_accuracy is not None
    assert 0.0 <= m_b3.address_accuracy <= 1.0
    assert 0.0 <= m_b3.halt_accuracy <= 1.0

    # Verify KV-cached `evaluate_addressed_ar` rollout matches uncached `rollout_addressed_ar`.
    from experiments.addition.variants.addressed_ar.evaluation import (
        _rollout_addressed_ar_chunk,
    )

    max_tokens_all = [
        sum(
            1 + len(encode_address(k, p.alphabet)) + 4
            for k in range(max(len(p.a), len(p.b)) + 1)
        )
        + 1
        for p in problems
    ]
    cached_rollouts = _rollout_addressed_ar_chunk(
        model,
        problems,
        max_tokens_all,
        include_alphabet=False,
        device=model.device,
    )
    for prob, cached in zip(problems, cached_rollouts, strict=True):
        uncached = rollout_addressed_ar(
            model,
            prob.alphabet,
            prob.a,
            prob.b,
            step_order=StepOrder.CARRY_FIRST,
            use_query_tokens=True,
            include_alphabet=False,
        )
        assert cached == uncached

    with pytest.raises(ValueError, match="num_problems must be >= 1"):
        evaluate_addressed_ar(model, problems, num_problems=0)
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        evaluate_addressed_ar(model, problems, num_problems=1, batch_size=0)
    with pytest.raises(ValueError, match="exhausted early"):
        evaluate_addressed_ar(model, [], num_problems=1)

    cls_model = Transformer(
        head_type=HeadType.PARALLEL_CLASSIFICATION,
        num_classes=(VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE),
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=24,
    )
    with pytest.raises(ValueError, match="SubspaceLMHead"):
        evaluate_addressed_ar(
            cls_model,
            iter_problems(bases=(2,), min_length=1, max_length=1, seed=1),
            num_problems=1,
        )
    with pytest.raises(ValueError, match="SubspaceLMHead"):
        rollout_addressed_ar(cls_model, b"01", b"0", b"1")


def test_evaluate_addressed_ar_token_budget_subchunking_is_invariant(
    monkeypatch: pytest.MonkeyPatch,
):
    import experiments.addition.variants.addressed_ar.evaluation as eval_mod

    seed_everything(0)
    model = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=0,
    )
    problems = list(
        itertools.islice(
            iter_problems(bases=(2,), min_length=6, max_length=8, seed=3), 5
        )
    )
    baseline = evaluate_addressed_ar(model, problems, num_problems=5, batch_size=1)
    monkeypatch.setattr(eval_mod, "MAX_EVAL_CHUNK_TOKENS", 100)
    subchunked = evaluate_addressed_ar(model, problems, num_problems=5, batch_size=256)
    assert subchunked == baseline


def test_partially_trained_addressed_ar_transformer_exact_match_matches_rollout():
    from yessir.training import train

    seed_everything(7)
    model = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=3,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=16,
    )
    train(
        model,
        AdditionAddressedArDataset(
            bases=(2, 3),
            min_length=1,
            max_length=1,
            p_prior=1.0,
            step_order=StepOrder.CARRY_FIRST,
            seed=7,
        ),
        max_steps=90,
        batch_size=8,
        lr=8e-4,
    )
    problems = list(
        itertools.islice(
            iter_problems(
                bases=(2, 3), min_length=1, max_length=3, p_prior=1.0, seed=99
            ),
            30,
        )
    )
    # Ensure multi-digit column addresses (`k >= B`) are exercised during rollout.
    assert any(
        len(reference_add(p.alphabet, p.a, p.b)) > len(p.alphabet) for p in problems
    )
    metrics = evaluate_addressed_ar(
        model,
        problems,
        num_problems=30,
        batch_size=7,
        step_order=StepOrder.CARRY_FIRST,
    )
    assert 0.0 < metrics.exact_match < 1.0
    assert metrics == evaluate_addressed_ar(
        model,
        problems,
        num_problems=30,
        batch_size=1,
        step_order=StepOrder.CARRY_FIRST,
    )

    from experiments.addition.variants.addressed_ar.evaluation import (
        _rollout_addressed_ar_chunk,
    )

    rollout_matches = 0
    for start in range(0, len(problems), 7):
        chunk = problems[start : start + 7]
        max_tokens_chunk = [
            sum(
                1 + len(encode_address(k, p.alphabet)) + 2
                for k in range(max(len(p.a), len(p.b)) + 1)
            )
            + 1
            for p in chunk
        ]
        batched_rollouts = _rollout_addressed_ar_chunk(
            model,
            chunk,
            max_tokens_chunk,
            include_alphabet=True,
            device=model.device,
        )
        for p, batched in zip(chunk, batched_rollouts, strict=True):
            expected = [
                *build_addressed_ar_trace_tokens(
                    reference_add(p.alphabet, p.a, p.b),
                    p.alphabet,
                    step_order=StepOrder.CARRY_FIRST,
                ),
                int(SpecialToken.EOS),
            ]
            single_rollout = rollout_addressed_ar(
                model, p.alphabet, p.a, p.b, step_order=StepOrder.CARRY_FIRST
            )
            assert batched == single_rollout
            single_metrics = evaluate_addressed_ar(
                model,
                [p],
                num_problems=1,
                batch_size=1,
                step_order=StepOrder.CARRY_FIRST,
            )
            is_match = single_rollout == expected
            assert single_metrics.exact_match == (1.0 if is_match else 0.0)
            if is_match:
                rollout_matches += 1
    assert rollout_matches / len(problems) == pytest.approx(metrics.exact_match)


def test_addressed_ar_use_value_token_layouts_rollout_and_eval(tmp_path: Path):
    """Verify `use_value_token=True` (`[VAL]`) across prefix, trace, CLI, rollout, and evaluation."""
    from experiments.addition.config import AdditionAddressedArConfig

    assert AdditionAddressedArConfig().use_value_token is False
    assert AdditionAddressedArConfig(use_value_token=True).use_value_token is True

    alphabet = b"0123456789"
    a = b"789"
    b = b"52"
    bos = int(SpecialToken.BOS)
    sep = int(SpecialToken.SEP)
    eos = int(SpecialToken.EOS)
    idx = int(AdditionToken.IDX)
    val = int(AdditionToken.VAL)
    q_s = int(AdditionToken.QUERY_SUM)
    q_c = int(AdditionToken.QUERY_CARRY)

    expected_prefix = (
        bos,
        *alphabet,
        sep,
        idx,
        ord("0"),
        val,
        ord("7"),
        idx,
        ord("1"),
        val,
        ord("8"),
        idx,
        ord("2"),
        val,
        ord("9"),
        sep,
        idx,
        ord("0"),
        val,
        ord("5"),
        idx,
        ord("1"),
        val,
        ord("2"),
        sep,
    )
    p_len = len(expected_prefix)

    # 1. `use_query_tokens=False` inserts `[VAL]` in both operands and trace.
    sf_val = build_addressed_ar_labelled_example(
        alphabet,
        a,
        b,
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=False,
        use_value_token=True,
    )
    expected_sf_trace = (
        idx,
        ord("0"),
        val,
        ord("2"),
        ord("1"),
        idx,
        ord("1"),
        val,
        ord("1"),
        ord("1"),
        idx,
        ord("2"),
        val,
        ord("0"),
        ord("1"),
        idx,
        ord("3"),
        val,
        ord("1"),
        ord("0"),
    )
    assert sf_val.example.input_ids == (*expected_prefix, *expected_sf_trace)
    assert sf_val.labels == (IGNORE_INDEX,) * (p_len - 1) + (*expected_sf_trace, eos)

    # 2. `use_query_tokens=True` inserts `[VAL]` in operands, keeping `[S]`/`[C]` in trace (no redundant `[VAL]`).
    sf_q_val = build_addressed_ar_labelled_example(
        alphabet,
        a,
        b,
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=True,
        use_value_token=True,
    )
    expected_sf_q_trace = (
        idx,
        ord("0"),
        q_s,
        ord("2"),
        q_c,
        ord("1"),
        idx,
        ord("1"),
        q_s,
        ord("1"),
        q_c,
        ord("1"),
        idx,
        ord("2"),
        q_s,
        ord("0"),
        q_c,
        ord("1"),
        idx,
        ord("3"),
        q_s,
        ord("1"),
        q_c,
        ord("0"),
    )
    assert sf_q_val.example.input_ids == (*expected_prefix, *expected_sf_q_trace)
    assert sf_q_val.labels == (IGNORE_INDEX,) * (p_len - 1) + (
        *expected_sf_q_trace,
        eos,
    )

    # 3. `rollout_addressed_ar` + `parse_addressed_ar_trace` with `use_value_token=True`.
    steps = reference_add(alphabet, a, b)
    scripted = [*expected_sf_trace, eos]
    model = _ScriptedRolloutAddressedArModel(scripted)
    emitted = rollout_addressed_ar(
        model,  # ty: ignore[invalid-argument-type]
        alphabet,
        a,
        b,
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=False,
        use_value_token=True,
    )
    assert emitted == scripted
    assert model.seen_examples[0].input_ids == expected_prefix
    parsed, ok = parse_addressed_ar_trace(
        emitted,
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=False,
        use_value_token=True,
    )
    assert ok is True
    assert len(parsed) == len(steps)

    # Missing or misplaced `[VAL]` parses as malformed.
    bad_no_val = [idx, ord("0"), ord("2"), ord("1"), eos]
    assert parse_addressed_ar_trace(bad_no_val, use_value_token=True)[1] is False
    bad_wrong_delim = [idx, ord("0"), q_s, ord("2"), ord("1"), eos]
    assert parse_addressed_ar_trace(bad_wrong_delim, use_value_token=True)[1] is False

    # 4. Evaluation parser + oracle counts under `use_value_token=True` (exact, bad `[VAL]`, premature EOS).
    prob = AdditionProblem(alphabet=tuple(alphabet), a=tuple(a), b=tuple(b))
    from experiments.addition.variants.addressed_ar.evaluation import (
        _parse_addressed_ar_rollout,
    )

    good_preds = _parse_addressed_ar_rollout(
        scripted,
        prob.alphabet,
        num_steps=len(steps),
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=False,
        use_value_token=True,
    )
    assert all(p.syntax_ok and p.address_ok and p.halt_ok for p in good_preds)

    # Wrong delimiter in place of `[VAL]` marks `address_ok=True`, `syntax_ok=False`.
    corrupted_val = list(scripted)
    corrupted_val[2] = q_s
    bad_preds = _parse_addressed_ar_rollout(
        corrupted_val,
        prob.alphabet,
        num_steps=len(steps),
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=False,
        use_value_token=True,
    )
    assert bad_preds[0].address_ok is True
    assert bad_preds[0].syntax_ok is False

    # Premature `[EOS]` immediately after `[VAL]` -> `address_ok=True`, `syntax_ok=True`, `pred_o=EOS`.
    premature_after_val = [idx, ord("0"), val, eos]
    prem_preds = _parse_addressed_ar_rollout(
        premature_after_val,
        prob.alphabet,
        num_steps=len(steps),
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=False,
        use_value_token=True,
    )
    assert prem_preds[0].address_ok is True
    assert prem_preds[0].syntax_ok is True
    assert prem_preds[0].sum_digit == eos

    # Premature `[EOS]` immediately before `[VAL]` -> `address_ok=True`, `syntax_ok=False`.
    premature_before_val = [idx, ord("0"), eos]
    prem_before = _parse_addressed_ar_rollout(
        premature_before_val,
        prob.alphabet,
        num_steps=len(steps),
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=False,
        use_value_token=True,
    )
    assert prem_before[0].address_ok is True
    assert prem_before[0].syntax_ok is False

    # 5. KV-cached `Transformer` batch-size invariance with `use_value_token=True` (both query modes).
    seed_everything(13)
    tiny = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=0,
    )
    probs = list(
        itertools.islice(
            iter_problems(bases=(2, 4), min_length=2, max_length=4, seed=9), 4
        )
    )
    for use_q in (False, True):
        m1 = evaluate_addressed_ar(
            tiny,
            probs,
            num_problems=4,
            batch_size=1,
            use_query_tokens=use_q,
            use_value_token=True,
        )
        m4 = evaluate_addressed_ar(
            tiny,
            probs,
            num_problems=4,
            batch_size=4,
            use_query_tokens=use_q,
            use_value_token=True,
        )
        assert m1 == m4

    # 6. Dataset CLI `--use-value-token` round-trip.
    dump_path = tmp_path / "val_dump.jsonl"
    addressed_ar_dataset_main(
        [
            "--bases",
            "4",
            "--min-length",
            "2",
            "--max-length",
            "3",
            "--use-value-token",
            "--num-examples",
            "2",
            "--out",
            str(dump_path),
        ]
    )
    assert len(dump_path.read_text().splitlines()) == 2


def test_addressed_ar_permute_operands_layout_dataset_and_eval(tmp_path: Path):
    """Verify `permute_operands=True` across layout, validation, dataset stream, rollout, and eval."""
    from experiments.addition.config import AdditionAddressedArConfig

    assert AdditionAddressedArConfig().permute_operands is False
    assert AdditionAddressedArConfig(permute_operands=True).permute_operands is True
    with pytest.raises(
        ValueError, match="permute_operands=True requires include_alphabet=True"
    ):
        AdditionAddressedArConfig(
            bases="2,4",
            min_length=4,
            max_length=6,
            eval_ood_bases=None,
            include_alphabet=False,
            permute_operands=True,
        )

    alphabet = b"0123456789"
    a = b"789"  # cols 0:'7', 1:'8', 2:'9'
    b = b"52"  # cols 0:'5', 1:'2'
    bos = int(SpecialToken.BOS)
    sep = int(SpecialToken.SEP)
    eos = int(SpecialToken.EOS)
    idx = int(AdditionToken.IDX)
    val = int(AdditionToken.VAL)

    # Explicit permutation on operands `a` and `b` with `use_value_token=True` keeps trace ascending.
    perm_ex = build_addressed_ar_labelled_example(
        alphabet,
        a,
        b,
        use_value_token=True,
        a_order=(2, 0, 1),
        b_order=(1, 0),
    )
    expected_prefix = (
        bos,
        *alphabet,
        sep,
        idx,
        ord("2"),
        val,
        ord("9"),
        idx,
        ord("0"),
        val,
        ord("7"),
        idx,
        ord("1"),
        val,
        ord("8"),
        sep,
        idx,
        ord("1"),
        val,
        ord("2"),
        idx,
        ord("0"),
        val,
        ord("5"),
        sep,
    )
    expected_trace = build_addressed_ar_trace_tokens(
        reference_add(alphabet, a, b), alphabet, use_value_token=True
    )
    assert perm_ex.example.input_ids == (*expected_prefix, *expected_trace)
    assert perm_ex.labels == (IGNORE_INDEX,) * (len(expected_prefix) - 1) + (
        *expected_trace,
        eos,
    )

    # Invalid permutations and zero-preamble combinations are rejected.
    with pytest.raises(ValueError, match="a_order must be a permutation"):
        build_addressed_ar_example(alphabet, a, b, a_order=(0, 0, 1))
    with pytest.raises(ValueError, match="b_order must be a permutation"):
        build_addressed_ar_example(alphabet, a, b, b_order=(0, 2))
    with pytest.raises(ValueError, match="include_alphabet=False"):
        build_addressed_ar_example(
            b"01", b"01", b"10", include_alphabet=False, a_order=(1, 0)
        )
    with pytest.raises(
        ValueError, match="permute_operands=True requires include_alphabet=True"
    ):
        AdditionAddressedArDataset(
            bases=(2,),
            min_length=2,
            max_length=4,
            include_alphabet=False,
            permute_operands=True,
        )

    # Dataset with `permute_operands=True` preserves the exact underlying problem/trace stream
    # while shuffling operand entries across problems.
    ds_ord = AdditionAddressedArDataset(
        bases=(4,),
        min_length=5,
        max_length=5,
        use_value_token=True,
        permute_operands=False,
        seed=19,
    )
    ds_perm = AdditionAddressedArDataset(
        bases=(4,),
        min_length=5,
        max_length=5,
        use_value_token=True,
        permute_operands=True,
        seed=19,
    )
    ord_items = list(itertools.islice(ds_ord, 8))
    perm_items = list(itertools.islice(ds_perm, 8))
    assert any(
        o.example.input_ids != p.example.input_ids
        for o, p in zip(ord_items, perm_items, strict=True)
    )
    for o_item, p_item in zip(ord_items, perm_items, strict=True):
        # Labels (the ground-truth ascending trace + EOS) are identical on every problem.
        assert o_item.labels == p_item.labels
        assert len(o_item.example.input_ids) == len(p_item.example.input_ids)

    # `rollout_addressed_ar` forwards `a_order` and `b_order` to every step prefix.
    scripted = [*expected_trace, eos]
    roll_model = _ScriptedRolloutAddressedArModel(scripted)
    emitted = rollout_addressed_ar(
        roll_model,  # ty: ignore[invalid-argument-type]
        alphabet,
        a,
        b,
        use_value_token=True,
        a_order=(2, 0, 1),
        b_order=(1, 0),
    )
    assert emitted == scripted
    assert roll_model.seen_examples[0].input_ids == expected_prefix

    # `evaluate_addressed_ar` with `permute_operands=True` is deterministic across calls and batch sizes.
    seed_everything(23)
    tiny = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=0,
    )
    probs = list(
        itertools.islice(
            iter_problems(bases=(2, 4), min_length=4, max_length=6, seed=17), 4
        )
    )
    for use_val in (False, True):
        m1 = evaluate_addressed_ar(
            tiny,
            probs,
            num_problems=4,
            batch_size=1,
            use_value_token=use_val,
            permute_operands=True,
            permute_seed=999,
        )
        m4 = evaluate_addressed_ar(
            tiny,
            probs,
            num_problems=4,
            batch_size=4,
            use_value_token=use_val,
            permute_operands=True,
            permute_seed=999,
        )
        assert m1 == m4

    with pytest.raises(
        ValueError, match="permute_operands=True requires include_alphabet=True"
    ):
        evaluate_addressed_ar(
            tiny, probs, num_problems=4, include_alphabet=False, permute_operands=True
        )

    # Dataset CLI `--permute-operands` round-trip.
    dump_path = tmp_path / "perm_dump.jsonl"
    addressed_ar_dataset_main(
        [
            "--bases",
            "4",
            "--min-length",
            "3",
            "--max-length",
            "4",
            "--use-value-token",
            "--permute-operands",
            "--num-examples",
            "2",
            "--out",
            str(dump_path),
        ]
    )
    assert len(dump_path.read_text().splitlines()) == 2


def test_addressed_ar_multi_width_offsets_eval_and_run_smoke(tmp_path: Path):
    """Verify `max_address_width` sampling, zero width leakage, prompt start header, `extrap_addr_width`, and runner."""
    import random

    from experiments.addition.config import AdditionAddressedArConfig
    from experiments.addition.inputs import sample_address_offset
    from experiments.addition.variants.addressed_ar.run import run_addition_addressed_ar

    # 1. Config validation and `eval_splits()` wiring.
    assert AdditionAddressedArConfig().max_address_width is None
    with pytest.raises(ValueError, match="max_address_width must be an int >= 2"):
        AdditionAddressedArConfig(max_address_width=1)
    with pytest.raises(
        ValueError, match="max_address_width requires include_alphabet=True"
    ):
        AdditionAddressedArConfig(
            bases="2,4",
            min_length=4,
            max_length=6,
            eval_ood_bases=None,
            include_alphabet=False,
            max_address_width=4,
        )
    with pytest.raises(ValueError, match="too small for base=2"):
        AdditionAddressedArConfig(bases="2,4,8,10", max_length=20, max_address_width=4)
    # With default `eval_extrap_max_length=40`, `W=5` (`2^5 = 32 <= 40`) would mix width
    # extrapolation into `extrap_len` on base 2, so validation requires `W >= 6` (or
    # `eval_extrap_max_length=None`).
    with pytest.raises(
        ValueError, match="too small for base=2 and eval_extrap_max_length=40"
    ):
        AdditionAddressedArConfig(bases="2,4,8,10", max_length=20, max_address_width=5)

    cfg_no_extrap = AdditionAddressedArConfig(
        bases="2,4,8,10",
        min_length=1,
        max_length=20,
        eval_extrap_max_length=None,
        max_address_width=5,
    )
    no_extrap_splits = {s.name: s for s in cfg_no_extrap.eval_splits()}
    assert "extrap_len" not in no_extrap_splits
    assert no_extrap_splits["id"].address_width_range == (1, 5)
    assert no_extrap_splits["extrap_addr_width"].address_width_range == (6, 6)

    cfg = AdditionAddressedArConfig(
        bases="2,4,8,10",
        min_length=1,
        max_length=20,
        eval_ood_bases="3,12",
        max_address_width=6,
    )
    splits_by_name = {s.name: s for s in cfg.eval_splits()}
    assert "extrap_addr_width" in splits_by_name
    assert splits_by_name["id"].address_width_range == (1, 6)
    assert splits_by_name["ood_base3"].address_width_range == (1, 6)
    assert splits_by_name["extrap_len"].address_width_range is None
    assert splits_by_name["extrap_addr_width"].address_width_range == (7, 7)
    assert splits_by_name["extrap_addr_width"].min_length == 1
    assert splits_by_name["extrap_addr_width"].max_length == 20

    # 2. `sample_address_offset`: zero leakage into width W+1, hits all widths + rollovers,
    # and unseen width (W+1, W+1) strictly stays inside width W+1.
    rng = random.Random(123)
    seen_start_widths: set[int] = set()
    saw_rollover = False
    for _ in range(300):
        off = sample_address_offset(10, 10, min_width=1, max_width=4, rng=rng)
        w_start = len(encode_address(off, b"0123456789"))
        w_end = len(encode_address(off + 10, b"0123456789"))
        assert 1 <= w_start <= 4
        assert w_end <= 4
        seen_start_widths.add(w_start)
        if w_end > w_start:
            saw_rollover = True
    assert seen_start_widths == {1, 2, 3, 4}
    assert saw_rollover is True

    for base in (2, 4, 10):
        alpha = bytes(range(ord("a"), ord("a") + base))
        for _ in range(50):
            off = sample_address_offset(
                base, 20, min_width=6, max_width=6, rng=rng, p_boundary=0.0
            )
            assert len(encode_address(off, alpha)) == 6
            assert len(encode_address(off + 20, alpha)) == 6

    # 3. Exact layout & labels with `address_offset > 0` + `prompt_start_address=True` + `[VAL]` + permutation.
    alphabet = b"0123456789"
    a = b"789"
    b = b"52"
    bos = int(SpecialToken.BOS)
    sep = int(SpecialToken.SEP)
    eos = int(SpecialToken.EOS)
    idx = int(AdditionToken.IDX)
    val = int(AdditionToken.VAL)

    # Offset 98 -> cols 98 ('8','9'), 99 ('9','9'), 100 ('0','0','1'), overflow 101 ('1','0','1')
    steps = reference_add(alphabet, a, b)
    ex_off = build_addressed_ar_labelled_example(
        alphabet,
        a,
        b,
        steps=steps,
        use_value_token=True,
        a_order=(2, 0, 1),
        b_order=(1, 0),
        address_offset=98,
        prompt_start_address=True,
    )
    expected_prefix = (
        bos,
        *alphabet,
        sep,
        idx,
        ord("0"),
        ord("0"),
        ord("1"),
        val,
        ord("9"),
        idx,
        ord("8"),
        ord("9"),
        val,
        ord("7"),
        idx,
        ord("9"),
        ord("9"),
        val,
        ord("8"),
        sep,
        idx,
        ord("9"),
        ord("9"),
        val,
        ord("2"),
        idx,
        ord("8"),
        ord("9"),
        val,
        ord("5"),
        sep,
        idx,
        ord("8"),
        ord("9"),
    )
    expected_trace = (
        val,
        ord("2"),
        ord("1"),
        idx,
        ord("9"),
        ord("9"),
        val,
        ord("1"),
        ord("1"),
        idx,
        ord("0"),
        ord("0"),
        ord("1"),
        val,
        ord("0"),
        ord("1"),
        idx,
        ord("1"),
        ord("0"),
        ord("1"),
        val,
        ord("1"),
        ord("0"),
    )
    assert ex_off.example.input_ids == (*expected_prefix, *expected_trace)
    assert ex_off.labels == (IGNORE_INDEX,) * (len(expected_prefix) - 1) + (
        *expected_trace,
        eos,
    )

    # Rollout + trace parsing with `prompt_start_address=True`.
    scripted = [*expected_trace, eos]
    roll_model = _ScriptedRolloutAddressedArModel(scripted)
    emitted = rollout_addressed_ar(
        roll_model,  # ty: ignore[invalid-argument-type]
        alphabet,
        a,
        b,
        use_value_token=True,
        a_order=(2, 0, 1),
        b_order=(1, 0),
        address_offset=98,
        prompt_start_address=True,
    )
    assert emitted == scripted
    assert roll_model.seen_examples[0].input_ids == expected_prefix
    parsed, ok = parse_addressed_ar_trace(
        emitted,
        use_value_token=True,
        start_address=encode_address(98, alphabet),
    )
    assert ok is True
    assert [st.address for st in parsed] == [
        encode_address(98 + k, alphabet) for k in range(len(steps))
    ]

    # 4. `address_accuracy` excludes prompt-supplied column 0 (`k == 0`) and scores `k >= 1`.
    from experiments.addition.evaluation import score_predictions
    from experiments.addition.variants.addressed_ar.evaluation import (
        _parse_addressed_ar_rollout,
    )

    prob = AdditionProblem(alphabet=tuple(alphabet), a=tuple(a), b=tuple(b))
    # Corrupt k = 1's address ('9','9' -> '7','9') while keeping k = 2, 3 correct -> 2/3 address_accuracy.
    bad_addr_trace = list(scripted)
    bad_addr_trace[4] = ord("7")
    preds = _parse_addressed_ar_rollout(
        bad_addr_trace,
        prob.alphabet,
        num_steps=len(steps),
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=False,
        use_value_token=True,
        address_offset=98,
        prompt_start_address=True,
    )
    assert preds[0].address_ok is None
    assert preds[1].address_ok is False
    assert preds[2].address_ok is True
    assert preds[3].address_ok is True
    scored = score_predictions(
        [(prob, steps, preds)],
        step_order=StepOrder.SUM_FIRST,
        track_addresses=True,
        skip_first_address=True,
    )
    assert scored.address_accuracy == pytest.approx(2 / 3)

    # 5. End-to-end `run_addition_addressed_ar` + dataset CLI smoke test with all 4 new flags combined.
    smoke_out = tmp_path / "addressed_ar_offsets_smoke"
    summary = run_addition_addressed_ar(
        AdditionAddressedArConfig(
            bases="2,4",
            min_length=1,
            max_length=3,
            eval_ood_bases="3",
            eval_extrap_max_length=5,
            use_value_token=True,
            permute_operands=True,
            max_address_width=3,
            use_ssmax=True,
            n_layers=1,
            n_heads=4,
            d_ff=32,
            d_scratch=0,
            max_steps=2,
            batch_size=4,
            eval_every=0,
            num_eval_problems=4,
            eval_batch_size=2,
            seed=5,
            eval_seed=99,
        ),
        out_dir=smoke_out,
        device="cpu",
        dtype="float32",
    )
    import json

    assert "extrap_addr_width_exact_match" in summary
    eval_splits_json = json.loads((smoke_out / "eval_splits.json").read_text())
    assert "extrap_addr_width" in eval_splits_json
    assert "extrap_addr_width_base2" in eval_splits_json
    assert "extrap_addr_width_base4" in eval_splits_json

    dump_path = tmp_path / "offset_dump.jsonl"
    addressed_ar_dataset_main(
        [
            "--bases",
            "2",
            "4",
            "--min-length",
            "1",
            "--max-length",
            "3",
            "--use-value-token",
            "--permute-operands",
            "--max-address-width",
            "3",
            "--num-examples",
            "2",
            "--out",
            str(dump_path),
        ]
    )
    assert len(dump_path.read_text().splitlines()) == 2


def test_addressed_ar_review_regressions(monkeypatch: pytest.MonkeyPatch):
    """Regression tests for oracle sub-chunking, `start_address` parsing, `[VAL]` corruption, and negative offsets."""
    from experiments.addition.evaluation import score_predictions
    from experiments.addition.variants.addressed_ar import evaluation as eval_mod
    from experiments.addition.variants.addressed_ar.evaluation import (
        _parse_addressed_ar_rollout,
    )

    idx = int(AdditionToken.IDX)
    val = int(AdditionToken.VAL)
    q_s = int(AdditionToken.QUERY_SUM)
    eos = int(SpecialToken.EOS)

    # 1. Oracle sub-chunking must cap each sub-chunk at the end of its outer batch
    # (regression when `len(outer_ex) % sub_size != 0` across multiple outer batches).
    seed_everything(7)
    tiny = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=0,
    )
    tiny.eval()
    probs = list(
        itertools.islice(
            iter_problems(bases=(2, 4), min_length=3, max_length=4, seed=41), 10
        )
    )
    # Longest full example for L=4 with `[VAL]` is ~55 tokens; setting `MAX_EVAL_CHUNK_TOKENS=120`
    # forces `sub_size = 2` inside `batch_size = 5` (5 % 2 == 1) across 2 outer batches.
    monkeypatch.setattr(eval_mod, "MAX_EVAL_CHUNK_TOKENS", 120)
    m_subchunk = evaluate_addressed_ar(
        tiny, probs, num_problems=10, batch_size=5, use_value_token=True
    )
    m_single = evaluate_addressed_ar(
        tiny, probs, num_problems=10, batch_size=1, use_value_token=True
    )
    assert m_subchunk == m_single
    assert m_subchunk.oracle_step_accuracy is not None
    assert 0.0 <= m_subchunk.oracle_step_accuracy <= 1.0

    # 2. `_parse_addressed_ar_rollout` must reject column-0 truncation or overrun under
    # `prompt_start_address=True` instead of slicing back into the prompt's `addr(offset)`.
    alphabet = b"0123456789"
    prob = AdditionProblem(alphabet=tuple(alphabet), a=tuple(b"71"), b=tuple(b"12"))
    steps = reference_add(alphabet, b"71", b"12")  # LSD-first: 17 + 21 = 38 (2 steps)
    assert len(steps) == 2

    # Missing `c_1` on column 0 at `address_offset=12` (`addr(12) = b"21"`, width 2):
    trunc_col0 = [
        val,
        steps[0].sum_digit,
        idx,
        ord("3"),
        ord("1"),
        val,
        steps[1].sum_digit,
        steps[1].carry_out,
        eos,
    ]
    # Zero tokens on column 0 (immediate `[IDX]`):
    empty_col0 = [
        idx,
        ord("3"),
        ord("1"),
        val,
        steps[1].sum_digit,
        steps[1].carry_out,
        eos,
    ]
    # Extra token on column 0 before `[IDX]`:
    overrun_col0 = [
        val,
        steps[0].sum_digit,
        steps[0].carry_out,
        ord("9"),
        idx,
        ord("3"),
        ord("1"),
        val,
        steps[1].sum_digit,
        steps[1].carry_out,
        eos,
    ]
    for bad_trace in (trunc_col0, empty_col0, overrun_col0):
        preds = _parse_addressed_ar_rollout(
            bad_trace,
            prob.alphabet,
            num_steps=len(steps),
            step_order=StepOrder.SUM_FIRST,
            use_query_tokens=False,
            use_value_token=True,
            address_offset=12,
            prompt_start_address=True,
        )
        assert preds[0].syntax_ok is False
        assert preds[0].halt_ok is False
        assert preds[0].address_ok is None
        scored = score_predictions(
            [(prob, steps, preds)],
            step_order=StepOrder.SUM_FIRST,
            track_addresses=True,
            skip_first_address=True,
        )
        assert scored.halt_accuracy == 0.0
        assert scored.exact_match == 0.0

    # 3. `parse_addressed_ar_trace` must not cannibalise `start_address` or absorb extra tokens.
    assert parse_addressed_ar_trace([eos], start_address=b"321") == ([], False)
    assert parse_addressed_ar_trace([ord("7"), eos], start_address=b"21") == ([], False)
    assert parse_addressed_ar_trace(
        [ord("7"), ord("8"), ord("9"), eos], start_address=b"21"
    ) == ([], False)
    assert parse_addressed_ar_trace(
        [val, ord("7"), eos], use_value_token=True, start_address=b"21"
    ) == ([], False)

    # 4. Full-length `[VAL]` segment with corrupted `[VAL]` token and accidental `[VAL]` inside
    # the payload must still score `address_ok=True` and `syntax_ok=False`.
    one_step_preds = _parse_addressed_ar_rollout(
        [idx, ord("0"), q_s, val, ord("1"), eos],
        prob.alphabet,
        num_steps=1,
        step_order=StepOrder.SUM_FIRST,
        use_query_tokens=False,
        use_value_token=True,
    )
    assert one_step_preds[0].address_ok is True
    assert one_step_preds[0].syntax_ok is False

    # 5. Standalone `build_addressed_ar_trace_tokens` rejects negative `address_offset` even
    # when `prompt_start_address=True` and `len(steps) == 1`.
    one_step = reference_add(alphabet, b"1", b"2")[:1]
    with pytest.raises(ValueError, match="address_offset must be a non-negative int"):
        build_addressed_ar_trace_tokens(
            one_step, alphabet, address_offset=-1, prompt_start_address=True
        )
