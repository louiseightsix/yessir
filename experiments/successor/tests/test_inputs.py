"""Tests for `successor` shared model input construction (`inputs.py`)."""

import itertools
import random

import pytest

from experiments.successor.inputs import (
    EmbeddingMode,
    OutputCorruptionType,
    SuccessorProblem,
    TokenType,
    build_example,
    corrupt_output_token,
    corrupt_output_tokens,
    iter_problems,
    parse_alphabet_sizes_csv,
    parse_corrupt_positions_csv,
    parse_corruption_types_csv,
    parse_offsets_csv,
    parse_offsets_spec,
    resolve_offsets_for_alphabet_size,
)
from experiments.successor.variants.ar.inputs import build_ar_labelled_example
from experiments.successor.variants.cls.inputs import (
    build_cls_labelled_example,
    build_cls_step_labelled_example,
)
from yessir.alphabet import SymbolSet, create_alphabet
from yessir.dataset import IGNORE_INDEX
from yessir.special_tokens import SpecialToken
from yessir.vocab import TOKEN_TYPE_RANGE


def test_token_types_are_in_valid_range():
    for token_type in TokenType:
        assert token_type in TOKEN_TYPE_RANGE, f"{token_type.name} = {token_type}"


def test_build_example_layout_and_position_coupling():
    """Verify exact layout and position coupling for Example 1 (`alphabet = '0123'`, `x = '130'`)."""
    alphabet = b"0123"
    x = b"130"

    # k = 0 (empty output): [BOS] 0 1 2 3 [SEP] 1 3 0 [SEP]
    ex0 = build_example(alphabet, x)
    assert ex0.input_ids == (
        SpecialToken.BOS,
        ord("0"),
        ord("1"),
        ord("2"),
        ord("3"),
        SpecialToken.SEP,
        ord("1"),
        ord("3"),
        ord("0"),
        SpecialToken.SEP,
    )
    assert ex0.token_type_ids == (
        TokenType.SPECIAL,
        TokenType.ALPHABET,
        TokenType.ALPHABET,
        TokenType.ALPHABET,
        TokenType.ALPHABET,
        TokenType.SPECIAL,
        TokenType.INPUT,
        TokenType.INPUT,
        TokenType.INPUT,
        TokenType.SPECIAL,
    )
    assert ex0.position_ids == (
        0,
        0,
        1,
        2,
        3,
        0,
        0,
        1,
        2,
        0,
    )

    # k = 2 (output = '20'): [BOS] 0 1 2 3 [SEP] 1 3 0 [SEP] 2 0
    # Output position_ids start at 1 (o_0 at 1, o_1 at 2) so the query token
    # at step k (second [SEP] at k=0, o_{k-1} at k>=1) sits at position_id = k.
    ex2 = build_example(alphabet, x, output=b"20")
    assert ex2.input_ids == ex0.input_ids + (ord("2"), ord("0"))
    assert ex2.token_type_ids == ex0.token_type_ids + (
        TokenType.OUTPUT,
        TokenType.OUTPUT,
    )
    assert ex2.position_ids == ex0.position_ids + (1, 2)


def test_embedding_modes_attach_expected_ids():
    alphabet = b"0123"
    x = b"130"
    output = b"20"

    ex_pe = build_example(
        alphabet, x, output, embedding_mode=EmbeddingMode.TOKEN_TYPE_PE
    )
    assert ex_pe.token_type_ids is not None
    assert ex_pe.position_ids is not None

    ex_type_only = build_example(
        alphabet, x, output, embedding_mode=EmbeddingMode.TOKEN_TYPE_NOPE
    )
    assert ex_type_only.input_ids == ex_pe.input_ids
    assert ex_type_only.token_type_ids == ex_pe.token_type_ids
    assert ex_type_only.position_ids is None

    ex_nope = build_example(alphabet, x, output, embedding_mode=EmbeddingMode.NOPE)
    assert ex_nope.input_ids == ex_pe.input_ids
    assert ex_nope.token_type_ids is None
    assert ex_nope.position_ids is None


def test_rejects_invalid_alphabet():
    with pytest.raises(ValueError, match="alphabet size must be between 2"):
        build_example(b"0", b"0")

    with pytest.raises(ValueError, match="duplicates"):
        build_example(b"001", b"0")

    with pytest.raises(ValueError, match="is not a symbol"):
        build_example([SpecialToken.BOS, SpecialToken.SEP], [SpecialToken.BOS])


def test_rejects_empty_x():
    with pytest.raises(ValueError, match="at least 1 symbol"):
        build_example(b"01", b"")


def test_rejects_input_symbol_not_in_alphabet():
    with pytest.raises(ValueError, match="input symbol .* not found in alphabet"):
        build_example(b"0123", b"190")


def test_rejects_unknown_embedding_mode():
    with pytest.raises(ValueError, match="unknown embedding_mode"):
        build_example(b"01", b"0", embedding_mode="invalid")  # ty: ignore[invalid-argument-type]


def test_build_ar_labelled_example_layout():
    """Verify `build_ar_labelled_example` for Example 1 (`alphabet = '0123'`, `x = '130'`)."""
    alphabet = b"0123"
    x = b"130"

    labelled = build_ar_labelled_example(alphabet, x)
    prefix_len = 1 + len(alphabet) + 1 + len(x) + 1  # [BOS] 0123 [SEP] 130 [SEP] = 10
    expected_output = (ord("2"), ord("0"), ord("1"))
    expected_targets = (*expected_output, int(SpecialToken.EOS))

    assert len(labelled.example) == prefix_len + len(x)
    assert len(labelled.labels) == len(labelled.example)
    assert labelled.example.input_ids[prefix_len:] == expected_output
    assert labelled.example.token_type_ids is None
    assert labelled.example.position_ids is None
    # Prefix before the second [SEP] is masked with IGNORE_INDEX; from second [SEP] onward predicts (o_0..o_{L-1}, EOS)
    assert labelled.labels[: prefix_len - 1] == (IGNORE_INDEX,) * (prefix_len - 1)
    assert labelled.labels[prefix_len - 1 :] == expected_targets


def test_build_cls_labelled_example_layout():
    """Verify `build_cls_labelled_example` for Example 1 (`alphabet = '0123'`, `x = '130'`)."""
    alphabet = b"0123"
    x = b"130"

    labelled = build_cls_labelled_example(alphabet, x)
    prefix_len = 1 + len(alphabet) + 1 + len(x) + 1  # [BOS] 0123 [SEP] 130 [SEP] = 10
    expected_steps = (
        (ord("2"), int(SpecialToken.FLAG_CONTINUE)),
        (ord("0"), int(SpecialToken.FLAG_CONTINUE)),
        (ord("1"), int(SpecialToken.FLAG_FINISHED)),
    )

    assert len(labelled.example) == prefix_len + len(x) - 1
    assert len(labelled.labels) == len(labelled.example)
    # Input sequence appends (o_0, ..., o_{L-2}) = ('2', '0')
    assert labelled.example.input_ids[prefix_len:] == (ord("2"), ord("0"))
    assert labelled.example.position_ids is not None
    # Query positions are second [SEP] at 0, o_0 at 1, o_1 at 2 (matching x_0, x_1, x_2)
    assert labelled.example.position_ids[prefix_len - 1 :] == (0, 1, 2)
    assert labelled.labels[: prefix_len - 1] == ((IGNORE_INDEX, IGNORE_INDEX),) * (
        prefix_len - 1
    )
    assert labelled.labels[prefix_len - 1 :] == expected_steps


def test_build_labelled_examples_with_offset_and_include_offset():
    """Verify Example 3 (`alphabet = '01234'`, `offset = 2`, `x = '134'` -> `o = '301'`)."""
    alphabet = b"01234"
    x = b"134"
    expected_out = (ord("3"), ord("0"), ord("1"))

    # AR with include_offset=True (P = 5 + 3 + 5 = 13)
    ar_in_ctx = build_ar_labelled_example(alphabet, x, offset=2, include_offset=True)
    prefix_len_ctx = len(alphabet) + len(x) + 5
    assert len(ar_in_ctx.example) == prefix_len_ctx + len(x)
    assert ar_in_ctx.example.input_ids[7] == ord("2")
    assert ar_in_ctx.example.input_ids[prefix_len_ctx:] == expected_out
    assert ar_in_ctx.labels[: prefix_len_ctx - 1] == (IGNORE_INDEX,) * (
        prefix_len_ctx - 1
    )
    assert ar_in_ctx.labels[prefix_len_ctx - 1 :] == (
        *expected_out,
        int(SpecialToken.EOS),
    )

    # AR with fixed offset=2, include_offset=False (P = 5 + 3 + 3 = 11)
    ar_fixed = build_ar_labelled_example(alphabet, x, offset=2, include_offset=False)
    prefix_len_fixed = len(alphabet) + len(x) + 3
    assert len(ar_fixed.example) == prefix_len_fixed + len(x)
    assert ar_fixed.labels[prefix_len_fixed - 1 :] == (
        *expected_out,
        int(SpecialToken.EOS),
    )

    # CLS single_pass with include_offset=True
    cls_in_ctx = build_cls_labelled_example(alphabet, x, offset=2, include_offset=True)
    expected_steps = (
        (ord("3"), int(SpecialToken.FLAG_CONTINUE)),
        (ord("0"), int(SpecialToken.FLAG_CONTINUE)),
        (ord("1"), int(SpecialToken.FLAG_FINISHED)),
    )
    assert len(cls_in_ctx.example) == prefix_len_ctx + len(x) - 1
    assert cls_in_ctx.example.position_ids is not None
    assert cls_in_ctx.example.position_ids[prefix_len_ctx - 1 :] == (0, 1, 2)
    assert cls_in_ctx.labels[: prefix_len_ctx - 1] == (
        (IGNORE_INDEX, IGNORE_INDEX),
    ) * (prefix_len_ctx - 1)
    assert cls_in_ctx.labels[prefix_len_ctx - 1 :] == expected_steps

    # CLS random_step (k = 2) with include_offset=True
    cls_step = build_cls_step_labelled_example(
        alphabet, x, k=2, offset=2, include_offset=True
    )
    assert len(cls_step.example) == prefix_len_ctx + 2
    assert cls_step.example.input_ids[prefix_len_ctx:] == (ord("3"), ord("0"))
    assert cls_step.labels == expected_steps[2]


def test_build_example_with_in_context_offset_layout():
    """Verify Example 3 layout (`alphabet = '01234'`, `offset = 2`, `x = '134'`, `output = '30'`)."""
    alphabet = b"01234"
    x = b"134"

    ex0 = build_example(alphabet, x, offset=2)
    assert ex0.input_ids == (
        SpecialToken.BOS,
        ord("0"),
        ord("1"),
        ord("2"),
        ord("3"),
        ord("4"),
        SpecialToken.SEP,
        ord("2"),
        SpecialToken.SEP,
        ord("1"),
        ord("3"),
        ord("4"),
        SpecialToken.SEP,
    )
    assert ex0.token_type_ids == (
        TokenType.SPECIAL,
        TokenType.ALPHABET,
        TokenType.ALPHABET,
        TokenType.ALPHABET,
        TokenType.ALPHABET,
        TokenType.ALPHABET,
        TokenType.SPECIAL,
        TokenType.OFFSET,
        TokenType.SPECIAL,
        TokenType.INPUT,
        TokenType.INPUT,
        TokenType.INPUT,
        TokenType.SPECIAL,
    )
    assert ex0.position_ids == (0, 0, 1, 2, 3, 4, 0, 0, 0, 0, 1, 2, 0)
    assert len(ex0) == len(alphabet) + len(x) + 5

    ex2 = build_example(alphabet, x, output=b"30", offset=2)
    assert ex2.input_ids == ex0.input_ids + (ord("3"), ord("0"))
    assert ex2.token_type_ids == ex0.token_type_ids + (
        TokenType.OUTPUT,
        TokenType.OUTPUT,
    )
    assert ex2.position_ids == ex0.position_ids + (1, 2)

    ex_nope = build_example(
        alphabet, x, output=b"30", offset=2, embedding_mode=EmbeddingMode.NOPE
    )
    assert ex_nope.input_ids == ex2.input_ids
    assert ex_nope.token_type_ids is None
    assert ex_nope.position_ids is None


@pytest.mark.parametrize("bad_offset", [-1, 4, True, False])
def test_build_example_rejects_invalid_offset(bad_offset):
    with pytest.raises(ValueError, match="offset must be an int in 0..3"):
        build_example(b"0123", b"130", offset=bad_offset)


def test_parse_alphabet_sizes_and_offsets_helpers():
    assert parse_alphabet_sizes_csv("5, 6, 8, 10", field_name="alphabet_sizes") == (
        5,
        6,
        8,
        10,
    )
    with pytest.raises(ValueError, match="at least 1 alphabet size"):
        parse_alphabet_sizes_csv(" , ", field_name="alphabet_sizes")
    with pytest.raises(ValueError, match="must be >= 2"):
        parse_alphabet_sizes_csv("1,4", field_name="alphabet_sizes")
    with pytest.raises(ValueError, match="duplicates"):
        parse_alphabet_sizes_csv("4,4", field_name="alphabet_sizes")

    assert parse_offsets_csv("0, 2, 5", field_name="offsets") == (0, 2, 5)
    assert parse_offsets_spec("all") == "all"
    assert parse_offsets_spec(" nonzero ") == "nonzero"
    assert parse_offsets_spec("1,2,4") == (1, 2, 4)

    with pytest.raises(ValueError, match="must be >= 0"):
        parse_offsets_csv("-1,2", field_name="offsets")
    with pytest.raises(ValueError, match="duplicates"):
        parse_offsets_csv("1,1", field_name="offsets")

    assert resolve_offsets_for_alphabet_size("all", 4) == (0, 1, 2, 3)
    assert resolve_offsets_for_alphabet_size("nonzero", 4) == (1, 2, 3)
    assert resolve_offsets_for_alphabet_size((0, 2), 4) == (0, 2)
    with pytest.raises(ValueError, match="out of range 0..3"):
        resolve_offsets_for_alphabet_size((4,), 4)
    with pytest.raises(ValueError, match="unknown offsets shorthand"):
        resolve_offsets_for_alphabet_size("invalid", 4)  # ty: ignore[invalid-argument-type]


def test_iter_problems_multi_size_and_offsets():
    pool = tuple(SymbolSet.ALL)
    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_sizes=(3, 5, 7),
                offsets="nonzero",
                x_length=4,
                symbol_pool=pool,
                seed=123,
            ),
            60,
        )
    )
    assert all(isinstance(p, SuccessorProblem) for p in problems)
    assert {len(p.alphabet) for p in problems} == {3, 5, 7}
    for p in problems:
        assert len(p.x) == 4
        assert set(p.x).issubset(p.alphabet)
        assert 1 <= p.offset < len(p.alphabet)

    # Shorthand "all" includes offset 0.
    all_problems = list(
        itertools.islice(
            iter_problems(
                alphabet_size=4,
                offsets="all",
                x_length=2,
                symbol_pool=pool,
                seed=7,
            ),
            40,
        )
    )
    assert {p.offset for p in all_problems} == {0, 1, 2, 3}

    # resample_alphabet=False uses canonical prefix symbol_pool[:B] per size.
    fixed_problems = list(
        itertools.islice(
            iter_problems(
                alphabet_sizes=(2, 4),
                offsets=(1,),
                x_length=2,
                symbol_pool=tuple(SymbolSet.DECIMAL),
                seed=11,
                resample_alphabet=False,
            ),
            20,
        )
    )
    for p in fixed_problems:
        assert p.alphabet == tuple(SymbolSet.DECIMAL[: len(p.alphabet)])
        assert p.offset == 1


def test_iter_problems_matches_create_alphabet_rng_sequence():
    pool = tuple(SymbolSet.ALL)

    # Single alphabet size: exact match with `create_alphabet(pool, sample_size=size, rng=rng)`.
    seed = 2026
    expected_rng = random.Random(seed)
    single_problems = list(
        itertools.islice(
            iter_problems(
                alphabet_size=6,
                offsets=(1,),
                x_length=4,
                symbol_pool=pool,
                seed=seed,
                resample_alphabet=True,
            ),
            25,
        )
    )
    for problem in single_problems:
        expected_alphabet = create_alphabet(pool, sample_size=6, rng=expected_rng)
        expected_x = tuple(expected_rng.choice(expected_alphabet) for _ in range(4))
        assert problem.alphabet == expected_alphabet
        assert problem.x == expected_x
        assert problem.offset == 1

    # Multi-size + nonzero offsets: exact match across size, alphabet, offset, and x draws.
    multi_seed = "multi-seed-42"
    sizes = (3, 5, 8)
    expected_rng = random.Random(multi_seed)
    multi_problems = list(
        itertools.islice(
            iter_problems(
                alphabet_sizes=sizes,
                offsets="nonzero",
                x_length=3,
                symbol_pool=pool,
                seed=multi_seed,
                resample_alphabet=True,
            ),
            25,
        )
    )
    for problem in multi_problems:
        size = expected_rng.choice(sizes)
        expected_alphabet = create_alphabet(pool, sample_size=size, rng=expected_rng)
        expected_offset = expected_rng.choice(tuple(range(1, size)))
        expected_x = tuple(expected_rng.choice(expected_alphabet) for _ in range(3))
        assert problem.alphabet == expected_alphabet
        assert problem.offset == expected_offset
        assert problem.x == expected_x


def test_iter_problems_eager_validation():
    pool = tuple(SymbolSet.DECIMAL[:4])
    with pytest.raises(ValueError, match="only one of"):
        iter_problems(
            alphabet_size=3, alphabet_sizes=(3,), x_length=2, symbol_pool=pool, seed=0
        )
    with pytest.raises(ValueError, match="one of alphabet_size or alphabet_sizes"):
        iter_problems(x_length=2, symbol_pool=pool, seed=0)
    with pytest.raises(ValueError, match="out of range 0..2"):
        iter_problems(
            alphabet_sizes=(3, 4), offsets=(1, 3), x_length=2, symbol_pool=pool, seed=0
        )
    with pytest.raises(ValueError, match="alphabet_size must be in 2..4"):
        iter_problems(alphabet_sizes=(2, 5), x_length=2, symbol_pool=pool, seed=0)


def test_output_corruption_primitives_and_labelled_builders():
    alphabet = tuple(b"0123")
    x = tuple(b"130")
    rng = random.Random(123)

    # All three corruption types produce the expected replacement domains.
    for _ in range(20):
        wrong = corrupt_output_token(
            ord("2"), alphabet, OutputCorruptionType.WRONG_IN_ALPHABET, rng
        )
        assert wrong in alphabet and wrong != ord("2")

        ooo = corrupt_output_token(
            ord("2"), alphabet, OutputCorruptionType.OUT_OF_ALPHABET, rng
        )
        assert ooo in SymbolSet.ALL and ooo not in alphabet

        sep = corrupt_output_token(ord("2"), alphabet, OutputCorruptionType.SEP, rng)
        assert sep == int(SpecialToken.SEP)

    # Position-based corruption only mutates requested indices; empty positions is a no-op.
    clean = (ord("2"), ord("0"), ord("1"))
    assert (
        corrupt_output_tokens(clean, alphabet, positions=(), rng=random.Random(0))
        == clean
    )
    corrupted_pos = corrupt_output_tokens(
        clean,
        alphabet,
        corruption_type=OutputCorruptionType.SEP,
        positions=(0, 2),
        rng=random.Random(0),
    )
    assert corrupted_pos == (int(SpecialToken.SEP), ord("0"), int(SpecialToken.SEP))

    # Validation errors on corruption helpers.
    with pytest.raises(ValueError, match="specify exactly one of rate or positions"):
        corrupt_output_tokens(clean, alphabet, rng=rng)
    with pytest.raises(ValueError, match="specify exactly one of rate or positions"):
        corrupt_output_tokens(clean, alphabet, rate=0.5, positions=(0,), rng=rng)
    with pytest.raises(ValueError, match="out of range"):
        corrupt_output_tokens(clean, alphabet, positions=(3,), rng=rng)
    with pytest.raises(ValueError, match="duplicates"):
        corrupt_output_tokens(clean, alphabet, positions=(1, 1), rng=rng)
    with pytest.raises(ValueError, match="requires alphabet size < 240"):
        corrupt_output_token(
            0, tuple(SymbolSet.ALL), OutputCorruptionType.OUT_OF_ALPHABET, rng
        )

    # Labelled builders corrupt only output input_ids, preserving token_type_ids, position_ids, and labels.
    ar_clean = build_ar_labelled_example(alphabet, x)
    cls_clean = build_cls_labelled_example(alphabet, x)
    cls_step_clean = build_cls_step_labelled_example(alphabet, x, k=2)
    prefix_len = len(alphabet) + len(x) + 3

    for kind in OutputCorruptionType:
        ar_corrupt = build_ar_labelled_example(
            alphabet,
            x,
            output_corruption_rate=1.0,
            output_corruption_type=kind,
            rng=random.Random(9),
        )
        assert ar_corrupt.labels == ar_clean.labels
        assert (
            ar_corrupt.example.input_ids[:prefix_len]
            == ar_clean.example.input_ids[:prefix_len]
        )
        assert (
            ar_corrupt.example.input_ids[prefix_len:]
            != ar_clean.example.input_ids[prefix_len:]
        )

        cls_corrupt = build_cls_labelled_example(
            alphabet,
            x,
            output_corruption_rate=1.0,
            output_corruption_type=kind,
            rng=random.Random(9),
        )
        assert cls_corrupt.labels == cls_clean.labels
        assert cls_corrupt.example.token_type_ids == cls_clean.example.token_type_ids
        assert cls_corrupt.example.position_ids == cls_clean.example.position_ids
        assert (
            cls_corrupt.example.input_ids[:prefix_len]
            == cls_clean.example.input_ids[:prefix_len]
        )
        assert (
            cls_corrupt.example.input_ids[prefix_len:]
            != cls_clean.example.input_ids[prefix_len:]
        )

        cls_step_corrupt = build_cls_step_labelled_example(
            alphabet,
            x,
            k=2,
            output_corruption_rate=1.0,
            output_corruption_type=kind,
            rng=random.Random(9),
        )
        assert cls_step_corrupt.labels == cls_step_clean.labels
        assert (
            cls_step_corrupt.example.token_type_ids
            == cls_step_clean.example.token_type_ids
        )
        assert (
            cls_step_corrupt.example.position_ids == cls_step_clean.example.position_ids
        )
        assert (
            cls_step_corrupt.example.input_ids[prefix_len:]
            != cls_step_clean.example.input_ids[prefix_len:]
        )

    with pytest.raises(ValueError, match="rng must be provided"):
        build_ar_labelled_example(alphabet, x, output_corruption_rate=0.5)
    with pytest.raises(ValueError, match="rng must be provided"):
        build_cls_labelled_example(alphabet, x, output_corruption_rate=0.5)
    with pytest.raises(ValueError, match="rng must be provided"):
        build_cls_step_labelled_example(alphabet, x, k=0, output_corruption_rate=0.5)


def test_labelled_builders_validate_corruption_boundary_and_x_length():
    alphabet = tuple(b"0123")
    x = tuple(b"130")
    x_single = tuple(b"1")
    rng = random.Random(7)

    # Invalid rates (negative, > 1.0, NaN, +/-inf) fail even when rate <= 0 or NaN.
    for bad_rate in (-0.5, 1.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="output_corruption_rate"):
            build_ar_labelled_example(
                alphabet, x, output_corruption_rate=bad_rate, rng=rng
            )
        with pytest.raises(ValueError, match="output_corruption_rate"):
            build_cls_labelled_example(
                alphabet, x, output_corruption_rate=bad_rate, rng=rng
            )
        with pytest.raises(ValueError, match="output_corruption_rate"):
            build_cls_step_labelled_example(
                alphabet, x, k=1, output_corruption_rate=bad_rate, rng=rng
            )

    # Invalid output_corruption_type is rejected even when output_corruption_rate == 0.0.
    with pytest.raises(ValueError, match="bogus"):
        build_ar_labelled_example(
            alphabet,
            x,
            output_corruption_rate=0.0,
            output_corruption_type="bogus",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="bogus"):
        build_cls_labelled_example(
            alphabet,
            x,
            output_corruption_rate=0.0,
            output_corruption_type="bogus",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="bogus"):
        build_cls_step_labelled_example(
            alphabet,
            x,
            k=0,
            output_corruption_rate=0.0,
            output_corruption_type="bogus",  # ty: ignore[invalid-argument-type]
        )

    # len(x) == 1 fails when output_corruption_rate > 0, but succeeds at rate 0.0.
    build_ar_labelled_example(alphabet, x_single, output_corruption_rate=0.0)
    build_cls_labelled_example(alphabet, x_single, output_corruption_rate=0.0)
    build_cls_step_labelled_example(alphabet, x_single, k=0, output_corruption_rate=0.0)
    with pytest.raises(ValueError, match=r"len\(x\) must be >= 2"):
        build_ar_labelled_example(
            alphabet, x_single, output_corruption_rate=0.5, rng=rng
        )
    with pytest.raises(ValueError, match=r"len\(x\) must be >= 2"):
        build_cls_labelled_example(
            alphabet, x_single, output_corruption_rate=0.5, rng=rng
        )
    with pytest.raises(ValueError, match=r"len\(x\) must be >= 2"):
        build_cls_step_labelled_example(
            alphabet, x_single, k=0, output_corruption_rate=0.5, rng=rng
        )

    # k == 0 remains valid in build_cls_step_labelled_example when len(x) >= 2 and rate > 0.
    step0 = build_cls_step_labelled_example(
        alphabet, x, k=0, output_corruption_rate=1.0, rng=rng
    )
    assert step0.labels == (ord("2"), int(SpecialToken.FLAG_CONTINUE))
    assert len(step0.example) == len(alphabet) + len(x) + 3


def test_out_of_alphabet_corruption_respects_restricted_symbol_pool():
    alphabet = tuple(b"0123")
    x = tuple(b"130")
    decimal_pool = tuple(SymbolSet.DECIMAL)
    small_pool = tuple(SymbolSet.ALL[:16])

    # Restricted pools sample strictly from symbol_pool \ alphabet.
    rng = random.Random(77)
    for pool in (decimal_pool, small_pool):
        sub_alpha = pool[:4]
        expected_outside = set(pool) - set(sub_alpha)
        for _ in range(30):
            tok = corrupt_output_token(
                sub_alpha[0],
                sub_alpha,
                OutputCorruptionType.OUT_OF_ALPHABET,
                rng,
                symbol_pool=pool,
            )
            assert tok in expected_outside

        clean = (sub_alpha[1], sub_alpha[2], sub_alpha[3])
        corrupted = corrupt_output_tokens(
            clean,
            sub_alpha,
            corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
            symbol_pool=pool,
            rate=1.0,
            rng=random.Random(19),
        )
        assert all(tok in expected_outside for tok in corrupted)

    # Labelled builders thread symbol_pool into OUT_OF_ALPHABET corruption.
    prefix_len = len(alphabet) + len(x) + 3
    decimal_outside = set(decimal_pool) - set(alphabet)
    ar_ex = build_ar_labelled_example(
        alphabet,
        x,
        output_corruption_rate=1.0,
        output_corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
        symbol_pool=decimal_pool,
        rng=random.Random(5),
    )
    assert all(tok in decimal_outside for tok in ar_ex.example.input_ids[prefix_len:])

    cls_ex = build_cls_labelled_example(
        alphabet,
        x,
        output_corruption_rate=1.0,
        output_corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
        symbol_pool=decimal_pool,
        rng=random.Random(5),
    )
    assert all(tok in decimal_outside for tok in cls_ex.example.input_ids[prefix_len:])

    cls_step_ex = build_cls_step_labelled_example(
        alphabet,
        x,
        k=2,
        output_corruption_rate=1.0,
        output_corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
        symbol_pool=decimal_pool,
        rng=random.Random(5),
    )
    assert all(
        tok in decimal_outside for tok in cls_step_ex.example.input_ids[prefix_len:]
    )

    # Full-pool alphabets (both restricted pools and B = 240) raise ValueError.
    with pytest.raises(ValueError, match="requires alphabet size < 10"):
        corrupt_output_token(
            decimal_pool[0],
            decimal_pool,
            OutputCorruptionType.OUT_OF_ALPHABET,
            rng,
            symbol_pool=decimal_pool,
        )
    with pytest.raises(ValueError, match="requires alphabet size < 16"):
        corrupt_output_token(
            small_pool[0],
            small_pool,
            OutputCorruptionType.OUT_OF_ALPHABET,
            rng,
            symbol_pool=small_pool,
        )
    with pytest.raises(ValueError, match="requires alphabet size < 240"):
        corrupt_output_token(
            0,
            tuple(SymbolSet.ALL),
            OutputCorruptionType.OUT_OF_ALPHABET,
            rng,
            symbol_pool=SymbolSet.ALL,
        )

    # CSV parsers for corruption types and positions.
    assert parse_corruption_types_csv("wrong_in_alphabet, sep", field_name="types") == (
        OutputCorruptionType.WRONG_IN_ALPHABET,
        OutputCorruptionType.SEP,
    )
    with pytest.raises(ValueError, match="at least 1 corruption type"):
        parse_corruption_types_csv(" , ", field_name="types")
    with pytest.raises(ValueError, match="invalid corruption type"):
        parse_corruption_types_csv("bogus", field_name="types")
    with pytest.raises(ValueError, match="duplicates"):
        parse_corruption_types_csv("sep,sep", field_name="types")

    assert parse_corrupt_positions_csv("0, 2", field_name="pos") == (0, 2)
    with pytest.raises(ValueError, match="at least 1 position"):
        parse_corrupt_positions_csv("  ", field_name="pos")
    with pytest.raises(ValueError, match="must be >= 0"):
        parse_corrupt_positions_csv("-1,0", field_name="pos")
    with pytest.raises(ValueError, match="duplicates"):
        parse_corrupt_positions_csv("1,1", field_name="pos")
