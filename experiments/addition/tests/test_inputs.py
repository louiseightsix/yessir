"""Unit tests for `addition` shared input primitives and problem/step generators (`inputs.py`)."""

import argparse
import itertools
import random

import pytest

from experiments.addition.inputs import (
    AdditionProblem,
    AdditionToken,
    EmbeddingMode,
    StepOrder,
    TokenType,
    add_common_dataset_args,
    build_addressed_prefix_example,
    build_prefix_example,
    encode_address,
    iter_problem_steps,
    iter_problems,
    make_example,
    resolve_exclude_length_range,
    sample_problem,
    validate_problem,
)
from experiments.addition.reference import reference_add
from yessir.alphabet import SymbolSet, create_alphabet
from yessir.special_tokens import SpecialToken
from yessir.vocab import EXPERIMENT_SPECIAL_RANGE, TOKEN_TYPE_RANGE


def test_enums_fall_in_valid_vocab_ranges():
    for token_type in TokenType:
        assert token_type in TOKEN_TYPE_RANGE, f"{token_type.name} = {token_type}"
    for tok in AdditionToken:
        assert tok in EXPERIMENT_SPECIAL_RANGE, f"{tok.name} = 0x{tok:02X}"
    assert tuple(StepOrder) == (StepOrder.SUM_FIRST, StepOrder.CARRY_FIRST)


def test_encode_address_lsd_first_in_prompt_alphabet():
    """Verify `encode_address` matches the `addressed_ar.md` examples."""
    # Base 10: addr(0) = ('0',), addr(9) = ('9',), addr(24) = ('4', '2')
    dec = SymbolSet.DECIMAL
    assert encode_address(0, dec) == (ord("0"),)
    assert encode_address(9, dec) == (ord("9"),)
    assert encode_address(24, dec) == (ord("4"), ord("2"))
    assert encode_address(105, dec) == (ord("5"), ord("0"), ord("1"))

    # Base 2 with custom symbols ('q' = 0, '#' = 1): addr(5) = ('#', 'q', '#')
    bin_alpha = (ord("q"), ord("#"))
    assert encode_address(0, bin_alpha) == (ord("q"),)
    assert encode_address(1, bin_alpha) == (ord("#"),)
    assert encode_address(2, bin_alpha) == (ord("q"), ord("#"))
    assert encode_address(5, bin_alpha) == (ord("#"), ord("q"), ord("#"))


@pytest.mark.parametrize("bad_j", [-1, -10, True])
def test_encode_address_rejects_invalid_index(bad_j):
    with pytest.raises(ValueError, match="non-negative int"):
        encode_address(bad_j, SymbolSet.DECIMAL)


def test_encode_address_rejects_short_alphabet():
    with pytest.raises(ValueError, match="at least 2 symbols"):
        encode_address(0, b"0")


def test_build_prefix_example_layout_and_embedding_modes():
    """Verify `[BOS] alphabet [SEP] a [SEP] b [SEP]` layout for Example 2 (`task.md` §2)."""
    alphabet = [ord("q"), ord("#"), ord("7")]
    a = [ord("7"), ord("#")]
    b = [ord("#")]

    ex_pe = build_prefix_example(
        alphabet, a, b, embedding_mode=EmbeddingMode.TOKEN_TYPE_PE
    )
    assert ex_pe.input_ids == (
        SpecialToken.BOS,
        ord("q"),
        ord("#"),
        ord("7"),
        SpecialToken.SEP,
        ord("7"),
        ord("#"),
        SpecialToken.SEP,
        ord("#"),
        SpecialToken.SEP,
    )
    assert ex_pe.token_type_ids == (
        TokenType.SPECIAL,
        TokenType.ALPHABET,
        TokenType.ALPHABET,
        TokenType.ALPHABET,
        TokenType.SPECIAL,
        TokenType.OPERAND_A,
        TokenType.OPERAND_A,
        TokenType.SPECIAL,
        TokenType.OPERAND_B,
        TokenType.SPECIAL,
    )
    assert ex_pe.position_ids == (
        0,
        0,
        1,
        2,
        0,
        0,
        1,
        0,
        0,
        0,
    )

    ex_type_only = build_prefix_example(
        alphabet, a, b, embedding_mode=EmbeddingMode.TOKEN_TYPE_NOPE
    )
    assert ex_type_only.input_ids == ex_pe.input_ids
    assert ex_type_only.token_type_ids == ex_pe.token_type_ids
    assert ex_type_only.position_ids is None

    ex_nope = build_prefix_example(alphabet, a, b, embedding_mode=EmbeddingMode.NOPE)
    assert ex_nope.input_ids == ex_pe.input_ids
    assert ex_nope.token_type_ids is None
    assert ex_nope.position_ids is None


def test_build_addressed_prefix_with_and_without_alphabet():
    """Verify addressed prefix layout with multi-digit addresses and zero-preamble mode."""
    # Base 2 ('q' = 0, '#' = 1). L_a = 3 > B = 2, so column 2 has the 2-digit address ('q', '#').
    alphabet = (ord("q"), ord("#"))
    a = (ord("#"), ord("q"), ord("#"))  # L_a = 3: j=0 ('q'), j=1 ('#'), j=2 ('q', '#')
    b = (ord("#"), ord("#"))  # L_b = 2: j=0 ('q'), j=1 ('#')

    ex_with = build_addressed_prefix_example(alphabet, a, b, include_alphabet=True)
    IDX = int(AdditionToken.IDX)
    assert ex_with.input_ids == (
        SpecialToken.BOS,
        ord("q"),
        ord("#"),
        SpecialToken.SEP,
        # a_0 at j=0 (addr = 'q'), a_1 at j=1 (addr = '#'), a_2 at j=2 (addr = 'q', '#')
        IDX,
        ord("q"),
        ord("#"),
        IDX,
        ord("#"),
        ord("q"),
        IDX,
        ord("q"),
        ord("#"),
        ord("#"),
        SpecialToken.SEP,
        # b_0 at j=0, b_1 at j=1
        IDX,
        ord("q"),
        ord("#"),
        IDX,
        ord("#"),
        ord("#"),
        SpecialToken.SEP,
    )
    # Multi-digit address tokens at j=2 all share position_id = 2 and TokenType.ADDRESS.
    assert ex_with.token_type_ids == (
        TokenType.SPECIAL,
        TokenType.ALPHABET,
        TokenType.ALPHABET,
        TokenType.SPECIAL,
        TokenType.SPECIAL,
        TokenType.ADDRESS,
        TokenType.OPERAND_A,
        TokenType.SPECIAL,
        TokenType.ADDRESS,
        TokenType.OPERAND_A,
        TokenType.SPECIAL,
        TokenType.ADDRESS,
        TokenType.ADDRESS,
        TokenType.OPERAND_A,
        TokenType.SPECIAL,
        TokenType.SPECIAL,
        TokenType.ADDRESS,
        TokenType.OPERAND_B,
        TokenType.SPECIAL,
        TokenType.ADDRESS,
        TokenType.OPERAND_B,
        TokenType.SPECIAL,
    )
    assert ex_with.position_ids == (
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        0,
    )

    # Zero-preamble mode (`include_alphabet=False`) omits `q # [SEP]` right after `[BOS]`.
    ex_zero = build_addressed_prefix_example(alphabet, a, b, include_alphabet=False)
    assert ex_zero.input_ids == (SpecialToken.BOS, *ex_with.input_ids[4:])
    assert ex_zero.token_type_ids == (TokenType.SPECIAL, *ex_with.token_type_ids[4:])
    assert ex_zero.position_ids == (0, *ex_with.position_ids[4:])


def test_validate_problem_enforces_zero_preamble_min_length():
    alphabet = b"012"  # B = 3
    with pytest.raises(ValueError, match="Zero-preamble mode .* lengths >= base"):
        validate_problem(alphabet, b"01", b"012", include_alphabet=False)
    with pytest.raises(ValueError, match="Zero-preamble mode .* lengths >= base"):
        validate_problem(alphabet, b"012", b"01", include_alphabet=False)


def test_make_example_catches_length_mismatch_even_in_nope():
    with pytest.raises(ValueError, match="Mismatched sequence lengths"):
        make_example([0, 1], [TokenType.SPECIAL], [0, 1], EmbeddingMode.NOPE)
    with pytest.raises(ValueError, match="Unknown embedding_mode"):
        make_example([0], [TokenType.SPECIAL], [0], "bad")  # ty: ignore[invalid-argument-type]


def test_iter_problems_determinism_bases_lengths_and_zero_preamble():
    stream_a = list(
        itertools.islice(
            iter_problems(
                bases=(2, 4, 8),
                min_length=2,
                max_length=10,
                include_alphabet=False,
                seed=123,
            ),
            50,
        )
    )
    stream_b = list(
        itertools.islice(
            iter_problems(
                bases=(2, 4, 8),
                min_length=2,
                max_length=10,
                include_alphabet=False,
                seed=123,
            ),
            50,
        )
    )
    assert stream_a == stream_b
    for prob in stream_a:
        base = len(prob.alphabet)
        assert base in (2, 4, 8)
        # Zero-preamble forces L_a, L_b >= base
        assert max(2, base) <= len(prob.a) <= 10
        assert max(2, base) <= len(prob.b) <= 10


def test_prior_mixture_and_permuted_canonical_alphabets():
    # p_prior = 1.0 always emits canonical ascending HEX[:B]
    canonical_probs = list(
        itertools.islice(iter_problems(bases=(10, 12), p_prior=1.0, seed=7), 20)
    )
    for prob in canonical_probs:
        assert prob.alphabet == tuple(SymbolSet.HEX[: len(prob.alphabet)])

    # permuted_canonical = True always samples a derangement of HEX[:B]
    # (no symbol remains at its canonical rank) across all supported bases.
    for base in (2, 3, 4, 8, 10, 16):
        canonical = tuple(SymbolSet.HEX[:base])
        perm_probs = list(
            itertools.islice(
                iter_problems(bases=(base,), permuted_canonical=True, seed=7 + base),
                50,
            )
        )
        assert all(set(p.alphabet) == set(canonical) for p in perm_probs)
        assert all(
            all(a != c for a, c in zip(p.alphabet, canonical, strict=True))
            for p in perm_probs
        )
        if base == 2:
            assert all(p.alphabet == (ord("1"), ord("0")) for p in perm_probs)


def test_carry_chain_injection_produces_multi_column_carries():
    """With `p_chain=1.0` and `min_length >= 4` in base 10, every problem injects a triggered or foil `B - 1` chain."""
    probs = list(
        itertools.islice(
            iter_problems(
                bases=(10,), min_length=4, max_length=6, p_chain=1.0, seed=99
            ),
            60,
        )
    )
    triggered_count = 0
    foil_count = 0
    for prob in probs:
        steps = reference_add(prob.alphabet, prob.a, prob.b)
        rank = {sym: idx for idx, sym in enumerate(prob.alphabet)}
        s_0, s_1 = prob.alphabet[0], prob.alphabet[1]
        n_shared = min(len(prob.a), len(prob.b))
        # Every problem must contain a starting column `i` followed by a `B - 1` column `i + 1`.
        has_triggered = False
        has_foil = False
        for i in range(n_shared - 1):
            next_is_b_minus_1 = rank[prob.a[i + 1]] + rank[prob.b[i + 1]] == 9
            if not next_is_b_minus_1:
                continue
            if steps[i].carry_out == s_1 and steps[i + 1].carry_out == s_1:
                has_triggered = True
            if steps[i].carry_out == s_0 and steps[i + 1].carry_out == s_0:
                has_foil = True
        assert has_triggered or has_foil
        if has_triggered:
            triggered_count += 1
        if has_foil:
            foil_count += 1
    assert triggered_count > 10
    assert foil_count > 10


@pytest.mark.parametrize("base", [2, 10])
def test_carry_chain_injection_balanced_triggered_vs_foil_across_bases(base: int):
    """Under `p_chain=1.0`, deep (`>= 3`-column) `B - 1` runs are balanced ~50/50 triggered vs foil."""
    probs = list(
        itertools.islice(
            iter_problems(
                bases=(base,), min_length=4, max_length=10, p_chain=1.0, seed=404 + base
            ),
            2000,
        )
    )
    triggered_cols = 0
    foil_cols = 0
    for prob in probs:
        steps = reference_add(prob.alphabet, prob.a, prob.b)
        rank = {sym: idx for idx, sym in enumerate(prob.alphabet)}
        s_1 = prob.alphabet[1]
        run = 0
        for k, step in enumerate(steps):
            if k >= 1:
                v_a = rank[prob.a[k]] if k < len(prob.a) else 0
                v_b = rank[prob.b[k]] if k < len(prob.b) else 0
                run = run + 1 if v_a + v_b == base - 1 else 0
            if run >= 3:
                if step.carry_in == s_1:
                    triggered_cols += 1
                else:
                    foil_cols += 1

    total = triggered_cols + foil_cols
    assert total >= 500
    triggered_share = triggered_cols / total
    assert 0.42 <= triggered_share <= 0.58


def test_carry_chain_injection_uniform_trigger_and_foil_pairs():
    """At `B = 10`, column-0 trigger and foil pairs are uniform over all 45 pairs in each half."""
    # `min_length == max_length == 2` with `p_chain=1.0` forces `m = 1, i = 0` on every problem.
    probs = list(
        itertools.islice(
            iter_problems(
                bases=(10,), min_length=2, max_length=2, p_chain=1.0, seed=777
            ),
            9000,
        )
    )
    trigger_counts: dict[tuple[int, int], int] = {}
    foil_counts: dict[tuple[int, int], int] = {}
    for prob in probs:
        rank = {sym: idx for idx, sym in enumerate(prob.alphabet)}
        pair = (rank[prob.a[0]], rank[prob.b[0]])
        assert rank[prob.a[1]] + rank[prob.b[1]] == 9
        total = pair[0] + pair[1]
        assert total != 9
        if total >= 10:
            trigger_counts[pair] = trigger_counts.get(pair, 0) + 1
        else:
            foil_counts[pair] = foil_counts.get(pair, 0) + 1

    expected_trigger_pairs = {
        (u, v) for u in range(10) for v in range(10) if u + v >= 10
    }
    expected_foil_pairs = {(u, v) for u in range(10) for v in range(10) if u + v <= 8}
    assert set(trigger_counts.keys()) == expected_trigger_pairs
    assert set(foil_counts.keys()) == expected_foil_pairs

    triggered_total = sum(trigger_counts.values())
    assert 0.46 <= triggered_total / len(probs) <= 0.54
    # Eliminates the old 9:1 skew between `(1, 9)` and `(9, 1)`.
    assert 0.7 <= trigger_counts[(1, 9)] / trigger_counts[(9, 1)] <= 1.4
    assert 0.7 <= foil_counts[(0, 8)] / foil_counts[(8, 0)] <= 1.4


def test_iter_problem_steps_decouples_problem_stream_and_oversamples_terminal():
    """Changing `p_terminal` preserves the exact underlying problem sequence."""
    base_problems = list(
        itertools.islice(
            iter_problems(bases=(4,), min_length=5, max_length=5, seed=55), 40
        )
    )
    steps_p0 = list(
        itertools.islice(
            iter_problem_steps(
                bases=(4,), min_length=5, max_length=5, p_terminal=0.0, seed=55
            ),
            40,
        )
    )
    steps_p1 = list(
        itertools.islice(
            iter_problem_steps(
                bases=(4,), min_length=5, max_length=5, p_terminal=1.0, seed=55
            ),
            40,
        )
    )
    assert [p for p, _, _ in steps_p0] == base_problems
    assert [p for p, _, _ in steps_p1] == base_problems
    assert all(isinstance(p, AdditionProblem) for p, _, _ in steps_p0)
    # p_terminal = 1.0 always selects k = K (the final FLAG_FINISHED step)
    assert all(k == len(steps) - 1 for _, steps, k in steps_p1)
    assert any(k < len(steps) - 1 for _, steps, k in steps_p0)


@pytest.mark.parametrize(
    ("p_prior", "permuted_canonical"),
    [(0.0, False), (0.5, False), (0.0, True)],
)
def test_iter_problems_matches_create_alphabet_rng_stream_and_validated_oracle(
    p_prior: float, permuted_canonical: bool
):
    bases = (2, 4, 8, 10)
    symbol_pool = create_alphabet(SymbolSet.ALL)
    rng = random.Random(123)

    stream = iter_problem_steps(
        bases=bases,
        min_length=1,
        max_length=12,
        p_prior=p_prior,
        permuted_canonical=permuted_canonical,
        p_chain=0.25,
        seed=123,
    )
    for problem, steps, _ in itertools.islice(stream, 40):
        base = rng.choice(bases)
        if permuted_canonical:
            canonical = create_alphabet(SymbolSet.HEX[:base])
            if base == 2:
                expected_alpha = (canonical[1], canonical[0])
            else:
                while True:
                    candidate = create_alphabet(SymbolSet.HEX[:base], rng=rng)
                    if all(a != c for a, c in zip(candidate, canonical, strict=True)):
                        expected_alpha = candidate
                        break
        elif p_prior > 0.0 and rng.random() < p_prior:
            expected_alpha = create_alphabet(SymbolSet.HEX[:base])
        else:
            expected_alpha = create_alphabet(symbol_pool, sample_size=base, rng=rng)

        len_a = rng.randint(1, 12)
        len_b = rng.randint(1, 12)
        a_vals = [rng.randrange(base) for _ in range(len_a)]
        b_vals = [rng.randrange(base) for _ in range(len_b)]
        n_shared = min(len_a, len_b)
        if n_shared >= 2 and rng.random() < 0.25:
            m = rng.randint(1, n_shared - 1)
            i = rng.randint(0, n_shared - 1 - m)
            triggered = rng.random() < 0.5
            while True:
                u = rng.randrange(base)
                v = rng.randrange(base)
                if triggered:
                    if u + v >= base:
                        break
                elif u + v <= base - 2:
                    break
            a_vals[i] = u
            b_vals[i] = v
            for j in range(i + 1, i + 1 + m):
                a_vals[j] = rng.randrange(base)
                b_vals[j] = base - 1 - a_vals[j]

        assert problem.alphabet == expected_alpha
        assert problem.a == tuple(expected_alpha[v] for v in a_vals)
        assert problem.b == tuple(expected_alpha[v] for v in b_vals)
        assert steps == reference_add(problem.alphabet, problem.a, problem.b)


def test_iter_problems_eagerly_rejects_invalid_sampling_params():
    with pytest.raises(ValueError, match="at least 1 base"):
        iter_problems(bases=())
    with pytest.raises(ValueError, match="duplicates"):
        iter_problems(bases=(2, 2))
    with pytest.raises(ValueError, match="p_prior must be in 0.0..1.0"):
        iter_problems(p_prior=1.5)
    with pytest.raises(ValueError, match="cannot be combined with p_prior"):
        iter_problems(permuted_canonical=True, p_prior=0.5)
    with pytest.raises(
        ValueError, match="Canonical numerals .* support bases up to 16"
    ):
        iter_problems(bases=(20,), p_prior=0.1)
    with pytest.raises(ValueError, match="include_alphabet=False"):
        iter_problems(bases=(10,), max_length=8, include_alphabet=False)
    with pytest.raises(ValueError, match="p_terminal must be in 0.0..1.0"):
        iter_problem_steps(p_terminal=-0.1)
    with pytest.raises(ValueError, match="min_length must be >= 1"):
        iter_problems(min_length=0)
    with pytest.raises(ValueError, match="must be >= min_length"):
        iter_problems(min_length=5, max_length=4)
    with pytest.raises(ValueError, match="p_chain must be in 0.0..1.0"):
        iter_problems(p_chain=1.5)
    with pytest.raises(ValueError, match="exceeds symbol_pool size"):
        iter_problems(bases=(5,), symbols=b"0123")
    with pytest.raises(ValueError, match="exclude_length_range min .* must be <= max"):
        iter_problems(min_length=1, max_length=10, exclude_length_range=(6, 5))
    with pytest.raises(ValueError, match="No valid operand lengths remain"):
        iter_problems(
            bases=(10,),
            min_length=1,
            max_length=12,
            exclude_length_range=(9, 12),
            include_alphabet=False,
        )
    with pytest.raises(ValueError, match="No valid operand lengths remain"):
        iter_problems(
            bases=(4,),
            min_length=3,
            max_length=5,
            exclude_length_range=(3, 5),
        )
    with pytest.raises(TypeError, match="exclude_min_length must be an int"):
        iter_problems(min_length=1, max_length=10, exclude_length_range=(True, 5))


def test_exclude_length_range_sampling_and_zero_preamble_no_leak():
    """Excluding `[9, 12]` never draws `L_a` or `L_b` in `[9, 12]`—even with `include_alphabet=False`."""
    gapped = list(
        itertools.islice(
            iter_problems(
                bases=(2, 4, 8, 10),
                min_length=1,
                max_length=20,
                exclude_length_range=(9, 12),
                seed=77,
            ),
            400,
        )
    )
    seen_lengths = {len(p.a) for p in gapped} | {len(p.b) for p in gapped}
    assert seen_lengths.isdisjoint({9, 10, 11, 12})
    assert any(1 <= length <= 8 for length in seen_lengths)
    assert any(13 <= length <= 20 for length in seen_lengths)

    # `interp_len` sampling draws BOTH `L_a` and `L_b` inside `[9, 12]`.
    interp = list(
        itertools.islice(
            iter_problems(
                bases=(2, 4, 8, 10),
                min_length=9,
                max_length=12,
                exclude_length_range=None,
                seed="999:eval:interp_len",
            ),
            200,
        )
    )
    for prob in interp:
        assert 9 <= len(prob.a) <= 12
        assert 9 <= len(prob.b) <= 12

    # Zero-preamble (`include_alphabet=False`) with `B=10` must clamp lower
    # lengths without leaking into `[9, 12]` (so `B=10` draws strictly in `13..20`).
    zero_gap = list(
        itertools.islice(
            iter_problems(
                bases=(2, 4, 8, 10),
                min_length=1,
                max_length=20,
                exclude_length_range=(9, 12),
                include_alphabet=False,
                seed=88,
            ),
            400,
        )
    )
    for prob in zero_gap:
        base = len(prob.alphabet)
        assert not (9 <= len(prob.a) <= 12)
        assert not (9 <= len(prob.b) <= 12)
        assert len(prob.a) >= base
        assert len(prob.b) >= base
        if base == 10:
            assert 13 <= len(prob.a) <= 20
            assert 13 <= len(prob.b) <= 20

    # `sample_problem` directly enforces `ex_min <= ex_max` and non-empty `valid_lengths`.
    pool = create_alphabet(SymbolSet.ALL)
    with pytest.raises(ValueError, match="exclude_length_range min .* must be <= max"):
        sample_problem(
            random.Random(0),
            bases=(4,),
            min_length=1,
            max_length=10,
            exclude_length_range=(7, 5),
            symbol_pool=pool,
        )
    with pytest.raises(ValueError, match="No valid operand lengths remain"):
        sample_problem(
            random.Random(0),
            bases=(10,),
            min_length=1,
            max_length=12,
            exclude_length_range=(9, 12),
            symbol_pool=pool,
            include_alphabet=False,
        )

    # `exclude_length_range=None` preserves the exact bit-identical RNG stream.
    rng_default = random.Random(314)
    rng_explicit_none = random.Random(314)
    for _ in range(30):
        p_default = sample_problem(
            rng_default,
            bases=(2, 4, 8, 10),
            min_length=1,
            max_length=20,
            symbol_pool=pool,
        )
        p_none = sample_problem(
            rng_explicit_none,
            bases=(2, 4, 8, 10),
            min_length=1,
            max_length=20,
            exclude_length_range=None,
            symbol_pool=pool,
        )
        assert p_default == p_none

    # `iter_problem_steps` forwards `exclude_length_range`.
    step_stream = list(
        itertools.islice(
            iter_problem_steps(
                bases=(2, 4),
                min_length=1,
                max_length=8,
                exclude_length_range=(4, 5),
                seed=19,
            ),
            100,
        )
    )
    for prob, _, _ in step_stream:
        assert not (4 <= len(prob.a) <= 5)
        assert not (4 <= len(prob.b) <= 5)


def test_resolve_exclude_length_range():
    assert resolve_exclude_length_range(None, None) is None
    assert resolve_exclude_length_range(9, 12) == (9, 12)
    with pytest.raises(ValueError, match="either both be set or both be None"):
        resolve_exclude_length_range(9, None)
    with pytest.raises(ValueError, match="either both be set or both be None"):
        resolve_exclude_length_range(None, 12)
    with pytest.raises(TypeError, match="exclude_min_length must be an int or None"):
        resolve_exclude_length_range(True, 12)


@pytest.mark.parametrize("bad_length", [1.5, "3", True])
def test_iter_problems_eagerly_rejects_non_int_lengths(bad_length):
    with pytest.raises(TypeError, match="min_length must be an int"):
        iter_problems(min_length=bad_length)
    with pytest.raises(TypeError, match="max_length must be an int"):
        iter_problems(max_length=bad_length)


def test_add_common_dataset_args_defaults_and_parsing():
    parser = argparse.ArgumentParser()
    add_common_dataset_args(parser)

    defaults = parser.parse_args([])
    assert defaults.bases == [2, 4, 8, 10]
    assert defaults.min_length == 1
    assert defaults.max_length == 20
    assert defaults.exclude_min_length is None
    assert defaults.exclude_max_length is None
    assert defaults.p_prior == 0.0
    assert defaults.permuted_canonical is False
    assert defaults.p_chain == 0.25
    assert defaults.embedding_mode is EmbeddingMode.TOKEN_TYPE_PE
    assert defaults.seed == 42

    args = parser.parse_args(
        [
            "--bases", "3", "12",
            "--min-length", "21",
            "--max-length", "40",
            "--exclude-min-length", "25",
            "--exclude-max-length", "30",
            "--p-prior", "0.5",
            "--permuted-canonical",
            "--p-chain", "0.0",
            "--embedding-mode", "nope",
            "--seed", "7",
        ]
    )  # fmt: skip
    assert args.bases == [3, 12]
    assert args.min_length == 21
    assert args.max_length == 40
    assert args.exclude_min_length == 25
    assert args.exclude_max_length == 30
    assert args.p_prior == 0.5
    assert args.permuted_canonical is True
    assert args.p_chain == 0.0
    assert args.embedding_mode is EmbeddingMode.NOPE
    assert args.seed == 7

    with pytest.raises(SystemExit):
        parser.parse_args(["--embedding-mode", "pe"])
