"""Tests for `experiments/successor/variants/cls/dataset.py` and `experiments/successor/variants/ar/dataset.py`."""

import itertools

import pytest

from experiments.successor.config import ClsSupervision
from experiments.successor.inputs import EmbeddingMode, OutputCorruptionType, TokenType
from experiments.successor.reference import reference_step
from experiments.successor.variants.ar.dataset import (
    SuccessorArDataset,
)
from experiments.successor.variants.ar.dataset import (
    main as ar_main,
)
from experiments.successor.variants.cls.dataset import SuccessorClsDataset, main
from yessir.alphabet import SymbolSet
from yessir.dataset import IGNORE_INDEX
from yessir.special_tokens import SpecialToken


def test_dataset_reproducibility_and_seed_variation():
    ds = SuccessorClsDataset(alphabet_size=4, x_length=3, seed=123)
    run1 = list(itertools.islice(ds, 6))
    run2 = list(itertools.islice(ds, 6))
    assert run1 == run2

    ds_other = SuccessorClsDataset(alphabet_size=4, x_length=3, seed=456)
    run_other = list(itertools.islice(ds_other, 6))
    assert run1 != run_other


def test_dataset_matches_reference_step_and_accumulates_output():
    alphabet_size = 5
    x_length = 4
    ds = SuccessorClsDataset(
        alphabet_size=alphabet_size,
        x_length=x_length,
        seed=7,
    )
    item = next(iter(ds))

    # Extract alphabet and input sequence x from the example's sections:
    # [BOS] alphabet[0..B-1] [SEP] x[0..L-1] [SEP] o_0 .. o_{L-2}
    ids = item.example.input_ids
    alphabet = ids[1 : 1 + alphabet_size]
    x_start = 1 + alphabet_size + 1
    x = ids[x_start : x_start + x_length]
    prefix_len = x_start + x_length + 1

    expected_steps = tuple(
        (o_k, int(flag_k))
        for o_k, flag_k in (reference_step(alphabet, x, k) for k in range(x_length))
    )
    expected_output = tuple(o_k for o_k, _ in expected_steps[:-1])
    assert ids[prefix_len:] == expected_output
    assert item.labels[: prefix_len - 1] == ((IGNORE_INDEX, IGNORE_INDEX),) * (
        prefix_len - 1
    )
    assert item.labels[prefix_len - 1 :] == expected_steps


@pytest.mark.parametrize(
    "mode",
    [
        EmbeddingMode.NOPE,
        EmbeddingMode.TOKEN_TYPE_NOPE,
        EmbeddingMode.TOKEN_TYPE_PE,
    ],
)
def test_dataset_respects_embedding_mode(mode: EmbeddingMode):
    ds = SuccessorClsDataset(
        alphabet_size=3,
        x_length=2,
        embedding_mode=mode,
        seed=0,
    )
    item = next(iter(ds))
    ex = item.example

    if mode == EmbeddingMode.NOPE:
        assert ex.token_type_ids is None
        assert ex.position_ids is None
    elif mode == EmbeddingMode.TOKEN_TYPE_NOPE:
        assert ex.token_type_ids is not None
        assert ex.token_type_ids[-1] == TokenType.OUTPUT
        assert ex.position_ids is None
    else:
        assert ex.token_type_ids is not None
        assert ex.position_ids is not None


def test_dataset_samples_only_from_given_symbols_pool():
    pool = SymbolSet.DECIMAL[:3]
    ds = SuccessorClsDataset(alphabet_size=3, x_length=2, symbols=pool, seed=42)
    items = list(itertools.islice(ds, 12))
    for item in items[::2]:
        alphabet = item.example.input_ids[1:4]
        assert set(alphabet) == set(pool)


def test_dataset_canonical_order_when_resample_alphabet_is_false():
    pool = SymbolSet.DECIMAL[:4]
    ds = SuccessorClsDataset(
        alphabet_size=4,
        x_length=3,
        symbols=pool,
        resample_alphabet=False,
        seed=42,
    )
    for item in itertools.islice(ds, 6):
        alphabet = item.example.input_ids[1:5]
        assert alphabet == tuple(pool)


def test_cls_dataset_random_step_mode():
    prefix_len = 1 + 4 + 1 + 3 + 1
    ds_single = SuccessorClsDataset(
        alphabet_size=4,
        x_length=3,
        supervision=ClsSupervision.SINGLE_PASS,
        seed=11,
    )
    single_item = next(iter(ds_single))

    ds_rand = SuccessorClsDataset(
        alphabet_size=4,
        x_length=3,
        supervision=ClsSupervision.RANDOM_STEP,
        seed=11,
    )
    rand_item = next(iter(ds_rand))
    # First problem's alphabet and x match ds_single's first problem.
    assert (
        rand_item.example.input_ids[:prefix_len]
        == single_item.example.input_ids[:prefix_len]
    )
    k = len(rand_item.example) - prefix_len
    assert 0 <= k < 3
    assert len(rand_item.labels) == 2
    assert isinstance(rand_item.labels[0], int)
    assert rand_item.labels == single_item.labels[prefix_len - 1 + k]

    # Verify `step_rng` is decoupled from `iter_problems` on problem 0 (when B == L and
    # resample_alphabet=False, sharing the same seed would force k == index(x[0]) for every seed).
    decoupled = False
    for s in range(20):
        item_s = next(
            iter(
                SuccessorClsDataset(
                    alphabet_size=3,
                    x_length=3,
                    symbols=SymbolSet.DECIMAL[:3],
                    resample_alphabet=False,
                    supervision=ClsSupervision.RANDOM_STEP,
                    seed=s,
                )
            )
        )
        # Prefix length is 1 + 3 + 1 + 3 + 1 = 9; output length is k.
        k = len(item_s.example) - 9
        x0_rank = SymbolSet.DECIMAL[:3].index(item_s.example.input_ids[5])
        if k != x0_rank:
            decoupled = True
            break
    assert decoupled


@pytest.mark.parametrize(
    ("alphabet_size", "x_length", "symbols", "match"),
    [
        (1, 3, SymbolSet.ALL, "alphabet_size must be in 2..240"),
        (241, 3, SymbolSet.ALL, "alphabet_size must be in 2..240"),
        (4, 3, SymbolSet.DECIMAL[:3], "alphabet_size must be in 2..3"),
        (4, 0, SymbolSet.ALL, "x_length must be >= 1"),
        (4, -2, SymbolSet.ALL, "x_length must be >= 1"),
    ],
)
def test_dataset_rejects_invalid_init_args(alphabet_size, x_length, symbols, match):
    with pytest.raises(ValueError, match=match):
        SuccessorClsDataset(
            alphabet_size=alphabet_size, x_length=x_length, symbols=symbols
        )
    with pytest.raises(ValueError, match=match):
        SuccessorArDataset(
            alphabet_size=alphabet_size, x_length=x_length, symbols=symbols
        )


def test_dataset_cli_main_prints_examples(capsys: pytest.CaptureFixture[str]):
    main(
        [
            "-n",
            "2",
            "-B",
            "3",
            "-L",
            "2",
            "--symbol-set",
            "decimal",
            "--symbol-pool-size",
            "3",
            "--embedding-mode",
            "nope",
            "--seed",
            "9",
        ]
    )
    out = capsys.readouterr().out
    assert "Example 0:" in out
    assert "Example 1:" in out
    assert "token_type_ids" not in out
    # Decimal[:3] ('0'=0x30, '1'=0x31, '2'=0x32) only emits 0x30..0x32 symbol bytes.
    assert "0x30" in out


def test_ar_dataset_yields_one_labelled_example_per_problem_and_cli(
    capsys: pytest.CaptureFixture[str],
):
    alphabet_size = 4
    x_length = 3
    ds = SuccessorArDataset(
        alphabet_size=alphabet_size,
        x_length=x_length,
        seed=17,
    )
    item = next(iter(ds))
    prefix_len = 1 + alphabet_size + 1 + x_length + 1
    ids = item.example.input_ids
    alphabet = ids[1 : 1 + alphabet_size]
    x = ids[1 + alphabet_size + 1 : prefix_len - 1]

    expected_output = tuple(reference_step(alphabet, x, k)[0] for k in range(x_length))
    expected_targets = (*expected_output, int(SpecialToken.EOS))
    assert item.labels[: prefix_len - 1] == (IGNORE_INDEX,) * (prefix_len - 1)
    assert item.labels[prefix_len - 1 :] == expected_targets

    ar_main(
        [
            "-n",
            "1",
            "-B",
            "3",
            "-L",
            "2",
            "--symbol-set",
            "decimal",
            "--symbol-pool-size",
            "3",
        ]
    )
    out = capsys.readouterr().out
    assert "Example 0:" in out
    assert "[-100]" in out
    assert "0x30" in out

    # `resample_alphabet=False` keeps fixed canonical prefix `symbols[:alphabet_size]`.
    fixed_ar = SuccessorArDataset(
        alphabet_size=3,
        x_length=2,
        symbols=SymbolSet.DECIMAL,
        resample_alphabet=False,
        seed=5,
    )
    for item_fixed in itertools.islice(fixed_ar, 4):
        assert item_fixed.example.input_ids[1:4] == tuple(b"012")


def test_datasets_multi_alphabet_size_offsets_and_padding_collation(
    capsys: pytest.CaptureFixture[str],
):
    from yessir.batch import collate_labelled

    ar_ds = SuccessorArDataset(
        alphabet_sizes=(3, 6),
        offsets="nonzero",
        include_offset=True,
        x_length=3,
        seed=21,
    )
    cls_ds = SuccessorClsDataset(
        alphabet_sizes=(3, 6),
        offsets="nonzero",
        include_offset=True,
        x_length=3,
        seed=21,
    )
    ar_items = list(itertools.islice(ar_ds, 16))
    cls_items = list(itertools.islice(cls_ds, 16))

    # Both datasets see the same mixed sequence lengths (B=3 vs B=6).
    assert {len(it.example) for it in ar_items} == {3 + 3 + 5 + 3, 6 + 3 + 5 + 3}
    assert {len(it.example) for it in cls_items} == {3 + 3 + 5 + 2, 6 + 3 + 5 + 2}

    # Verify in-context offset symbol matches the label transition on every item.
    for item in cls_items:
        ids = item.example.input_ids
        seps = [i for i, tok in enumerate(ids) if tok == SpecialToken.SEP]
        assert len(seps) == 3
        alphabet = ids[1 : seps[0]]
        offset_sym = ids[seps[0] + 1 : seps[1]]
        assert len(offset_sym) == 1
        offset = alphabet.index(offset_sym[0])
        assert 1 <= offset < len(alphabet)
        x = ids[seps[1] + 1 : seps[2]]
        expected_steps = tuple(
            (o_k, int(flag_k))
            for o_k, flag_k in (
                reference_step(alphabet, x, k, offset=offset) for k in range(len(x))
            )
        )
        assert item.labels[seps[2] :] == expected_steps

    # Mixed-B batches collate cleanly with IGNORE_INDEX right-padding in both variants.
    ar_batch, ar_labels = collate_labelled(ar_items)
    assert ar_batch.input_ids.shape == (16, 6 + 3 + 5 + 3)
    assert ar_labels.shape == (16, 6 + 3 + 5 + 3)
    cls_batch, cls_labels = collate_labelled(cls_items)
    assert cls_batch.input_ids.shape == (16, 6 + 3 + 5 + 2)
    assert cls_labels.shape == (16, 6 + 3 + 5 + 2, 2)

    # Validation errors on dataset init.
    with pytest.raises(ValueError, match="only one of alphabet_size or alphabet_sizes"):
        SuccessorArDataset(alphabet_size=5, alphabet_sizes=(5, 6))
    with pytest.raises(ValueError, match="include_offset must be True"):
        SuccessorClsDataset(alphabet_size=5, offsets=(1, 2), include_offset=False)
    with pytest.raises(ValueError, match="include_offset must be True"):
        SuccessorArDataset(alphabet_size=5, offsets="nonzero", include_offset=False)

    # CLI flags `--alphabet-sizes`, `--offsets`, `--include-offset` work end to end.
    main(
        [
            "-n",
            "1",
            "--alphabet-sizes",
            "4,5",
            "--offsets",
            "1,2",
            "--include-offset",
            "-L",
            "2",
            "--seed",
            "3",
        ]
    )
    assert "Example 0:" in capsys.readouterr().out
    ar_main(
        [
            "-n",
            "1",
            "--alphabet-sizes",
            "4,5",
            "--offsets",
            "nonzero",
            "--include-offset",
            "-L",
            "2",
            "--seed",
            "3",
        ]
    )
    assert "Example 0:" in capsys.readouterr().out


def test_datasets_output_corruption_preserves_problems_and_labels(
    capsys: pytest.CaptureFixture[str],
):
    prefix_len = 1 + 4 + 1 + 3 + 1
    ar_clean = list(
        itertools.islice(SuccessorArDataset(alphabet_size=4, x_length=3, seed=31), 5)
    )
    ar_sep = list(
        itertools.islice(
            SuccessorArDataset(
                alphabet_size=4,
                x_length=3,
                output_corruption_rate=1.0,
                output_corruption_type=OutputCorruptionType.SEP,
                seed=31,
            ),
            5,
        )
    )
    for clean_item, sep_item in zip(ar_clean, ar_sep, strict=True):
        assert clean_item.labels == sep_item.labels
        assert (
            clean_item.example.input_ids[:prefix_len]
            == sep_item.example.input_ids[:prefix_len]
        )
        assert sep_item.example.input_ids[prefix_len:] == (int(SpecialToken.SEP),) * 3

    for supervision in (ClsSupervision.SINGLE_PASS, ClsSupervision.RANDOM_STEP):
        cls_clean = list(
            itertools.islice(
                SuccessorClsDataset(
                    alphabet_size=4,
                    x_length=3,
                    supervision=supervision,
                    seed=31,
                ),
                8,
            )
        )
        cls_sep = list(
            itertools.islice(
                SuccessorClsDataset(
                    alphabet_size=4,
                    x_length=3,
                    supervision=supervision,
                    output_corruption_rate=1.0,
                    output_corruption_type=OutputCorruptionType.SEP,
                    seed=31,
                ),
                8,
            )
        )
        for clean_item, sep_item in zip(cls_clean, cls_sep, strict=True):
            assert clean_item.labels == sep_item.labels
            assert clean_item.example.token_type_ids == sep_item.example.token_type_ids
            assert clean_item.example.position_ids == sep_item.example.position_ids
            assert (
                clean_item.example.input_ids[:prefix_len]
                == sep_item.example.input_ids[:prefix_len]
            )
            out_len = len(sep_item.example) - prefix_len
            assert (
                sep_item.example.input_ids[prefix_len:]
                == (int(SpecialToken.SEP),) * out_len
            )

    # Dataset validation mirrors config rules (including restricted symbol_pool).
    for non_default_type in (
        OutputCorruptionType.OUT_OF_ALPHABET,
        OutputCorruptionType.SEP,
    ):
        with pytest.raises(
            ValueError,
            match="output_corruption_type is unused when output_corruption_rate == 0.0",
        ):
            SuccessorArDataset(
                output_corruption_rate=0.0, output_corruption_type=non_default_type
            )
        with pytest.raises(
            ValueError,
            match="output_corruption_type is unused when output_corruption_rate == 0.0",
        ):
            SuccessorClsDataset(
                output_corruption_rate=0.0, output_corruption_type=non_default_type
            )
    with pytest.raises(ValueError, match="x_length must be >= 2"):
        SuccessorArDataset(x_length=1, output_corruption_rate=0.5)
    with pytest.raises(ValueError, match="requires all alphabet sizes < 240"):
        SuccessorClsDataset(
            alphabet_size=240,
            output_corruption_rate=0.5,
            output_corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
        )
    with pytest.raises(ValueError, match="requires all alphabet sizes < 10"):
        SuccessorArDataset(
            alphabet_size=10,
            symbols=SymbolSet.DECIMAL,
            output_corruption_rate=0.5,
            output_corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
        )
    with pytest.raises(ValueError, match="requires all alphabet sizes < 16"):
        SuccessorClsDataset(
            alphabet_size=16,
            symbols=SymbolSet.ALL[:16],
            output_corruption_rate=0.5,
            output_corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
        )

    # Restricted symbol_pool keeps OUT_OF_ALPHABET replacements inside symbol_pool \ alphabet.
    decimal_set = set(SymbolSet.DECIMAL)
    for ds in (
        SuccessorArDataset(
            alphabet_size=4,
            x_length=3,
            symbols=SymbolSet.DECIMAL,
            output_corruption_rate=1.0,
            output_corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
            seed=19,
        ),
        SuccessorClsDataset(
            alphabet_size=4,
            x_length=3,
            symbols=SymbolSet.DECIMAL,
            output_corruption_rate=1.0,
            output_corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
            seed=19,
        ),
    ):
        for item in itertools.islice(ds, 10):
            alphabet = item.example.input_ids[1:5]
            corrupted_out = item.example.input_ids[prefix_len:]
            assert corrupted_out
            assert set(corrupted_out).issubset(decimal_set - set(alphabet))

    # CLI flags work end to end.
    main(
        [
            "-n",
            "1",
            "--output-corruption-rate",
            "1.0",
            "--output-corruption-type",
            "sep",
        ]
    )
    assert "Example 0:" in capsys.readouterr().out
    ar_main(
        [
            "-n",
            "1",
            "--output-corruption-rate",
            "1.0",
            "--output-corruption-type",
            "out_of_alphabet",
        ]
    )
    assert "Example 0:" in capsys.readouterr().out
