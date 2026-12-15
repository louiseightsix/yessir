"""Tests for `experiments.structure_discovery.datasets` and `metrics`."""

from __future__ import annotations

import pytest

from experiments.addition.reference import reference_add
from experiments.structure_discovery.datasets import (
    DatasetName,
    iter_addition_streams,
    iter_interleaved,
    iter_regime_blocks,
    iter_shuffled_bag,
    iter_successor_prefix_streams,
    iter_successor_streams,
    iter_white_noise,
    sample_dataset,
    sample_ood_dataset,
    sample_ood_splits,
)
from experiments.structure_discovery.metrics import (
    adjusted_rand_index,
    contiguous_run_ids_and_ranks,
    format_cluster_table,
    leaf_purity,
    v_measure,
    within_group_ranks,
)
from experiments.successor.reference import reference_step
from yessir.special_tokens import SpecialToken


@pytest.mark.parametrize("name", list(DatasetName))
def test_sample_dataset_deterministic_and_valid(name: DatasetName) -> None:
    batch_a = sample_dataset(name, 8, seed=42)
    batch_b = sample_dataset(name, 8, seed=42)
    assert batch_a == batch_b
    assert len(batch_a) == 8
    for ex in batch_a:
        assert len(ex.tokens) == len(ex.group_labels)
        assert all(0 <= t <= 255 for t in ex.tokens)
        assert all(0 <= g < len(ex.group_names) for g in ex.group_labels)


def test_white_noise_invariants() -> None:
    ex = next(iter_white_noise(seed=7, seq_len=12, pool_size=10))
    assert len(ex.tokens) == 12
    assert set(ex.group_labels) == {0}
    assert ex.group_names == ("noise",)
    assert all(0 <= t < 10 for t in ex.tokens)


def test_shuffled_bag_invariants() -> None:
    stream = iter_shuffled_bag(
        seed=123, num_groups=3, group_vocab_size=8, items_per_group=4
    )
    examples = [next(stream) for _ in range(30)]
    orders_seen = set()
    for ex in examples:
        assert len(ex.tokens) == 12
        assert ex.group_names == ("group_0", "group_1", "group_2")
        # Each group contributes 4 distinct bytes from its disjoint range.
        for g in range(3):
            group_tokens = [
                t for t, lbl in zip(ex.tokens, ex.group_labels, strict=True) if lbl == g
            ]
            assert len(group_tokens) == 4
            assert len(set(group_tokens)) == 4
            assert all(g * 8 <= t < (g + 1) * 8 for t in group_tokens)
        orders_seen.add(ex.group_labels)
    # Shuffling produces many distinct group orderings (not contiguous blocks).
    assert len(orders_seen) > 20


def test_interleaved_invariants() -> None:
    stream = iter_interleaved(seed=9, n_pairs=6, vocab_a=10, vocab_b=2)
    examples = [next(stream) for _ in range(25)]
    for ex in examples:
        assert len(ex.tokens) == 12
        assert ex.group_labels == (0, 1) * 6
        assert ex.group_names == ("stream_a", "stream_b")
        evens = ex.tokens[0::2]
        odds = ex.tokens[1::2]
        assert all(0 <= t < 10 for t in evens)
        assert all(0 <= t < 2 for t in odds)
    # Stream A genuinely overlaps with Stream B's {0, 1} bytes across samples.
    all_evens = {t for ex in examples for t in ex.tokens[0::2]}
    assert 0 in all_evens and 1 in all_evens and max(all_evens) >= 5


def test_regime_blocks_invariants() -> None:
    stream = iter_regime_blocks(
        seed=5,
        num_groups=2,
        min_block_len=4,
        max_block_len=8,
        subset_size=4,
        pool_size=20,
    )
    examples = [next(stream) for _ in range(25)]
    lengths_seen = set()
    for ex in examples:
        assert ex.group_names == ("regime_0", "regime_1")
        block_0 = [t for t, g in zip(ex.tokens, ex.group_labels, strict=True) if g == 0]
        block_1 = [t for t, g in zip(ex.tokens, ex.group_labels, strict=True) if g == 1]
        assert 4 <= len(block_0) <= 8
        assert 4 <= len(block_1) <= 8
        # Blocks are contiguous (all 0s before all 1s) and draw from disjoint subsets.
        assert ex.group_labels == (0,) * len(block_0) + (1,) * len(block_1)
        assert set(block_0).isdisjoint(set(block_1))
        assert len(set(block_0)) <= 4 and len(set(block_1)) <= 4
        lengths_seen.add((len(block_0), len(block_1)))
    assert len(lengths_seen) > 5


def test_successor_stream_matches_reference() -> None:
    stream = iter_successor_streams(seed=11)
    bos, sep, eos = int(SpecialToken.BOS), int(SpecialToken.SEP), int(SpecialToken.EOS)
    for _ in range(10):
        ex = next(stream)
        assert ex.tokens[0] == bos and ex.group_labels[0] == 0
        assert ex.tokens[-1] == eos and ex.group_labels[-1] == 2
        sep_positions = [i for i, tok in enumerate(ex.tokens) if tok == sep]
        assert len(sep_positions) == 3
        s1, s2, s3 = sep_positions
        alphabet = ex.tokens[1:s1]
        offset_sym = ex.tokens[s1 + 1 : s2]
        x = ex.tokens[s2 + 1 : s3]
        out = ex.tokens[s3 + 1 : -1]
        assert len(offset_sym) == 1
        assert len(x) == len(out) == 8
        offset = alphabet.index(offset_sym[0])
        expected_out = tuple(
            reference_step(alphabet, x, k, offset=offset)[0] for k in range(len(x))
        )
        assert out == expected_out


def test_addition_stream_matches_reference() -> None:
    stream = iter_addition_streams(seed=17)
    bos, sep, eos = int(SpecialToken.BOS), int(SpecialToken.SEP), int(SpecialToken.EOS)
    for _ in range(10):
        ex = next(stream)
        assert ex.tokens[0] == bos and ex.group_labels[0] == 0
        assert ex.tokens[-1] == eos and ex.group_labels[-1] == 2
        sep_positions = [i for i, tok in enumerate(ex.tokens) if tok == sep]
        assert len(sep_positions) == 3
        s1, s2, s3 = sep_positions
        alphabet = ex.tokens[1:s1]
        a = ex.tokens[s1 + 1 : s2]
        b = ex.tokens[s2 + 1 : s3]
        trace = ex.tokens[s3 + 1 : -1]
        steps = reference_add(alphabet, a, b)
        expected_trace = tuple(
            tok for step in steps for tok in (step.sum_digit, step.carry_out)
        )
        assert trace == expected_trace
        # Verify alternating sum_digit (6) / carry (7) labels and binary carry values in {s_0, s_1}.
        trace_labels = ex.group_labels[s3 + 1 : -1]
        assert trace_labels == tuple(6 if i % 2 == 0 else 7 for i in range(len(trace)))
        carries = trace[1::2]
        assert all(c in alphabet[:2] for c in carries)


def test_sample_ood_dataset_splits() -> None:
    assert sample_ood_dataset(DatasetName.WHITE_NOISE, 4, seed=1) is None
    for name, min_expected_len in [
        (DatasetName.SHUFFLED_BAG, 14),
        (DatasetName.SHUFFLED_BAG_3, 21),
        (DatasetName.INTERLEAVED, 32),
        (DatasetName.REGIME_BLOCKS, 24),
        (DatasetName.SUCCESSOR, 36),
        (DatasetName.ADDITION, 26),
    ]:
        ood = sample_ood_dataset(name, 5, seed=2)
        assert ood is not None and len(ood) == 5
        assert all(len(ex.tokens) >= min_expected_len for ex in ood)

    # Variable-length training varies lengths across examples and provides OOD-interp + OOD-extrap.
    var_bag = sample_dataset(
        DatasetName.SHUFFLED_BAG, 30, seed=3, variable_lengths=True
    )
    assert {len(ex.tokens) for ex in var_bag} == {6, 8, 12}
    bag_splits = sample_ood_splits(
        DatasetName.SHUFFLED_BAG, 5, seed=4, variable_lengths=True
    )
    assert set(bag_splits) == {"OOD-interp", "OOD-extrap"}
    assert all(len(ex.tokens) == 10 for ex in bag_splits["OOD-interp"])
    assert all(len(ex.tokens) == 14 for ex in bag_splits["OOD-extrap"])

    var_succ = sample_dataset(DatasetName.SUCCESSOR, 40, seed=5, variable_lengths=True)
    x_lens = {sum(1 for g in ex.group_labels if g == 5) for ex in var_succ}
    assert x_lens == {4, 6, 8, 10}
    succ_splits = sample_ood_splits(
        DatasetName.SUCCESSOR, 10, seed=6, variable_lengths=True
    )
    assert set(succ_splits) == {"OOD-interp", "OOD-extrap"}
    assert all(
        sum(1 for g in ex.group_labels if g == 5) in {5, 7, 9}
        for ex in succ_splits["OOD-interp"]
    )
    assert all(
        sum(1 for g in ex.group_labels if g == 5) == 12
        for ex in succ_splits["OOD-extrap"]
    )

    add_splits = sample_ood_splits(DatasetName.ADDITION, 5, seed=7)
    assert set(add_splits) == {"OOD-interp", "OOD-extrap"}


def test_clustering_metrics_permutation_invariance_and_edge_cases() -> None:
    true = [0, 0, 0, 1, 1, 1, 2, 2]
    permuted = [5, 5, 5, 2, 2, 2, 9, 9]
    assert adjusted_rand_index(true, permuted) == pytest.approx(1.0)
    h, c, v = v_measure(true, permuted)
    assert (h, c, v) == (pytest.approx(1.0), pytest.approx(1.0), pytest.approx(1.0))
    assert leaf_purity(true, permuted) == pytest.approx(1.0)

    # Over-splitting: homogeneity stays 1.0 while completeness drops < 1.0.
    over_split = [0, 0, 1, 2, 2, 3, 4, 4]
    h_over, c_over, v_over = v_measure(true, over_split)
    assert h_over == pytest.approx(1.0)
    assert 0.0 < c_over < 1.0
    assert 0.0 < v_over < 1.0

    # Under-splitting (merging 1 and 2): completeness stays 1.0 while homogeneity drops.
    under_split = [0, 0, 0, 1, 1, 1, 1, 1]
    h_under, c_under, _ = v_measure(true, under_split)
    assert c_under == pytest.approx(1.0)
    assert 0.0 < h_under < 1.0

    # White-noise negative control: 1 true cluster, 1 pred cluster -> perfect.
    noise_true = [0] * 10
    assert adjusted_rand_index(noise_true, [0] * 10) == pytest.approx(1.0)
    assert v_measure(noise_true, [0] * 10) == (1.0, 1.0, 1.0)
    # Splitting white noise into 2 clusters drops completeness and ARI to 0.0.
    assert adjusted_rand_index(noise_true, [0] * 5 + [1] * 5) == pytest.approx(0.0)
    assert v_measure(noise_true, [0] * 5 + [1] * 5) == (1.0, 0.0, 0.0)


def test_successor_prefix_stream_invariants() -> None:
    stream = iter_successor_prefix_streams(seed=23)
    bos, sep, eos = int(SpecialToken.BOS), int(SpecialToken.SEP), int(SpecialToken.EOS)
    k_values: set[int] = set()
    corrupted_count = 0
    total_out_tokens = 0
    for _ in range(60):
        ex = next(stream)
        assert ex.tokens[0] == bos and ex.group_labels[0] == 0
        assert eos not in ex.tokens
        sep_pos = [i for i, tok in enumerate(ex.tokens) if tok == sep]
        assert len(sep_pos) == 2
        s1, s2 = sep_pos
        alphabet = ex.tokens[1:s1]
        x = ex.tokens[s1 + 1 : s2]
        out_prefix = ex.tokens[s2 + 1 :]
        assert len(alphabet) == 10 and len(set(alphabet)) == 10
        assert len(x) == 8
        assert 0 <= len(out_prefix) <= 8
        k_values.add(len(out_prefix))
        for j, tok in enumerate(out_prefix):
            clean = reference_step(alphabet, x, j, offset=2)[0]
            assert tok in alphabet
            total_out_tokens += 1
            if tok != clean:
                corrupted_count += 1
    assert k_values == set(range(9))
    assert 0.75 < (corrupted_count / total_out_tokens) < 0.98


def test_within_group_ranks_and_cluster_table() -> None:
    # Contiguous sections
    assert within_group_ranks([0, 0, 0, 1, 1]) == (0, 1, 2, 0, 1)
    # Interleaved streams
    assert within_group_ranks([0, 1, 0, 1, 0, 1]) == (0, 0, 1, 1, 2, 2)
    # Mixed-up bag
    assert within_group_ranks([2, 0, 2, 1, 0, 2]) == (0, 0, 1, 0, 1, 2)

    runs, run_ranks = contiguous_run_ids_and_ranks([0, 1, 1, 1, 2, 3, 3, 2, 3, 3])
    assert runs == (0, 1, 1, 1, 2, 3, 3, 4, 5, 5)
    assert run_ranks == (0, 0, 1, 2, 0, 0, 1, 0, 0, 1)
    assert contiguous_run_ids_and_ranks([]) == ((), ())

    table = format_cluster_table([0, 0, 1, 1], [10, 10, 20, 10], ("alpha", "beta"))
    assert "cluster 10 (n=3, purity=66.7%): alpha=2, beta=1" in table
    assert "cluster 20 (n=1, purity=100.0%): beta=1" in table
