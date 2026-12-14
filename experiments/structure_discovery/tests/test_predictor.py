"""Tests for `experiments.structure_discovery.predictor`."""

from __future__ import annotations

import itertools
import math
import random

import pytest
import torch

from experiments.structure_discovery.datasets import DatasetName, sample_dataset
from experiments.structure_discovery.predictor import (
    BottleneckedCrossPredictor,
    StructureToken,
    collate_masked_examples,
    fit_predictor_on_fixed_leaves,
    nll_bits,
    one_hot_leaf_probs,
)


def _remap_labels(labels: torch.Tensor, mapping: dict[int, int]) -> torch.Tensor:
    out = labels.clone()
    for src, dst in mapping.items():
        out[labels == src] = dst
    return out


def test_predictor_strictly_ignores_target_and_padding_tokens() -> None:
    examples = sample_dataset(DatasetName.SUCCESSOR, 8, seed=1)
    batch = collate_masked_examples(examples, rng=random.Random(2))
    assert (
        batch.masked_input_ids[torch.arange(8), batch.target_pos]
        == int(StructureToken.MASK)
    ).all()

    torch.manual_seed(0)
    predictor = BottleneckedCrossPredictor(num_leaves=4)
    leaf_probs = torch.softmax(
        torch.randn(8, batch.masked_input_ids.size(1), 4), dim=-1
    )

    logits_base = predictor(
        batch.masked_input_ids, leaf_probs, batch.target_pos, batch.lengths
    )

    # Mutate masked_input_ids at target_pos, leaf_probs at target_pos, and all PAD positions.
    mutated_ids = batch.masked_input_ids.clone()
    mutated_ids[torch.arange(8), batch.target_pos] = 77
    max_len = mutated_ids.size(1)
    pad_mask = torch.arange(max_len).unsqueeze(0) >= batch.lengths.unsqueeze(1)
    mutated_ids[pad_mask] = 99

    mutated_probs = leaf_probs.clone()
    mutated_probs[torch.arange(8), batch.target_pos] = 0.0
    mutated_probs[pad_mask] = 1.0

    logits_mutated = predictor(
        mutated_ids, mutated_probs, batch.target_pos, batch.lengths
    )
    assert torch.equal(logits_base, logits_mutated)


def test_predictor_gradients_flow_to_visible_leaf_probs() -> None:
    examples = sample_dataset(DatasetName.REGIME_BLOCKS, 6, seed=3)
    batch = collate_masked_examples(examples, rng=random.Random(4))
    predictor = BottleneckedCrossPredictor(num_leaves=2)

    raw = torch.randn(6, batch.masked_input_ids.size(1), 2, requires_grad=True)
    leaf_probs = torch.softmax(raw, dim=-1)
    logits = predictor(
        batch.masked_input_ids, leaf_probs, batch.target_pos, batch.lengths
    )
    loss = nll_bits(logits, batch.target_tokens).mean()
    loss.backward()

    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
    assert raw.grad.abs().sum().item() > 0.0
    # Default include_curr_leaf=False: gradient at target_pos itself is exactly zero.
    assert (raw.grad[torch.arange(6), batch.target_pos] == 0.0).all()


def test_white_noise_arbitrary_split_does_not_compress() -> None:
    train_batch = collate_masked_examples(
        sample_dataset(DatasetName.WHITE_NOISE, 400, seed=10), rng=random.Random(12)
    )
    val_batch = collate_masked_examples(
        sample_dataset(DatasetName.WHITE_NOISE, 400, seed=11), rng=random.Random(13)
    )

    root_train = one_hot_leaf_probs(
        torch.zeros_like(train_batch.masked_input_ids), 1, lengths=train_batch.lengths
    )
    root_val = one_hot_leaf_probs(
        torch.zeros_like(val_batch.masked_input_ids), 1, lengths=val_batch.lengths
    )
    _, root_eval = fit_predictor_on_fixed_leaves(
        train_batch, root_train, val_batch, root_val, num_leaves=1, steps=150, seed=0
    )

    # Arbitrary byte-value split (0..9 vs 10..19) on visible tokens.
    split_train = one_hot_leaf_probs(
        (train_batch.masked_input_ids >= 10).long(), 2, lengths=train_batch.lengths
    )
    split_val = one_hot_leaf_probs(
        (val_batch.masked_input_ids >= 10).long(), 2, lengths=val_batch.lengths
    )
    _, split_eval = fit_predictor_on_fixed_leaves(
        train_batch, split_train, val_batch, split_val, num_leaves=2, steps=150, seed=0
    )

    # True entropy is log2(20) ≈ 4.322 bits; arbitrary split must not beat root.
    assert root_eval.mean_bits == pytest.approx(math.log2(20), abs=0.25)
    assert split_eval.mean_bits >= root_eval.mean_bits - 0.05


@pytest.mark.parametrize(
    ("dataset", "num_leaves", "min_gain_bits"),
    [
        (DatasetName.SHUFFLED_BAG, 2, 0.5),
        (DatasetName.INTERLEAVED, 2, 0.3),
        (DatasetName.REGIME_BLOCKS, 2, 0.3),
        (DatasetName.SUCCESSOR, 7, 1.0),
    ],
)
def test_oracle_groups_compress_all_structured_datasets(
    dataset: DatasetName,
    num_leaves: int,
    min_gain_bits: float,
) -> None:
    train_batch = collate_masked_examples(
        sample_dataset(dataset, 500, seed=20), rng=random.Random(22)
    )
    val_batch = collate_masked_examples(
        sample_dataset(dataset, 500, seed=21), rng=random.Random(23)
    )

    root_train = one_hot_leaf_probs(
        torch.zeros_like(train_batch.masked_input_ids), 1, lengths=train_batch.lengths
    )
    root_val = one_hot_leaf_probs(
        torch.zeros_like(val_batch.masked_input_ids), 1, lengths=val_batch.lengths
    )
    _, root_eval = fit_predictor_on_fixed_leaves(
        train_batch, root_train, val_batch, root_val, num_leaves=1, steps=150, seed=0
    )

    oracle_train = one_hot_leaf_probs(
        train_batch.true_labels, num_leaves, lengths=train_batch.lengths
    )
    oracle_val = one_hot_leaf_probs(
        val_batch.true_labels, num_leaves, lengths=val_batch.lengths
    )
    _, oracle_eval = fit_predictor_on_fixed_leaves(
        train_batch,
        oracle_train,
        val_batch,
        oracle_val,
        num_leaves=num_leaves,
        steps=150,
        seed=0,
    )

    gain = root_eval.mean_bits - oracle_eval.mean_bits
    assert gain >= min_gain_bits, (
        f"{dataset}: expected >= {min_gain_bits:.2f} bits gain, "
        f"got root={root_eval.mean_bits:.3f}, oracle={oracle_eval.mean_bits:.3f} (gain={gain:.3f})"
    )


def test_successor_coarse_to_mid_hierarchy_compresses_monotonically() -> None:
    """Verify the two major type-level splits of `successor` (`delims`, `alphabet` vs `draws`) compress strongly."""
    train_batch = collate_masked_examples(
        sample_dataset(DatasetName.SUCCESSOR, 500, seed=30), rng=random.Random(32)
    )
    val_batch = collate_masked_examples(
        sample_dataset(DatasetName.SUCCESSOR, 500, seed=31), rng=random.Random(33)
    )

    # True labels: 0=bos, 1=sep, 2=eos, 3=alphabet, 4=offset, 5=input, 6=output
    stages: list[tuple[str, int, dict[int, int]]] = [
        ("root", 1, {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}),
        ("delims_vs_symbols", 2, {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1}),
        ("alphabet_vs_draws", 3, {0: 0, 1: 0, 2: 0, 3: 1, 4: 2, 5: 2, 6: 2}),
    ]

    scores: list[tuple[str, float]] = []
    for name, num_leaves, mapping in stages:
        tr_probs = one_hot_leaf_probs(
            _remap_labels(train_batch.true_labels, mapping),
            num_leaves,
            lengths=train_batch.lengths,
        )
        va_probs = one_hot_leaf_probs(
            _remap_labels(val_batch.true_labels, mapping),
            num_leaves,
            lengths=val_batch.lengths,
        )
        _, result = fit_predictor_on_fixed_leaves(
            train_batch,
            tr_probs,
            val_batch,
            va_probs,
            num_leaves=num_leaves,
            steps=150,
            seed=0,
        )
        scores.append((name, result.mean_bits))

    for (prev_name, prev_bits), (curr_name, curr_bits) in itertools.pairwise(scores):
        assert curr_bits < prev_bits - 0.25, (
            f"expected {curr_name} ({curr_bits:.4f} bits) < {prev_name} ({prev_bits:.4f} bits) - 0.25"
        )
