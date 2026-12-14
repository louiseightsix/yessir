"""Tests for `experiments.structure_discovery.predictor` (two-way causal cross-predictor)."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from experiments.structure_discovery.datasets import DatasetName, sample_dataset
from experiments.structure_discovery.predictor import (
    DualCausalCrossPredictor,
    collate_examples,
    fit_predictor_on_fixed_leaves,
    nll_bits,
    one_hot_leaf_probs,
)


def _remap_labels(labels: torch.Tensor, mapping: dict[int, int]) -> torch.Tensor:
    out = labels.clone()
    for src, dst in mapping.items():
        out[labels == src] = dst
    return out


def test_predictor_strictly_excludes_self_and_padding() -> None:
    examples = sample_dataset(DatasetName.REGIME_BLOCKS, 6, seed=1)
    batch = collate_examples(examples)
    torch.manual_seed(0)
    predictor = DualCausalCrossPredictor(num_leaves=3)

    max_len = int(batch.input_ids.size(1))
    fwd_probs = torch.softmax(torch.randn(6, max_len, 3), dim=-1)
    bwd_probs = torch.softmax(torch.randn(6, max_len, 3), dim=-1)

    feats_base = predictor.extract_valid_features(
        batch.input_ids, fwd_probs, bwd_probs, batch.lengths
    )
    logits_base = predictor.predict_from_features(feats_base)

    # Mutate token t = 2 in sequence 0 AND all PAD positions; logits at (b=0, t=2) must be bitwise identical.
    mutated_ids = batch.input_ids.clone()
    mutated_ids[0, 2] = (int(mutated_ids[0, 2].item()) + 17) % 200
    pad_mask = ~batch.valid_mask
    mutated_ids[pad_mask] = 99

    mutated_fwd = fwd_probs.clone()
    mutated_bwd = bwd_probs.clone()
    mutated_fwd[0, 2] = torch.tensor([0.0, 1.0, 0.0])
    mutated_bwd[0, 2] = torch.tensor([0.0, 0.0, 1.0])
    mutated_fwd[pad_mask] = 1.0
    mutated_bwd[pad_mask] = 1.0

    feats_mut = predictor.extract_valid_features(
        mutated_ids, mutated_fwd, mutated_bwd, batch.lengths
    )
    logits_mut = predictor.predict_from_features(feats_mut)

    # Token index 2 in sequence 0 is flat index 2 (since sequence 0 starts at flat index 0).
    assert torch.equal(logits_base[2], logits_mut[2])


def test_predictor_gradients_flow_to_both_fwd_and_bwd_probs() -> None:
    examples = sample_dataset(DatasetName.INTERLEAVED, 4, seed=3)
    batch = collate_examples(examples)
    predictor = DualCausalCrossPredictor(num_leaves=2)

    raw_fwd = torch.randn(4, batch.input_ids.size(1), 2, requires_grad=True)
    raw_bwd = torch.randn(4, batch.input_ids.size(1), 2, requires_grad=True)
    logits, targets, _ = predictor(
        batch.input_ids,
        torch.softmax(raw_fwd, dim=-1),
        torch.softmax(raw_bwd, dim=-1),
        batch.lengths,
    )
    loss = nll_bits(logits, targets).mean()
    loss.backward()

    assert raw_fwd.grad is not None and torch.isfinite(raw_fwd.grad).all()
    assert raw_bwd.grad is not None and torch.isfinite(raw_bwd.grad).all()
    assert raw_fwd.grad.abs().sum().item() > 0.0
    assert raw_bwd.grad.abs().sum().item() > 0.0


def test_white_noise_arbitrary_split_does_not_compress() -> None:
    train_batch = collate_examples(
        sample_dataset(DatasetName.WHITE_NOISE, 150, seed=10)
    )
    val_batch = collate_examples(sample_dataset(DatasetName.WHITE_NOISE, 150, seed=11))

    root_tr = one_hot_leaf_probs(
        torch.zeros_like(train_batch.input_ids), 1, lengths=train_batch.lengths
    )
    root_va = one_hot_leaf_probs(
        torch.zeros_like(val_batch.input_ids), 1, lengths=val_batch.lengths
    )
    _, root_eval = fit_predictor_on_fixed_leaves(
        train_batch,
        root_tr,
        root_tr,
        val_batch,
        root_va,
        root_va,
        num_leaves=1,
        steps=120,
        seed=0,
    )

    split_tr = one_hot_leaf_probs(
        (train_batch.input_ids >= 10).long(), 2, lengths=train_batch.lengths
    )
    split_va = one_hot_leaf_probs(
        (val_batch.input_ids >= 10).long(), 2, lengths=val_batch.lengths
    )
    _, split_eval = fit_predictor_on_fixed_leaves(
        train_batch,
        split_tr,
        split_tr,
        val_batch,
        split_va,
        split_va,
        num_leaves=2,
        steps=120,
        seed=0,
    )

    assert root_eval.mean_bits == pytest.approx(math.log2(20), abs=0.15)
    assert split_eval.mean_bits >= root_eval.mean_bits - 0.03


@pytest.mark.parametrize(
    ("dataset", "num_leaves", "min_gain_bits"),
    [
        (DatasetName.SHUFFLED_BAG, 2, 0.5),
        (DatasetName.INTERLEAVED, 2, 0.3),
        (DatasetName.REGIME_BLOCKS, 2, 0.4),
        (DatasetName.SUCCESSOR, 7, 1.0),
    ],
)
def test_oracle_groups_compress_all_structured_datasets(
    dataset: DatasetName,
    num_leaves: int,
    min_gain_bits: float,
) -> None:
    train_batch = collate_examples(sample_dataset(dataset, 150, seed=20))
    val_batch = collate_examples(sample_dataset(dataset, 150, seed=21))

    root_tr = one_hot_leaf_probs(
        torch.zeros_like(train_batch.input_ids), 1, lengths=train_batch.lengths
    )
    root_va = one_hot_leaf_probs(
        torch.zeros_like(val_batch.input_ids), 1, lengths=val_batch.lengths
    )
    _, root_eval = fit_predictor_on_fixed_leaves(
        train_batch,
        root_tr,
        root_tr,
        val_batch,
        root_va,
        root_va,
        num_leaves=1,
        steps=120,
        seed=0,
    )

    oracle_tr = one_hot_leaf_probs(
        train_batch.true_labels, num_leaves, lengths=train_batch.lengths
    )
    oracle_va = one_hot_leaf_probs(
        val_batch.true_labels, num_leaves, lengths=val_batch.lengths
    )
    _, oracle_eval = fit_predictor_on_fixed_leaves(
        train_batch,
        oracle_tr,
        oracle_tr,
        val_batch,
        oracle_va,
        oracle_va,
        num_leaves=num_leaves,
        steps=120,
        seed=0,
    )

    gain = root_eval.mean_bits - oracle_eval.mean_bits
    assert gain >= min_gain_bits, (
        f"{dataset}: expected >= {min_gain_bits:.2f} bits gain, "
        f"got root={root_eval.mean_bits:.3f}, oracle={oracle_eval.mean_bits:.3f} (gain={gain:.3f})"
    )


def test_successor_coarse_to_mid_hierarchy_compresses_monotonically() -> None:
    train_batch = collate_examples(sample_dataset(DatasetName.SUCCESSOR, 150, seed=30))
    val_batch = collate_examples(sample_dataset(DatasetName.SUCCESSOR, 150, seed=31))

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
            tr_probs,
            val_batch,
            va_probs,
            va_probs,
            num_leaves=num_leaves,
            steps=120,
            seed=0,
        )
        scores.append((name, result.mean_bits))

    for (prev_name, prev_bits), (curr_name, curr_bits) in itertools.pairwise(scores):
        assert curr_bits < prev_bits - 0.25, (
            f"expected {curr_name} ({curr_bits:.4f} bits) < {prev_name} ({prev_bits:.4f} bits) - 0.25"
        )
