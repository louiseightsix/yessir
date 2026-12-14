"""Tests for `experiments.structure_discovery.predictor` (`LeafCrossPredictor`)."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from experiments.structure_discovery.datasets import DatasetName, sample_dataset
from experiments.structure_discovery.predictor import (
    LeafCrossPredictor,
    collate_examples,
    extract_raw_histograms,
    fit_predictor_on_fixed_leaves,
    nll_bits,
    one_hot_leaf_probs,
)


def _remap_labels(labels: torch.Tensor, mapping: dict[int, int]) -> torch.Tensor:
    out = labels.clone()
    for src, dst in mapping.items():
        out[labels == src] = dst
    return out


def test_raw_histograms_strictly_exclude_self_and_padding() -> None:
    examples = sample_dataset(DatasetName.REGIME_BLOCKS, 4, seed=1)
    batch = collate_examples(examples)
    hists_base = extract_raw_histograms(batch)

    # Mutate position t = 3 in sequence 0 AND all PAD positions.
    mutated_ids = batch.input_ids.clone()
    mutated_ids[0, 3] = (int(mutated_ids[0, 3].item()) + 17) % 200
    mutated_ids[~batch.valid_mask] = 99
    mutated_batch = collate_examples(examples)
    mutated_batch = type(batch)(
        input_ids=mutated_ids,
        lengths=batch.lengths,
        true_labels=batch.true_labels,
    )
    hists_mut = extract_raw_histograms(mutated_batch)

    # Position t = 3 in sequence 0 is flat index 3: its left and right histograms must be bitwise identical.
    assert torch.equal(hists_base.c_left_pres[3], hists_mut.c_left_pres[3])
    assert torch.equal(hists_base.c_left_freq[3], hists_mut.c_left_freq[3])
    assert torch.equal(hists_base.c_right_pres[3], hists_mut.c_right_pres[3])
    assert torch.equal(hists_base.c_right_freq[3], hists_mut.c_right_freq[3])


def test_predictor_gradients_flow_to_leaf_probs() -> None:
    examples = sample_dataset(DatasetName.INTERLEAVED, 4, seed=3)
    batch = collate_examples(examples)
    predictor = LeafCrossPredictor(num_leaves=2)
    with torch.no_grad():
        predictor.unigram.normal_(0.0, 0.2)
        predictor.w_hist.normal_(0.0, 0.2)

    raw = torch.randn(4, batch.input_ids.size(1), 2, requires_grad=True)
    logits, targets, _ = predictor(batch, torch.softmax(raw, dim=-1))
    loss = nll_bits(logits, targets).mean()
    loss.backward()

    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert raw.grad.abs().sum().item() > 0.0


def test_white_noise_arbitrary_split_does_not_compress() -> None:
    train_batch = collate_examples(
        sample_dataset(DatasetName.WHITE_NOISE, 200, seed=10)
    )
    val_batch = collate_examples(sample_dataset(DatasetName.WHITE_NOISE, 200, seed=11))

    root_tr = one_hot_leaf_probs(
        torch.zeros_like(train_batch.input_ids), 1, lengths=train_batch.lengths
    )
    root_va = one_hot_leaf_probs(
        torch.zeros_like(val_batch.input_ids), 1, lengths=val_batch.lengths
    )
    _, root_eval = fit_predictor_on_fixed_leaves(
        train_batch, root_tr, val_batch, root_va, num_leaves=1, steps=150, seed=0
    )

    # Arbitrary position-based split (even vs odd — strictly blind to x_t).
    even_odd_tr = (
        (torch.arange(train_batch.input_ids.size(1)) % 2)
        .unsqueeze(0)
        .expand_as(train_batch.input_ids)
    )
    even_odd_va = (
        (torch.arange(val_batch.input_ids.size(1)) % 2)
        .unsqueeze(0)
        .expand_as(val_batch.input_ids)
    )
    split_tr = one_hot_leaf_probs(even_odd_tr, 2, lengths=train_batch.lengths)
    split_va = one_hot_leaf_probs(even_odd_va, 2, lengths=val_batch.lengths)
    _, split_eval = fit_predictor_on_fixed_leaves(
        train_batch, split_tr, val_batch, split_va, num_leaves=2, steps=150, seed=0
    )

    assert root_eval.mean_bits == pytest.approx(math.log2(20), abs=0.1)
    assert split_eval.mean_bits >= root_eval.mean_bits - 0.02


@pytest.mark.parametrize(
    ("dataset", "num_leaves", "min_gain_bits"),
    [
        (DatasetName.SHUFFLED_BAG, 2, 0.7),
        (DatasetName.INTERLEAVED, 2, 0.4),
        (DatasetName.REGIME_BLOCKS, 2, 0.2),
        (DatasetName.SUCCESSOR, 7, 1.0),
    ],
)
def test_oracle_groups_compress_all_structured_datasets(
    dataset: DatasetName,
    num_leaves: int,
    min_gain_bits: float,
) -> None:
    train_batch = collate_examples(sample_dataset(dataset, 200, seed=20))
    val_batch = collate_examples(sample_dataset(dataset, 200, seed=21))

    root_tr = one_hot_leaf_probs(
        torch.zeros_like(train_batch.input_ids), 1, lengths=train_batch.lengths
    )
    root_va = one_hot_leaf_probs(
        torch.zeros_like(val_batch.input_ids), 1, lengths=val_batch.lengths
    )
    _, root_eval = fit_predictor_on_fixed_leaves(
        train_batch, root_tr, val_batch, root_va, num_leaves=1, steps=200, seed=0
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
        val_batch,
        oracle_va,
        num_leaves=num_leaves,
        steps=200,
        seed=0,
    )

    gain = root_eval.mean_bits - oracle_eval.mean_bits
    assert gain >= min_gain_bits, (
        f"{dataset}: expected >= {min_gain_bits:.2f} bits gain, "
        f"got root={root_eval.mean_bits:.3f}, oracle={oracle_eval.mean_bits:.3f} (gain={gain:.3f})"
    )


def test_successor_coarse_to_mid_hierarchy_compresses_monotonically() -> None:
    train_batch = collate_examples(sample_dataset(DatasetName.SUCCESSOR, 200, seed=30))
    val_batch = collate_examples(sample_dataset(DatasetName.SUCCESSOR, 200, seed=31))

    # True labels: 0=bos, 1=sep, 2=eos, 3=alphabet, 4=offset, 5=input, 6=output
    stages: list[tuple[str, int, dict[int, int]]] = [
        ("root", 1, {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}),
        ("delims_vs_symbols", 2, {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1}),
        ("split_delim_types", 4, {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 3, 6: 3}),
        ("alphabet_vs_draws", 5, {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4}),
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
            steps=200,
            seed=0,
        )
        scores.append((name, result.mean_bits))

    for (prev_name, prev_bits), (curr_name, curr_bits) in itertools.pairwise(scores):
        assert curr_bits < prev_bits - 0.1, (
            f"expected {curr_name} ({curr_bits:.4f} bits) < {prev_name} ({prev_bits:.4f} bits) - 0.1"
        )
