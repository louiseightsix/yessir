"""Tests for `experiments.structure_discovery.tree`."""

from __future__ import annotations

import random

import torch

from experiments.structure_discovery.datasets import DatasetName, sample_dataset
from experiments.structure_discovery.predictor import (
    collate_masked_examples,
    one_hot_leaf_probs,
)
from experiments.structure_discovery.tree import (
    BinarySplitter,
    TreeGrowthConfig,
    apply_binary_split,
    format_tree_report,
    grow_mdl_tree,
)


def test_binary_splitter_ignores_padded_positions() -> None:
    examples = sample_dataset(DatasetName.REGIME_BLOCKS, 6, seed=1)
    batch = collate_masked_examples(examples, rng=random.Random(2))
    torch.manual_seed(0)
    splitter = BinarySplitter(
        num_parent_leaves=2, d_model=32, n_heads=4, n_layers=2, d_ff=64
    )
    splitter.eval()

    parent_probs = one_hot_leaf_probs(
        torch.zeros_like(batch.masked_input_ids), 2, lengths=batch.lengths
    )
    logits_base = splitter(batch.masked_input_ids, parent_probs, batch.lengths)

    # Mutate all padded positions; valid positions' logits must stay bitwise identical.
    mutated_ids = batch.masked_input_ids.clone()
    max_len = mutated_ids.size(1)
    pad_mask = torch.arange(max_len).unsqueeze(0) >= batch.lengths.unsqueeze(1)
    mutated_ids[pad_mask] = 123
    logits_mutated = splitter(mutated_ids, parent_probs, batch.lengths)

    valid_mask = ~pad_mask
    assert torch.allclose(
        logits_base[valid_mask], logits_mutated[valid_mask], atol=1e-6
    )


def test_apply_binary_split_preserves_probability_simplex_and_padding() -> None:
    lengths = torch.tensor([3, 5])
    parent = torch.zeros(2, 5, 2)
    parent[0, :3, 0] = 0.7
    parent[0, :3, 1] = 0.3
    parent[1, :5, 0] = 0.4
    parent[1, :5, 1] = 0.6
    logits = torch.randn(2, 5)

    for hard in (False, True):
        child = apply_binary_split(
            parent, logits, split_leaf=0, lengths=lengths, hard=hard, tau=0.5
        )
        assert child.shape == (2, 5, 3)
        # Leaf 1 (not split) is unchanged at valid positions.
        assert torch.allclose(child[0, :3, 1], parent[0, :3, 1])
        assert torch.allclose(child[1, :5, 1], parent[1, :5, 1])
        # Split leaf mass is conserved across (0, 2) and total sums to 1 at valid positions.
        assert torch.allclose(child[0, :3, 0] + child[0, :3, 2], parent[0, :3, 0])
        assert torch.allclose(child[0, :3].sum(dim=-1), torch.ones(3))
        assert torch.allclose(child[1, :5].sum(dim=-1), torch.ones(5))
        # Padded positions are strictly zero.
        assert (child[0, 3:] == 0.0).all()


def test_grow_mdl_tree_stops_at_root_on_white_noise() -> None:
    train_ex = sample_dataset(DatasetName.WHITE_NOISE, 250, seed=40)
    val_ex = sample_dataset(DatasetName.WHITE_NOISE, 250, seed=41)
    config = TreeGrowthConfig(
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        split_steps=40,
        batch_size=64,
        predictor_eval_steps=80,
        min_z_score=3.0,
        seed=0,
    )
    tree = grow_mdl_tree(train_ex, val_ex, config=config, device="cpu")
    assert tree.num_leaves == 1
    assert len(tree.accepted_splits) == 0
    assert len(tree.history) == 1
    assert not tree.history[0].accepted

    report = format_tree_report(tree, val_ex[:20], device="cpu")
    assert "Leaves: 1" in report


def test_grow_mdl_tree_discovers_interleaved_structure() -> None:
    train_ex = sample_dataset(DatasetName.INTERLEAVED, 300, seed=50)
    val_ex = sample_dataset(DatasetName.INTERLEAVED, 300, seed=51)
    config = TreeGrowthConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        split_steps=100,
        batch_size=64,
        predictor_eval_steps=100,
        min_z_score=3.0,
        max_depth=2,
        max_leaves=4,
        seed=0,
    )
    tree = grow_mdl_tree(train_ex, val_ex, config=config, device="cpu")
    assert tree.num_leaves >= 2
    assert tree.final_bits < tree.root_bits - 0.3

    pred_seqs = tree.predict_leaf_ids(val_ex[:50], device="cpu")
    assert len(pred_seqs) == 50
    assert all(
        len(p) == len(ex.tokens) for p, ex in zip(pred_seqs, val_ex[:50], strict=True)
    )
    report = format_tree_report(tree, val_ex[:50], device="cpu")
    assert "Post-hoc eval:" in report
