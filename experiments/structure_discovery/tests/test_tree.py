"""Tests for `experiments.structure_discovery.tree` (two-way causal MDL tree)."""

from __future__ import annotations

import torch

from experiments.structure_discovery.datasets import DatasetName, sample_dataset
from experiments.structure_discovery.predictor import (
    DualCausalCrossPredictor,
    collate_examples,
    one_hot_leaf_probs,
)
from experiments.structure_discovery.tree import (
    DualCausalSplitter,
    MDLStructureTree,
    SplitRecord,
    TreeGrowthConfig,
    apply_binary_split,
    format_tree_report,
    grow_mdl_tree,
)


def test_dual_causal_splitter_strict_directionality_and_padding_invariance() -> None:
    examples = sample_dataset(DatasetName.REGIME_BLOCKS, 4, seed=1)
    batch = collate_examples(examples)
    torch.manual_seed(0)
    splitter = DualCausalSplitter(
        num_parent_leaves=2, d_model=32, n_heads=4, n_layers=2, d_ff=64
    )
    splitter.eval()

    parent = one_hot_leaf_probs(
        torch.zeros_like(batch.input_ids), 2, lengths=batch.lengths
    )
    lf_base, lb_base = splitter(batch.input_ids, parent, parent, batch.lengths)

    # Mutate position t = 3 in sequence 0 AND all padded positions.
    mutated = batch.input_ids.clone()
    mutated[0, 3] = (int(mutated[0, 3].item()) + 11) % 200
    pad_mask = ~batch.valid_mask
    mutated[pad_mask] = 123
    lf_mut, lb_mut = splitter(mutated, parent, parent, batch.lengths)

    # Forward logits at j < 3 must be completely blind to position 3.
    assert torch.allclose(lf_base[0, :3], lf_mut[0, :3], atol=1e-6)
    # Backward logits at j > 3 (up to length) must be completely blind to position 3.
    len0 = int(batch.lengths[0].item())
    assert torch.allclose(lb_base[0, 4:len0], lb_mut[0, 4:len0], atol=1e-6)
    # Other sequences unaffected by padding mutations.
    for b in range(1, 4):
        lb = int(batch.lengths[b].item())
        assert torch.allclose(lf_base[b, :lb], lf_mut[b, :lb], atol=1e-6)
        assert torch.allclose(lb_base[b, :lb], lb_mut[b, :lb], atol=1e-6)


def test_multidepth_tree_plus_predictor_has_zero_self_leakage() -> None:
    """Verify a 2-depth `MDLStructureTree` + `DualCausalCrossPredictor` leaks zero info from `x_t` to `logits[t]`."""
    examples = sample_dataset(DatasetName.SUCCESSOR, 3, seed=7)
    batch = collate_examples(examples)
    torch.manual_seed(42)

    tree = MDLStructureTree()
    for depth, (num_parent, split_leaf) in enumerate([(1, 0), (2, 1)], start=1):
        sp = DualCausalSplitter(
            num_parent_leaves=num_parent, d_model=32, n_heads=4, n_layers=2, d_ff=64
        )
        sp.eval()
        tree.accepted_splits.append(
            SplitRecord(
                parent_leaf=split_leaf,
                left_leaf=split_leaf,
                right_leaf=num_parent,
                depth=depth,
                parent_bits=3.0,
                child_bits=2.0,
                gain_bits=1.0,
                z_score=10.0,
                left_fraction=0.5,
                right_fraction=0.5,
                fwd_bwd_agreement=1.0,
                accepted=True,
                reason="accepted",
                splitter=sp,
            )
        )
        tree.num_leaves += 1

    predictor = DualCausalCrossPredictor(num_leaves=3)
    predictor.eval()

    with torch.no_grad():
        fwd_base, bwd_base = tree.assign_dual_leaf_probs(
            batch.input_ids, batch.lengths, hard=False
        )
        logits_base, _, _ = predictor(
            batch.input_ids, fwd_base, bwd_base, batch.lengths
        )

        # Mutate token t = 5 in sequence 0.
        mutated = batch.input_ids.clone()
        mutated[0, 5] = (int(mutated[0, 5].item()) + 13) % 200
        fwd_mut, bwd_mut = tree.assign_dual_leaf_probs(
            mutated, batch.lengths, hard=False
        )
        logits_mut, _, _ = predictor(mutated, fwd_mut, bwd_mut, batch.lengths)

    # Sequence 0 starts at flat index 0, so position t = 5 is flat index 5.
    assert torch.allclose(logits_base[5], logits_mut[5], atol=1e-5)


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
        assert torch.allclose(child[0, :3, 1], parent[0, :3, 1])
        assert torch.allclose(child[1, :5, 1], parent[1, :5, 1])
        assert torch.allclose(child[0, :3, 0] + child[0, :3, 2], parent[0, :3, 0])
        assert torch.allclose(child[0, :3].sum(dim=-1), torch.ones(3))
        assert torch.allclose(child[1, :5].sum(dim=-1), torch.ones(5))
        assert (child[0, 3:] == 0.0).all()


def test_grow_mdl_tree_stops_at_root_on_white_noise() -> None:
    train_ex = sample_dataset(DatasetName.WHITE_NOISE, 120, seed=40)
    val_ex = sample_dataset(DatasetName.WHITE_NOISE, 120, seed=41)
    config = TreeGrowthConfig(
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        split_steps=30,
        batch_size=32,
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
    train_ex = sample_dataset(DatasetName.INTERLEAVED, 150, seed=50)
    val_ex = sample_dataset(DatasetName.INTERLEAVED, 150, seed=51)
    config = TreeGrowthConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        split_steps=80,
        batch_size=32,
        predictor_eval_steps=80,
        min_z_score=3.0,
        max_depth=2,
        max_leaves=4,
        seed=0,
    )
    tree = grow_mdl_tree(train_ex, val_ex, config=config, device="cpu")
    assert tree.num_leaves >= 2
    assert tree.final_bits < tree.root_bits - 0.3

    pred_seqs = tree.predict_leaf_ids(val_ex[:30], device="cpu")
    assert len(pred_seqs) == 30
    assert all(
        len(p) == len(ex.tokens) for p, ex in zip(pred_seqs, val_ex[:30], strict=True)
    )
    report = format_tree_report(tree, val_ex[:30], device="cpu")
    assert "Post-hoc eval:" in report
