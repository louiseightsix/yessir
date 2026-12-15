"""Tests for `experiments.structure_discovery.tree` (dual-context unified MDL tree)."""

from __future__ import annotations

from pathlib import Path

import torch

from experiments.structure_discovery.datasets import (
    DatasetName,
    iter_dataset,
    sample_dataset,
)
from experiments.structure_discovery.metrics import (
    adjusted_rand_index,
    contiguous_run_ids_and_ranks,
)
from experiments.structure_discovery.predictor import (
    LeafCrossPredictor,
    collate_examples,
    one_hot_leaf_probs,
)
from experiments.structure_discovery.tree import (
    DualContextSplitter,
    MDLStructureTree,
    SplitRecord,
    TreeGrowthConfig,
    apply_binary_split,
    contiguous_runs_from_leaf_ids,
    format_tree_report,
    grow_mdl_tree,
    leaf_bic_cost_bits,
    load_tree,
    save_tree,
)


def test_dual_context_splitter_is_strictly_blind_to_self_and_padding() -> None:
    examples = sample_dataset(DatasetName.REGIME_BLOCKS, 4, seed=1)
    batch = collate_examples(examples)
    torch.manual_seed(0)
    splitter = DualContextSplitter(
        num_parent_leaves=2, d_model=32, n_heads=4, n_layers=2, d_ff=64
    )
    splitter.eval()

    parent = one_hot_leaf_probs(
        torch.zeros_like(batch.input_ids), 2, lengths=batch.lengths
    )
    logits_base = splitter(batch.input_ids, parent, batch.lengths)

    # Mutate position t = 3 in sequence 0 AND all padded positions.
    mutated = batch.input_ids.clone()
    mutated[0, 3] = (int(mutated[0, 3].item()) + 11) % 200
    mutated[~batch.valid_mask] = 123
    logits_mut = splitter(mutated, parent, batch.lengths)

    # Position t = 3's own split logit must be completely blind to x_3!
    assert torch.allclose(logits_base[0, 3], logits_mut[0, 3], atol=1e-6)
    # Other sequences unaffected by padding mutations.
    for b in range(1, 4):
        lb = int(batch.lengths[b].item())
        assert torch.allclose(logits_base[b, :lb], logits_mut[b, :lb], atol=1e-6)


def test_multidepth_tree_plus_predictor_has_zero_self_leakage() -> None:
    """Verify a 2-depth unified `MDLStructureTree` + `LeafCrossPredictor` leaks zero info from `x_t` to `logits[t]`."""
    examples = sample_dataset(DatasetName.SUCCESSOR, 3, seed=7)
    batch = collate_examples(examples)
    torch.manual_seed(42)

    tree = MDLStructureTree()
    for depth, (num_parent, split_leaf) in enumerate([(1, 0), (2, 1)], start=1):
        sp = DualContextSplitter(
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
                bic_cost_bits=0.01,
                net_gain_bits=0.99,
                z_score=10.0,
                left_fraction=0.5,
                right_fraction=0.5,
                accepted=True,
                reason="accepted",
                splitter=sp,
            )
        )
        tree.num_leaves += 1

    predictor = LeafCrossPredictor(num_leaves=3)
    with torch.no_grad():
        predictor.unigram.normal_(0.0, 0.3)
        predictor.w_hist.normal_(0.0, 0.3)
    predictor.eval()

    with torch.no_grad():
        probs_base = tree.assign_leaf_probs(batch.input_ids, batch.lengths, hard=False)
        logits_base, _, _ = predictor(batch, probs_base)

        # Mutate token t = 5 in sequence 0.
        mutated_ids = batch.input_ids.clone()
        mutated_ids[0, 5] = (int(mutated_ids[0, 5].item()) + 13) % 200
        mutated_batch = type(batch)(
            input_ids=mutated_ids,
            lengths=batch.lengths,
            true_labels=batch.true_labels,
        )
        probs_mut = tree.assign_leaf_probs(mutated_ids, batch.lengths, hard=False)
        logits_mut, _, _ = predictor(mutated_batch, probs_mut)

    # Position t = 5's leaf probabilities AND byte logits must be strictly blind to x_5.
    assert torch.allclose(probs_base[0, 5], probs_mut[0, 5], atol=1e-6)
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
        predictor_eval_steps=100,
        min_z_score=3.0,
        seed=0,
    )
    tree = grow_mdl_tree(
        train_ex,
        val_ex,
        train_stream=iter_dataset(DatasetName.WHITE_NOISE, seed=42),
        config=config,
        device="cpu",
    )
    assert tree.num_leaves == 1
    assert len(tree.accepted_splits) == 0
    assert len(tree.history) == 1
    assert not tree.history[0].accepted

    report = format_tree_report(tree, val_ex[:20], device="cpu")
    assert "Leaves: 1" in report


def test_grow_mdl_tree_discovers_exact_interleaved_alternation() -> None:
    train_ex = sample_dataset(DatasetName.INTERLEAVED, 200, seed=50)
    val_ex = sample_dataset(DatasetName.INTERLEAVED, 200, seed=51)
    config = TreeGrowthConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        split_steps=120,
        batch_size=32,
        predictor_eval_steps=120,
        min_z_score=3.0,
        max_depth=2,
        max_leaves=4,
        seed=0,
    )
    tree = grow_mdl_tree(
        train_ex,
        val_ex,
        train_stream=iter_dataset(DatasetName.INTERLEAVED, seed=52),
        config=config,
        device="cpu",
    )
    assert tree.num_leaves == 2
    assert tree.final_bits < tree.root_bits - 0.4

    pred_seqs = tree.predict_leaf_ids(val_ex[:50], device="cpu")
    flat_true = [g for ex in val_ex[:50] for g in ex.group_labels]
    flat_pred = [p for seq in pred_seqs for p in seq]
    assert adjusted_rand_index(flat_true, flat_pred) > 0.95


def test_leaf_bic_cost_bits_scales_as_expected() -> None:
    # Larger active vocabulary costs more; more tokens amortises the cost downward.
    c_small = leaf_bic_cost_bits(active_vocab_size=10, num_eval_tokens=10_000)
    c_large_vocab = leaf_bic_cost_bits(active_vocab_size=30, num_eval_tokens=10_000)
    c_more_tokens = leaf_bic_cost_bits(active_vocab_size=10, num_eval_tokens=40_000)
    assert 0.0 < c_more_tokens < c_small < c_large_vocab


def test_contiguous_runs_from_leaf_ids_matches_scalar_helper() -> None:
    seqs = [
        [0, 1, 1, 1, 2, 3, 3, 2, 3, 3],
        [4, 4, 0, 0, 0],
    ]
    lengths = torch.tensor([len(s) for s in seqs])
    leaf_ids = torch.zeros((2, 10), dtype=torch.long)
    for b, seq in enumerate(seqs):
        leaf_ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long)

    run_ids, run_ranks = contiguous_runs_from_leaf_ids(leaf_ids, lengths)
    for b, seq in enumerate(seqs):
        exp_runs, exp_ranks = contiguous_run_ids_and_ranks(seq)
        assert tuple(run_ids[b, : len(seq)].tolist()) == exp_runs
        assert tuple(run_ranks[b, : len(seq)].tolist()) == exp_ranks
    # Padded positions must be zeroed.
    assert (run_ids[1, 5:] == 0).all()
    assert (run_ranks[1, 5:] == 0).all()


def test_save_and_load_tree_roundtrip(tmp_path: Path) -> None:
    examples = sample_dataset(DatasetName.SUCCESSOR_PREFIX, 6, seed=9)
    batch = collate_examples(examples)
    torch.manual_seed(123)

    tree = MDLStructureTree()
    tree.root_bits = 3.5
    tree.final_bits = 2.1
    for depth, (num_parent, split_leaf) in enumerate([(1, 0), (2, 1)], start=1):
        sp = DualContextSplitter(
            num_parent_leaves=num_parent, d_model=32, n_heads=4, n_layers=2, d_ff=64
        )
        sp.eval()
        tree.accepted_splits.append(
            SplitRecord(
                parent_leaf=split_leaf,
                left_leaf=split_leaf,
                right_leaf=num_parent,
                depth=depth,
                parent_bits=3.5 - 0.5 * (depth - 1),
                child_bits=3.5 - 0.5 * depth,
                gain_bits=0.5,
                bic_cost_bits=0.01,
                net_gain_bits=0.49,
                z_score=15.0,
                left_fraction=0.5,
                right_fraction=0.5,
                accepted=True,
                reason="accepted",
                splitter=sp,
            )
        )
        tree.num_leaves += 1
        tree.leaf_depths[split_leaf] = depth
        tree.leaf_depths[num_parent] = depth

    ckpt_path = save_tree(tree, tmp_path / "tree.pt")
    loaded = load_tree(ckpt_path, device="cpu")

    assert loaded.num_leaves == tree.num_leaves
    assert loaded.leaf_depths == tree.leaf_depths
    assert loaded.root_bits == tree.root_bits
    assert loaded.final_bits == tree.final_bits
    assert len(loaded.accepted_splits) == len(tree.accepted_splits)

    with torch.no_grad():
        probs_orig = tree.assign_leaf_probs(batch.input_ids, batch.lengths, hard=False)
        probs_loaded = loaded.assign_leaf_probs(
            batch.input_ids, batch.lengths, hard=False
        )
    assert torch.equal(probs_orig, probs_loaded)
    assert loaded.predict_leaf_ids(examples) == tree.predict_leaf_ids(examples)
