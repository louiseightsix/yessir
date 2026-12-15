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
    delimiter_scoped_positions,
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
    delimiter_scoped_structure_from_leaf_ids,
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
    assert 0 in tree.leaf_bits and tree.leaf_bits[0] > 3.5
    assert tree.delimiter_leaves() == frozenset()

    report = format_tree_report(tree, val_ex[:20], device="cpu")
    assert "Leaves: 1" in report
    assert "Leaf val bits:" in report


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
    # Both streams carry >= 1 bit of entropy, so neither is treated as a constant delimiter.
    assert set(tree.leaf_bits) == {0, 1}
    assert all(bits > 0.8 for bits in tree.leaf_bits.values())
    assert tree.delimiter_leaves() == frozenset()

    pred_seqs = tree.predict_leaf_ids(val_ex[:50], device="cpu")
    flat_true = [g for ex in val_ex[:50] for g in ex.group_labels]
    flat_pred = [p for seq in pred_seqs for p in seq]
    assert adjusted_rand_index(flat_true, flat_pred) > 0.95

    batch = collate_examples(val_ex[:4])
    encoded = tree.encode_structure(batch.input_ids, batch.lengths)
    assert (encoded.chunk_ids == 0).all()
    assert torch.equal(encoded.scoped_group_ids, encoded.leaf_ids)
    # Each alternating stream of 8 items squashes cleanly to positions 0..7.
    expected_pos = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7])
    assert torch.equal(encoded.within_group_positions[0], expected_pos)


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
    tree.leaf_bits = {0: 2.31, 1: 0.0004, 2: 3.32}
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
    assert loaded.leaf_bits == tree.leaf_bits
    assert loaded.delimiter_leaves() == frozenset({1})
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


def test_delimiter_scoped_structure_handles_successor_addition_and_interleaved() -> (
    None
):
    # Leaf ids: 0=alphabet, 1=[SEP] (delimiter), 2=digit/draw, 3=carry.
    # Row 0 (successor_prefix): [BOS] s0 s1 [SEP] x0 x1 x2 x3 [SEP] o0 o1 o2
    # Row 1 (addition):         s0 s1 [SEP] a0 a1 a2 [SEP] b0 b1 [SEP] o0 c1 o1 c2 o2 c3
    row_succ = [0, 0, 0, 1, 2, 2, 2, 2, 1, 2, 2, 2]
    row_add = [0, 0, 1, 2, 2, 2, 1, 2, 2, 1, 2, 3, 2, 3, 2, 3]
    lengths = torch.tensor([len(row_succ), len(row_add)])
    max_len = len(row_add)
    leaf_ids = torch.zeros((2, max_len), dtype=torch.long)
    leaf_ids[0, : len(row_succ)] = torch.tensor(row_succ, dtype=torch.long)
    leaf_ids[1, : len(row_add)] = torch.tensor(row_add, dtype=torch.long)
    # Fill padding with a non-zero delimiter leaf to ensure padding never increments chunks.
    leaf_ids[0, len(row_succ) :] = 1

    enc = delimiter_scoped_structure_from_leaf_ids(
        leaf_ids, lengths, delimiter_leaves={1}, num_leaves=4
    )

    # Cross-check against scalar reference helper.
    for b, seq in enumerate((row_succ, row_add)):
        exp_chunks, exp_pos = delimiter_scoped_positions(seq, {1})
        assert tuple(enc.chunk_ids[b, : len(seq)].tolist()) == exp_chunks
        assert tuple(enc.within_group_positions[b, : len(seq)].tolist()) == exp_pos

    # Row 0 (successor): x0..x3 gets 0..3 and o0..o2 resets to 0..2 in distinct canonical groups.
    assert enc.within_group_positions[0, 4:8].tolist() == [0, 1, 2, 3]
    assert enc.within_group_positions[0, 9:12].tolist() == [0, 1, 2]
    assert enc.scoped_group_ids[0, 4].item() != enc.scoped_group_ids[0, 9].item()
    # Padding beyond length is strictly zeroed across all fields.
    assert (enc.leaf_ids[0, len(row_succ) :] == 0).all()
    assert (enc.chunk_ids[0, len(row_succ) :] == 0).all()
    assert (enc.scoped_group_ids[0, len(row_succ) :] == 0).all()
    assert (enc.within_group_positions[0, len(row_succ) :] == 0).all()

    # Row 1 (addition): a -> 0..2, b -> 0..1, and inside final chunk o and c both squash 0, 1, 2!
    assert enc.within_group_positions[1, 3:6].tolist() == [0, 1, 2]
    assert enc.within_group_positions[1, 7:9].tolist() == [0, 1]
    assert enc.within_group_positions[1, 10:16].tolist() == [0, 0, 1, 1, 2, 2]
    # All 3 chunks for digits have distinct canonical scoped_group_ids, distinct from carry.
    g_a = enc.scoped_group_ids[1, 3].item()
    g_b = enc.scoped_group_ids[1, 7].item()
    g_o = enc.scoped_group_ids[1, 10].item()
    g_c = enc.scoped_group_ids[1, 11].item()
    assert len({g_a, g_b, g_o, g_c}) == 4


def test_delimiter_scoped_structure_is_order_invariant_without_delimiters() -> None:
    # Shuffled-bag style: leaf 0 and leaf 1 appear in opposite orders across rows.
    seqs = [
        [0, 1, 1, 0, 0, 1],
        [1, 0, 0, 1, 1, 0],
    ]
    leaf_ids = torch.tensor(seqs, dtype=torch.long)
    lengths = torch.tensor([6, 6])

    enc = delimiter_scoped_structure_from_leaf_ids(
        leaf_ids, lengths, delimiter_leaves=set(), num_leaves=2
    )
    assert (enc.chunk_ids == 0).all()
    # Canonical scoped_group_ids equal leaf_ids regardless of which group appeared first.
    assert torch.equal(enc.scoped_group_ids, leaf_ids)
    assert enc.within_group_positions[0].tolist() == [0, 0, 1, 1, 2, 2]
    assert enc.within_group_positions[1].tolist() == [0, 0, 1, 1, 2, 2]
