"""Tests for `experiments.structure_discovery.stage2_successor`."""

from __future__ import annotations

import itertools

import pytest
import torch

from experiments.structure_discovery.stage2_successor import (
    BridgeMode,
    Stage2Config,
    StructurallyBridgedTransformer,
    collate_prefix_batch,
    evaluate_stage2_rollout,
    iter_prefix_examples,
    train_stage2,
)
from experiments.structure_discovery.tree import (
    DualContextSplitter,
    MDLStructureTree,
    SplitRecord,
)
from yessir.special_tokens import SpecialToken


def _make_stub_tree(d_model: int = 32) -> MDLStructureTree:
    """Create a deterministic 3-leaf stub tree with leaf 1 marked as a delimiter."""
    torch.manual_seed(7)
    tree = MDLStructureTree()
    tree.root_bits = 3.2
    tree.final_bits = 2.1
    tree.leaf_bits = {0: 2.3, 1: 0.005, 2: 3.3}
    for depth, (num_parent, split_leaf) in enumerate([(1, 0), (2, 1)], start=1):
        splitter = DualContextSplitter(
            num_parent_leaves=num_parent,
            d_model=d_model,
            n_heads=4,
            n_layers=1,
            d_ff=64,
        )
        splitter.eval()
        tree.accepted_splits.append(
            SplitRecord(
                parent_leaf=split_leaf,
                left_leaf=split_leaf,
                right_leaf=num_parent,
                depth=depth,
                parent_bits=3.0,
                child_bits=2.1,
                gain_bits=0.9,
                bic_cost_bits=0.01,
                net_gain_bits=0.89,
                z_score=10.0,
                left_fraction=0.5,
                right_fraction=0.5,
                accepted=True,
                reason="accepted",
                splitter=splitter,
            )
        )
        tree.num_leaves += 1
        tree.leaf_depths[split_leaf] = depth
        tree.leaf_depths[num_parent] = depth
    return tree


@pytest.mark.parametrize("bridge", list(BridgeMode))
def test_backbone_param_count_matches_equipped_crawdad_and_tree_is_frozen(
    bridge: BridgeMode,
) -> None:
    tree = None if bridge == BridgeMode.NONE else _make_stub_tree()
    model = StructurallyBridgedTransformer(bridge=bridge, tree=tree)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Exact parameter count of the 6-layer, 8-head, d_model=512, d_ff=1376 `ar` Transformer.
    assert trainable == 18_978_816
    assert sum(p.numel() for p in model.parameters()) == 18_978_816


@pytest.mark.parametrize("bridge", list(BridgeMode))
def test_right_padding_does_not_affect_final_token_logits(bridge: BridgeMode) -> None:
    tree = None if bridge == BridgeMode.NONE else _make_stub_tree()
    torch.manual_seed(0)
    model = StructurallyBridgedTransformer(
        bridge=bridge, tree=tree, n_layers=2, n_heads=4, d_ff=128
    )
    model.eval()

    examples = list(itertools.islice(iter_prefix_examples(seed=11), 4))
    batch = collate_prefix_batch(examples)
    pad = int(SpecialToken.PAD)
    extra_pad = torch.full((4, 5), pad, dtype=torch.long)
    padded_ids = torch.cat((batch.input_ids, extra_pad), dim=1)

    with torch.no_grad():
        logits_tight = model(batch.input_ids, batch.lengths)
        logits_padded = model(padded_ids, batch.lengths)

    assert logits_tight.shape == (4, 256)
    assert torch.allclose(logits_tight, logits_padded, atol=1e-5)


def test_tree_residual_embedding_layout_and_unit_norms() -> None:
    tree = _make_stub_tree(d_model=32)  # 2 splits -> 64-d residual
    assert tree.residual_dim == 64
    model = StructurallyBridgedTransformer(
        bridge=BridgeMode.TREE_RESIDUAL, tree=tree, n_layers=1, n_heads=4, d_ff=128
    )
    examples = list(itertools.islice(iter_prefix_examples(seed=5), 2))
    batch = collate_prefix_batch(examples)

    with torch.no_grad():
        x0, rope_pos = model._build_initial_residual(batch.input_ids, batch.lengths)

    assert rope_pos is None
    assert x0.shape == (2, batch.input_ids.size(1), 512)
    for b in range(2):
        lb = int(batch.lengths[b].item())
        # Symbol slice 0..255 has exact L2 norm 1.0 on every token.
        assert torch.allclose(x0[b, :lb, :256].norm(dim=-1), torch.ones(lb), atol=1e-5)
        # Tree residual slice 256..320 has unit norm on valid tokens and 0 on padding.
        assert torch.allclose(
            x0[b, :lb, 256:320].norm(dim=-1), torch.ones(lb), atol=1e-5
        )
        if lb < batch.input_ids.size(1):
            assert (x0[b, lb:, 256:320] == 0.0).all()
        # Remaining scratchpad 320..512 is strictly zero.
        assert (x0[b, :, 320:] == 0.0).all()


@pytest.mark.parametrize("bridge", list(BridgeMode))
def test_stage2_smoke_train_and_rollout_eval_id_and_ood(bridge: BridgeMode) -> None:
    tree = None if bridge == BridgeMode.NONE else _make_stub_tree()
    config = Stage2Config(
        bridge=bridge,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        batch_size=4,
        max_steps=2,
        eval_every=2,
        log_every=2,
        num_eval_problems=4,
        eval_batch_size=4,
        x_length=6,
        ood_x_length=10,
        seed=42,
    )
    model, evals = train_stage2(
        config, tree=tree, device="cpu", dtype="float32", verbose=False
    )
    assert set(evals) == {"id", "ood_len_10"}
    for metrics in evals.values():
        assert 0.0 <= metrics.exact_match <= 1.0
        assert 0.0 <= metrics.step_accuracy <= 1.0
        assert 0.0 <= metrics.halt_accuracy <= 1.0

    # Direct rollout call matches deterministic eval.
    direct = evaluate_stage2_rollout(
        model,
        alphabet_size=config.alphabet_size,
        offset=config.offset,
        x_length=config.x_length,
        symbol_pool_size=config.symbol_pool_size,
        num_problems=4,
        eval_batch_size=4,
        seed=config.eval_seed,
        device="cpu",
    )
    assert direct == evals["id"]
