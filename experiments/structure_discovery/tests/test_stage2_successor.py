"""Tests for `experiments.structure_discovery.stage2_successor`."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
import torch

from experiments.structure_discovery.datasets import (
    DatasetName,
    sample_dataset,
    sample_ood_splits,
)
from experiments.structure_discovery.stage2_successor import (
    AttentionMaskMode,
    BridgeMode,
    HeadMode,
    PositionScope,
    RopeHeadFraction,
    RopeLayerSchedule,
    Stage2Config,
    StructurallyBridgedTransformer,
    SupervisionMode,
    _build_prefix_lm_attention_mask,
    _layer_uses_rope,
    _oracle_successor_structure,
    _run_block_with_custom_rope,
    check_tree_causal_parity,
    collate_prefix_batch,
    collate_single_pass_batch,
    evaluate_stage2_rollout,
    iter_prefix_examples,
    iter_single_pass_examples,
    resolve_supervision_mode,
    train_stage2,
)
from experiments.structure_discovery.tree import (
    DualContextSplitter,
    MDLStructureTree,
    SplitRecord,
    delimiter_scoped_structure_from_leaf_ids,
    load_tree,
    save_tree,
)
from yessir.blocks import TransformerBlock
from yessir.dataset import IGNORE_INDEX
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
    needs_tree = bridge in (
        BridgeMode.SCOPED_ROPE,
        BridgeMode.SCOPED_PE,
        BridgeMode.TREE_RESIDUAL,
    )
    tree = _make_stub_tree() if needs_tree else None
    model = StructurallyBridgedTransformer(bridge=bridge, tree=tree)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Exact parameter count of the 6-layer, 8-head, d_model=512, d_ff=1376 `ar` Transformer.
    assert trainable == 18_978_816
    assert sum(p.numel() for p in model.parameters()) == 18_978_816


@pytest.mark.parametrize("bridge", list(BridgeMode))
def test_right_padding_does_not_affect_final_token_logits(bridge: BridgeMode) -> None:
    needs_tree = bridge in (
        BridgeMode.SCOPED_ROPE,
        BridgeMode.SCOPED_PE,
        BridgeMode.TREE_RESIDUAL,
    )
    tree = _make_stub_tree() if needs_tree else None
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


def test_oracle_successor_structure_sections_and_positions() -> None:
    bos, sep = int(SpecialToken.BOS), int(SpecialToken.SEP)
    seq = [bos, 1, 2, 3, sep, 2, 1, 3, 2, sep, 3, 2]
    input_ids = torch.tensor([seq + [int(SpecialToken.PAD)] * 2], dtype=torch.long)
    lengths = torch.tensor([len(seq)], dtype=torch.long)
    sections, positions = _oracle_successor_structure(input_ids, lengths)
    assert sections[0, : len(seq)].tolist() == [0, 1, 1, 1, 2, 3, 3, 3, 3, 4, 5, 5]
    assert positions[0, : len(seq)].tolist() == [0, 0, 1, 2, 0, 0, 1, 2, 3, 0, 0, 1]
    assert sections[0, len(seq) :].tolist() == [0, 0]
    assert positions[0, len(seq) :].tolist() == [0, 0]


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
    needs_tree = bridge in (
        BridgeMode.SCOPED_ROPE,
        BridgeMode.SCOPED_PE,
        BridgeMode.TREE_RESIDUAL,
    )
    tree = _make_stub_tree() if needs_tree else None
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
        x_lengths=(6, 8),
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
        alphabet_sizes=config.alphabet_sizes,
        offsets=config.offsets,
        include_offset=config.include_offset,
        x_length=8,
        symbol_pool_size=config.symbol_pool_size,
        num_problems=4,
        eval_batch_size=4,
        seed=config.eval_seed,
        device="cpu",
    )
    assert direct == evals["id"]


def test_single_pass_examples_targets_and_supervision_guardrails() -> None:
    examples = list(
        itertools.islice(iter_single_pass_examples(x_length=(6, 8), seed=19), 4)
    )
    batch = collate_single_pass_batch(examples)
    eos = int(SpecialToken.EOS)
    sep = int(SpecialToken.SEP)
    for b, ex in enumerate(examples):
        sep_indices = [i for i, tok in enumerate(ex.tokens) if tok == sep]
        assert len(sep_indices) == 2
        sep2 = sep_indices[1]
        # Everything before [SEP]_2 is ignored; [SEP]_2 .. end has L + 1 supervised targets ending in EOS.
        assert all(t == IGNORE_INDEX for t in ex.targets[:sep2])
        assert all(t != IGNORE_INDEX for t in ex.targets[sep2:])
        assert ex.targets[-1] == eos
        assert eos not in ex.tokens
        # Padded tail is ignored in collated batch.
        if len(ex.tokens) < batch.targets.size(1):
            assert (batch.targets[b, len(ex.tokens) :] == IGNORE_INDEX).all()

    assert (
        resolve_supervision_mode(BridgeMode.ORACLE_ROPE, SupervisionMode.AUTO)
        == SupervisionMode.SINGLE_PASS
    )
    assert (
        resolve_supervision_mode(BridgeMode.SCOPED_ROPE, SupervisionMode.AUTO)
        == SupervisionMode.SINGLE_PASS
    )
    assert (
        resolve_supervision_mode(BridgeMode.TREE_RESIDUAL, SupervisionMode.AUTO)
        == SupervisionMode.PREFIX
    )
    with pytest.raises(ValueError, match="tree_residual"):
        resolve_supervision_mode(BridgeMode.TREE_RESIDUAL, SupervisionMode.SINGLE_PASS)

    # Parity check runs cleanly and counts every causal prefix position.
    tree = _make_stub_tree()
    mismatches, checked = check_tree_causal_parity(tree, examples[:2], device="cpu")
    assert checked > 0
    assert 0 <= mismatches <= checked


def test_hybrid_rope_layers_and_half_heads_behaviour() -> None:
    assert [_layer_uses_rope(i, RopeLayerSchedule.ALL) for i in range(6)] == [True] * 6
    assert [_layer_uses_rope(i, RopeLayerSchedule.EVEN) for i in range(6)] == [
        True,
        False,
        True,
        False,
        True,
        False,
    ]
    assert [_layer_uses_rope(i, RopeLayerSchedule.FIRST) for i in range(6)] == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]

    # With rope_heads="half", zeroing out the first half of heads (the RoPE heads)
    # makes the block output strictly invariant to rope_positions!
    torch.manual_seed(0)
    model = StructurallyBridgedTransformer(
        bridge=BridgeMode.ORACLE_ROPE,
        rope_layers=RopeLayerSchedule.EVEN,
        rope_heads=RopeHeadFraction.HALF,
        n_layers=2,
        n_heads=4,
        d_ff=128,
    )
    model.eval()
    layer0 = model.backbone.layers[0]
    assert isinstance(layer0, TransformerBlock)
    # Zero out the first 2 heads (the RoPE half) in v_proj so only the unrotated half contributes.
    d_head = 512 // 4
    with torch.no_grad():
        layer0.attn.v_proj.weight[: 2 * d_head].zero_()
        x = torch.randn(2, 10, 512)
        pos_a = torch.arange(10).unsqueeze(0).expand(2, -1)
        pos_b = torch.randint(0, 50, (2, 10))
        out_a = _run_block_with_custom_rope(
            layer0,
            x,
            pos_a,
            rope_heads=RopeHeadFraction.HALF,
        )
        out_b = _run_block_with_custom_rope(
            layer0,
            x,
            pos_b,
            rope_heads=RopeHeadFraction.HALF,
        )
        assert torch.allclose(out_a, out_b, atol=1e-6)

    # Full forward + padding invariance across hybrid combinations.
    examples = list(itertools.islice(iter_prefix_examples(seed=3), 3))
    batch = collate_prefix_batch(examples)
    for sched in (RopeLayerSchedule.EVEN, RopeLayerSchedule.FIRST):
        for heads in (RopeHeadFraction.ALL, RopeHeadFraction.HALF):
            m = StructurallyBridgedTransformer(
                bridge=BridgeMode.ORACLE_ROPE,
                rope_layers=sched,
                rope_heads=heads,
                n_layers=2,
                n_heads=4,
                d_ff=128,
            )
            m.eval()
            with torch.no_grad():
                logits = m(batch.input_ids, batch.lengths)
            assert logits.shape == (3, 256)
            assert torch.isfinite(logits).all()


def test_prefix_lm_mask_is_bidirectional_on_prompt_and_strictly_causal_on_outputs() -> (
    None
):
    bos, sep = int(SpecialToken.BOS), int(SpecialToken.SEP)
    # Prompt: [BOS] s0 s1 [SEP]_1 x0 x1 x2 [SEP]_2  (indices 0..7, prompt_end = 7)
    # Outputs: o0 o1 o2                             (indices 8..10)
    seq = [bos, 1, 2, sep, 2, 1, 2, sep, 3, 4, 5]
    pad = int(SpecialToken.PAD)
    input_ids = torch.tensor([seq + [pad, pad]], dtype=torch.long)
    lengths = torch.tensor([len(seq)], dtype=torch.long)

    mask = _build_prefix_lm_attention_mask(input_ids, lengths)[0, 0]  # (13, 13)
    # Prompt tokens 0..7 all attend to each other bidirectionally.
    assert mask[:8, :8].all()
    # Prompt tokens NEVER attend to outputs (8..10) or padding (11..12).
    assert (~mask[:8, 8:]).all()
    # Output tokens 8..10 attend strictly causally (k <= q) and never to padding.
    for q in range(8, 11):
        assert mask[q, : q + 1].all()
        assert (~mask[q, q + 1 :]).all()

    # Verify future-output mutation never changes earlier output logits under prefix_lm!
    torch.manual_seed(0)
    model = StructurallyBridgedTransformer(
        bridge=BridgeMode.ORACLE_ROPE,
        attention_mask=AttentionMaskMode.PREFIX_LM,
        rope_layers=RopeLayerSchedule.FIRST,
        n_layers=2,
        n_heads=4,
        d_ff=128,
    )
    model.eval()
    mutated = input_ids.clone()
    mutated[0, 10] = 9  # Mutate final output token o2
    with torch.no_grad():
        logits_base = model.forward_all_positions(input_ids, lengths)
        logits_mut = model.forward_all_positions(mutated, lengths)
    # Positions 0..9 (prompt + o0, o1) are completely unaffected by mutating o2!
    assert torch.allclose(logits_base[0, :10], logits_mut[0, :10], atol=1e-5)


def test_output_pos_start_coupling_and_cls_head_smoke() -> None:
    bos, sep = int(SpecialToken.BOS), int(SpecialToken.SEP)
    seq = [bos, 1, 2, 3, sep, 2, 1, 3, 2, sep, 3, 2]
    input_ids = torch.tensor([seq], dtype=torch.long)
    lengths = torch.tensor([len(seq)], dtype=torch.long)
    _, pos_0 = _oracle_successor_structure(input_ids, lengths, output_pos_start=0)
    _, pos_1 = _oracle_successor_structure(input_ids, lengths, output_pos_start=1)
    assert pos_0[0].tolist() == [0, 0, 1, 2, 0, 0, 1, 2, 3, 0, 0, 1]
    assert pos_1[0].tolist() == [0, 0, 1, 2, 0, 0, 1, 2, 3, 0, 1, 2]

    # CLS head exact parameter count matches novel-mink (19,111,424 = 18,978,816 + 512 + 512*256 + 512*2).
    cls_full = StructurallyBridgedTransformer(
        bridge=BridgeMode.ORACLE_PE,
        head=HeadMode.CLS,
        output_pos_start=1,
    )
    assert sum(p.numel() for p in cls_full.parameters()) == 19_111_424

    # Smoke train + rollout with CLS head + prefix_lm + output_pos_start=1 + min_lr_ratio=1.0.
    tree = _make_stub_tree()
    for bridge in (BridgeMode.ORACLE_PE, BridgeMode.SCOPED_ROPE):
        cfg = Stage2Config(
            bridge=bridge,
            head=HeadMode.CLS,
            attention_mask=AttentionMaskMode.PREFIX_LM,
            output_pos_start=1,
            rope_layers=RopeLayerSchedule.FIRST,
            min_lr_ratio=1.0,
            n_layers=1,
            n_heads=4,
            d_ff=128,
            batch_size=4,
            max_steps=2,
            eval_every=2,
            log_every=2,
            num_eval_problems=4,
            eval_batch_size=4,
            x_lengths=(6, 8),
            ood_x_length=10,
            seed=7,
        )
        _, evals = train_stage2(
            cfg,
            tree=tree if bridge == BridgeMode.SCOPED_ROPE else None,
            device="cpu",
            dtype="float32",
            verbose=False,
        )
        assert set(evals) == {"id", "ood_len_10"}


def test_chunk_position_scope_unifies_split_chunks_and_avoids_type_overflow() -> None:
    # Uncapped 6-leaf pattern: L4/L1/L3 split the alphabet, L5=[SEP]_1, L2={x, o}, L0=[SEP]_2.
    # Delimiters = {0, 5}. Under CHUNK scope, alphabet gets continuous 0..4, x gets 0..2, o gets 0..1.
    leaf_ids = torch.tensor([[4, 4, 1, 1, 3, 5, 2, 2, 2, 0, 2, 2, 0]], dtype=torch.long)
    lengths = torch.tensor([12], dtype=torch.long)
    enc = delimiter_scoped_structure_from_leaf_ids(
        leaf_ids, lengths, delimiter_leaves={0, 5}, num_leaves=6
    )
    assert enc.chunk_ids[0, :12].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
    assert enc.chunk_group_ids[0, :12].tolist() == [1, 1, 1, 1, 1, 2, 3, 3, 3, 4, 5, 5]
    assert enc.within_chunk_positions[0, :12].tolist() == [
        0,
        1,
        2,
        3,
        4,
        0,
        0,
        1,
        2,
        0,
        0,
        1,
    ]
    assert enc.chunk_group_ids[0, 12].item() == 0
    assert enc.within_chunk_positions[0, 12].item() == 0
    # Contrast: scoped_leaf resets within alphabet across L4, L1, L3.
    assert enc.within_group_positions[0, :5].tolist() == [0, 1, 0, 1, 0]

    # Verify PositionScope.CHUNK works end-to-end in StructurallyBridgedTransformer + parity check.
    tree = _make_stub_tree()
    examples = list(itertools.islice(iter_single_pass_examples(seed=21), 2))
    mismatches, checked = check_tree_causal_parity(
        tree, examples, position_scope=PositionScope.CHUNK, device="cpu"
    )
    assert checked > 0
    assert 0 <= mismatches <= checked


def test_fluent_baboon_multi_base_include_offset_and_ood_evals() -> None:
    bos, sep = int(SpecialToken.BOS), int(SpecialToken.SEP)
    # [BOS] s0 s1 s2 [SEP]_1 s_n [SEP]_2 x0 x1 [SEP]_3 o0 o1
    seq = [bos, 1, 2, 3, sep, 2, sep, 3, 1, sep, 1, 2]
    input_ids = torch.tensor([seq], dtype=torch.long)
    lengths = torch.tensor([len(seq)], dtype=torch.long)
    sec, pos0 = _oracle_successor_structure(
        input_ids, lengths, output_pos_start=0, include_offset=True
    )
    _, pos1 = _oracle_successor_structure(
        input_ids, lengths, output_pos_start=1, include_offset=True
    )
    assert sec[0].tolist() == [0, 1, 1, 1, 2, 3, 4, 5, 5, 6, 7, 7]
    assert pos0[0].tolist() == [0, 0, 1, 2, 0, 0, 0, 0, 1, 0, 0, 1]
    assert pos1[0].tolist() == [0, 0, 1, 2, 0, 0, 0, 0, 1, 0, 1, 2]

    # Prefix-LM mask with prompt_sep_index=3 makes indices 0..9 bidirectional, 10..11 causal.
    mask = _build_prefix_lm_attention_mask(input_ids, lengths, prompt_sep_index=3)[0, 0]
    assert mask[:10, :10].all()
    assert (~mask[:10, 10:]).all()
    assert mask[10, :11].all() and (~mask[10, 11:]).all()

    # Smoke train + variable-base rollout eval with all 4 splits (ID, OOD len, OOD bases, OOD offsets).
    cfg = Stage2Config(
        bridge=BridgeMode.ORACLE_ROPE,
        rope_layers=RopeLayerSchedule.EVEN,
        head=HeadMode.CLS,
        output_pos_start=1,
        alphabet_sizes=(8, 10, 12),
        offsets=(0, 1, 2, 4, 5, 7),
        include_offset=True,
        symbol_pool_size=14,
        x_lengths=(4, 6),
        ood_x_length=8,
        ood_alphabet_sizes=(9, 11, 14),
        ood_offsets=(3, 6),
        n_layers=2,
        n_heads=4,
        d_ff=128,
        batch_size=4,
        max_steps=2,
        eval_every=2,
        log_every=2,
        num_eval_problems=4,
        eval_batch_size=4,
        seed=9,
    )
    _, evals = train_stage2(cfg, device="cpu", dtype="float32", verbose=False)
    assert set(evals) == {"id", "ood_len_8", "ood_bases", "ood_offsets"}


def test_ssmax_splitter_save_load_roundtrip_and_prefix_offset_dataset(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    splitter = DualContextSplitter(
        num_parent_leaves=1,
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        use_ssmax=True,
    )
    tree = MDLStructureTree()
    tree.root_bits = 3.0
    tree.final_bits = 2.0
    tree.leaf_bits = {0: 2.0, 1: 0.01}
    tree.num_leaves = 2
    tree.leaf_depths = {0: 1, 1: 1}
    tree.accepted_splits.append(
        SplitRecord(
            parent_leaf=0,
            left_leaf=0,
            right_leaf=1,
            depth=1,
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
            splitter=splitter,
        )
    )
    ckpt = tmp_path / "ssmax_tree.pt"
    save_tree(tree, ckpt)
    loaded = load_tree(ckpt, device="cpu")
    assert loaded.accepted_splits[0].splitter is not None
    assert loaded.accepted_splits[0].splitter.use_ssmax is True

    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    lens = torch.tensor([5], dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(
            tree.assign_leaf_probs(ids, lens, hard=False),
            loaded.assign_leaf_probs(ids, lens, hard=False),
            atol=1e-6,
        )

    # Verify SUCCESSOR_PREFIX_OFFSET dataset + OOD splits construct valid sequences.
    id_ex = sample_dataset(DatasetName.SUCCESSOR_PREFIX_OFFSET, 4, seed=1)
    assert len(id_ex) == 4
    assert id_ex[0].group_names == (
        "bos",
        "sep",
        "alphabet",
        "offset",
        "input",
        "output",
    )
    ood = sample_ood_splits(DatasetName.SUCCESSOR_PREFIX_OFFSET, 4, seed=2)
    assert set(ood) == {"clean-prefix", "OOD-extrap"}
