"""Tests for `experiments.addition.config` (`AdditionConfig`, `AdditionClsConfig`, `parse_bases_csv`)."""

import json
import subprocess
import sys

import pytest

from experiments.addition.config import (
    AdditionAddressedArConfig,
    AdditionAddressedStepArConfig,
    AdditionArConfig,
    AdditionClsConfig,
    AdditionConfig,
    AdditionStepArConfig,
    AdditionStepConfig,
    AdditionStepForkConfig,
    EvalSplit,
    SymbolSetName,
    parse_bases_csv,
)
from experiments.addition.inputs import EmbeddingMode, StepOrder
from yessir.alphabet import SymbolSet


def test_parse_bases_csv():
    assert parse_bases_csv("2, 4, 8, 10", field_name="bases") == (2, 4, 8, 10)
    assert parse_bases_csv("3", field_name="bases") == (3,)

    with pytest.raises(TypeError, match="bases must be a str"):
        parse_bases_csv([2, 10], field_name="bases")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="at least 1 base"):
        parse_bases_csv(" , ", field_name="bases")
    with pytest.raises(ValueError, match="invalid integer"):
        parse_bases_csv("2,ten", field_name="bases")
    with pytest.raises(ValueError, match="must be >= 2"):
        parse_bases_csv("1,2", field_name="bases")
    with pytest.raises(ValueError, match="must not contain duplicates"):
        parse_bases_csv("2,4,2", field_name="bases")


def test_default_configs_and_derived_properties():
    cfg = AdditionConfig()
    assert cfg.bases == "2,4,8,10"
    assert cfg.parsed_bases == (2, 4, 8, 10)
    assert cfg.eval_ood_bases == "3,12"
    assert cfg.parsed_eval_ood_bases == (3, 12)
    assert cfg.min_length == 1
    assert cfg.max_length == 20
    assert cfg.exclude_min_length is None
    assert cfg.exclude_max_length is None
    assert cfg.exclude_length_range is None
    assert cfg.symbol_set == SymbolSetName.ALL
    assert cfg.symbol_pool_size is None
    assert cfg.symbol_pool == bytes(SymbolSet.ALL)
    assert not hasattr(cfg, "embedding_mode")
    assert not hasattr(cfg, "d_position")
    assert not hasattr(cfg, "fixed_d_model")
    assert cfg.use_token_type is False
    assert cfg.effective_d_position == 0
    assert cfg.effective_d_scratch == 256
    assert cfg.d_model == 256 + 256 == 512
    assert cfg.batch_size == 256
    assert cfg.grad_accum_steps == 1
    assert cfg.weight_decay == 0.1
    assert cfg.warmup_steps == 1000
    assert cfg.min_lr_ratio == 0.1
    assert cfg.max_grad_norm == 1.0
    assert cfg.log_every == 100
    assert cfg.eval_every is None
    assert cfg.eval_permuted_canonical is True
    assert cfg.eval_carry_chain is False
    assert cfg.effective_eval_every == 5_000
    assert (
        cfg.derived_summary()
        == "d_model=512 (d_pos=0, d_scratch=256), symbol_pool=240, eval_every=5000, splits=[id,ood_base3,ood_base12,extrap_len,permuted]"
    )
    assert AdditionConfig(max_steps=500_000).effective_eval_every == 25_000
    assert AdditionConfig(max_steps=30_000).effective_eval_every == 2_500
    assert AdditionConfig(eval_every=250).effective_eval_every == 250
    assert AdditionConfig(eval_every=0).effective_eval_every is None
    assert (
        AdditionConfig(eval_every=0).derived_summary()
        == "d_model=512 (d_pos=0, d_scratch=256), symbol_pool=240, eval_every=final, splits=[id,ood_base3,ood_base12,extrap_len,permuted]"
    )

    cls_cfg = AdditionClsConfig()
    assert isinstance(cls_cfg, AdditionStepConfig)
    assert cls_cfg.embedding_mode == EmbeddingMode.TOKEN_TYPE_PE
    assert cls_cfg.use_token_type is True
    assert cls_cfg.fixed_d_model is True
    assert cls_cfg.effective_d_position == 32
    assert cls_cfg.effective_d_scratch == 208
    assert cls_cfg.d_model == 512
    assert cls_cfg.p_terminal == 0.2

    fork_cfg = AdditionStepForkConfig()
    assert isinstance(fork_cfg, AdditionStepConfig)
    assert fork_cfg.embedding_mode == EmbeddingMode.TOKEN_TYPE_PE
    assert fork_cfg.p_terminal == 0.2

    step_ar_cfg = AdditionStepArConfig()
    assert isinstance(step_ar_cfg, AdditionStepConfig)
    assert step_ar_cfg.embedding_mode == EmbeddingMode.TOKEN_TYPE_PE
    assert step_ar_cfg.step_order == StepOrder.SUM_FIRST
    assert step_ar_cfg.use_query_tokens is False

    ar_cfg = AdditionArConfig()
    assert not isinstance(ar_cfg, AdditionStepConfig)
    assert not hasattr(ar_cfg, "embedding_mode")
    assert ar_cfg.d_scratch == 256
    assert ar_cfg.d_model == 512
    assert ar_cfg.step_order == StepOrder.SUM_FIRST
    assert ar_cfg.use_query_tokens is False

    addr_step_ar_cfg = AdditionAddressedStepArConfig()
    assert isinstance(addr_step_ar_cfg, AdditionStepArConfig)
    assert addr_step_ar_cfg.embedding_mode == EmbeddingMode.NOPE
    assert addr_step_ar_cfg.use_token_type is False
    assert addr_step_ar_cfg.effective_d_position == 0
    assert addr_step_ar_cfg.effective_d_scratch == 256
    assert addr_step_ar_cfg.d_model == 512
    assert addr_step_ar_cfg.step_order == StepOrder.SUM_FIRST
    assert addr_step_ar_cfg.use_query_tokens is False
    assert addr_step_ar_cfg.include_alphabet is True

    addr_ar_cfg = AdditionAddressedArConfig()
    assert isinstance(addr_ar_cfg, AdditionArConfig)
    assert not isinstance(addr_ar_cfg, AdditionStepConfig)
    assert not hasattr(addr_ar_cfg, "embedding_mode")
    assert addr_ar_cfg.d_scratch == 256
    assert addr_ar_cfg.d_model == 512
    assert addr_ar_cfg.step_order == StepOrder.SUM_FIRST
    assert addr_ar_cfg.use_query_tokens is False
    assert addr_ar_cfg.include_alphabet is True


def test_embedding_mode_and_fixed_d_model_combinations():
    cfg_tt_nope = AdditionStepConfig(embedding_mode=EmbeddingMode.TOKEN_TYPE_NOPE)
    assert cfg_tt_nope.use_token_type is True
    assert cfg_tt_nope.effective_d_position == 0
    assert cfg_tt_nope.effective_d_scratch == 208 + 32 == 240
    assert cfg_tt_nope.d_model == 512

    cfg_nope = AdditionStepConfig(embedding_mode=EmbeddingMode.NOPE)
    assert cfg_nope.use_token_type is False
    assert cfg_nope.effective_d_position == 0
    assert cfg_nope.effective_d_scratch == 208 + 16 + 32 == 256
    assert cfg_nope.d_model == 512

    cfg_tt_nope_shrink = AdditionStepConfig(
        embedding_mode=EmbeddingMode.TOKEN_TYPE_NOPE,
        fixed_d_model=False,
    )
    assert cfg_tt_nope_shrink.effective_d_position == 0
    assert cfg_tt_nope_shrink.effective_d_scratch == 208
    assert cfg_tt_nope_shrink.d_model == 480

    cfg_nope_shrink = AdditionStepConfig(
        embedding_mode=EmbeddingMode.NOPE,
        fixed_d_model=False,
    )
    assert cfg_nope_shrink.effective_d_position == 0
    assert cfg_nope_shrink.effective_d_scratch == 208
    assert cfg_nope_shrink.d_model == 464


def test_eval_splits_construction_and_seed_sweep_invariance():
    # OOD bases already present in `bases` are automatically skipped; blank string disables OOD bases.
    cfg = AdditionConfig(
        bases="2, 3, 10",
        eval_ood_bases="3, 12",
        max_length=10,
        eval_extrap_max_length=25,
        eval_permuted_canonical=True,
        p_prior=0.5,
        p_chain=0.0,
        eval_p_chain=0.3,
        seed=1999,
        eval_seed=999,
    )
    cfg_blank_ood = AdditionConfig(
        bases="2,10",
        eval_ood_bases="",
        eval_extrap_max_length=30,
        eval_permuted_canonical=False,
        seed=2999,
        eval_seed=999,
    )
    assert cfg_blank_ood.eval_ood_bases is None
    assert cfg_blank_ood.parsed_eval_ood_bases == ()
    assert [s.name for s in cfg_blank_ood.eval_splits()] == ["id", "extrap_len"]

    # The stored value keeps only the OOD bases that get a split; `permuted` is enabled by default.
    assert cfg.eval_ood_bases == "12"
    assert cfg.parsed_eval_ood_bases == (12,)
    all_trained = AdditionConfig(bases="2,3,12", eval_ood_bases="3,12")
    assert all_trained.eval_ood_bases is None
    assert [s.name for s in all_trained.eval_splits()] == [
        "id",
        "extrap_len",
        "permuted",
    ]

    splits = cfg.eval_splits()
    assert splits == (
        EvalSplit(
            name="id",
            prefix="",
            bases=(2, 3, 10),
            min_length=1,
            max_length=10,
            p_prior=0.5,
            permuted_canonical=False,
            p_chain=0.3,
            seed="999:eval:id",
        ),
        EvalSplit(
            name="ood_base12",
            prefix="ood_base12_",
            bases=(12,),
            min_length=1,
            max_length=10,
            p_prior=0.0,
            permuted_canonical=False,
            p_chain=0.3,
            seed="999:eval:ood_base12",
        ),
        EvalSplit(
            name="extrap_len",
            prefix="extrap_len_",
            bases=(2, 3, 10),
            min_length=11,
            max_length=25,
            p_prior=0.5,
            permuted_canonical=False,
            p_chain=0.3,
            seed="999:eval:extrap_len",
        ),
        EvalSplit(
            name="permuted",
            prefix="permuted_",
            bases=(3, 10),
            min_length=1,
            max_length=10,
            p_prior=0.0,
            permuted_canonical=True,
            p_chain=0.3,
            seed="999:eval:permuted",
        ),
    )

    # Pure-binary `bases="2"` falls back to `(2,)` on `permuted` instead of an empty tuple.
    b2_only = AdditionConfig(
        bases="2", eval_ood_bases="", eval_permuted_canonical=True
    ).eval_splits()
    assert b2_only[-1].name == "permuted"
    assert b2_only[-1].bases == (2,)

    # Multi-seed training sweeps (including seeds like 2002, 2011, 2999, 3999 that
    # previously triggered integer +1 collision bumps at `eval_seed=999`) evaluate on
    # strictly identical problem sets, and adjacent `ood_base3`/`ood_base4` splits
    # receive distinct domain-separated seeds.
    from itertools import islice

    from experiments.addition.inputs import iter_problems

    baseline_cfg = AdditionConfig(
        bases="2,8,10",
        eval_ood_bases="3,4,12",
        eval_permuted_canonical=True,
        seed=42,
        eval_seed=999,
    )
    baseline_splits = baseline_cfg.eval_splits()
    assert len({s.seed for s in baseline_splits}) == len(baseline_splits)
    baseline_problems = {
        s.name: list(
            islice(
                iter_problems(
                    bases=s.bases,
                    min_length=s.min_length,
                    max_length=s.max_length,
                    p_prior=s.p_prior,
                    permuted_canonical=s.permuted_canonical,
                    p_chain=s.p_chain,
                    seed=s.seed,
                ),
                10,
            )
        )
        for s in baseline_splits
    }
    for sweep_seed in (1999, 2002, 2003, 2011, 2999, 3999):
        sweep_cfg = AdditionConfig(
            bases="2,8,10",
            eval_ood_bases="3,4,12",
            eval_permuted_canonical=True,
            seed=sweep_seed,
            eval_seed=999,
        )
        assert sweep_cfg.eval_splits() == baseline_splits
        for s in sweep_cfg.eval_splits():
            probs = list(
                islice(
                    iter_problems(
                        bases=s.bases,
                        min_length=s.min_length,
                        max_length=s.max_length,
                        p_prior=s.p_prior,
                        permuted_canonical=s.permuted_canonical,
                        p_chain=s.p_chain,
                        seed=s.seed,
                    ),
                    10,
                )
            )
            assert probs == baseline_problems[s.name]
        # Domain-separated `"999:eval:id"` never replays integer `sweep_seed` stream.
        train_probs = list(islice(iter_problems(bases=(2, 8, 10), seed=sweep_seed), 10))
        assert train_probs != baseline_problems["id"]


def test_config_validation_rejections():
    with pytest.raises(ValueError, match="symbol_pool_size must be in 2..10"):
        AdditionConfig(symbol_set=SymbolSetName.DECIMAL, symbol_pool_size=11)
    with pytest.raises(ValueError, match="exceeds symbol_pool size"):
        AdditionConfig(
            bases="2,10",
            eval_ood_bases=None,
            symbol_set=SymbolSetName.DECIMAL,
            symbol_pool_size=5,
        )
    # `max(bases) <= len(symbol_pool)` holds even when `p_prior == 1.0`.
    with pytest.raises(ValueError, match="exceeds symbol_pool size"):
        AdditionConfig(
            bases="2,12",
            symbol_set=SymbolSetName.DECIMAL,
            p_prior=1.0,
        )
    # `symbol_set` and `symbol_pool_size` are rejected when `p_prior == 1.0` and no OOD bases use `symbol_pool`.
    with pytest.raises(ValueError, match="symbol_set and symbol_pool_size are unused"):
        AdditionConfig(
            bases="2,10",
            eval_ood_bases=None,
            symbol_pool_size=12,
            p_prior=1.0,
        )
    with pytest.raises(ValueError, match="symbol_set and symbol_pool_size are unused"):
        AdditionConfig(
            bases="2,10",
            eval_ood_bases=None,
            symbol_set=SymbolSetName.DECIMAL,
            p_prior=1.0,
        )
    with pytest.raises(ValueError, match="eval_ood_bases entry 12 exceeds symbol_pool"):
        AdditionConfig(
            bases="2,8",
            eval_ood_bases="12",
            symbol_set=SymbolSetName.DECIMAL,
        )
    with pytest.raises(ValueError, match="p_prior > 0 requires bases <= 16"):
        AdditionConfig(bases="2,20", p_prior=0.5)
    with pytest.raises(
        ValueError, match="eval_permuted_canonical=True requires bases <= 16"
    ):
        AdditionConfig(bases="2,20", eval_permuted_canonical=True)
    with pytest.raises(ValueError, match="min_length must be >= 1"):
        AdditionConfig(min_length=0)
    with pytest.raises(ValueError, match="max_length .* must be >= min_length"):
        AdditionConfig(min_length=5, max_length=4)
    with pytest.raises(ValueError, match="either both be set or both be None"):
        AdditionConfig(min_length=1, max_length=20, exclude_min_length=9)
    with pytest.raises(ValueError, match="either both be set or both be None"):
        AdditionConfig(min_length=1, max_length=20, exclude_max_length=12)
    with pytest.raises(ValueError, match="exclude_min_length must be an int or None"):
        AdditionConfig(
            min_length=1,
            max_length=20,
            exclude_min_length=True,
            exclude_max_length=12,
        )
    with pytest.raises(
        ValueError, match="exclude_min_length .* must be <= exclude_max_length"
    ):
        AdditionConfig(
            min_length=1,
            max_length=20,
            exclude_min_length=13,
            exclude_max_length=12,
        )
    for bad_ex_min, bad_ex_max in ((1, 5), (15, 20), (1, 20), (0, 5), (15, 21)):
        with pytest.raises(ValueError, match="strict interior sub-range"):
            AdditionConfig(
                min_length=1,
                max_length=20,
                exclude_min_length=bad_ex_min,
                exclude_max_length=bad_ex_max,
            )
    with pytest.raises(ValueError, match="eval_extrap_max_length .* must be >"):
        AdditionConfig(max_length=20, eval_extrap_max_length=20)
    with pytest.raises(
        ValueError, match="eval_carry_chain=True requires max_length >= 4"
    ):
        AdditionConfig(max_length=3, eval_carry_chain=True)
    with pytest.raises(ValueError, match="p_prior must be in 0.0..1.0"):
        AdditionConfig(p_prior=1.2)
    with pytest.raises(ValueError, match="p_chain must be in 0.0..1.0"):
        AdditionConfig(p_chain=-0.1)
    with pytest.raises(ValueError, match="eval_p_chain must be in 0.0..1.0"):
        AdditionConfig(eval_p_chain=1.5)
    with pytest.raises(ValueError, match="non-negative even int"):
        AdditionStepConfig(d_position=15)
    with pytest.raises(ValueError, match="d_position must be >= 4"):
        AdditionStepConfig(embedding_mode=EmbeddingMode.TOKEN_TYPE_PE, d_position=0)
    with pytest.raises(ValueError, match="d_position must be >= 4"):
        AdditionStepConfig(embedding_mode=EmbeddingMode.TOKEN_TYPE_PE, d_position=2)
    for non_pe_mode in (EmbeddingMode.NOPE, EmbeddingMode.TOKEN_TYPE_NOPE):
        for fixed in (True, False):
            with pytest.raises(ValueError, match="d_position is unused"):
                AdditionStepConfig(
                    embedding_mode=non_pe_mode, d_position=0, fixed_d_model=fixed
                )
            with pytest.raises(ValueError, match="d_position is unused"):
                AdditionStepConfig(
                    embedding_mode=non_pe_mode, d_position=8, fixed_d_model=fixed
                )
    with pytest.raises(ValueError, match="d_scratch must be >= 0"):
        AdditionConfig(d_scratch=-1)
    with pytest.raises(ValueError, match="n_layers must be > 0"):
        AdditionConfig(n_layers=0)
    with pytest.raises(ValueError, match="n_heads must be > 0"):
        AdditionConfig(n_heads=0)
    with pytest.raises(ValueError, match="divisible by n_heads"):
        AdditionConfig(n_heads=7)
    with pytest.raises(ValueError, match="d_ff must be > 0"):
        AdditionConfig(d_ff=0)
    with pytest.raises(ValueError, match="max_steps must be >= 1"):
        AdditionConfig(max_steps=0)
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        AdditionConfig(batch_size=0)
    with pytest.raises(ValueError, match="grad_accum_steps must be >= 1"):
        AdditionConfig(grad_accum_steps=0)
    with pytest.raises(ValueError, match="must be divisible by grad_accum_steps"):
        AdditionConfig(batch_size=256, grad_accum_steps=3)
    for bad_lr in (0.0, -1e-4, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="lr must be > 0"):
            AdditionConfig(lr=bad_lr)
    for bad_wd in (-0.05, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="weight_decay must be >= 0"):
            AdditionConfig(weight_decay=bad_wd)
    with pytest.raises(ValueError, match="warmup_steps must be >= 0"):
        AdditionConfig(warmup_steps=-1)
    for bad_ratio in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="min_lr_ratio must be in 0.0..1.0"):
            AdditionConfig(min_lr_ratio=bad_ratio)
    for bad_norm in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_grad_norm must be > 0"):
            AdditionConfig(max_grad_norm=bad_norm)
    assert AdditionConfig(weight_decay=0.0, max_grad_norm=None).max_grad_norm is None
    with pytest.raises(ValueError, match="log_every must be >= 1"):
        AdditionConfig(log_every=0)
    with pytest.raises(ValueError, match="eval_every must be an int >= 0 or None"):
        AdditionConfig(eval_every=-5)
    with pytest.raises(ValueError, match="eval_every must be an int >= 0 or None"):
        AdditionConfig(eval_every=False)
    with pytest.raises(ValueError, match="num_eval_problems must be >= 1"):
        AdditionConfig(num_eval_problems=0)
    with pytest.raises(ValueError, match="eval_batch_size must be >= 1"):
        AdditionConfig(eval_batch_size=0)
    with pytest.raises(ValueError, match="eval_seed .* must differ from training seed"):
        AdditionConfig(seed=42, eval_seed=42)
    with pytest.raises(ValueError, match="p_terminal must be in 0.0..1.0"):
        AdditionClsConfig(p_terminal=1.5)
    with pytest.raises(ValueError, match="include_alphabet=False requires max_length"):
        AdditionAddressedStepArConfig(
            bases="2,10", max_length=8, eval_ood_bases=None, include_alphabet=False
        )
    with pytest.raises(
        ValueError, match="include_alphabet=False requires max_length .* eval_ood_bases"
    ):
        AdditionAddressedStepArConfig(
            bases="2,8",
            max_length=10,
            eval_ood_bases="3,12",
            include_alphabet=False,
        )
    with pytest.raises(ValueError, match="include_alphabet=False requires max_length"):
        AdditionAddressedArConfig(
            bases="2,10", max_length=8, eval_ood_bases=None, include_alphabet=False
        )
    # Zero-preamble mode with an interior gap requires `exclude_max_length >= max(bases)`
    # so `interp_len` can sample `L >= B` for every training base without leaving the gap.
    with pytest.raises(
        ValueError, match="include_alphabet=False requires exclude_max_length"
    ):
        AdditionAddressedStepArConfig(
            bases="2,4,8,10",
            min_length=1,
            max_length=20,
            exclude_min_length=5,
            exclude_max_length=9,
            eval_ood_bases=None,
            include_alphabet=False,
        )
    with pytest.raises(
        ValueError, match="include_alphabet=False requires exclude_max_length"
    ):
        AdditionAddressedArConfig(
            bases="2,4,8,10",
            min_length=1,
            max_length=20,
            exclude_min_length=5,
            exclude_max_length=9,
            eval_ood_bases=None,
            include_alphabet=False,
        )
    # Valid zero-preamble interior-gap config (`exclude_max_length=12 >= max(bases)=10`,
    # `max_length=20 >= max(eval_ood_bases)=12`).
    valid_zero_gap = AdditionAddressedArConfig(
        bases="2,4,8,10",
        min_length=1,
        max_length=20,
        exclude_min_length=9,
        exclude_max_length=12,
        eval_ood_bases="3,12",
        include_alphabet=False,
    )
    assert valid_zero_gap.exclude_length_range == (9, 12)


def test_eval_splits_with_interior_length_gap():
    cfg = AdditionConfig(
        bases="2,4,8,10",
        min_length=1,
        max_length=20,
        exclude_min_length=9,
        exclude_max_length=12,
        eval_ood_bases="3",
        eval_extrap_max_length=40,
        eval_permuted_canonical=True,
        p_prior=0.25,
        eval_p_chain=0.3,
        seed=42,
        eval_seed=999,
    )
    assert cfg.exclude_length_range == (9, 12)
    assert (
        "splits=[id,ood_base3,interp_len,extrap_len,permuted]" in cfg.derived_summary()
    )

    splits = cfg.eval_splits()
    assert splits == (
        EvalSplit(
            name="id",
            prefix="",
            bases=(2, 4, 8, 10),
            min_length=1,
            max_length=20,
            exclude_length_range=(9, 12),
            p_prior=0.25,
            permuted_canonical=False,
            p_chain=0.3,
            seed="999:eval:id",
        ),
        EvalSplit(
            name="ood_base3",
            prefix="ood_base3_",
            bases=(3,),
            min_length=1,
            max_length=20,
            exclude_length_range=(9, 12),
            p_prior=0.0,
            permuted_canonical=False,
            p_chain=0.3,
            seed="999:eval:ood_base3",
        ),
        EvalSplit(
            name="interp_len",
            prefix="interp_len_",
            bases=(2, 4, 8, 10),
            min_length=9,
            max_length=12,
            exclude_length_range=None,
            p_prior=0.25,
            permuted_canonical=False,
            p_chain=0.3,
            seed="999:eval:interp_len",
        ),
        EvalSplit(
            name="extrap_len",
            prefix="extrap_len_",
            bases=(2, 4, 8, 10),
            min_length=21,
            max_length=40,
            exclude_length_range=None,
            p_prior=0.25,
            permuted_canonical=False,
            p_chain=0.3,
            seed="999:eval:extrap_len",
        ),
        EvalSplit(
            name="permuted",
            prefix="permuted_",
            bases=(4, 8, 10),
            min_length=1,
            max_length=20,
            exclude_length_range=(9, 12),
            p_prior=0.0,
            permuted_canonical=True,
            p_chain=0.3,
            seed="999:eval:permuted",
        ),
    )

    # Single-length interior gap (`exclude_min_length == exclude_max_length`) is valid.
    single_gap = AdditionConfig(
        min_length=1, max_length=5, exclude_min_length=3, exclude_max_length=3
    )
    interp = next(s for s in single_gap.eval_splits() if s.name == "interp_len")
    assert (interp.min_length, interp.max_length, interp.exclude_length_range) == (
        3,
        3,
        None,
    )


def test_eval_carry_chain_split_and_gap_compatibility():
    cfg = AdditionConfig(
        bases="2,4,8,10",
        min_length=1,
        max_length=20,
        exclude_min_length=9,
        exclude_max_length=12,
        eval_ood_bases="",
        eval_extrap_max_length=None,
        eval_permuted_canonical=False,
        eval_carry_chain=True,
        p_prior=0.25,
        eval_p_chain=0.2,
        seed=42,
        eval_seed=999,
    )
    assert "splits=[id,interp_len,carry_chain]" in cfg.derived_summary()
    splits = cfg.eval_splits()
    assert splits[-1] == EvalSplit(
        name="carry_chain",
        prefix="carry_chain_",
        bases=(2, 4, 8, 10),
        min_length=4,
        max_length=20,
        exclude_length_range=(9, 12),
        p_prior=0.25,
        permuted_canonical=False,
        p_chain=1.0,
        seed="999:eval:carry_chain",
    )

    # When `min_length > 4`, `carry_chain` preserves `min_length`.
    cfg_min6 = AdditionConfig(
        min_length=6,
        max_length=10,
        eval_ood_bases=None,
        eval_extrap_max_length=None,
        eval_permuted_canonical=False,
        eval_carry_chain=True,
    )
    assert cfg_min6.eval_splits()[-1].min_length == 6

    # Minimum valid `max_length=4` and zero-preamble mode work cleanly.
    cfg_min4 = AdditionConfig(min_length=1, max_length=4, eval_carry_chain=True)
    assert cfg_min4.eval_splits()[-1].min_length == 4
    assert cfg_min4.eval_splits()[-1].max_length == 4

    cfg_zero_cc = AdditionAddressedArConfig(
        bases="2,4,8,10",
        min_length=1,
        max_length=20,
        exclude_min_length=9,
        exclude_max_length=12,
        eval_ood_bases="3,12",
        eval_carry_chain=True,
        include_alphabet=False,
    )
    assert cfg_zero_cc.eval_splits()[-1].name == "carry_chain"


def test_json_round_trip():
    original = AdditionClsConfig(
        bases="2, 5, 10",
        min_length=2,
        max_length=8,
        exclude_min_length=4,
        exclude_max_length=5,
        symbol_set=SymbolSetName.HEX,
        symbol_pool_size=12,
        p_prior=0.25,
        p_chain=0.4,
        embedding_mode=EmbeddingMode.TOKEN_TYPE_PE,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_position=8,
        d_scratch=16,
        fixed_d_model=False,
        max_steps=500,
        batch_size=32,
        grad_accum_steps=4,
        lr=1e-3,
        weight_decay=0.05,
        warmup_steps=25,
        min_lr_ratio=0.2,
        max_grad_norm=None,
        log_every=50,
        seed=7,
        num_eval_problems=40,
        eval_batch_size=16,
        eval_seed=100,
        eval_p_chain=0.3,
        eval_ood_bases="3, 8",
        eval_extrap_max_length=None,
        eval_permuted_canonical=False,
        eval_carry_chain=True,
        p_terminal=0.35,
    )
    assert original.bases == "2,5,10"
    assert original.eval_ood_bases == "3,8"
    payload = json.dumps(original.to_dict())
    restored = AdditionClsConfig.from_dict(json.loads(payload))
    assert restored == original
    assert isinstance(restored.symbol_set, SymbolSetName)
    assert isinstance(restored.embedding_mode, EmbeddingMode)

    step_ar = AdditionStepArConfig(
        step_order=StepOrder.CARRY_FIRST, use_query_tokens=True
    )
    restored_step_ar = AdditionStepArConfig.from_dict(
        json.loads(json.dumps(step_ar.to_dict()))
    )
    assert restored_step_ar == step_ar
    assert isinstance(restored_step_ar.step_order, StepOrder)

    ar = AdditionArConfig(step_order=StepOrder.CARRY_FIRST, use_query_tokens=True)
    restored_ar = AdditionArConfig.from_dict(json.loads(json.dumps(ar.to_dict())))
    assert restored_ar == ar
    assert isinstance(restored_ar.step_order, StepOrder)

    addr_step_ar = AdditionAddressedStepArConfig(
        step_order=StepOrder.CARRY_FIRST,
        use_query_tokens=True,
        include_alphabet=False,
    )
    restored_addr_step_ar = AdditionAddressedStepArConfig.from_dict(
        json.loads(json.dumps(addr_step_ar.to_dict()))
    )
    assert restored_addr_step_ar == addr_step_ar
    assert isinstance(restored_addr_step_ar.step_order, StepOrder)
    assert restored_addr_step_ar.include_alphabet is False

    addr_ar = AdditionAddressedArConfig(
        step_order=StepOrder.CARRY_FIRST,
        use_query_tokens=True,
        include_alphabet=False,
    )
    restored_addr_ar = AdditionAddressedArConfig.from_dict(
        json.loads(json.dumps(addr_ar.to_dict()))
    )
    assert restored_addr_ar == addr_ar
    assert isinstance(restored_addr_ar.step_order, StepOrder)
    assert restored_addr_ar.include_alphabet is False


def test_use_rope_defaults_backwards_compat_and_validation():
    for cfg_cls in (
        AdditionConfig,
        AdditionClsConfig,
        AdditionStepForkConfig,
        AdditionStepArConfig,
        AdditionArConfig,
        AdditionAddressedStepArConfig,
        AdditionAddressedArConfig,
    ):
        assert cfg_cls().use_rope is False

    # Backwards compatibility: legacy config.json dicts lacking `use_rope` default to False.
    for cfg_cls in (
        AdditionClsConfig,
        AdditionStepForkConfig,
        AdditionStepArConfig,
        AdditionArConfig,
        AdditionAddressedStepArConfig,
        AdditionAddressedArConfig,
    ):
        legacy = cfg_cls().to_dict()
        del legacy["use_rope"]
        assert cfg_cls.from_dict(legacy).use_rope is False

    # Pure-LM variants accept `use_rope=True` (and compose with `use_ssmax=True`) and round-trip JSON.
    for cfg_cls in (AdditionArConfig, AdditionAddressedArConfig):
        rope_cfg = cfg_cls(use_rope=True, use_ssmax=True)
        assert cfg_cls.from_dict(json.loads(json.dumps(rope_cfg.to_dict()))) == rope_cfg

    # Step-harnessed variants allow `use_rope=True` with `nope` / `token_type_nope` and reject `token_type_pe`.
    for cfg_cls in (
        AdditionClsConfig,
        AdditionStepForkConfig,
        AdditionStepArConfig,
        AdditionAddressedStepArConfig,
    ):
        for mode in (EmbeddingMode.NOPE, EmbeddingMode.TOKEN_TYPE_NOPE):
            rope_step = cfg_cls(embedding_mode=mode, use_rope=True)
            assert (
                cfg_cls.from_dict(json.loads(json.dumps(rope_step.to_dict())))
                == rope_step
            )
        with pytest.raises(
            ValueError,
            match="use_rope=True cannot be combined with embedding_mode='token_type_pe'",
        ):
            cfg_cls(embedding_mode=EmbeddingMode.TOKEN_TYPE_PE, use_rope=True)

    # Odd d_head is rejected when use_rope=True (256 + 4 = 260, 260 // 4 = 65).
    with pytest.raises(ValueError, match="use_rope requires an even d_head"):
        AdditionArConfig(d_scratch=4, n_heads=4, use_rope=True)
    assert AdditionArConfig(d_scratch=4, n_heads=4, use_rope=False).use_rope is False


def test_config_import_does_not_load_torch():
    code = (
        "import sys\n"
        "import experiments.addition.config\n"
        "assert 'torch' not in sys.modules, 'importing addition.config loaded torch'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
