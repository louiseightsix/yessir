"""Tests for `experiments.successor.config` (`SuccessorConfig`, `SuccessorClsConfig`)."""

import json
import subprocess
import sys

import pytest

from experiments.successor.config import (
    ClsSupervision,
    SuccessorArConfig,
    SuccessorClsConfig,
    SuccessorConfig,
    SymbolSetName,
)
from experiments.successor.inputs import EmbeddingMode, OutputCorruptionType
from yessir.alphabet import SymbolSet


def test_default_config_is_valid():
    ar_cfg = SuccessorArConfig()
    assert ar_cfg.alphabet_size == 4
    assert ar_cfg.alphabet_sizes is None
    assert ar_cfg.training_alphabet_sizes == (4,)
    assert ar_cfg.offsets == "1"
    assert ar_cfg.parsed_offsets == (1,)
    assert ar_cfg.include_offset is False
    assert ar_cfg.eval_ood_alphabet_sizes is None
    assert ar_cfg.parsed_eval_ood_alphabet_sizes == ()
    assert ar_cfg.eval_ood_offsets is None
    assert ar_cfg.parsed_eval_ood_offsets == ()
    assert ar_cfg.x_length == 3
    assert ar_cfg.symbol_set == SymbolSetName.ALL
    assert ar_cfg.symbol_pool_size is None
    assert ar_cfg.symbol_pool == bytes(SymbolSet.ALL)
    assert ar_cfg.resample_alphabet is True
    assert not hasattr(ar_cfg, "embedding_mode")
    assert not hasattr(ar_cfg, "d_position")
    assert not hasattr(ar_cfg, "fixed_d_model")
    assert ar_cfg.use_token_type is False
    assert ar_cfg.effective_d_position == 0
    assert ar_cfg.effective_d_scratch == 256
    assert ar_cfg.d_model == 256 + 256 == 512
    assert ar_cfg.batch_size == 64
    assert ar_cfg.grad_accum_steps == 1
    assert ar_cfg.weight_decay == 0.1
    assert ar_cfg.warmup_steps == 50
    assert ar_cfg.min_lr_ratio == 0.1
    assert ar_cfg.max_grad_norm == 1.0
    assert ar_cfg.log_every == 10
    assert ar_cfg.eval_every is None
    assert ar_cfg.effective_eval_every == 50
    assert ar_cfg.num_eval_problems == 200
    assert (
        ar_cfg.derived_summary()
        == "d_model=512 (d_pos=0, d_scratch=256), symbol_pool_size=240, eval_every=50"
    )

    cls_cfg = SuccessorClsConfig()
    assert cls_cfg.num_eval_problems == 200
    assert cls_cfg.embedding_mode == EmbeddingMode.TOKEN_TYPE_PE
    assert cls_cfg.use_token_type is True
    assert cls_cfg.fixed_d_model is True
    assert cls_cfg.effective_d_position == 32
    assert cls_cfg.effective_d_scratch == 208
    assert cls_cfg.d_model == 256 + 16 + 32 + 208 == 512
    assert SuccessorConfig(max_steps=200).effective_eval_every == 50
    assert SuccessorConfig(max_steps=2_000).effective_eval_every == 100
    assert SuccessorConfig(max_steps=100_000).effective_eval_every == 5_000
    assert SuccessorConfig(max_steps=500_000).effective_eval_every == 25_000
    assert SuccessorConfig(eval_every=200).effective_eval_every == 200
    assert SuccessorConfig(eval_every=0).effective_eval_every is None
    assert (
        SuccessorConfig(eval_every=0).derived_summary()
        == "d_model=512 (d_pos=0, d_scratch=256), symbol_pool_size=240, eval_every=final"
    )


def test_embedding_mode_and_d_position_combinations():
    # Default fixed_d_model=True keeps d_model=512 across modes by growing effective_d_scratch.
    cfg_tt_nope = SuccessorClsConfig(embedding_mode=EmbeddingMode.TOKEN_TYPE_NOPE)
    assert cfg_tt_nope.use_token_type is True
    assert cfg_tt_nope.effective_d_position == 0
    assert cfg_tt_nope.effective_d_scratch == 208 + 32 == 240
    assert cfg_tt_nope.d_model == 256 + 16 + 0 + 240 == 512

    cfg_nope = SuccessorClsConfig(embedding_mode=EmbeddingMode.NOPE)
    assert cfg_nope.use_token_type is False
    assert cfg_nope.effective_d_position == 0
    assert cfg_nope.effective_d_scratch == 208 + 16 + 32 == 256
    assert cfg_nope.d_model == 256 + 0 + 0 + 256 == 512

    # With fixed_d_model=False, omitted slices shrink d_model instead of growing d_scratch.
    cfg_tt_nope_shrink = SuccessorClsConfig(
        embedding_mode=EmbeddingMode.TOKEN_TYPE_NOPE,
        fixed_d_model=False,
    )
    assert cfg_tt_nope_shrink.effective_d_position == 0
    assert cfg_tt_nope_shrink.effective_d_scratch == 208
    assert cfg_tt_nope_shrink.d_model == 256 + 16 + 0 + 208 == 480

    cfg_nope_shrink = SuccessorClsConfig(
        embedding_mode=EmbeddingMode.NOPE,
        fixed_d_model=False,
    )
    assert cfg_nope_shrink.effective_d_position == 0
    assert cfg_nope_shrink.effective_d_scratch == 208
    assert cfg_nope_shrink.d_model == 256 + 0 + 0 + 208 == 464

    # TOKEN_TYPE_PE rejects d_position < 4 (including d_position == 2 single-wavelength trap).
    with pytest.raises(ValueError, match="d_position must be >= 4"):
        SuccessorClsConfig(embedding_mode=EmbeddingMode.TOKEN_TYPE_PE, d_position=0)
    with pytest.raises(ValueError, match="d_position must be >= 4"):
        SuccessorClsConfig(embedding_mode=EmbeddingMode.TOKEN_TYPE_PE, d_position=2)

    # Non-PE modes reject non-default d_position != 32 under both fixed_d_model=True and False.
    for non_pe_mode in (EmbeddingMode.NOPE, EmbeddingMode.TOKEN_TYPE_NOPE):
        for fixed in (True, False):
            with pytest.raises(ValueError, match="d_position is unused"):
                SuccessorClsConfig(
                    embedding_mode=non_pe_mode, d_position=0, fixed_d_model=fixed
                )
            with pytest.raises(ValueError, match="d_position is unused"):
                SuccessorClsConfig(
                    embedding_mode=non_pe_mode, d_position=8, fixed_d_model=fixed
                )

    # Odd or negative d_position is rejected.
    with pytest.raises(ValueError, match="non-negative even int"):
        SuccessorClsConfig(d_position=15)
    with pytest.raises(ValueError, match="non-negative even int"):
        SuccessorClsConfig(d_position=-2)


def test_symbol_pool_and_alphabet_size_validation():
    cfg = SuccessorConfig(
        symbol_set=SymbolSetName.DECIMAL,
        symbol_pool_size=3,
        alphabet_size=3,
    )
    assert cfg.symbol_pool == b"012"

    # alphabet_size cannot exceed symbol_pool_size or symbol_set length.
    with pytest.raises(ValueError, match="alphabet_size must be in 2..3"):
        SuccessorConfig(
            symbol_set=SymbolSetName.DECIMAL,
            symbol_pool_size=3,
            alphabet_size=4,
        )
    with pytest.raises(ValueError, match="alphabet_size must be in 2..10"):
        SuccessorConfig(symbol_set=SymbolSetName.DECIMAL, alphabet_size=11)
    with pytest.raises(ValueError, match="alphabet_size must be in 2.."):
        SuccessorConfig(alphabet_size=1)

    # symbol_pool_size itself must be in 2..len(symbol_set), and None when resample_alphabet=False.
    with pytest.raises(ValueError, match="symbol_pool_size must be in 2..10"):
        SuccessorConfig(symbol_set=SymbolSetName.DECIMAL, symbol_pool_size=1)
    with pytest.raises(ValueError, match="symbol_pool_size must be in 2..10"):
        SuccessorConfig(symbol_set=SymbolSetName.DECIMAL, symbol_pool_size=11)
    with pytest.raises(
        ValueError, match="symbol_pool_size is unused when resample_alphabet=False"
    ):
        SuccessorConfig(
            symbol_set=SymbolSetName.DECIMAL,
            symbol_pool_size=6,
            resample_alphabet=False,
        )


def test_model_and_training_bounds():
    with pytest.raises(ValueError, match="x_length must be >= 1"):
        SuccessorConfig(x_length=0)
    with pytest.raises(ValueError, match="d_scratch must be >= 0"):
        SuccessorConfig(d_scratch=-1)
    with pytest.raises(ValueError, match="n_layers must be > 0"):
        SuccessorConfig(n_layers=0)
    with pytest.raises(ValueError, match="n_heads must be > 0"):
        SuccessorConfig(n_heads=0)
    with pytest.raises(ValueError, match="divisible by n_heads"):
        SuccessorConfig(n_heads=7)
    with pytest.raises(ValueError, match="d_ff must be > 0"):
        SuccessorConfig(d_ff=0)
    with pytest.raises(ValueError, match="max_steps must be >= 1"):
        SuccessorConfig(max_steps=0)
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        SuccessorConfig(batch_size=0)
    with pytest.raises(ValueError, match="grad_accum_steps must be >= 1"):
        SuccessorConfig(grad_accum_steps=0)
    with pytest.raises(ValueError, match="must be divisible by grad_accum_steps"):
        SuccessorConfig(batch_size=64, grad_accum_steps=3)
    for bad_lr in (0.0, -1e-4, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="lr must be > 0"):
            SuccessorConfig(lr=bad_lr)
    for bad_wd in (-0.05, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="weight_decay must be >= 0"):
            SuccessorConfig(weight_decay=bad_wd)
    with pytest.raises(ValueError, match="warmup_steps must be >= 0"):
        SuccessorConfig(warmup_steps=-1)
    for bad_ratio in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="min_lr_ratio must be in 0.0..1.0"):
            SuccessorConfig(min_lr_ratio=bad_ratio)
    for bad_norm in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_grad_norm must be > 0"):
            SuccessorConfig(max_grad_norm=bad_norm)
    assert SuccessorConfig(weight_decay=0.0, max_grad_norm=None).max_grad_norm is None
    with pytest.raises(ValueError, match="log_every must be >= 1"):
        SuccessorConfig(log_every=0)
    with pytest.raises(ValueError, match="eval_every must be an int >= 0 or None"):
        SuccessorConfig(eval_every=-1)
    with pytest.raises(ValueError, match="eval_every must be an int >= 0 or None"):
        SuccessorConfig(eval_every=True)
    with pytest.raises(ValueError, match="num_eval_problems must be >= 1"):
        SuccessorConfig(num_eval_problems=0)
    with pytest.raises(ValueError, match="eval_batch_size must be >= 1"):
        SuccessorConfig(eval_batch_size=0)
    with pytest.raises(ValueError, match="eval_seed .* must differ from training seed"):
        SuccessorConfig(seed=42, eval_seed=42)


def test_json_round_trip():
    original = SuccessorClsConfig(
        alphabet_size=3,
        x_length=4,
        symbol_set=SymbolSetName.HEX,
        symbol_pool_size=6,
        resample_alphabet=True,
        embedding_mode=EmbeddingMode.TOKEN_TYPE_PE,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_position=8,
        d_scratch=16,
        fixed_d_model=False,
        max_steps=600,
        batch_size=24,
        grad_accum_steps=2,
        lr=1e-3,
        weight_decay=0.05,
        warmup_steps=20,
        min_lr_ratio=0.2,
        max_grad_norm=None,
        seed=7,
        num_eval_problems=50,
        eval_batch_size=32,
        eval_seed=100,
        supervision=ClsSupervision.RANDOM_STEP,
    )
    payload = json.dumps(original.to_dict())
    restored = SuccessorClsConfig.from_dict(json.loads(payload))
    assert restored == original
    assert isinstance(restored.symbol_set, SymbolSetName)
    assert isinstance(restored.embedding_mode, EmbeddingMode)
    assert isinstance(restored.supervision, ClsSupervision)

    ar_fixed = SuccessorArConfig(
        symbol_set=SymbolSetName.DECIMAL, resample_alphabet=False
    )
    assert (
        SuccessorArConfig.from_dict(json.loads(json.dumps(ar_fixed.to_dict())))
        == ar_fixed
    )

    multi_cfg = SuccessorClsConfig(
        alphabet_sizes="5, 6, 8",
        offsets="1, 2",
        include_offset=True,
        eval_ood_alphabet_sizes="7, 10",
        eval_ood_offsets="3, 4",
    )
    assert multi_cfg.alphabet_sizes == "5,6,8"
    assert multi_cfg.offsets == "1,2"
    assert multi_cfg.eval_ood_alphabet_sizes == "7,10"
    assert multi_cfg.eval_ood_offsets == "3,4"
    assert (
        SuccessorClsConfig.from_dict(json.loads(json.dumps(multi_cfg.to_dict())))
        == multi_cfg
    )


def test_variable_alphabet_sizes_offsets_and_ood_validation():
    # Whitespace-only optional CSVs normalise to None.
    cfg_blank = SuccessorConfig(
        alphabet_sizes="  ",
        eval_ood_alphabet_sizes="",
        eval_ood_offsets="   ",
    )
    assert cfg_blank.alphabet_sizes is None
    assert cfg_blank.eval_ood_alphabet_sizes is None
    assert cfg_blank.eval_ood_offsets is None

    # Valid fixed +n offset without include_offset (n < B).
    cfg_plus2 = SuccessorConfig(alphabet_size=5, offsets="2", include_offset=False)
    assert cfg_plus2.parsed_offsets == (2,)

    # Valid shorthand offsets with include_offset=True and OOD alphabet sizes.
    cfg_shorthand = SuccessorConfig(
        alphabet_sizes="4,6",
        offsets=" nonzero ",
        include_offset=True,
        eval_ood_alphabet_sizes="5,8",
    )
    assert cfg_shorthand.offsets == "nonzero"
    assert cfg_shorthand.parsed_offsets == "nonzero"
    assert cfg_shorthand.parsed_eval_ood_alphabet_sizes == (5, 8)

    # alphabet_sizes requires default alphabet_size=4 and sizes <= len(symbol_pool).
    with pytest.raises(ValueError, match="alphabet_size must remain at its default 4"):
        SuccessorConfig(alphabet_size=5, alphabet_sizes="5,6")
    with pytest.raises(ValueError, match="exceeds symbol_pool size"):
        SuccessorConfig(
            symbol_set=SymbolSetName.DECIMAL,
            symbol_pool_size=6,
            alphabet_sizes="4,7",
        )

    # offsets bounds and include_offset coupling.
    with pytest.raises(ValueError, match="must be < min\\(training alphabet sizes\\)"):
        SuccessorConfig(alphabet_sizes="4,6", offsets="4", include_offset=True)
    with pytest.raises(ValueError, match="include_offset must be True"):
        SuccessorConfig(alphabet_size=5, offsets="1,2", include_offset=False)
    for shorthand in ("all", "nonzero"):
        with pytest.raises(ValueError, match="include_offset must be True"):
            SuccessorConfig(offsets=shorthand, include_offset=False)

    # eval_ood_alphabet_sizes rules: disjoint, <= pool, > max(offsets).
    with pytest.raises(ValueError, match="disjoint from training alphabet sizes"):
        SuccessorConfig(alphabet_sizes="5,6", eval_ood_alphabet_sizes="6,8")
    with pytest.raises(ValueError, match="exceeds symbol_pool size"):
        SuccessorConfig(
            symbol_set=SymbolSetName.DECIMAL,
            alphabet_size=4,
            eval_ood_alphabet_sizes="11",
        )
    with pytest.raises(ValueError, match="must be > max\\(offsets\\)"):
        SuccessorConfig(
            alphabet_sizes="5,6",
            offsets="3",
            eval_ood_alphabet_sizes="3,7",
        )

    # eval_ood_offsets rules: include_offset=True, explicit training offsets, disjoint, < min(B).
    with pytest.raises(ValueError, match="include_offset must be True"):
        SuccessorConfig(alphabet_size=5, offsets="1", eval_ood_offsets="2")
    with pytest.raises(ValueError, match="requires explicit training offsets"):
        SuccessorConfig(
            alphabet_size=5,
            offsets="nonzero",
            include_offset=True,
            eval_ood_offsets="0",
        )
    with pytest.raises(ValueError, match="disjoint from training offsets"):
        SuccessorConfig(
            alphabet_size=6,
            offsets="1,2",
            include_offset=True,
            eval_ood_offsets="2,3",
        )
    with pytest.raises(ValueError, match="must be < min\\(training alphabet sizes\\)"):
        SuccessorConfig(
            alphabet_sizes="5,8",
            offsets="1,2",
            include_offset=True,
            eval_ood_offsets="5",
        )

    # eval_splits() builds id only by default, and adds OOD splits when configured.
    default_splits = SuccessorConfig(eval_seed=777).eval_splits()
    assert [s.name for s in default_splits] == ["id"]
    assert default_splits[0].seed == 777
    assert default_splits[0].slice_by is None

    ood_cfg = SuccessorConfig(
        alphabet_sizes="5,6",
        offsets="1,2",
        include_offset=True,
        eval_seed=777,
        eval_ood_alphabet_sizes="4,8",
        eval_ood_offsets="3,4",
    )
    ood_splits = ood_cfg.eval_splits()
    assert [s.name for s in ood_splits] == ["id", "ood_alphabet_size", "ood_offset"]
    assert ood_splits[1].alphabet_sizes == (4, 8)
    assert ood_splits[1].offsets == (1, 2)
    assert ood_splits[1].slice_by == "alphabet_size"
    assert ood_splits[1].seed == "777:eval:ood_alphabet_size"
    assert ood_splits[2].alphabet_sizes == (5, 6)
    assert ood_splits[2].offsets == (3, 4)
    assert ood_splits[2].slice_by == "offset"
    assert ood_splits[2].seed == "777:eval:ood_offset"


def test_output_corruption_config_validation_and_round_trip():
    default_cfg = SuccessorConfig()
    assert default_cfg.output_corruption_rate == 0.0
    assert default_cfg.output_corruption_type == OutputCorruptionType.WRONG_IN_ALPHABET

    noisy_cfg = SuccessorClsConfig(
        output_corruption_rate=0.5,
        output_corruption_type=OutputCorruptionType.SEP,
    )
    restored = SuccessorClsConfig.from_dict(json.loads(json.dumps(noisy_cfg.to_dict())))
    assert restored == noisy_cfg
    assert isinstance(restored.output_corruption_type, OutputCorruptionType)

    for bad_rate in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(
            ValueError, match="output_corruption_rate must be in 0.0..1.0"
        ):
            SuccessorConfig(output_corruption_rate=bad_rate)
    with pytest.raises(
        ValueError,
        match="output_corruption_type is unused when output_corruption_rate == 0.0",
    ):
        SuccessorConfig(
            output_corruption_rate=0.0,
            output_corruption_type=OutputCorruptionType.SEP,
        )
    with pytest.raises(
        ValueError, match="x_length must be >= 2 when output_corruption_rate > 0"
    ):
        SuccessorConfig(x_length=1, output_corruption_rate=0.5)
    with pytest.raises(
        ValueError,
        match="output_corruption_type='out_of_alphabet' requires all training alphabet sizes",
    ):
        SuccessorConfig(
            alphabet_size=240,
            output_corruption_rate=0.5,
            output_corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
        )
    with pytest.raises(
        ValueError,
        match="requires all training alphabet sizes < 10",
    ):
        SuccessorConfig(
            symbol_set=SymbolSetName.DECIMAL,
            alphabet_size=10,
            output_corruption_rate=0.5,
            output_corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
        )
    with pytest.raises(
        ValueError,
        match="requires all training alphabet sizes < 16",
    ):
        SuccessorConfig(
            symbol_pool_size=16,
            alphabet_size=16,
            output_corruption_rate=0.5,
            output_corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
        )

    # save_checkpoint and inline eval_output_corruption_* defaults, normalisation, and validation.
    assert default_cfg.save_checkpoint is False
    assert default_cfg.eval_output_corruption_types is None
    assert default_cfg.eval_output_corruption_positions is None
    assert default_cfg.eval_output_corruption_count is None
    assert default_cfg.parsed_eval_output_corruption_types == ()
    assert default_cfg.parsed_eval_output_corruption_positions is None

    # Whitespace-only optional strings normalise to None.
    blank_eval_cfg = SuccessorConfig(
        eval_output_corruption_types="  ",
        eval_output_corruption_positions=" ",
    )
    assert blank_eval_cfg.eval_output_corruption_types is None
    assert blank_eval_cfg.eval_output_corruption_positions is None

    # Setting eval_output_corruption_types without positions/count defaults positions to (0,).
    probe_default_pos = SuccessorClsConfig(
        x_length=4,
        save_checkpoint=True,
        eval_output_corruption_types=" wrong_in_alphabet , sep ",
    )
    assert probe_default_pos.eval_output_corruption_types == "wrong_in_alphabet,sep"
    assert probe_default_pos.parsed_eval_output_corruption_types == (
        OutputCorruptionType.WRONG_IN_ALPHABET,
        OutputCorruptionType.SEP,
    )
    assert probe_default_pos.parsed_eval_output_corruption_positions == (0,)
    assert (
        SuccessorClsConfig.from_dict(
            json.loads(json.dumps(probe_default_pos.to_dict()))
        )
        == probe_default_pos
    )

    # Explicit positions and count round-trip cleanly.
    probe_pos_cfg = SuccessorArConfig(
        x_length=4,
        eval_output_corruption_types="out_of_alphabet",
        eval_output_corruption_positions="0, 2",
    )
    assert probe_pos_cfg.eval_output_corruption_positions == "0,2"
    assert probe_pos_cfg.parsed_eval_output_corruption_positions == (0, 2)

    probe_count_cfg = SuccessorArConfig(
        x_length=4,
        eval_output_corruption_types="sep",
        eval_output_corruption_count=2,
    )
    assert probe_count_cfg.parsed_eval_output_corruption_positions is None
    assert (
        SuccessorArConfig.from_dict(json.loads(json.dumps(probe_count_cfg.to_dict())))
        == probe_count_cfg
    )

    # Validation errors on eval_output_corruption_*.
    with pytest.raises(
        ValueError,
        match="eval_output_corruption_positions requires eval_output_corruption_types",
    ):
        SuccessorConfig(eval_output_corruption_positions="0")
    with pytest.raises(
        ValueError,
        match="eval_output_corruption_count requires eval_output_corruption_types",
    ):
        SuccessorConfig(eval_output_corruption_count=1)
    with pytest.raises(
        ValueError, match="x_length must be >= 2 when eval_output_corruption_types"
    ):
        SuccessorConfig(x_length=1, eval_output_corruption_types="sep")
    with pytest.raises(
        ValueError,
        match="eval_output_corruption_types='out_of_alphabet' requires all training alphabet sizes < 10",
    ):
        SuccessorConfig(
            symbol_set=SymbolSetName.DECIMAL,
            alphabet_size=10,
            eval_output_corruption_types="out_of_alphabet",
        )
    with pytest.raises(
        ValueError,
        match="specify at most one of eval_output_corruption_positions or eval_output_corruption_count",
    ):
        SuccessorConfig(
            x_length=4,
            eval_output_corruption_types="sep",
            eval_output_corruption_positions="0",
            eval_output_corruption_count=1,
        )
    with pytest.raises(ValueError, match="must be < x_length - 1"):
        SuccessorConfig(
            x_length=3,
            eval_output_corruption_types="sep",
            eval_output_corruption_positions="2",
        )
    for bad_count in (0, 3, True):
        with pytest.raises(
            ValueError, match="eval_output_corruption_count must be an int in 1..2"
        ):
            SuccessorConfig(
                x_length=3,
                eval_output_corruption_types="sep",
                eval_output_corruption_count=bad_count,
            )


def test_config_import_does_not_load_torch():
    # Runs in a fresh interpreter: in this pytest process other tests have
    # already imported torch, so checking `sys.modules` here would prove nothing.
    code = (
        "import sys\n"
        "import experiments.successor.config\n"
        "assert 'torch' not in sys.modules, 'importing the config loaded torch'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_use_rope_defaults_backwards_compat_and_validation():
    # Defaults to False on both variants.
    assert SuccessorConfig().use_rope is False
    assert SuccessorArConfig().use_rope is False
    assert SuccessorClsConfig().use_rope is False

    # Backwards compatibility: legacy config.json dicts lacking `use_rope` default to False.
    legacy_ar = SuccessorArConfig().to_dict()
    del legacy_ar["use_rope"]
    assert SuccessorArConfig.from_dict(legacy_ar).use_rope is False

    legacy_cls = SuccessorClsConfig().to_dict()
    del legacy_cls["use_rope"]
    assert SuccessorClsConfig.from_dict(legacy_cls).use_rope is False

    # Round-trip when enabled on ar, cls nope, and cls token_type_nope.
    ar_rope = SuccessorArConfig(use_rope=True)
    assert (
        SuccessorArConfig.from_dict(json.loads(json.dumps(ar_rope.to_dict())))
        == ar_rope
    )
    for mode in (EmbeddingMode.NOPE, EmbeddingMode.TOKEN_TYPE_NOPE):
        cls_rope = SuccessorClsConfig(embedding_mode=mode, use_rope=True)
        assert (
            SuccessorClsConfig.from_dict(json.loads(json.dumps(cls_rope.to_dict())))
            == cls_rope
        )

    # Combining use_rope=True with cls token_type_pe is rejected.
    with pytest.raises(
        ValueError, match="cannot be combined with embedding_mode='token_type_pe'"
    ):
        SuccessorClsConfig(embedding_mode=EmbeddingMode.TOKEN_TYPE_PE, use_rope=True)

    # Odd d_head is rejected when use_rope=True (256 + 4 = 260, 260 // 4 = 65).
    with pytest.raises(ValueError, match="even d_head"):
        SuccessorArConfig(d_scratch=4, n_heads=4, use_rope=True)
    # Odd d_head remains allowed when use_rope=False.
    assert SuccessorArConfig(d_scratch=4, n_heads=4, use_rope=False).d_model == 260
