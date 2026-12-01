"""Tests for the interactive terminal config editor (`yessir.tui`)."""

from dataclasses import dataclass, field
from enum import StrEnum, unique

from experiments.addition.config import AdditionClsConfig
from experiments.successor.config import SuccessorClsConfig
from experiments.successor.inputs import EmbeddingMode
from yessir.experiment import ExperimentConfig, ExperimentVariant
from yessir.tui import ConfigEditorState, EditorOutcome


@unique
class _Choice(StrEnum):
    ALPHA = "alpha"
    BETA = "beta"
    GAMMA = "gamma"


@dataclass(frozen=True, kw_only=True)
class _SmallConfig(ExperimentConfig):
    choice: _Choice = _Choice.ALPHA
    count: int = field(default=4, metadata={"domain": "int >= 2", "step": 2})
    rate: float = field(default=0.001, metadata={"domain": "float > 0", "step": 0.0005})
    opt_limit: int | None = field(default=None, metadata={"domain": "int >= 2 or None"})
    flag: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "choice", _Choice(self.choice))
        if self.count < 2:
            raise ValueError("count must be >= 2")
        if self.rate <= 0:
            raise ValueError("rate must be > 0")
        if self.opt_limit is not None and self.opt_limit < 2:
            raise ValueError("opt_limit must be >= 2")


def test_arrow_navigation_and_left_right_value_stepping():
    state = ConfigEditorState(_SmallConfig, title="small", description="Test config")
    assert state.cursor == 0

    # Row 0 is `choice` (Enum): RIGHT cycles alpha -> beta -> gamma -> alpha.
    assert state.values["choice"] == "alpha"
    assert state.handle_key("RIGHT") == EditorOutcome.CONTINUE
    assert state.values["choice"] == "beta"
    assert state.handle_key("RIGHT") == EditorOutcome.CONTINUE
    assert state.values["choice"] == "gamma"
    assert state.handle_key("RIGHT") == EditorOutcome.CONTINUE
    assert state.values["choice"] == "alpha"
    assert state.handle_key("LEFT") == EditorOutcome.CONTINUE
    assert state.values["choice"] == "gamma"

    # DOWN moves to Row 1 (`count`, step=2): RIGHT increments by 2, LEFT decrements by 2.
    state.handle_key("DOWN")
    assert state.cursor == 1
    assert state.values["count"] == 4
    state.handle_key("RIGHT")
    assert state.values["count"] == 6
    state.handle_key("LEFT")
    assert state.values["count"] == 4

    # DOWN moves to Row 2 (`rate`, step=0.0005).
    state.handle_key("DOWN")
    assert state.cursor == 2
    state.handle_key("RIGHT")
    assert state.values["rate"] == 0.0015

    # DOWN moves to Row 3 (`opt_limit`, int | None): RIGHT from None sets to 2; LEFT goes back to None.
    state.handle_key("DOWN")
    assert state.cursor == 3
    assert state.values["opt_limit"] is None
    state.handle_key("RIGHT")
    assert state.values["opt_limit"] == 2
    state.handle_key("LEFT")
    assert state.values["opt_limit"] is None

    # DOWN moves to Row 4 (`flag`, bool): RIGHT toggles False -> True.
    state.handle_key("DOWN")
    assert state.cursor == 4
    assert state.values["flag"] is False
    state.handle_key("RIGHT")
    assert state.values["flag"] is True

    # DOWN moves to the "[ Run experiment ]" row; DOWN again wraps to 0.
    state.handle_key("DOWN")
    assert state.cursor == state.run_row_index
    state.handle_key("DOWN")
    assert state.cursor == 0


def test_inline_typing_commit_and_escape_cancel():
    state = ConfigEditorState(_SmallConfig)
    # Move to `count` (row 1).
    state.handle_key("DOWN")
    assert state.cursor == 1

    # Typing digits directly starts inline editing without needing ENTER first.
    state.handle_key("1")
    state.handle_key("2")
    assert state.edit_buffer == "12"
    state.handle_key("ENTER")
    assert state.edit_buffer is None
    assert state.values["count"] == 12

    # Pressing ENTER opens edit_buffer with current value; ESC cancels without changing value.
    state.handle_key("ENTER")
    assert state.edit_buffer == "12"
    state.handle_key("BACKSPACE")
    state.handle_key("9")
    assert state.edit_buffer == "19"
    state.handle_key("ESC")
    assert state.edit_buffer is None
    assert state.values["count"] == 12

    # Invalid inline text keeps edit_buffer open and records an error note until fixed or cancelled.
    state.handle_key("ENTER")
    state.handle_key("a")
    state.handle_key("ENTER")
    assert state.edit_buffer == "12a"
    assert state.message is not None and "Invalid count" in state.message
    state.handle_key("BACKSPACE")
    state.handle_key("ENTER")
    assert state.edit_buffer is None
    assert state.values["count"] == 12


def test_live_cross_parameter_validation_and_run_blocking():
    state = ConfigEditorState(SuccessorClsConfig, title="successor")
    cfg, err = state.validate()
    assert cfg is not None and err is None

    # Navigate to `d_position` and step left down to 0 while `embedding_mode` is still `token_type_pe`.
    d_pos_idx = next(i for i, s in enumerate(state.specs) if s.name == "d_position")
    state.cursor = d_pos_idx
    for _ in range(18):
        state.handle_key("LEFT")
        assert state.values["d_position"] % 2 == 0
    assert state.values["d_position"] == 0

    # Cross-parameter validation fails because token_type_pe requires d_position >= 4.
    cfg, err = state.validate()
    assert cfg is None
    assert err is not None and "d_position must be >= 4" in err

    # Pressing 'r' while invalid is blocked and sets a helpful message.
    assert state.handle_key("r") == EditorOutcome.CONTINUE
    assert state.message is not None and "Cannot run" in state.message
    rendered = "\n".join(state.render_lines())
    assert "Status: INVALID" in rendered

    # Stepping `d_position` back to 32 and switching `embedding_mode` to `nope` keeps d_model=512 valid.
    for _ in range(16):
        state.handle_key("RIGHT")
    assert state.values["d_position"] == 32
    emb_idx = next(i for i, s in enumerate(state.specs) if s.name == "embedding_mode")
    state.cursor = emb_idx
    state.handle_key("RIGHT")  # token_type_pe -> nope
    assert state.values["embedding_mode"] == EmbeddingMode.NOPE

    cfg, err = state.validate()
    assert cfg is not None and err is None
    rendered_valid = "\n".join(state.render_lines())
    assert (
        "Status: VALID (d_model=512 (d_pos=0, d_scratch=256), symbol_pool_size=240, eval_every=50)"
        in rendered_valid
    )

    # `eval_every` (`min=0`, `step=50`) steps `None -> 0 -> 50 -> 0 -> None`.
    eval_idx = next(i for i, s in enumerate(state.specs) if s.name == "eval_every")
    state.cursor = eval_idx
    assert state.values["eval_every"] is None
    state.handle_key("RIGHT")
    assert state.values["eval_every"] == 0
    state.handle_key("RIGHT")
    assert state.values["eval_every"] == 50
    state.handle_key("LEFT")
    assert state.values["eval_every"] == 0
    state.handle_key("LEFT")
    assert state.values["eval_every"] is None

    # Now pressing 'r' (or ENTER on the Run row) succeeds and returns RUN.
    assert state.handle_key("r") == EditorOutcome.RUN


def test_stray_letter_keys_do_not_start_inline_edit_without_enter():
    state = ConfigEditorState(_SmallConfig)
    # Row 0 is `choice` (Enum): stray letter 'j' is ignored unless ENTER is pressed first.
    assert state.cursor == 0
    state.handle_key("j")
    assert state.edit_buffer is None

    # Row 1 is `count` (int): stray letter 'x' is ignored, whereas digit '5' starts inline editing.
    state.handle_key("DOWN")
    assert state.cursor == 1
    state.handle_key("x")
    assert state.edit_buffer is None
    state.handle_key("5")
    assert state.edit_buffer == "5"


def test_quit_cancels_editor():
    state = ConfigEditorState(_SmallConfig)
    assert state.handle_key("q") == EditorOutcome.CANCEL
    assert state.handle_key("ESC") == EditorOutcome.CANCEL


def test_duplicate_run_alert_and_confirmation():
    default_cfg = _SmallConfig().to_dict()
    state = ConfigEditorState(
        _SmallConfig,
        existing_runs=[("2026-11-12-953e4d9-amber-falcon", default_cfg)],
    )

    # Matching run is detected immediately and displayed in rendered lines.
    assert state.matching_runs() == ["2026-11-12-953e4d9-amber-falcon"]
    rendered = "\n".join(state.render_lines())
    assert (
        "Alert:  Config matches existing run(s): 2026-11-12-953e4d9-amber-falcon"
        in rendered
    )

    # First press of 'r' pauses to ask for confirmation instead of immediately running.
    assert state.handle_key("r") == EditorOutcome.CONTINUE
    assert state.confirm_duplicate is True
    assert state.message is not None and "Duplicate of" in state.message

    # Changing a parameter clears the duplicate alert and confirmation state.
    state.handle_key("RIGHT")
    assert state.matching_runs() == []
    assert state.confirm_duplicate is False

    # Stepping back to the matching parameter value re-triggers the alert,
    # and pressing 'r' twice confirms and runs.
    state.handle_key("LEFT")
    assert state.matching_runs() == ["2026-11-12-953e4d9-amber-falcon"]
    assert state.handle_key("r") == EditorOutcome.CONTINUE
    assert state.handle_key("r") == EditorOutcome.RUN


def test_duplicate_run_matching_overlays_defaults_for_missing_keys():
    # Older saved run predating additive `opt_limit` and `flag` fields.
    legacy_cfg = _SmallConfig().to_dict()
    del legacy_cfg["opt_limit"]
    del legacy_cfg["flag"]

    # Saved run containing an unknown removed field must not falsely match.
    extra_key_cfg = {**legacy_cfg, "removed_legacy_field": True}

    state = ConfigEditorState(
        _SmallConfig,
        existing_runs=[
            ("2026-11-12-legacy-missing-fields", legacy_cfg),
            ("2026-11-12-legacy-extra-key", extra_key_cfg),
        ],
    )

    # Current config keeps the new fields at their defaults -> legacy run matches.
    assert state.matching_runs() == ["2026-11-12-legacy-missing-fields"]

    # Changing a newly added field (`flag`) away from its default clears the match.
    flag_idx = next(i for i, s in enumerate(state.specs) if s.name == "flag")
    state.cursor = flag_idx
    state.handle_key("RIGHT")
    assert state.values["flag"] is True
    assert state.matching_runs() == []

    # Restoring `flag` to its default matches again; changing `opt_limit` clears it.
    state.handle_key("LEFT")
    assert state.matching_runs() == ["2026-11-12-legacy-missing-fields"]
    opt_idx = next(i for i, s in enumerate(state.specs) if s.name == "opt_limit")
    state.cursor = opt_idx
    state.handle_key("RIGHT")
    assert state.values["opt_limit"] == 2
    assert state.matching_runs() == []


def test_duplicate_run_matching_preserves_explicit_none_and_variant_defaults():
    # Pre-branch `SuccessorClsConfig` missing the additive fields and `save_checkpoint`.
    old_successor_cfg = SuccessorClsConfig().to_dict()
    for added_key in (
        "alphabet_sizes",
        "offsets",
        "include_offset",
        "output_corruption_rate",
        "output_corruption_type",
        "eval_ood_alphabet_sizes",
        "eval_ood_offsets",
        "save_checkpoint",
    ):
        del old_successor_cfg[added_key]

    # Run that explicitly set a non-None default (`max_grad_norm=1.0`) to `None`.
    explicit_none_cfg = {**old_successor_cfg, "max_grad_norm": None}

    state = ConfigEditorState(
        SuccessorClsConfig,
        existing_runs=[
            ("2026-11-12-old-successor", old_successor_cfg),
            ("2026-11-12-no-grad-clip", explicit_none_cfg),
        ],
    )
    assert state.matching_runs() == ["2026-11-12-old-successor"]

    # Changing `include_offset` away from its default (`False`) breaks the match.
    inc_idx = next(i for i, s in enumerate(state.specs) if s.name == "include_offset")
    state.cursor = inc_idx
    state.handle_key("RIGHT")
    assert state.matching_runs() == []
    state.handle_key("LEFT")
    assert state.matching_runs() == ["2026-11-12-old-successor"]

    # Variant-scoped runs overlay the active variant's defaults, not another variant's.
    v_a = ExperimentVariant(
        name="cls",
        description="Parallel classification.",
        config_cls=_SmallConfig,
        run=lambda cfg, out=None, *, device="auto", dtype="auto": {},
    )
    v_b = ExperimentVariant(
        name="ar",
        description="Autoregressive generation.",
        config_cls=_VariantBConfig,
        run=lambda cfg, out=None, *, device="auto", dtype="auto": {},
    )
    old_ar_cfg = _VariantBConfig().to_dict()
    del old_ar_cfg["extra_mode"]
    variant_state = ConfigEditorState(
        _SmallConfig,
        variants=(v_a, v_b),
        initial_variant="ar",
        existing_runs_by_variant={"cls": [], "ar": [("2026-11-12-old-ar", old_ar_cfg)]},
    )
    assert variant_state.matching_runs() == ["2026-11-12-old-ar"]
    extra_idx = next(
        i for i, s in enumerate(variant_state.specs) if s.name == "extra_mode"
    )
    variant_state.cursor = extra_idx
    variant_state.handle_key("ENTER")
    variant_state.edit_buffer = "slow"
    variant_state.handle_key("ENTER")
    assert variant_state.matching_runs() == []


@dataclass(frozen=True, kw_only=True)
class _VariantBConfig(_SmallConfig):
    rate: float = 0.75
    extra_mode: str = "fast"


def test_variant_switching_preserves_shared_values_and_swaps_schema():
    v_a = ExperimentVariant(
        name="cls",
        description="Parallel classification.",
        config_cls=_SmallConfig,
        run=lambda cfg, out=None, *, device="auto", dtype="auto": {},
    )
    v_b = ExperimentVariant(
        name="ar",
        description="Autoregressive generation.",
        config_cls=_VariantBConfig,
        run=lambda cfg, out=None, *, device="auto", dtype="auto": {},
    )

    state = ConfigEditorState(
        _SmallConfig,
        title="successor",
        variants=(v_a, v_b),
        initial_variant="cls",
        existing_runs_by_variant={
            "cls": [("2026-11-12-953e4d9-amber-falcon", _SmallConfig().to_dict())],
            "ar": [],
        },
    )

    # Row 0 is the `variant` selector.
    assert state.specs[0].name == "variant"
    assert state.active_variant is v_a
    assert [s.name for s in state.specs] == [
        "variant",
        "choice",
        "count",
        "rate",
        "opt_limit",
        "flag",
    ]
    assert state.matching_runs() == ["2026-11-12-953e4d9-amber-falcon"]

    # Edit `count` (row 2) to 10 on `cls`.
    state.cursor = 2
    state.handle_key("RIGHT")
    state.handle_key("RIGHT")
    state.handle_key("RIGHT")
    assert state.values["count"] == 10

    # Move back to row 0 (`variant`) and step RIGHT to switch to `ar`.
    state.cursor = 0
    state.handle_key("RIGHT")
    assert state.values["variant"] == "ar"
    assert state.active_variant is v_b
    assert [s.name for s in state.specs] == [
        "variant",
        "choice",
        "count",
        "rate",
        "opt_limit",
        "flag",
        "extra_mode",
    ]
    # Edited `count` keeps 10; untouched `rate` syncs to `_VariantBConfig`'s default (0.75);
    # and `extra_mode` gets its default ("fast").
    assert state.values["count"] == 10
    assert state.values["rate"] == 0.75
    assert state.values["extra_mode"] == "fast"
    assert state.matching_runs() == []

    cfg, err = state.validate()
    assert err is None
    assert isinstance(cfg, _VariantBConfig)
    assert cfg.count == 10
    assert cfg.rate == 0.75
    assert cfg.extra_mode == "fast"


def test_float_stepping_clamps_probabilities_to_zero_and_one_while_keeping_lr_positive():
    state = ConfigEditorState(AdditionClsConfig, title="addition/cls")

    for field_name in ("p_prior", "p_chain", "eval_p_chain", "p_terminal"):
        idx = next(i for i, s in enumerate(state.specs) if s.name == field_name)
        state.cursor = idx
        state.handle_key("RIGHT")
        assert state.values[field_name] > 0.0
        for _ in range(25):
            state.handle_key("LEFT")
        assert state.values[field_name] == 0.0
        for _ in range(25):
            state.handle_key("RIGHT")
        assert state.values[field_name] == 1.0

    lr_idx = next(i for i, s in enumerate(state.specs) if s.name == "lr")
    state.cursor = lr_idx
    for _ in range(10):
        state.handle_key("LEFT")
    assert state.values["lr"] == 1e-4

    # weight_decay steps cleanly down to 0.0; max_grad_norm steps down to None and back to 1.0
    wd_idx = next(i for i, s in enumerate(state.specs) if s.name == "weight_decay")
    state.cursor = wd_idx
    for _ in range(5):
        state.handle_key("LEFT")
    assert state.values["weight_decay"] == 0.0

    gn_idx = next(i for i, s in enumerate(state.specs) if s.name == "max_grad_norm")
    state.cursor = gn_idx
    state.handle_key("LEFT")
    assert state.values["max_grad_norm"] == 0.5
    state.handle_key("LEFT")
    assert state.values["max_grad_norm"] is None
    state.handle_key("RIGHT")
    assert state.values["max_grad_norm"] == 1.0

    cfg, err = state.validate()
    assert cfg is not None and err is None
