"""Configuration schemas and cross-parameter validation for `successor` (`SuccessorConfig`, `SuccessorArConfig`, `SuccessorClsConfig`)."""

import math
from dataclasses import dataclass, field
from enum import StrEnum, unique
from typing import Literal

from experiments.successor.inputs import (
    EmbeddingMode,
    OffsetSpec,
    OutputCorruptionType,
    parse_alphabet_sizes_csv,
    parse_corrupt_positions_csv,
    parse_corruption_types_csv,
    parse_offsets_csv,
    parse_offsets_spec,
)
from yessir.alphabet import SymbolSetName
from yessir.defaults import (
    DEFAULT_LR,
    DEFAULT_MAX_GRAD_NORM,
    DEFAULT_MIN_LR_RATIO,
    DEFAULT_WEIGHT_DECAY,
)
from yessir.experiment import ExperimentConfig
from yessir.vocab import MAX_TOKEN_TYPES, VOCAB_SIZE

SUCCESSOR_MIN_EVAL_EVERY = 50

SUCCESSOR_DESCRIPTION = "In-context cyclic successor lookup smoke-test experiment."
CLS_DESCRIPTION = (
    "Parallel classification variant read through ParallelClassificationHead."
)
AR_DESCRIPTION = "Autoregressive variant read through SubspaceLMHead."


@unique
class ClsSupervision(StrEnum):
    """How `cls` training examples are supervised per problem (`studies/successor/within-batch-diversity.json`)."""

    SINGLE_PASS = (
        "single_pass"  # 1 per-position example supervising all L query positions
    )
    RANDOM_STEP = "random_step"  # 1 randomly sampled single-step example k per problem


@dataclass(frozen=True, kw_only=True)
class EvalSplit:
    """One named evaluation distribution for `successor` (`experiments/successor/spec/task.md` §3)."""

    name: str
    prefix: str
    alphabet_sizes: tuple[int, ...]
    offsets: OffsetSpec
    seed: int | str
    slice_by: Literal["alphabet_size", "offset"] | None = None


@dataclass(frozen=True, kw_only=True)
class SuccessorConfig(ExperimentConfig):
    """Shared base and pure-LM (`ar`) configuration schema for `successor`.

    Autoregressive runs (`ar`) operate purely on `input_ids` (`use_token_type=False`,
    `effective_d_position=0`, `d_scratch=256` -> `d_model=512`), passing no side-channel
    `token_type_ids` or `position_ids` during generation. Step-harnessed runs
    (`SuccessorClsConfig`) add `embedding_mode`, `d_position`, `fixed_d_model`, and
    `supervision`.

    Cross-parameter rules enforced in `__post_init__`:
    1. **Symbol pool & alphabet size (`B`)**: `symbol_pool_size` (if given) slices the
       first `symbol_pool_size` bytes of `symbol_set` (useful for small-pool smoke
       tests on CPU), and `alphabet_size` must satisfy `2 <= alphabet_size <= len(symbol_pool)`.
    2. **Attention head divisibility**: `d_model` must be divisible by `n_heads`.
    3. **Disjoint train/eval streams**: `eval_seed` must differ from `seed` so evaluation
       does not replay the training problem stream.
    """

    # Task & data
    alphabet_size: int = field(
        default=4, metadata={"domain": "int in 2..len(symbol_pool)"}
    )
    alphabet_sizes: str | None = field(
        default=None, metadata={"domain": "comma-separated ints >= 2 or None"}
    )
    offsets: str = field(
        default="1",
        metadata={"domain": "comma-separated ints >= 0, 'all', or 'nonzero'"},
    )
    include_offset: bool = False
    x_length: int = field(default=3, metadata={"domain": "int >= 1"})
    symbol_set: SymbolSetName = SymbolSetName.ALL
    symbol_pool_size: int | None = field(
        default=None, metadata={"domain": "int in 2..len(symbol_set) or None"}
    )
    resample_alphabet: bool = True
    output_corruption_rate: float = field(
        default=0.0,
        metadata={"domain": "float in 0.0..1.0", "step": 0.1, "min": 0.0, "max": 1.0},
    )
    output_corruption_type: OutputCorruptionType = (
        OutputCorruptionType.WRONG_IN_ALPHABET
    )

    # Model architecture
    n_layers: int = field(default=6, metadata={"domain": "int >= 1"})
    n_heads: int = field(default=8, metadata={"domain": "int >= 1 (divides d_model)"})
    d_ff: int = field(default=1376, metadata={"domain": "int >= 1", "step": 32})
    d_scratch: int = field(default=256, metadata={"domain": "int >= 0", "step": 16})
    use_rope: bool = False

    # Training & evaluation
    max_steps: int = field(default=1000, metadata={"domain": "int >= 1", "step": 100})
    batch_size: int = field(default=64, metadata={"domain": "int >= 1", "step": 8})
    grad_accum_steps: int = field(
        default=1, metadata={"domain": "int >= 1 (divides batch_size)", "min": 1}
    )
    lr: float = field(
        default=DEFAULT_LR, metadata={"domain": "float > 0", "step": 1e-4}
    )
    weight_decay: float = field(
        default=DEFAULT_WEIGHT_DECAY,
        metadata={"domain": "float >= 0.0", "step": 0.05, "min": 0.0},
    )
    warmup_steps: int = field(
        default=50, metadata={"domain": "int >= 0", "step": 10, "min": 0}
    )
    min_lr_ratio: float = field(
        default=DEFAULT_MIN_LR_RATIO,
        metadata={"domain": "float in 0.0..1.0", "step": 0.05, "min": 0.0, "max": 1.0},
    )
    max_grad_norm: float | None = field(
        default=DEFAULT_MAX_GRAD_NORM,
        metadata={"domain": "float > 0 or None", "step": 0.5, "min": 0.1},
    )
    log_every: int = field(default=10, metadata={"domain": "int >= 1", "step": 10})
    seed: int = field(default=42, metadata={"domain": "int (!= eval_seed)"})
    eval_every: int | None = field(
        default=None,
        metadata={
            "domain": "int >= 0 or None (None = max(50, max_steps // 20); 0 = final only)",
            "step": 50,
            "min": 0,
        },
    )
    num_eval_problems: int = field(
        default=200, metadata={"domain": "int >= 1", "step": 50}
    )
    eval_batch_size: int = field(default=64, metadata={"domain": "int >= 1", "step": 8})
    eval_seed: int = field(default=999, metadata={"domain": "int (!= seed)"})
    eval_ood_alphabet_sizes: str | None = field(
        default=None, metadata={"domain": "comma-separated ints >= 2 or None"}
    )
    eval_ood_offsets: str | None = field(
        default=None, metadata={"domain": "comma-separated ints >= 0 or None"}
    )
    save_checkpoint: bool = False
    eval_output_corruption_types: str | None = field(
        default=None,
        metadata={"domain": "comma-separated OutputCorruptionType values or None"},
    )
    eval_output_corruption_positions: str | None = field(
        default=None,
        metadata={"domain": "comma-separated ints in 0..x_length-2 or None"},
    )
    eval_output_corruption_count: int | None = field(
        default=None,
        metadata={"domain": "int in 1..x_length-1 or None", "min": 1},
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol_set", SymbolSetName(self.symbol_set))

        full_pool = self.symbol_set.resolve()
        if self.symbol_pool_size is not None and not (
            2 <= self.symbol_pool_size <= len(full_pool)
        ):
            raise ValueError(
                f"symbol_pool_size must be in 2..{len(full_pool)} for "
                f"symbol_set={self.symbol_set.value!r}, got {self.symbol_pool_size}"
            )
        if not self.resample_alphabet and self.symbol_pool_size is not None:
            raise ValueError(
                f"symbol_pool_size is unused when resample_alphabet=False "
                f"(uses symbol_set[:alphabet_size]); leave symbol_pool_size=None, got {self.symbol_pool_size}"
            )

        pool_len = len(self.symbol_pool)
        if self.alphabet_sizes is not None and not self.alphabet_sizes.strip():
            object.__setattr__(self, "alphabet_sizes", None)
        if self.alphabet_sizes is not None:
            if self.alphabet_size != 4:
                raise ValueError(
                    f"alphabet_size must remain at its default 4 when alphabet_sizes is set, "
                    f"got alphabet_size={self.alphabet_size} with alphabet_sizes={self.alphabet_sizes!r}"
                )
            train_sizes = parse_alphabet_sizes_csv(
                self.alphabet_sizes, field_name="alphabet_sizes"
            )
            for size in train_sizes:
                if size > pool_len:
                    raise ValueError(
                        f"alphabet_sizes entry {size} exceeds symbol_pool size ({pool_len})"
                    )
            object.__setattr__(
                self, "alphabet_sizes", ",".join(str(b) for b in train_sizes)
            )
        else:
            if not (2 <= self.alphabet_size <= pool_len):
                raise ValueError(
                    f"alphabet_size must be in 2..{pool_len} (size of symbol_pool), "
                    f"got {self.alphabet_size}"
                )
            train_sizes = (self.alphabet_size,)

        min_train_size = min(train_sizes)
        parsed_offsets = parse_offsets_spec(self.offsets, field_name="offsets")
        if isinstance(parsed_offsets, str):
            object.__setattr__(self, "offsets", parsed_offsets)
            if not self.include_offset:
                raise ValueError(
                    f"include_offset must be True when offsets={parsed_offsets!r}"
                )
        else:
            for offset in parsed_offsets:
                if offset >= min_train_size:
                    raise ValueError(
                        f"offsets entry {offset} must be < min(training alphabet sizes) "
                        f"({min_train_size})"
                    )
            object.__setattr__(
                self, "offsets", ",".join(str(n) for n in parsed_offsets)
            )
            if not self.include_offset and len(parsed_offsets) != 1:
                raise ValueError(
                    "include_offset must be True when offsets specifies more than one offset"
                )

        if (
            self.eval_ood_alphabet_sizes is not None
            and not self.eval_ood_alphabet_sizes.strip()
        ):
            object.__setattr__(self, "eval_ood_alphabet_sizes", None)
        if self.eval_ood_alphabet_sizes is not None:
            ood_sizes = parse_alphabet_sizes_csv(
                self.eval_ood_alphabet_sizes, field_name="eval_ood_alphabet_sizes"
            )
            overlap = sorted(set(ood_sizes) & set(train_sizes))
            if overlap:
                raise ValueError(
                    f"eval_ood_alphabet_sizes must be disjoint from training alphabet sizes "
                    f"{train_sizes}, overlap: {overlap}"
                )
            for size in ood_sizes:
                if size > pool_len:
                    raise ValueError(
                        f"eval_ood_alphabet_sizes entry {size} exceeds symbol_pool size ({pool_len})"
                    )
                if isinstance(parsed_offsets, tuple) and size <= max(parsed_offsets):
                    raise ValueError(
                        f"eval_ood_alphabet_sizes entry {size} must be > max(offsets) "
                        f"({max(parsed_offsets)})"
                    )
            object.__setattr__(
                self, "eval_ood_alphabet_sizes", ",".join(str(b) for b in ood_sizes)
            )

        if self.eval_ood_offsets is not None and not self.eval_ood_offsets.strip():
            object.__setattr__(self, "eval_ood_offsets", None)
        if self.eval_ood_offsets is not None:
            ood_offsets = parse_offsets_csv(
                self.eval_ood_offsets, field_name="eval_ood_offsets"
            )
            if not self.include_offset:
                raise ValueError(
                    "include_offset must be True when eval_ood_offsets is set"
                )
            if isinstance(parsed_offsets, str):
                raise ValueError(
                    f"eval_ood_offsets requires explicit training offsets, got offsets={parsed_offsets!r}"
                )
            overlap_offsets = sorted(set(ood_offsets) & set(parsed_offsets))
            if overlap_offsets:
                raise ValueError(
                    f"eval_ood_offsets must be disjoint from training offsets "
                    f"{parsed_offsets}, overlap: {overlap_offsets}"
                )
            for offset in ood_offsets:
                if offset >= min_train_size:
                    raise ValueError(
                        f"eval_ood_offsets entry {offset} must be < min(training alphabet sizes) "
                        f"({min_train_size})"
                    )
            object.__setattr__(
                self, "eval_ood_offsets", ",".join(str(n) for n in ood_offsets)
            )

        if self.x_length < 1:
            raise ValueError(f"x_length must be >= 1, got {self.x_length}")

        object.__setattr__(
            self,
            "output_corruption_type",
            OutputCorruptionType(self.output_corruption_type),
        )
        if not math.isfinite(self.output_corruption_rate) or not (
            0.0 <= self.output_corruption_rate <= 1.0
        ):
            raise ValueError(
                f"output_corruption_rate must be in 0.0..1.0 and finite, got {self.output_corruption_rate}"
            )
        if self.output_corruption_rate == 0.0:
            if self.output_corruption_type != OutputCorruptionType.WRONG_IN_ALPHABET:
                raise ValueError(
                    "output_corruption_type is unused when output_corruption_rate == 0.0; "
                    f"leave output_corruption_type='wrong_in_alphabet', got {self.output_corruption_type.value!r}"
                )
        else:
            if self.x_length < 2:
                raise ValueError(
                    f"x_length must be >= 2 when output_corruption_rate > 0, got {self.x_length}"
                )
            if (
                self.output_corruption_type == OutputCorruptionType.OUT_OF_ALPHABET
                and max(train_sizes) >= pool_len
            ):
                raise ValueError(
                    f"output_corruption_type='out_of_alphabet' requires all training alphabet sizes "
                    f"< {pool_len} (len(symbol_pool)), got max {max(train_sizes)}"
                )

        if (
            self.eval_output_corruption_types is not None
            and not self.eval_output_corruption_types.strip()
        ):
            object.__setattr__(self, "eval_output_corruption_types", None)
        if (
            self.eval_output_corruption_positions is not None
            and not self.eval_output_corruption_positions.strip()
        ):
            object.__setattr__(self, "eval_output_corruption_positions", None)

        if self.eval_output_corruption_types is None:
            if self.eval_output_corruption_positions is not None:
                raise ValueError(
                    "eval_output_corruption_positions requires eval_output_corruption_types to be set"
                )
            if self.eval_output_corruption_count is not None:
                raise ValueError(
                    "eval_output_corruption_count requires eval_output_corruption_types to be set"
                )
        else:
            eval_corruption_types = parse_corruption_types_csv(
                self.eval_output_corruption_types,
                field_name="eval_output_corruption_types",
            )
            object.__setattr__(
                self,
                "eval_output_corruption_types",
                ",".join(t.value for t in eval_corruption_types),
            )
            if self.x_length < 2:
                raise ValueError(
                    f"x_length must be >= 2 when eval_output_corruption_types is set, got {self.x_length}"
                )
            if (
                OutputCorruptionType.OUT_OF_ALPHABET in eval_corruption_types
                and max(train_sizes) >= pool_len
            ):
                raise ValueError(
                    f"eval_output_corruption_types='out_of_alphabet' requires all training alphabet sizes "
                    f"< {pool_len} (len(symbol_pool)), got max {max(train_sizes)}"
                )
            if (
                self.eval_output_corruption_positions is not None
                and self.eval_output_corruption_count is not None
            ):
                raise ValueError(
                    "specify at most one of eval_output_corruption_positions or eval_output_corruption_count"
                )
            if self.eval_output_corruption_positions is not None:
                eval_positions = parse_corrupt_positions_csv(
                    self.eval_output_corruption_positions,
                    field_name="eval_output_corruption_positions",
                )
                for pos in eval_positions:
                    if pos >= self.x_length - 1:
                        raise ValueError(
                            f"eval_output_corruption_positions entry {pos} must be < x_length - 1 "
                            f"({self.x_length - 1})"
                        )
                object.__setattr__(
                    self,
                    "eval_output_corruption_positions",
                    ",".join(str(p) for p in eval_positions),
                )
            if self.eval_output_corruption_count is not None and (
                isinstance(self.eval_output_corruption_count, bool)
                or not isinstance(self.eval_output_corruption_count, int)
                or not (1 <= self.eval_output_corruption_count <= self.x_length - 1)
            ):
                raise ValueError(
                    f"eval_output_corruption_count must be an int in 1..{self.x_length - 1} "
                    f"(x_length - 1), got {self.eval_output_corruption_count!r}"
                )

        if self.d_scratch < 0:
            raise ValueError(f"d_scratch must be >= 0, got {self.d_scratch}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be > 0, got {self.n_layers}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be > 0, got {self.n_heads}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.use_rope and (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(
                f"use_rope requires an even d_head (d_model // n_heads), "
                f"got d_head={self.d_model // self.n_heads} "
                f"(d_model={self.d_model}, n_heads={self.n_heads})"
            )
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be > 0, got {self.d_ff}")

        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(
                f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}"
            )
        if self.batch_size % self.grad_accum_steps != 0:
            raise ValueError(
                f"batch_size ({self.batch_size}) must be divisible by "
                f"grad_accum_steps ({self.grad_accum_steps})"
            )
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError(f"lr must be > 0 and finite, got {self.lr}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError(
                f"weight_decay must be >= 0 and finite, got {self.weight_decay}"
            )
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if not math.isfinite(self.min_lr_ratio) or not (
            0.0 <= self.min_lr_ratio <= 1.0
        ):
            raise ValueError(
                f"min_lr_ratio must be in 0.0..1.0 and finite, got {self.min_lr_ratio}"
            )
        if self.max_grad_norm is not None and (
            not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0
        ):
            raise ValueError(
                f"max_grad_norm must be > 0 and finite (or None), got {self.max_grad_norm}"
            )
        if self.log_every < 1:
            raise ValueError(f"log_every must be >= 1, got {self.log_every}")
        if self.eval_every is not None and (
            isinstance(self.eval_every, bool)
            or not isinstance(self.eval_every, int)
            or self.eval_every < 0
        ):
            raise ValueError(
                f"eval_every must be an int >= 0 or None, got {self.eval_every!r}"
            )
        if self.num_eval_problems < 1:
            raise ValueError(
                f"num_eval_problems must be >= 1, got {self.num_eval_problems}"
            )
        if self.eval_batch_size < 1:
            raise ValueError(
                f"eval_batch_size must be >= 1, got {self.eval_batch_size}"
            )
        if self.eval_seed == self.seed:
            raise ValueError(
                f"eval_seed ({self.eval_seed}) must differ from training seed ({self.seed})"
            )

    @property
    def symbol_pool(self) -> bytes:
        """The active byte symbol pool to draw alphabets from."""
        pool = bytes(self.symbol_set.resolve())
        if self.symbol_pool_size is not None:
            return pool[: self.symbol_pool_size]
        return pool

    @property
    def training_alphabet_sizes(self) -> tuple[int, ...]:
        """Resolved tuple of training alphabet sizes `(B, ...)`."""
        if self.alphabet_sizes is not None:
            return parse_alphabet_sizes_csv(
                self.alphabet_sizes, field_name="alphabet_sizes"
            )
        return (self.alphabet_size,)

    @property
    def parsed_offsets(self) -> OffsetSpec:
        """Parsed training offsets (`'all'`, `'nonzero'`, or tuple of ints)."""
        return parse_offsets_spec(self.offsets, field_name="offsets")

    @property
    def parsed_eval_ood_alphabet_sizes(self) -> tuple[int, ...]:
        """Parsed unseen evaluation alphabet sizes (empty tuple if disabled)."""
        if self.eval_ood_alphabet_sizes is None:
            return ()
        return parse_alphabet_sizes_csv(
            self.eval_ood_alphabet_sizes, field_name="eval_ood_alphabet_sizes"
        )

    @property
    def parsed_eval_ood_offsets(self) -> tuple[int, ...]:
        """Parsed unseen evaluation offsets (empty tuple if disabled)."""
        if self.eval_ood_offsets is None:
            return ()
        return parse_offsets_csv(self.eval_ood_offsets, field_name="eval_ood_offsets")

    @property
    def parsed_eval_output_corruption_types(self) -> tuple[OutputCorruptionType, ...]:
        """Parsed inline output-corruption evaluation probe types (empty tuple if disabled)."""
        if self.eval_output_corruption_types is None:
            return ()
        return parse_corruption_types_csv(
            self.eval_output_corruption_types,
            field_name="eval_output_corruption_types",
        )

    @property
    def parsed_eval_output_corruption_positions(self) -> tuple[int, ...] | None:
        """Resolved fixed prefix positions for inline corruption probes (`None` when disabled or count-based)."""
        if (
            self.eval_output_corruption_types is None
            or self.eval_output_corruption_count is not None
        ):
            return None
        if self.eval_output_corruption_positions is None:
            return (0,)
        return parse_corrupt_positions_csv(
            self.eval_output_corruption_positions,
            field_name="eval_output_corruption_positions",
        )

    def eval_splits(self) -> tuple[EvalSplit, ...]:
        """Build the ordered sequence of evaluation splits (`id` first, followed by enabled OOD splits)."""
        train_sizes = self.training_alphabet_sizes
        train_offsets = self.parsed_offsets
        splits: list[EvalSplit] = [
            EvalSplit(
                name="id",
                prefix="",
                alphabet_sizes=train_sizes,
                offsets=train_offsets,
                seed=self.eval_seed,
            )
        ]
        ood_sizes = self.parsed_eval_ood_alphabet_sizes
        if ood_sizes:
            splits.append(
                EvalSplit(
                    name="ood_alphabet_size",
                    prefix="ood_alphabet_size_",
                    alphabet_sizes=ood_sizes,
                    offsets=train_offsets,
                    seed=f"{self.eval_seed}:eval:ood_alphabet_size",
                    slice_by="alphabet_size",
                )
            )
        ood_offsets = self.parsed_eval_ood_offsets
        if ood_offsets:
            splits.append(
                EvalSplit(
                    name="ood_offset",
                    prefix="ood_offset_",
                    alphabet_sizes=train_sizes,
                    offsets=ood_offsets,
                    seed=f"{self.eval_seed}:eval:ood_offset",
                    slice_by="offset",
                )
            )
        return tuple(splits)

    @property
    def use_token_type(self) -> bool:
        """Whether `SubspaceEmbedding` includes the 16-d `token_type_ids` slice."""
        return False

    @property
    def effective_d_position(self) -> int:
        """Position-slice width passed to `SubspaceEmbedding` (`0` for pure-LM `ar`)."""
        return 0

    @property
    def effective_d_scratch(self) -> int:
        """Scratch-slice width passed to `SubspaceEmbedding`."""
        return self.d_scratch

    @property
    def embedding_mode_label(self) -> str:
        """Human-readable embedding mode name for run startup logs."""
        return EmbeddingMode.NOPE.value

    @property
    def d_model(self) -> int:
        """Total residual-stream width (`256 + d_token_type + effective_d_position + effective_d_scratch`)."""
        d_token_type = MAX_TOKEN_TYPES if self.use_token_type else 0
        return (
            VOCAB_SIZE
            + d_token_type
            + self.effective_d_position
            + self.effective_d_scratch
        )

    @property
    def effective_eval_every(self) -> int | None:
        """Periodic evaluation interval in steps (`None` when `eval_every == 0` disables mid-run checkpoints)."""
        if self.eval_every is None:
            return max(SUCCESSOR_MIN_EVAL_EVERY, self.max_steps // 20)
        return self.eval_every if self.eval_every > 0 else None

    def derived_summary(self) -> str:
        """Derived quantities displayed in the interactive TUI status bar."""
        eval_str = (
            str(self.effective_eval_every)
            if self.effective_eval_every is not None
            else "final"
        )
        return (
            f"d_model={self.d_model} (d_pos={self.effective_d_position}, "
            f"d_scratch={self.effective_d_scratch}), symbol_pool_size={len(self.symbol_pool)}, "
            f"eval_every={eval_str}"
        )


@dataclass(frozen=True, kw_only=True)
class SuccessorArConfig(SuccessorConfig):
    """Configuration schema for the pure-LM `ar` variant of `successor` (`input_ids` only)."""


@dataclass(frozen=True, kw_only=True)
class SuccessorClsConfig(SuccessorConfig):
    """Configuration schema for the harnessed `cls` variant of `successor`.

    Adds harness-supplied `embedding_mode`, `d_position`, `fixed_d_model` (keeping
    `d_model = 256 + 16 + d_position + d_scratch = 512` across modes by default),
    and `supervision`.
    """

    embedding_mode: EmbeddingMode = EmbeddingMode.TOKEN_TYPE_PE
    d_position: int = field(
        default=32,
        metadata={"domain": "even int >= 4 (32 unless token_type_pe)", "step": 2},
    )
    d_scratch: int = field(default=208, metadata={"domain": "int >= 0", "step": 16})
    fixed_d_model: bool = True
    supervision: ClsSupervision = ClsSupervision.SINGLE_PASS

    def __post_init__(self) -> None:
        object.__setattr__(self, "embedding_mode", EmbeddingMode(self.embedding_mode))
        object.__setattr__(self, "supervision", ClsSupervision(self.supervision))
        if self.d_position < 0 or self.d_position % 2 != 0:
            raise ValueError(
                f"d_position must be a non-negative even int, got {self.d_position}"
            )
        if self.embedding_mode == EmbeddingMode.TOKEN_TYPE_PE:
            if self.use_rope:
                raise ValueError(
                    "use_rope=True cannot be combined with embedding_mode='token_type_pe' "
                    "(section-resetting sinusoidal PE conflicts with global 1D RoPE); "
                    "use embedding_mode='nope' or 'token_type_nope'"
                )
            if self.d_position < 4:
                raise ValueError(
                    f"d_position must be >= 4 when embedding_mode is 'token_type_pe' "
                    f"(d_position=2 has single period 2*pi ~ 6.28), got {self.d_position}"
                )
        elif self.d_position != 32:
            raise ValueError(
                f"d_position is unused when embedding_mode={self.embedding_mode.value!r}; "
                f"leave d_position=32 (got {self.d_position}) and adjust d_scratch or fixed_d_model instead"
            )
        super().__post_init__()

    @property
    def use_token_type(self) -> bool:
        return self.embedding_mode != EmbeddingMode.NOPE

    @property
    def effective_d_position(self) -> int:
        return (
            self.d_position if self.embedding_mode == EmbeddingMode.TOKEN_TYPE_PE else 0
        )

    @property
    def effective_d_scratch(self) -> int:
        if not self.fixed_d_model:
            return self.d_scratch
        dropped_token_type = 0 if self.use_token_type else MAX_TOKEN_TYPES
        dropped_position = (
            0 if self.embedding_mode == EmbeddingMode.TOKEN_TYPE_PE else self.d_position
        )
        return self.d_scratch + dropped_token_type + dropped_position

    @property
    def embedding_mode_label(self) -> str:
        return self.embedding_mode.value
