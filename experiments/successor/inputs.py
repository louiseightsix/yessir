"""Shared model input primitives (`TokenType`, `EmbeddingMode`, `OutputCorruptionType`, `SuccessorProblem`, `validate_problem`, `parse_alphabet_sizes_csv`, `parse_offsets_csv`, `parse_offsets_spec`, `parse_corruption_types_csv`, `parse_corrupt_positions_csv`, `resolve_offsets_for_alphabet_size`, `corrupt_output_token`, `corrupt_output_tokens`, `sections_to_example`, `build_example`, `resolve_symbol_pool`, `iter_problems`, `add_common_dataset_args`) for `successor`."""

import argparse
import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum, unique
from typing import Literal

from yessir.alphabet import SymbolSet, SymbolSetName, create_alphabet
from yessir.example import Example
from yessir.special_tokens import SpecialToken
from yessir.vocab import TokenSequence

OffsetSpec = tuple[int, ...] | Literal["all", "nonzero"]


@unique
class OutputCorruptionType(StrEnum):
    """Replacement strategy for output-token corruption (`experiments/successor/spec/task.md` §2)."""

    WRONG_IN_ALPHABET = "wrong_in_alphabet"  # Uniform symbol from alphabet \ {o_j}
    OUT_OF_ALPHABET = (
        "out_of_alphabet"  # Uniform symbol byte from symbol_pool \ alphabet
    )
    SEP = "sep"  # SpecialToken.SEP


@unique
class TokenType(IntEnum):
    """Section identifiers (`token_type_ids`) for `successor` inputs."""

    SPECIAL = 0  # Delimiters and markers ([BOS], [SEP])
    ALPHABET = 1  # Alphabet symbols (s_0 .. s_{B-1})
    INPUT = 2  # Input sequence symbols (x_0 .. x_{L-1})
    OUTPUT = 3  # Emitted output symbols (o_0 .. o_{k-1})
    OFFSET = 4  # In-context offset symbol (s_n when include_offset=True)


@dataclass(frozen=True)
class SuccessorProblem:
    """One sampled `successor` problem instance `(alphabet, x, offset)`."""

    alphabet: tuple[int, ...]
    x: tuple[int, ...]
    offset: int = 1


@unique
class EmbeddingMode(StrEnum):
    """Which of `token_type_ids` and `position_ids` are attached to an `Example`.

    Why there is no `PE`-only mode (`position_ids` without `token_type_ids`) here:
    - Section-resetting `position_ids` (`0..B-1`, `0..L-1`, `1..k`) reuse small integers
      in every section, so without `token_type_ids` to identify the section, tokens
      from the alphabet, input `x`, and output section collide at the same positions.
    - Global 1D `position_ids` (`0 .. T - 1` across the whole sequence) place `x_k`
      at `B + 2 + k`, so changing the alphabet size `B` or input length `L` shifts
      every downstream position and would likely hurt length/base generalisation
      compared to `NOPE`.
    """

    NOPE = "nope"  # input_ids only (token_type_ids=None, position_ids=None)
    TOKEN_TYPE_NOPE = (
        "token_type_nope"  # input_ids + token_type_ids (position_ids=None)
    )
    TOKEN_TYPE_PE = "token_type_pe"  # input_ids + token_type_ids + position_ids


def parse_alphabet_sizes_csv(raw: str, *, field_name: str) -> tuple[int, ...]:
    """Parse a comma-separated string like `'5,6,8,10'` into distinct alphabet sizes `>= 2`."""
    if not isinstance(raw, str):
        raise TypeError(f"{field_name} must be a str, got {type(raw).__name__}")
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"{field_name} must contain at least 1 alphabet size")

    values: list[int] = []
    for part in parts:
        try:
            size = int(part)
        except ValueError as exc:
            raise ValueError(
                f"invalid integer {part!r} in {field_name}={raw!r}"
            ) from exc
        if size < 2:
            raise ValueError(
                f"each alphabet size in {field_name} must be >= 2, got {size} in {raw!r}"
            )
        values.append(size)

    if len(set(values)) != len(values):
        raise ValueError(f"{field_name} must not contain duplicates, got {raw!r}")
    return tuple(values)


def parse_offsets_csv(raw: str, *, field_name: str) -> tuple[int, ...]:
    """Parse a comma-separated string like `'1,2,4,5'` into distinct non-negative offsets."""
    if not isinstance(raw, str):
        raise TypeError(f"{field_name} must be a str, got {type(raw).__name__}")
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"{field_name} must contain at least 1 offset")

    values: list[int] = []
    for part in parts:
        try:
            offset = int(part)
        except ValueError as exc:
            raise ValueError(
                f"invalid integer {part!r} in {field_name}={raw!r}"
            ) from exc
        if offset < 0:
            raise ValueError(
                f"each offset in {field_name} must be >= 0, got {offset} in {raw!r}"
            )
        values.append(offset)

    if len(set(values)) != len(values):
        raise ValueError(f"{field_name} must not contain duplicates, got {raw!r}")
    return tuple(values)


def parse_offsets_spec(raw: str, *, field_name: str = "offsets") -> OffsetSpec:
    """Parse `offsets` (`'all'`, `'nonzero'`, or comma-separated non-negative ints)."""
    if not isinstance(raw, str):
        raise TypeError(f"{field_name} must be a str, got {type(raw).__name__}")
    stripped = raw.strip()
    if stripped == "all":
        return "all"
    if stripped == "nonzero":
        return "nonzero"
    return parse_offsets_csv(raw, field_name=field_name)


def resolve_offsets_for_alphabet_size(
    offsets: Sequence[int] | Literal["all", "nonzero"],
    alphabet_size: int,
) -> tuple[int, ...]:
    """Resolve an offset specification (`'all'`, `'nonzero'`, or explicit ints) for `alphabet_size`."""
    if (
        isinstance(alphabet_size, bool)
        or not isinstance(alphabet_size, int)
        or alphabet_size < 2
    ):
        raise ValueError(f"alphabet_size must be an int >= 2, got {alphabet_size!r}")

    if isinstance(offsets, str):
        if offsets == "all":
            return tuple(range(alphabet_size))
        if offsets == "nonzero":
            return tuple(range(1, alphabet_size))
        raise ValueError(
            f"unknown offsets shorthand {offsets!r}; expected 'all', 'nonzero', or a sequence of ints"
        )

    resolved: list[int] = []
    for offset in offsets:
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise TypeError(f"each offset must be an int, got {offset!r}")
        if not (0 <= offset < alphabet_size):
            raise ValueError(
                f"offset {offset} out of range 0..{alphabet_size - 1} for alphabet_size={alphabet_size}"
            )
        resolved.append(offset)

    if not resolved:
        raise ValueError("offsets must contain at least 1 offset")
    if len(set(resolved)) != len(resolved):
        raise ValueError(
            f"offsets must not contain duplicates, got {tuple(resolved)!r}"
        )
    return tuple(resolved)


def parse_corruption_types_csv(
    raw: str, *, field_name: str
) -> tuple[OutputCorruptionType, ...]:
    """Parse a comma-separated string like `'wrong_in_alphabet,sep'` into distinct `OutputCorruptionType`s."""
    if not isinstance(raw, str):
        raise TypeError(f"{field_name} must be a str, got {type(raw).__name__}")
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"{field_name} must contain at least 1 corruption type")

    values: list[OutputCorruptionType] = []
    for part in parts:
        try:
            ctype = OutputCorruptionType(part)
        except ValueError as exc:
            valid = ", ".join(member.value for member in OutputCorruptionType)
            raise ValueError(
                f"invalid corruption type {part!r} in {field_name}={raw!r}; expected one of {{{valid}}}"
            ) from exc
        values.append(ctype)

    if len(set(values)) != len(values):
        raise ValueError(f"{field_name} must not contain duplicates, got {raw!r}")
    return tuple(values)


def parse_corrupt_positions_csv(raw: str, *, field_name: str) -> tuple[int, ...]:
    """Parse a comma-separated string like `'0,2'` into distinct non-negative prefix indices."""
    if not isinstance(raw, str):
        raise TypeError(f"{field_name} must be a str, got {type(raw).__name__}")
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"{field_name} must contain at least 1 position")

    values: list[int] = []
    for part in parts:
        try:
            pos = int(part)
        except ValueError as exc:
            raise ValueError(
                f"invalid integer {part!r} in {field_name}={raw!r}"
            ) from exc
        if pos < 0:
            raise ValueError(
                f"each position in {field_name} must be >= 0, got {pos} in {raw!r}"
            )
        values.append(pos)

    if len(set(values)) != len(values):
        raise ValueError(f"{field_name} must not contain duplicates, got {raw!r}")
    return tuple(values)


def corrupt_output_token(
    token: int,
    alphabet: Sequence[int],
    corruption_type: OutputCorruptionType,
    rng: random.Random,
    *,
    symbol_pool: TokenSequence = SymbolSet.ALL,
) -> int:
    """Sample a single corrupted replacement byte for `token` under `corruption_type`."""
    kind = OutputCorruptionType(corruption_type)
    if kind == OutputCorruptionType.SEP:
        return int(SpecialToken.SEP)
    if kind == OutputCorruptionType.WRONG_IN_ALPHABET:
        candidates = [sym for sym in alphabet if sym != token]
        if not candidates:
            raise ValueError(
                f"wrong_in_alphabet corruption requires at least 2 distinct symbols, got alphabet of length {len(alphabet)}"
            )
        return rng.choice(candidates)
    alphabet_set = set(alphabet)
    outside_pool = [sym for sym in symbol_pool if sym not in alphabet_set]
    if not outside_pool:
        raise ValueError(
            f"out_of_alphabet corruption requires alphabet size < {len(symbol_pool)} "
            "(at least 1 byte in symbol_pool \\ alphabet)"
        )
    return rng.choice(outside_pool)


def corrupt_output_tokens(
    output: Sequence[int],
    alphabet: Sequence[int],
    *,
    corruption_type: OutputCorruptionType = OutputCorruptionType.WRONG_IN_ALPHABET,
    symbol_pool: TokenSequence = SymbolSet.ALL,
    rate: float | None = None,
    positions: Sequence[int] | None = None,
    rng: random.Random,
) -> tuple[int, ...]:
    """Corrupt `output` token ids either independently at `rate` or at explicit `positions`.

    Exactly one of `rate` (training corruption in `0.0..1.0`) or `positions`
    (evaluation corruption probe indices in `0 .. len(output) - 1`) must be provided.
    Only the returned token ids change; callers keep `TokenType.OUTPUT`,
    `position_ids`, and `labels` unchanged (`experiments/successor/spec/task.md` §2).
    """
    if (rate is None) == (positions is None):
        raise ValueError("specify exactly one of rate or positions")
    kind = OutputCorruptionType(corruption_type)
    out_list = list(output)

    if rate is not None:
        if not math.isfinite(rate) or not (0.0 <= rate <= 1.0):
            raise ValueError(
                f"output_corruption_rate must be in 0.0..1.0 and finite, got {rate}"
            )
        if rate == 0.0 or not out_list:
            return tuple(out_list)
        for idx, tok in enumerate(out_list):
            if rng.random() < rate:
                out_list[idx] = corrupt_output_token(
                    tok, alphabet, kind, rng, symbol_pool=symbol_pool
                )
        return tuple(out_list)

    assert positions is not None
    seen: set[int] = set()
    for pos in positions:
        if isinstance(pos, bool) or not isinstance(pos, int):
            raise TypeError(f"each corrupt position must be an int, got {pos!r}")
        if not (0 <= pos < len(out_list)):
            raise ValueError(
                f"corrupt position {pos} out of range 0..{len(out_list) - 1}"
            )
        if pos in seen:
            raise ValueError(
                f"corrupt positions must not contain duplicates, got {tuple(positions)!r}"
            )
        seen.add(pos)
    for pos in positions:
        out_list[pos] = corrupt_output_token(
            out_list[pos], alphabet, kind, rng, symbol_pool=symbol_pool
        )
    return tuple(out_list)


def validate_problem(
    alphabet: TokenSequence, x: TokenSequence
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate `(alphabet, x)` and return both as tuples of ints."""
    alphabet_tokens = create_alphabet(alphabet)
    alphabet_set = set(alphabet_tokens)

    x_tokens = tuple(x)
    if not x_tokens:
        raise ValueError("input sequence x must contain at least 1 symbol")

    for idx, sym in enumerate(x_tokens):
        if sym not in alphabet_set:
            raise ValueError(
                f"input symbol {sym!r} at position {idx} not found in alphabet"
            )

    return alphabet_tokens, x_tokens


def sections_to_example(
    sections: list[tuple[tuple[int, ...], TokenType]],
    embedding_mode: EmbeddingMode,
) -> Example:
    """Flatten `(tokens, token_type)` sections into an `Example` for `embedding_mode`.

    Output tokens (`TokenType.OUTPUT`) are assigned `position_ids = 1, 2, ..., k`
    (starting at `1`), while the preceding `[SEP]` delimiter sits at `position_id = 0`.
    Consequently, at every step `k` in `0 .. L - 1`, the query token that predicts `o_k`
    (`[SEP]` at `k == 0`, `o_{k-1}` at `k >= 1`) has `position_id = k`, matching `x_k`
    in `TokenType.INPUT` with zero offset (position coupling).
    """
    input_ids: list[int] = []
    token_type_ids: list[int] = []
    position_ids: list[int] = []
    for tokens, token_type in sections:
        input_ids.extend(tokens)
        token_type_ids.extend([token_type] * len(tokens))
        start_pos = 1 if token_type == TokenType.OUTPUT else 0
        position_ids.extend(range(start_pos, start_pos + len(tokens)))

    if embedding_mode == EmbeddingMode.NOPE:
        return Example(input_ids=tuple(input_ids))
    if embedding_mode == EmbeddingMode.TOKEN_TYPE_NOPE:
        return Example(
            input_ids=tuple(input_ids),
            token_type_ids=tuple(token_type_ids),
        )
    if embedding_mode == EmbeddingMode.TOKEN_TYPE_PE:
        return Example(
            input_ids=tuple(input_ids),
            token_type_ids=tuple(token_type_ids),
            position_ids=tuple(position_ids),
        )
    raise ValueError(f"unknown embedding_mode: {embedding_mode!r}")


def build_example(
    alphabet: TokenSequence,
    x: TokenSequence,
    output: TokenSequence = (),
    *,
    offset: int | None = None,
    embedding_mode: EmbeddingMode = EmbeddingMode.TOKEN_TYPE_PE,
) -> Example:
    """Build the shared `successor` input `Example` for `(alphabet, x)`, optional `offset`, and `output`.

    Both `ar` and `cls` use the same sequence layout (`experiments/successor/spec/task.md` §2):

    Default (`offset=None`, `include_offset=False`, `P = B + L + 3`):
        input_ids:       [BOS]  s_0 ... s_{B-1}  [SEP]  x_0 ... x_{L-1}  [SEP]  o_0 ... o_{k-1}
        token_type_ids:    0     1  ...    1       0     2  ...    2       0     3  ...    3
        position_ids:      0     0  ...  B - 1     0     0  ...  L - 1     0     1  ...    k

    In-context offset (`offset=n`, `include_offset=True`, `P = B + L + 5`):
        input_ids:       [BOS]  s_0 ... s_{B-1}  [SEP]  s_n  [SEP]  x_0 ... x_{L-1}  [SEP]  o_0 ... o_{k-1}
        token_type_ids:    0     1  ...    1       0     4     0     2  ...    2       0     3  ...    3
        position_ids:      0     0  ...  B - 1     0     0     0     0  ...  L - 1     0     1  ...    k

    At `k == 0` (`output = ()`), the sequence ends at the final `[SEP]` (`position_id = 0`).
    At `k >= 1`, `o_{k-1}` is the final token (`position_id = k`).
    """
    alphabet_tokens, x_tokens = validate_problem(alphabet, x)
    out_tokens = tuple(output)

    sections: list[tuple[tuple[int, ...], TokenType]] = [
        ((SpecialToken.BOS,), TokenType.SPECIAL),
        (alphabet_tokens, TokenType.ALPHABET),
        ((SpecialToken.SEP,), TokenType.SPECIAL),
    ]
    if offset is not None:
        base = len(alphabet_tokens)
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or not (0 <= offset < base)
        ):
            raise ValueError(
                f"offset must be an int in 0..{base - 1} for alphabet size {base}, got {offset!r}"
            )
        sections.append(((alphabet_tokens[offset],), TokenType.OFFSET))
        sections.append(((SpecialToken.SEP,), TokenType.SPECIAL))

    sections.extend(
        [
            (x_tokens, TokenType.INPUT),
            ((SpecialToken.SEP,), TokenType.SPECIAL),
            (out_tokens, TokenType.OUTPUT),
        ]
    )
    return sections_to_example(sections, embedding_mode)


def resolve_symbol_pool(
    alphabet_size: int | Sequence[int],
    x_length: int,
    symbols: TokenSequence = SymbolSet.ALL,
) -> tuple[int, ...]:
    """Validate `(alphabet_size(s), x_length, symbols)` and return the symbol pool tuple."""
    symbol_pool = create_alphabet(symbols)
    pool_len = len(symbol_pool)
    if isinstance(alphabet_size, int) and not isinstance(alphabet_size, bool):
        if not (2 <= alphabet_size <= pool_len):
            raise ValueError(
                f"alphabet_size must be in 2..{pool_len}, got {alphabet_size}"
            )
    elif isinstance(alphabet_size, Sequence) and not isinstance(
        alphabet_size, (str, bytes)
    ):
        if not alphabet_size:
            raise ValueError("alphabet_sizes must contain at least 1 size")
        seen: set[int] = set()
        for size in alphabet_size:
            if isinstance(size, bool) or not isinstance(size, int):
                raise TypeError(f"each alphabet_size must be an int, got {size!r}")
            if not (2 <= size <= pool_len):
                raise ValueError(f"alphabet_size must be in 2..{pool_len}, got {size}")
            if size in seen:
                raise ValueError(
                    f"alphabet_sizes must not contain duplicates, got {tuple(alphabet_size)!r}"
                )
            seen.add(size)
    else:
        raise TypeError(
            f"alphabet_size must be an int or sequence of ints, got {alphabet_size!r}"
        )

    if isinstance(x_length, bool) or not isinstance(x_length, int) or x_length < 1:
        raise ValueError(f"x_length must be >= 1, got {x_length}")
    return symbol_pool


def iter_problems(
    *,
    alphabet_size: int | None = None,
    alphabet_sizes: Sequence[int] | None = None,
    offsets: Sequence[int] | Literal["all", "nonzero"] = (1,),
    x_length: int,
    symbol_pool: tuple[int, ...],
    seed: int | str,
    resample_alphabet: bool = True,
) -> Iterator[SuccessorProblem]:
    """Yield an infinite deterministic stream of `SuccessorProblem(alphabet, x, offset)` instances.

    Pass either `alphabet_size` (single fixed `B`) or `alphabet_sizes` (distinct sizes `B >= 2`).
    Each problem samples `B` uniformly from the configured sizes, constructs an alphabet of
    length `B` (sampled randomly without replacement when `resample_alphabet=True`, or the
    fixed canonical prefix `symbol_pool[:B]` when `resample_alphabet=False`), samples `offset`
    uniformly from the valid offsets for `B`, and draws `x` of length `x_length` uniformly from
    `alphabet` (`experiments/successor/spec/task.md` §1).
    """
    if alphabet_size is not None and alphabet_sizes is not None:
        raise ValueError("specify only one of alphabet_size or alphabet_sizes")
    if alphabet_size is None and alphabet_sizes is None:
        raise ValueError("one of alphabet_size or alphabet_sizes must be provided")

    sizes: tuple[int, ...]
    if alphabet_sizes is not None:
        validated_pool = resolve_symbol_pool(alphabet_sizes, x_length, symbol_pool)
        sizes = tuple(alphabet_sizes)
    else:
        assert alphabet_size is not None
        validated_pool = resolve_symbol_pool(alphabet_size, x_length, symbol_pool)
        sizes = (alphabet_size,)

    offsets_by_size = {
        size: resolve_offsets_for_alphabet_size(offsets, size) for size in sizes
    }
    fixed_alphabets = {size: create_alphabet(validated_pool[:size]) for size in sizes}

    def _stream() -> Iterator[SuccessorProblem]:
        rng = random.Random(seed)
        while True:
            size = sizes[0] if len(sizes) == 1 else rng.choice(sizes)
            alphabet = (
                create_alphabet(validated_pool, sample_size=size, rng=rng)
                if resample_alphabet
                else fixed_alphabets[size]
            )
            valid_offsets = offsets_by_size[size]
            offset = (
                valid_offsets[0]
                if len(valid_offsets) == 1
                else rng.choice(valid_offsets)
            )
            x = tuple(rng.choice(alphabet) for _ in range(x_length))
            yield SuccessorProblem(alphabet=alphabet, x=x, offset=offset)

    return _stream()


def add_common_dataset_args(
    parser: argparse.ArgumentParser,
    *,
    include_embedding_mode: bool = True,
) -> None:
    """Attach `-B`/`--alphabet-size`, `--alphabet-sizes`, `--offsets`, `--include-offset`, `-L`/`--x-length`, `--symbol-set`, `--symbol-pool-size`, `--resample-alphabet`, optional `--embedding-mode`, and `--seed` flags."""
    parser.add_argument(
        "-B",
        "--alphabet-size",
        type=int,
        default=4,
        help="Alphabet size B (default: 4)",
    )
    parser.add_argument(
        "--alphabet-sizes",
        type=str,
        default=None,
        help="Optional comma-separated list of distinct alphabet sizes >= 2 (default: None)",
    )
    parser.add_argument(
        "--offsets",
        type=str,
        default="1",
        help="Offsets n: comma-separated non-negative ints, 'all', or 'nonzero' (default: '1')",
    )
    parser.add_argument(
        "--include-offset",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include [SEP] s_n offset token in the prompt (default: False)",
    )
    parser.add_argument(
        "-L",
        "--x-length",
        type=int,
        default=3,
        help="Length L of input sequence x (default: 3)",
    )
    parser.add_argument(
        "--symbol-set",
        type=SymbolSetName,
        choices=tuple(SymbolSetName),
        default=SymbolSetName.ALL,
        help="Named symbol pool to draw alphabets from: all, decimal, or hex (default: all)",
    )
    parser.add_argument(
        "--symbol-pool-size",
        type=int,
        default=None,
        help="Optional slice size in 2..len(symbol_set) for the symbol pool (default: None)",
    )
    parser.add_argument(
        "--resample-alphabet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sample/permute the alphabet per problem rather than using fixed canonical order (default: True)",
    )
    parser.add_argument(
        "--output-corruption-rate",
        type=float,
        default=0.0,
        help="Per-token output-input corruption rate in 0.0..1.0 (default: 0.0)",
    )
    parser.add_argument(
        "--output-corruption-type",
        type=OutputCorruptionType,
        choices=tuple(OutputCorruptionType),
        default=OutputCorruptionType.WRONG_IN_ALPHABET,
        help="Replacement strategy for output corruption: wrong_in_alphabet, out_of_alphabet, or sep (default: wrong_in_alphabet)",
    )
    if include_embedding_mode:
        parser.add_argument(
            "--embedding-mode",
            type=EmbeddingMode,
            choices=tuple(EmbeddingMode),
            default=EmbeddingMode.TOKEN_TYPE_PE,
            help="Embedding mode for token_type_ids and position_ids (default: token_type_pe)",
        )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
