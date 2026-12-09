"""Shared model input primitives, special tokens, address encoding, and problem/step generators for `addition`."""

import argparse
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum, unique

from experiments.addition.reference import (
    ColumnStep,
    _reference_add_trusted,
    _validate_inputs,
)
from yessir.alphabet import SymbolSet, SymbolSetName, create_alphabet
from yessir.example import Example
from yessir.special_tokens import SpecialToken
from yessir.vocab import Token, TokenSequence, TokenTypeId


@unique
class TokenType(IntEnum):
    """Section identifiers (`token_type_ids` in `0..15`) across all `addition` variants (`spec/task.md` §2)."""

    SPECIAL = (
        0  # Delimiters ([BOS], [SEP], [EOS], [IDX]) and query tokens ([S], [C], [F])
    )
    ALPHABET = 1  # Alphabet symbols s_0 .. s_{B-1}
    OPERAND_A = 2  # Operand a digits a_0 .. a_{L_a-1}
    OPERAND_B = 3  # Operand b digits b_0 .. b_{L_b-1}
    CARRY = 4  # Incoming carry c_k (at k) and outgoing carry c_{k+1} (at k + 1)
    OUTPUT = 5  # Emitted sum digits o_j
    ADDRESS = 6  # Base-B column address digits addr(j) in addressed variants


@unique
class AdditionToken(IntEnum):
    """Experiment-specific special tokens in `vocab.EXPERIMENT_SPECIAL_RANGE` (`0xF8..0xFF`)."""

    QUERY_SUM = 0xF8  # [S]: queries or marks the sum digit o_k
    QUERY_CARRY = 0xF9  # [C]: queries or marks the outgoing carry c_{k+1}
    QUERY_FLAG = 0xFA  # [F]: queries the halting flag flag_k
    IDX = 0xFB  # [IDX]: opens a base-B column-addressed entry [IDX] addr(j) ...
    VAL = 0xFC  # [VAL]: closes a base-B address before its value token(s)


ADDITION_TOKEN_LABELS: dict[int, str] = {
    int(AdditionToken.QUERY_SUM): "[S]",
    int(AdditionToken.QUERY_CARRY): "[C]",
    int(AdditionToken.QUERY_FLAG): "[F]",
    int(AdditionToken.IDX): "[IDX]",
    int(AdditionToken.VAL): "[VAL]",
}

_HEX_SYMBOLS: tuple[int, ...] = tuple(SymbolSet.HEX)


@unique
class EmbeddingMode(StrEnum):
    """Which of `token_type_ids` and `position_ids` are attached to an `Example` (`spec/task.md` §2)."""

    NOPE = "nope"  # input_ids only (token_type_ids=None, position_ids=None)
    TOKEN_TYPE_NOPE = (
        "token_type_nope"  # input_ids + token_type_ids (position_ids=None)
    )
    TOKEN_TYPE_PE = "token_type_pe"  # input_ids + token_type_ids + position_ids


@unique
class StepOrder(StrEnum):
    """Within-column emission order for autoregressive variants (`step_ar`, `ar`, `addressed_*`)."""

    SUM_FIRST = "sum_first"  # Emits o_k before c_{k+1}
    CARRY_FIRST = "carry_first"  # Emits c_{k+1} before o_k


def pack_step_order(
    sum_digit: Token,
    carry_out: Token,
    step_order: StepOrder,
) -> tuple[Token, Token]:
    """Order `(sum_digit, carry_out)` into `(t_0, t_1)` according to `step_order`."""
    order = StepOrder(step_order)
    if order == StepOrder.SUM_FIRST:
        return int(sum_digit), int(carry_out)
    return int(carry_out), int(sum_digit)


def unpack_step_order(
    t_0: Token,
    t_1: Token,
    step_order: StepOrder,
) -> tuple[Token, Token]:
    """Unpack `(t_0, t_1)` back into `(sum_digit, carry_out)` according to `step_order`."""
    order = StepOrder(step_order)
    if order == StepOrder.SUM_FIRST:
        return int(t_0), int(t_1)
    return int(t_1), int(t_0)


def step_query_tokens(
    step_order: StepOrder,
) -> tuple[AdditionToken, AdditionToken, AdditionToken]:
    """Return `(Q_0, Q_1, Q_2)` (`([S], [C], [F])` or `([C], [S], [F])`) for `step_order`."""
    order = StepOrder(step_order)
    if order == StepOrder.SUM_FIRST:
        return (
            AdditionToken.QUERY_SUM,
            AdditionToken.QUERY_CARRY,
            AdditionToken.QUERY_FLAG,
        )
    return (
        AdditionToken.QUERY_CARRY,
        AdditionToken.QUERY_SUM,
        AdditionToken.QUERY_FLAG,
    )


@dataclass(frozen=True)
class AdditionProblem:
    """One validated or sampled addition problem instance `(alphabet, a, b)`."""

    alphabet: tuple[Token, ...]
    a: tuple[Token, ...]
    b: tuple[Token, ...]


def encode_address(j: int, alphabet: TokenSequence) -> tuple[Token, ...]:
    """Encode non-negative column index `j` as an `LSD -> MSD` base-`B` numeral in `alphabet`.

    Follows `spec/variants/addressed_ar.md`:
    - `encode_address(0, alphabet) == (s_0,)`
    - For `j > 0`, returns the non-empty tuple `(s_{d_0}, s_{d_1}, ...)` where
      `j = sum(d_p * B**p)` (`0 <= j < B` gives `(s_j,)`; `B <= j < B**2` gives
      `(s_{j % B}, s_{j // B})`).
    """
    if isinstance(j, bool) or not isinstance(j, int) or j < 0:
        raise ValueError(f"Column index j must be a non-negative int, got {j!r}")
    base = len(alphabet)
    if base < 2:
        raise ValueError(f"Alphabet must contain at least 2 symbols, got {base}")

    if j < base:
        return (alphabet[j],)

    digits: list[Token] = []
    remaining = j
    while remaining > 0:
        digits.append(alphabet[remaining % base])
        remaining //= base
    return tuple(digits)


def validate_problem(
    alphabet: TokenSequence,
    a: TokenSequence,
    b: TokenSequence,
    *,
    include_alphabet: bool = True,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Validate `(alphabet, a, b)` and return all three as tuples of token ints.

    When `include_alphabet=False` (zero-preamble mode in `addressed_step_ar` and
    `addressed_ar`), both operands must have length `>= len(alphabet)` so all `B`
    symbols appear in ascending order as single-digit addresses `addr(0)..addr(B-1)`.
    """
    a_tokens = tuple(a)
    b_tokens = tuple(b)
    # The alphabet and operand checks are the oracle's, so a problem that builds
    # a prefix is always one `reference_add` accepts.
    alphabet_tokens, _ = _validate_inputs(alphabet, a_tokens, b_tokens)

    if not include_alphabet:
        base = len(alphabet_tokens)
        if len(a_tokens) < base or len(b_tokens) < base:
            raise ValueError(
                f"Zero-preamble mode (include_alphabet=False) requires operand "
                f"lengths >= base ({base}), got ({len(a_tokens)}, {len(b_tokens)})"
            )

    return alphabet_tokens, a_tokens, b_tokens


def make_example(
    input_ids: Sequence[Token],
    token_type_ids: Sequence[TokenTypeId],
    position_ids: Sequence[int],
    embedding_mode: EmbeddingMode,
) -> Example:
    """Assemble an `Example` from aligned `(input_ids, token_type_ids, position_ids)` for `embedding_mode`.

    Length alignment across all three sequences is checked unconditionally before
    dropping slices for `TOKEN_TYPE_NOPE` or `NOPE`, so coordinate-construction
    bugs are caught regardless of the active embedding mode.
    """
    n_tokens = len(input_ids)
    if len(token_type_ids) != n_tokens or len(position_ids) != n_tokens:
        raise ValueError(
            f"Mismatched sequence lengths: input_ids={n_tokens}, "
            f"token_type_ids={len(token_type_ids)}, position_ids={len(position_ids)}"
        )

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
    raise ValueError(f"Unknown embedding_mode: {embedding_mode!r}")


def build_prefix_tokens(
    alphabet: TokenSequence,
    a: TokenSequence,
    b: TokenSequence,
    *,
    validate: bool = True,
) -> tuple[list[int], list[TokenTypeId], list[int]]:
    """Build mutable `(input_ids, token_type_ids, position_ids)` lists for `[BOS] alphabet [SEP] a [SEP] b [SEP]`.

    Shared by `cls`, `step_fork`, `step_ar`, and `ar` (`spec/task.md` §2).
    """
    if validate:
        alphabet_tokens, a_tokens, b_tokens = validate_problem(alphabet, a, b)
    else:
        alphabet_tokens, a_tokens, b_tokens = tuple(alphabet), tuple(a), tuple(b)

    input_ids: list[int] = [
        int(SpecialToken.BOS),
        *alphabet_tokens,
        int(SpecialToken.SEP),
        *a_tokens,
        int(SpecialToken.SEP),
        *b_tokens,
        int(SpecialToken.SEP),
    ]
    token_type_ids: list[TokenTypeId] = [
        TokenType.SPECIAL,
        *([TokenType.ALPHABET] * len(alphabet_tokens)),
        TokenType.SPECIAL,
        *([TokenType.OPERAND_A] * len(a_tokens)),
        TokenType.SPECIAL,
        *([TokenType.OPERAND_B] * len(b_tokens)),
        TokenType.SPECIAL,
    ]
    position_ids: list[int] = [
        0,
        *range(len(alphabet_tokens)),
        0,
        *range(len(a_tokens)),
        0,
        *range(len(b_tokens)),
        0,
    ]
    return input_ids, token_type_ids, position_ids


def build_prefix_example(
    alphabet: TokenSequence,
    a: TokenSequence,
    b: TokenSequence,
    *,
    embedding_mode: EmbeddingMode = EmbeddingMode.TOKEN_TYPE_PE,
) -> Example:
    """Build the shared unaddressed prefix `Example` (`[BOS] alphabet [SEP] a [SEP] b [SEP]`)."""
    input_ids, token_type_ids, position_ids = build_prefix_tokens(alphabet, a, b)
    return make_example(input_ids, token_type_ids, position_ids, embedding_mode)


def append_index_header(
    input_ids: list[int],
    token_type_ids: list[TokenTypeId],
    position_ids: list[int],
    j: int,
    alphabet: TokenSequence,
) -> None:
    """Append `[IDX] addr(j, alphabet)` at `position_id = j` to the three parallel lists."""
    addr = encode_address(j, alphabet)
    input_ids.append(int(AdditionToken.IDX))
    token_type_ids.append(TokenType.SPECIAL)
    position_ids.append(j)

    input_ids.extend(addr)
    token_type_ids.extend([TokenType.ADDRESS] * len(addr))
    position_ids.extend([j] * len(addr))


def _resolve_operand_order(
    length: int,
    order: Sequence[int] | None,
    *,
    name: str,
) -> tuple[int, ...]:
    """Validate an optional permutation `order` of `range(length)` and return it as a tuple."""
    if order is None:
        return tuple(range(length))
    resolved = tuple(order)
    if len(resolved) != length or any(
        isinstance(idx, bool) or not isinstance(idx, int) for idx in resolved
    ):
        raise ValueError(
            f"{name} must be a permutation of 0..{length - 1}, got {resolved!r}"
        )
    if set(resolved) != set(range(length)):
        raise ValueError(
            f"{name} must be a permutation of 0..{length - 1}, got {resolved!r}"
        )
    return resolved


def sample_operand_orders(
    len_a: int,
    len_b: int,
    rng: random.Random,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Sample independent random column-index permutations for operands `a` and `b`."""
    a_order = list(range(len_a))
    b_order = list(range(len_b))
    rng.shuffle(a_order)
    rng.shuffle(b_order)
    return tuple(a_order), tuple(b_order)


def sample_address_offset(
    base: int,
    max_col: int,
    *,
    min_width: int,
    max_width: int,
    rng: random.Random,
    p_boundary: float = 0.25,
) -> int:
    """Sample a starting base-`B` address offset uniformly across widths `min_width..max_width`.

    Guarantees `offset + max_col <= base**max_width - 1` so no column address
    (including overflow column `max_col`) leaks into width `max_width + 1`.
    When `min_width < max_width` and `max_col >= 1`, samples from the width
    rollover band `[base**w - max_col, base**w - 1]` with probability
    `p_boundary` so multi-digit width carries (`B**w - 1 -> B**w`) are well
    represented even in larger bases.
    """
    if isinstance(base, bool) or not isinstance(base, int) or base < 2:
        raise ValueError(f"base must be an int >= 2, got {base!r}")
    if isinstance(max_col, bool) or not isinstance(max_col, int) or max_col < 0:
        raise ValueError(f"max_col must be an int >= 0, got {max_col!r}")
    for name, val in (("min_width", min_width), ("max_width", max_width)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{name} must be an int >= 1, got {val!r}")
    if min_width > max_width:
        raise ValueError(f"min_width ({min_width}) must be <= max_width ({max_width})")
    if not (0.0 <= p_boundary <= 1.0):
        raise ValueError(f"p_boundary must be in 0.0..1.0, got {p_boundary}")

    max_addr = base**max_width - 1
    max_start = max_addr - max_col
    if max_start < 0:
        raise ValueError(
            f"base**max_width - 1 ({max_addr}) cannot accommodate max_col={max_col} "
            f"for base={base}, max_width={max_width}"
        )

    valid_widths: list[tuple[int, int, int]] = []
    for w in range(min_width, max_width + 1):
        lo = 0 if w == 1 else base ** (w - 1)
        hi = min(base**w - 1, max_start)
        if lo <= hi:
            valid_widths.append((w, lo, hi))
    if not valid_widths:
        raise ValueError(
            f"No valid address offsets in widths {min_width}..{max_width} for "
            f"base={base}, max_col={max_col}"
        )

    w, lo, hi = rng.choice(valid_widths)
    if (
        w < max_width
        and max_col >= 1
        and p_boundary > 0.0
        and rng.random() < p_boundary
    ):
        rollover_lo = max(lo, base**w - max_col)
        rollover_hi = min(base**w - 1, hi)
        if rollover_lo <= rollover_hi:
            return rng.randint(rollover_lo, rollover_hi)
    return rng.randint(lo, hi)


def build_addressed_prefix_tokens(
    alphabet: TokenSequence,
    a: TokenSequence,
    b: TokenSequence,
    *,
    include_alphabet: bool = True,
    use_value_token: bool = False,
    a_order: Sequence[int] | None = None,
    b_order: Sequence[int] | None = None,
    address_offset: int = 0,
    validate: bool = True,
) -> tuple[list[int], list[TokenTypeId], list[int]]:
    """Build mutable `(input_ids, token_type_ids, position_ids)` lists for the addressed problem prefix.

    Shared by `addressed_step_ar` and `addressed_ar`:
    `[BOS] (alphabet [SEP])? [IDX] addr(offset + j) ([VAL])? a_j ... [SEP] [IDX] addr(offset + j) ([VAL])? b_j ... [SEP]`.
    """
    if validate:
        alphabet_tokens, a_tokens, b_tokens = validate_problem(
            alphabet, a, b, include_alphabet=include_alphabet
        )
    else:
        alphabet_tokens, a_tokens, b_tokens = tuple(alphabet), tuple(a), tuple(b)

    if (
        isinstance(address_offset, bool)
        or not isinstance(address_offset, int)
        or address_offset < 0
    ):
        raise ValueError(
            f"address_offset must be a non-negative int, got {address_offset!r}"
        )
    if not include_alphabet and address_offset > 0:
        raise ValueError(
            "address_offset > 0 cannot be combined with include_alphabet=False "
            "(zero-preamble mode relies on addr(0)..addr(B-1) appearing at the start)"
        )
    if not include_alphabet and (a_order is not None or b_order is not None):
        raise ValueError(
            "a_order / b_order cannot be combined with include_alphabet=False "
            "(zero-preamble mode relies on addr(0)..addr(B-1) appearing in ascending order)"
        )
    resolved_a_order = _resolve_operand_order(len(a_tokens), a_order, name="a_order")
    resolved_b_order = _resolve_operand_order(len(b_tokens), b_order, name="b_order")

    input_ids: list[int] = [int(SpecialToken.BOS)]
    token_type_ids: list[TokenTypeId] = [TokenType.SPECIAL]
    position_ids: list[int] = [0]

    if include_alphabet:
        input_ids.extend(alphabet_tokens)
        token_type_ids.extend([TokenType.ALPHABET] * len(alphabet_tokens))
        position_ids.extend(range(len(alphabet_tokens)))

        input_ids.append(int(SpecialToken.SEP))
        token_type_ids.append(TokenType.SPECIAL)
        position_ids.append(0)

    for j in resolved_a_order:
        sym = a_tokens[j]
        addr_idx = address_offset + j
        append_index_header(
            input_ids, token_type_ids, position_ids, addr_idx, alphabet_tokens
        )
        if use_value_token:
            input_ids.append(int(AdditionToken.VAL))
            token_type_ids.append(TokenType.SPECIAL)
            position_ids.append(addr_idx)
        input_ids.append(sym)
        token_type_ids.append(TokenType.OPERAND_A)
        position_ids.append(addr_idx)

    input_ids.append(int(SpecialToken.SEP))
    token_type_ids.append(TokenType.SPECIAL)
    position_ids.append(0)

    for j in resolved_b_order:
        sym = b_tokens[j]
        addr_idx = address_offset + j
        append_index_header(
            input_ids, token_type_ids, position_ids, addr_idx, alphabet_tokens
        )
        if use_value_token:
            input_ids.append(int(AdditionToken.VAL))
            token_type_ids.append(TokenType.SPECIAL)
            position_ids.append(addr_idx)
        input_ids.append(sym)
        token_type_ids.append(TokenType.OPERAND_B)
        position_ids.append(addr_idx)

    input_ids.append(int(SpecialToken.SEP))
    token_type_ids.append(TokenType.SPECIAL)
    position_ids.append(0)

    return input_ids, token_type_ids, position_ids


def build_addressed_prefix_example(
    alphabet: TokenSequence,
    a: TokenSequence,
    b: TokenSequence,
    *,
    include_alphabet: bool = True,
    use_value_token: bool = False,
    a_order: Sequence[int] | None = None,
    b_order: Sequence[int] | None = None,
    address_offset: int = 0,
    embedding_mode: EmbeddingMode = EmbeddingMode.TOKEN_TYPE_PE,
) -> Example:
    """Build the shared addressed prefix `Example` for `addressed_step_ar` and `addressed_ar`."""
    input_ids, token_type_ids, position_ids = build_addressed_prefix_tokens(
        alphabet,
        a,
        b,
        include_alphabet=include_alphabet,
        use_value_token=use_value_token,
        a_order=a_order,
        b_order=b_order,
        address_offset=address_offset,
    )
    return make_example(input_ids, token_type_ids, position_ids, embedding_mode)


def resolve_exclude_length_range(
    exclude_min_length: int | None,
    exclude_max_length: int | None,
) -> tuple[int, int] | None:
    """Pair optional `exclude_min_length` / `exclude_max_length` bounds into a range tuple or `None`."""
    for name, val in (
        ("exclude_min_length", exclude_min_length),
        ("exclude_max_length", exclude_max_length),
    ):
        if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
            raise TypeError(f"{name} must be an int or None, got {val!r}")
    if (exclude_min_length is None) != (exclude_max_length is None):
        raise ValueError(
            "exclude_min_length and exclude_max_length must either both be set or both be None, "
            f"got ({exclude_min_length!r}, {exclude_max_length!r})"
        )
    if exclude_min_length is None or exclude_max_length is None:
        return None
    return (exclude_min_length, exclude_max_length)


def _validate_exclude_length_range(
    exclude_length_range: tuple[int, int] | None,
) -> tuple[int, int] | None:
    """Validate an optional inclusive `(ex_min, ex_max)` operand-length exclusion range."""
    if exclude_length_range is None:
        return None
    if len(exclude_length_range) != 2:
        raise ValueError(
            f"exclude_length_range must be a (min, max) 2-tuple, got {exclude_length_range!r}"
        )
    ex_min, ex_max = exclude_length_range
    for name, val in (("exclude_min_length", ex_min), ("exclude_max_length", ex_max)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{name} must be an int, got {val!r}")
    if ex_min > ex_max:
        raise ValueError(
            f"exclude_length_range min ({ex_min}) must be <= max ({ex_max})"
        )
    return (ex_min, ex_max)


def validate_sampling_params(
    *,
    bases: Sequence[int],
    min_length: int,
    max_length: int,
    exclude_length_range: tuple[int, int] | None = None,
    symbols: TokenSequence = SymbolSet.ALL,
    p_prior: float = 0.0,
    permuted_canonical: bool = False,
    p_chain: float = 0.25,
    include_alphabet: bool = True,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate problem-sampling parameters and return `(bases_tuple, symbol_pool)`."""
    bases_tuple = tuple(bases)
    if not bases_tuple:
        raise ValueError("bases must contain at least 1 base")
    if len(set(bases_tuple)) != len(bases_tuple):
        raise ValueError(f"bases must not contain duplicates, got {bases_tuple}")
    for base in bases_tuple:
        if isinstance(base, bool) or not isinstance(base, int) or base < 2:
            raise ValueError(f"Each base must be an int >= 2, got {base!r}")

    for name, length in (("min_length", min_length), ("max_length", max_length)):
        if isinstance(length, bool) or not isinstance(length, int):
            raise TypeError(f"{name} must be an int, got {length!r}")
    if min_length < 1:
        raise ValueError(f"min_length must be >= 1, got {min_length}")
    if max_length < min_length:
        raise ValueError(
            f"max_length ({max_length}) must be >= min_length ({min_length})"
        )

    validated_exclude = _validate_exclude_length_range(exclude_length_range)

    if not (0.0 <= p_prior <= 1.0):
        raise ValueError(f"p_prior must be in 0.0..1.0, got {p_prior}")
    if permuted_canonical and p_prior != 0.0:
        raise ValueError("permuted_canonical=True cannot be combined with p_prior > 0")
    if not (0.0 <= p_chain <= 1.0):
        raise ValueError(f"p_chain must be in 0.0..1.0, got {p_chain}")

    symbol_pool = create_alphabet(symbols)
    max_base = max(bases_tuple)

    if (permuted_canonical or p_prior > 0.0) and max_base > len(SymbolSet.HEX):
        raise ValueError(
            f"Canonical numerals (SymbolSet.HEX) support bases up to "
            f"{len(SymbolSet.HEX)}, got base {max_base}"
        )
    if (not permuted_canonical and p_prior < 1.0) and max_base > len(symbol_pool):
        raise ValueError(
            f"max(bases) ({max_base}) exceeds symbol_pool size ({len(symbol_pool)})"
        )
    if not include_alphabet and max_length < max_base:
        raise ValueError(
            f"max_length ({max_length}) must be >= max(bases) ({max_base}) "
            f"when include_alphabet=False"
        )

    if validated_exclude is not None:
        ex_min, ex_max = validated_exclude
        for base in bases_tuple:
            eff_min = max(min_length, base) if not include_alphabet else min_length
            valid_lengths = [
                length
                for length in range(eff_min, max_length + 1)
                if not (ex_min <= length <= ex_max)
            ]
            if not valid_lengths:
                raise ValueError(
                    f"No valid operand lengths remain for base {base} in "
                    f"[{eff_min}, {max_length}] after excluding [{ex_min}, {ex_max}]"
                )

    return bases_tuple, symbol_pool


def sample_problem(
    rng: random.Random,
    *,
    bases: tuple[int, ...],
    min_length: int,
    max_length: int,
    exclude_length_range: tuple[int, int] | None = None,
    symbol_pool: tuple[int, ...],
    p_prior: float = 0.0,
    permuted_canonical: bool = False,
    p_chain: float = 0.25,
    include_alphabet: bool = True,
) -> AdditionProblem:
    """Sample one `AdditionProblem` from already-validated sampling parameters (`spec/task.md` §1)."""
    base = rng.choice(bases)

    if permuted_canonical:
        # Sample a derangement of `HEX[:base]` so no symbol keeps its canonical
        # rank (`alphabet[i] != canonical[i]` for every `i`). In base 2 the only
        # derangement is the swapped pair `(s_1, s_0)`; for `base >= 3`,
        # rejection-sampling `rng.sample` has ~1/e (~36.8%) acceptance rate.
        canonical = _HEX_SYMBOLS[:base]
        if base == 2:
            alphabet = (canonical[1], canonical[0])
        else:
            while True:
                candidate = tuple(rng.sample(canonical, base))
                if all(a != c for a, c in zip(candidate, canonical, strict=True)):
                    alphabet = candidate
                    break
    elif p_prior > 0.0 and rng.random() < p_prior:
        alphabet = _HEX_SYMBOLS[:base]
    else:
        alphabet = tuple(rng.sample(symbol_pool, base))

    eff_min = max(min_length, base) if not include_alphabet else min_length
    if exclude_length_range is None:
        len_a = rng.randint(eff_min, max_length)
        len_b = rng.randint(eff_min, max_length)
    else:
        ex_min, ex_max = exclude_length_range
        if ex_min > ex_max:
            raise ValueError(
                f"exclude_length_range min ({ex_min}) must be <= max ({ex_max})"
            )
        valid_lengths = [
            length
            for length in range(eff_min, max_length + 1)
            if not (ex_min <= length <= ex_max)
        ]
        if not valid_lengths:
            raise ValueError(
                f"No valid operand lengths remain for base {base} in "
                f"[{eff_min}, {max_length}] after excluding [{ex_min}, {ex_max}]"
            )
        len_a = rng.choice(valid_lengths)
        len_b = rng.choice(valid_lengths)

    a_vals = [rng.randrange(base) for _ in range(len_a)]
    b_vals = [rng.randrange(base) for _ in range(len_b)]

    # Carry-chain injection (`spec/task.md` §1): with probability `p_chain`,
    # set starting column `i` to unconditionally generate a carry
    # (`v_a + v_b >= B`, 50%) or unconditionally block one (`v_a + v_b <= B - 2`,
    # 50% un-triggered foil), drawn uniformly over the `B * (B - 1) / 2` pairs
    # in each half, and set the next `m` columns to propagate (`v_a + v_b == B - 1`).
    n_shared = min(len_a, len_b)
    if p_chain > 0.0 and n_shared >= 2 and rng.random() < p_chain:
        m = rng.randint(1, n_shared - 1)
        i = rng.randint(0, n_shared - 1 - m)
        triggered = rng.random() < 0.5
        while True:
            u = rng.randrange(base)
            v = rng.randrange(base)
            if triggered:
                if u + v >= base:
                    break
            elif u + v <= base - 2:
                break
        a_vals[i] = u
        b_vals[i] = v
        for j in range(i + 1, i + 1 + m):
            a_vals[j] = rng.randrange(base)
            b_vals[j] = base - 1 - a_vals[j]

    a = tuple(alphabet[v] for v in a_vals)
    b = tuple(alphabet[v] for v in b_vals)
    return AdditionProblem(alphabet=alphabet, a=a, b=b)


def iter_problems(
    *,
    bases: Sequence[int] = (2, 4, 8, 10),
    min_length: int = 1,
    max_length: int = 20,
    exclude_length_range: tuple[int, int] | None = None,
    symbols: TokenSequence = SymbolSet.ALL,
    p_prior: float = 0.0,
    permuted_canonical: bool = False,
    p_chain: float = 0.25,
    include_alphabet: bool = True,
    seed: int | str = 42,
) -> Iterator[AdditionProblem]:
    """Validate parameters eagerly and return an infinite deterministic stream of `AdditionProblem`s."""
    bases_tuple, symbol_pool = validate_sampling_params(
        bases=bases,
        min_length=min_length,
        max_length=max_length,
        exclude_length_range=exclude_length_range,
        symbols=symbols,
        p_prior=p_prior,
        permuted_canonical=permuted_canonical,
        p_chain=p_chain,
        include_alphabet=include_alphabet,
    )

    def _stream() -> Iterator[AdditionProblem]:
        rng = random.Random(seed)
        while True:
            yield sample_problem(
                rng,
                bases=bases_tuple,
                min_length=min_length,
                max_length=max_length,
                exclude_length_range=exclude_length_range,
                symbol_pool=symbol_pool,
                p_prior=p_prior,
                permuted_canonical=permuted_canonical,
                p_chain=p_chain,
                include_alphabet=include_alphabet,
            )

    return _stream()


def iter_problem_steps(
    *,
    bases: Sequence[int] = (2, 4, 8, 10),
    min_length: int = 1,
    max_length: int = 20,
    exclude_length_range: tuple[int, int] | None = None,
    symbols: TokenSequence = SymbolSet.ALL,
    p_prior: float = 0.0,
    permuted_canonical: bool = False,
    p_chain: float = 0.25,
    include_alphabet: bool = True,
    p_terminal: float = 0.2,
    seed: int | str = 42,
) -> Iterator[tuple[AdditionProblem, tuple[ColumnStep, ...], int]]:
    """Yield `(problem, steps, k)` items for step-by-step harnessed variants.

    Each yielded item comes from a fresh independent `AdditionProblem`
    (`batch_size` distinct alphabets/operand pairs per optimiser step;
    `spec/task.md` §1), sampling `k = K` with probability `p_terminal` and a
    uniform `k in 0..K` otherwise. Step-index selection uses a separate PRNG
    stream (`f"{seed}:step"`) decoupled from `iter_problems(seed=seed)`, so
    changing `p_terminal` keeps the underlying sequence of generated
    `AdditionProblem`s identical.
    """
    if not (0.0 <= p_terminal <= 1.0):
        raise ValueError(f"p_terminal must be in 0.0..1.0, got {p_terminal}")

    problems = iter_problems(
        bases=bases,
        min_length=min_length,
        max_length=max_length,
        exclude_length_range=exclude_length_range,
        symbols=symbols,
        p_prior=p_prior,
        permuted_canonical=permuted_canonical,
        p_chain=p_chain,
        include_alphabet=include_alphabet,
        seed=seed,
    )

    def _stream() -> Iterator[tuple[AdditionProblem, tuple[ColumnStep, ...], int]]:
        step_rng = random.Random(f"{seed}:step")
        for problem in problems:
            steps = _reference_add_trusted(problem.alphabet, problem.a, problem.b)
            last_k = len(steps) - 1
            k = (
                last_k
                if step_rng.random() < p_terminal
                else step_rng.randint(0, last_k)
            )
            yield problem, steps, k

    return _stream()


def add_common_dataset_args(
    parser: argparse.ArgumentParser,
    *,
    include_embedding_mode: bool = True,
    default_embedding_mode: EmbeddingMode = EmbeddingMode.TOKEN_TYPE_PE,
) -> None:
    """Attach shared `addition` dataset inspection CLI flags to `parser`."""
    parser.add_argument(
        "--bases",
        type=int,
        nargs="+",
        default=[2, 4, 8, 10],
        help="Bases B to sample from (default: 2 4 8 10)",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=1,
        help="Minimum operand length (default: 1)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=20,
        help="Maximum operand length (default: 20)",
    )
    parser.add_argument(
        "--exclude-min-length",
        type=int,
        default=None,
        help="Optional lower bound of an excluded interior operand-length band (default: None)",
    )
    parser.add_argument(
        "--exclude-max-length",
        type=int,
        default=None,
        help="Optional upper bound of an excluded interior operand-length band (default: None)",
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
        "--p-prior",
        type=float,
        default=0.0,
        help="Fraction of problems using ascending canonical numerals (default: 0.0)",
    )
    parser.add_argument(
        "--permuted-canonical",
        action="store_true",
        default=False,
        help="Use shuffled canonical numerals per problem (default: False)",
    )
    parser.add_argument(
        "--p-chain",
        type=float,
        default=0.25,
        help="Probability of injecting a multi-column carry chain (default: 0.25)",
    )
    if include_embedding_mode:
        parser.add_argument(
            "--embedding-mode",
            type=EmbeddingMode,
            choices=tuple(EmbeddingMode),
            default=default_embedding_mode,
            help=f"Embedding mode for token_type_ids and position_ids (default: {default_embedding_mode.value})",
        )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
