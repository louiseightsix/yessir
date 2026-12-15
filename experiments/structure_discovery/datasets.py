"""Unlabelled token-stream datasets for unsupervised structure discovery.

Each generator yields `StructureExample(tokens, group_labels, group_names)`.
`group_labels` and `group_names` exist strictly for post-hoc clustering
evaluation and must never be fed into unsupervised training or inference.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum, unique

from experiments.addition.inputs import StepOrder as AdditionStepOrder
from experiments.addition.inputs import iter_problems as iter_addition_problems
from experiments.addition.reference import _reference_add_trusted
from experiments.addition.variants.ar.inputs import build_ar_trace_tokens
from experiments.successor.inputs import (
    OutputCorruptionType,
    corrupt_output_tokens,
    iter_problems,
)
from experiments.successor.reference import reference_step
from yessir.alphabet import SymbolSet
from yessir.special_tokens import SpecialToken


@unique
class DatasetName(StrEnum):
    """Built-in unlabelled stream distributions for structure discovery."""

    WHITE_NOISE = "white_noise"
    SHUFFLED_BAG = "shuffled_bag"
    SHUFFLED_BAG_3 = "shuffled_bag_3"
    INTERLEAVED = "interleaved"
    REGIME_BLOCKS = "regime_blocks"
    SUCCESSOR = "successor"
    SUCCESSOR_PREFIX = "successor_prefix"
    SUCCESSOR_PREFIX_OFFSET = "successor_prefix_offset"
    ADDITION = "addition"


@dataclass(frozen=True)
class StructureExample:
    """One raw token sequence paired with post-hoc evaluation group labels."""

    tokens: tuple[int, ...]
    group_labels: tuple[int, ...]
    group_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.tokens:
            raise ValueError("tokens must be non-empty")
        if len(self.tokens) != len(self.group_labels):
            raise ValueError(
                f"tokens length ({len(self.tokens)}) != group_labels length ({len(self.group_labels)})"
            )
        if not self.group_names:
            raise ValueError("group_names must be non-empty")
        for token in self.tokens:
            if not (0 <= token <= 255):
                raise ValueError(f"token id {token} out of byte range 0..255")
        num_groups = len(self.group_names)
        for label in self.group_labels:
            if not (0 <= label < num_groups):
                raise ValueError(
                    f"group label {label} out of range 0..{num_groups - 1}"
                )


def iter_white_noise(
    *,
    seed: int = 0,
    seq_len: int = 16,
    pool_size: int = 20,
) -> Iterator[StructureExample]:
    """Negative control: i.i.d. uniform random bytes with zero latent structure."""
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if not (2 <= pool_size <= len(SymbolSet.ALL)):
        raise ValueError(
            f"pool_size must be in 2..{len(SymbolSet.ALL)}, got {pool_size}"
        )
    pool = SymbolSet.ALL[:pool_size]
    labels = (0,) * seq_len
    names = ("noise",)
    rng = random.Random(seed)
    while True:
        tokens = tuple(rng.choice(pool) for _ in range(seq_len))
        yield StructureExample(tokens=tokens, group_labels=labels, group_names=names)


def _normalize_int_choices(
    value: int | Sequence[int], *, field_name: str, min_value: int, max_value: int
) -> tuple[int, ...]:
    if isinstance(value, int) and not isinstance(value, bool):
        choices = (value,)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if not value:
            raise ValueError(f"{field_name} must be non-empty")
        choices = tuple(value)
    else:
        raise TypeError(
            f"{field_name} must be an int or sequence of ints, got {type(value).__name__}"
        )
    for item in choices:
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"each value in {field_name} must be an int, got {item!r}")
        if not (min_value <= item <= max_value):
            raise ValueError(
                f"{field_name} values must be in {min_value}..{max_value}, got {item}"
            )
    return choices


def iter_shuffled_bag(
    *,
    seed: int = 0,
    num_groups: int = 2,
    group_vocab_size: int = 10,
    items_per_group: int | Sequence[int] = 5,
) -> Iterator[StructureExample]:
    """Mixed-up bag of hidden disjoint groups with no delimiters and no order.

    Every example samples `m` from `items_per_group`, draws `m` distinct symbols
    without replacement from each of `num_groups` disjoint byte sets, and randomly
    shuffles all drawn items into a single list. Marginal byte frequencies are
    identical across all groups; only within-bag co-occurrence separates them.
    """
    if num_groups < 2:
        raise ValueError(f"num_groups must be >= 2, got {num_groups}")
    if group_vocab_size < 2:
        raise ValueError(f"group_vocab_size must be >= 2, got {group_vocab_size}")
    count_choices = _normalize_int_choices(
        items_per_group,
        field_name="items_per_group",
        min_value=1,
        max_value=group_vocab_size - 1,
    )
    total_vocab = num_groups * group_vocab_size
    if total_vocab > len(SymbolSet.ALL):
        raise ValueError(
            f"num_groups * group_vocab_size ({total_vocab}) exceeds {len(SymbolSet.ALL)}"
        )

    pools = tuple(
        SymbolSet.ALL[g * group_vocab_size : (g + 1) * group_vocab_size]
        for g in range(num_groups)
    )
    names = tuple(f"group_{g}" for g in range(num_groups))
    rng = random.Random(seed)
    while True:
        count = (
            count_choices[0] if len(count_choices) == 1 else rng.choice(count_choices)
        )
        pairs: list[tuple[int, int]] = []
        for group_id, pool in enumerate(pools):
            for tok in rng.sample(pool, count):
                pairs.append((tok, group_id))
        rng.shuffle(pairs)
        tokens = tuple(tok for tok, _ in pairs)
        labels = tuple(gid for _, gid in pairs)
        yield StructureExample(tokens=tokens, group_labels=labels, group_names=names)


def iter_interleaved(
    *,
    seed: int = 0,
    n_pairs: int = 8,
    vocab_a: int = 10,
    vocab_b: int = 2,
) -> Iterator[StructureExample]:
    """Two alternating non-contiguous streams `[a_0, b_0, a_1, b_1, ...]` with no delimiters.

    Stream A draws uniformly from `SymbolSet.ALL[:vocab_a]` and Stream B draws
    uniformly from `SymbolSet.ALL[:vocab_b]`, mirroring overlapping digit/carry
    streams where byte identity alone cannot separate the two roles.
    """
    if n_pairs < 2:
        raise ValueError(f"n_pairs must be >= 2, got {n_pairs}")
    max_vocab = len(SymbolSet.ALL)
    if not (2 <= vocab_a <= max_vocab) or not (2 <= vocab_b <= max_vocab):
        raise ValueError(f"vocab_a and vocab_b must be in 2..{max_vocab}")
    if vocab_a == vocab_b:
        raise ValueError(
            "vocab_a and vocab_b must differ so the alternating streams are statistically distinct"
        )

    pool_a = SymbolSet.ALL[:vocab_a]
    pool_b = SymbolSet.ALL[:vocab_b]
    labels = tuple(i % 2 for i in range(2 * n_pairs))
    names = ("stream_a", "stream_b")
    rng = random.Random(seed)
    while True:
        tokens: list[int] = []
        for _ in range(n_pairs):
            tokens.append(rng.choice(pool_a))
            tokens.append(rng.choice(pool_b))
        yield StructureExample(
            tokens=tuple(tokens), group_labels=labels, group_names=names
        )


def iter_regime_blocks(
    *,
    seed: int = 0,
    num_groups: int = 2,
    min_block_len: int = 4,
    max_block_len: int = 10,
    subset_size: int = 4,
    pool_size: int = 24,
) -> Iterator[StructureExample]:
    """Contiguous variable-length blocks with no delimiters and per-example resampled subsets.

    Each block draws with replacement from its own freshly resampled disjoint
    subset of `subset_size` bytes from `SymbolSet.ALL[:pool_size]`. Because
    subsets are resampled every example, global byte marginals are uniform;
    only local in-context distributional coherence separates the regimes.
    """
    if num_groups < 2:
        raise ValueError(f"num_groups must be >= 2, got {num_groups}")
    if min_block_len < 2 or max_block_len < min_block_len:
        raise ValueError(
            f"require 2 <= min_block_len <= max_block_len, got {min_block_len}..{max_block_len}"
        )
    if subset_size < 2:
        raise ValueError(f"subset_size must be >= 2, got {subset_size}")
    if num_groups * subset_size > pool_size:
        raise ValueError(
            f"num_groups * subset_size ({num_groups * subset_size}) exceeds pool_size ({pool_size})"
        )
    if pool_size > len(SymbolSet.ALL):
        raise ValueError(f"pool_size ({pool_size}) exceeds {len(SymbolSet.ALL)}")

    pool = SymbolSet.ALL[:pool_size]
    names = tuple(f"regime_{g}" for g in range(num_groups))
    rng = random.Random(seed)
    while True:
        drawn = rng.sample(pool, num_groups * subset_size)
        subsets = [
            drawn[g * subset_size : (g + 1) * subset_size] for g in range(num_groups)
        ]
        tokens: list[int] = []
        labels: list[int] = []
        for group_id, subset in enumerate(subsets):
            block_len = rng.randint(min_block_len, max_block_len)
            for _ in range(block_len):
                tokens.append(rng.choice(subset))
                labels.append(group_id)
        yield StructureExample(
            tokens=tuple(tokens), group_labels=tuple(labels), group_names=names
        )


def iter_successor_streams(
    *,
    seed: int = 0,
    alphabet_sizes: Sequence[int] = (8, 10, 12),
    offsets: Sequence[int] = (0, 1, 2, 4, 5, 7),
    x_length: int | Sequence[int] = 8,
    symbol_pool_size: int = 14,
    resample_alphabet: bool = True,
) -> Iterator[StructureExample]:
    """Unlabelled full `successor` traces `[BOS] alphabet [SEP] s_n [SEP] x [SEP] o [EOS]`."""
    symbol_pool = tuple(SymbolSet.ALL[:symbol_pool_size])
    x_lengths = _normalize_int_choices(
        x_length, field_name="x_length", min_value=1, max_value=128
    )
    max_x_len = max(x_lengths)
    names = ("bos", "sep", "eos", "alphabet", "offset", "input", "output")
    bos, sep, eos = int(SpecialToken.BOS), int(SpecialToken.SEP), int(SpecialToken.EOS)
    len_rng = random.Random(f"{seed}:x_length")

    for problem in iter_problems(
        alphabet_sizes=alphabet_sizes,
        offsets=offsets,
        x_length=max_x_len,
        symbol_pool=symbol_pool,
        seed=seed,
        resample_alphabet=resample_alphabet,
    ):
        chosen_len = x_lengths[0] if len(x_lengths) == 1 else len_rng.choice(x_lengths)
        x = problem.x[:chosen_len]
        offset_sym = problem.alphabet[problem.offset]
        outputs = tuple(
            reference_step(problem.alphabet, x, k, offset=problem.offset)[0]
            for k in range(chosen_len)
        )
        tokens = (
            (bos,)
            + problem.alphabet
            + (sep, offset_sym, sep)
            + x
            + (sep,)
            + outputs
            + (eos,)
        )
        labels = (
            (0,)
            + (3,) * len(problem.alphabet)
            + (1, 4, 1)
            + (5,) * chosen_len
            + (1,)
            + (6,) * chosen_len
            + (2,)
        )
        yield StructureExample(tokens=tokens, group_labels=labels, group_names=names)


def iter_successor_prefix_streams(
    *,
    seed: int = 0,
    alphabet_sizes: Sequence[int] = (10,),
    offsets: Sequence[int] = (2,),
    include_offset: bool = False,
    x_length: int | Sequence[int] = 8,
    symbol_pool_size: int = 20,
    resample_alphabet: bool = True,
    output_corruption_rate: float = 0.9,
    output_corruption_type: OutputCorruptionType = OutputCorruptionType.WRONG_IN_ALPHABET,
) -> Iterator[StructureExample]:
    """Unlabelled `successor` generation prefixes `[BOS] alphabet [SEP] [s_n [SEP]] x [SEP] o_0..o_{k-1}`.

    Matches the `equipped-crawdad` pure `+2` layout (`B = 10`, `offset = 2`,
    `x_length = 8`, `corrupt = 0.9`), sampling a uniform random rollout step
    `k in 0..L` per example with no `[EOS]` token so a tree grown on this stream
    matches every step of autoregressive generation identically. Uses `pool = 20`
    (`pool > B`) by default so the resampled alphabet is not a deterministic full
    permutation of `0..B-1` (which would otherwise let MDL invert the missing byte).
    """
    symbol_pool = tuple(SymbolSet.ALL[:symbol_pool_size])
    x_lengths = _normalize_int_choices(
        x_length, field_name="x_length", min_value=1, max_value=128
    )
    max_x_len = max(x_lengths)
    names = (
        ("bos", "sep", "alphabet", "offset", "input", "output")
        if include_offset
        else ("bos", "sep", "alphabet", "input", "output")
    )
    bos, sep = int(SpecialToken.BOS), int(SpecialToken.SEP)
    step_rng = random.Random(f"{seed}:prefix_step")
    corrupt_rng = random.Random(f"{seed}:corrupt")

    for problem in iter_problems(
        alphabet_sizes=alphabet_sizes,
        offsets=offsets,
        x_length=max_x_len,
        symbol_pool=symbol_pool,
        seed=seed,
        resample_alphabet=resample_alphabet,
    ):
        chosen_len = x_lengths[0] if len(x_lengths) == 1 else step_rng.choice(x_lengths)
        x = problem.x[:chosen_len]
        clean_out = tuple(
            reference_step(problem.alphabet, x, j, offset=problem.offset)[0]
            for j in range(chosen_len)
        )
        if output_corruption_rate > 0.0 and chosen_len >= 2:
            out_tokens = corrupt_output_tokens(
                clean_out,
                problem.alphabet,
                corruption_type=output_corruption_type,
                symbol_pool=symbol_pool,
                rate=output_corruption_rate,
                rng=corrupt_rng,
            )
        else:
            out_tokens = clean_out

        k = step_rng.randint(0, chosen_len)
        out_prefix = out_tokens[:k]

        if include_offset:
            offset_sym = problem.alphabet[problem.offset]
            tokens = (
                (bos,)
                + problem.alphabet
                + (sep, offset_sym, sep)
                + x
                + (sep,)
                + out_prefix
            )
            labels = (
                (0,)
                + (2,) * len(problem.alphabet)
                + (1, 3, 1)
                + (4,) * chosen_len
                + (1,)
                + (5,) * k
            )
        else:
            tokens = (bos,) + problem.alphabet + (sep,) + x + (sep,) + out_prefix
            labels = (
                (0,)
                + (2,) * len(problem.alphabet)
                + (1,)
                + (3,) * chosen_len
                + (1,)
                + (4,) * k
            )
        yield StructureExample(tokens=tokens, group_labels=labels, group_names=names)


def iter_addition_streams(
    *,
    seed: int = 0,
    bases: Sequence[int] = (4, 6, 8, 10),
    min_length: int = 3,
    max_length: int = 8,
    symbol_pool_size: int = 14,
) -> Iterator[StructureExample]:
    """Unlabelled full `addition` `ar` traces `[BOS] alphabet [SEP] a [SEP] b [SEP] o_0 c_1 ... [EOS]`."""
    symbol_pool = tuple(SymbolSet.ALL[:symbol_pool_size])
    names = (
        "bos",
        "sep",
        "eos",
        "alphabet",
        "operand_a",
        "operand_b",
        "sum_digit",
        "carry",
    )
    bos, sep, eos = int(SpecialToken.BOS), int(SpecialToken.SEP), int(SpecialToken.EOS)

    for problem in iter_addition_problems(
        bases=bases,
        min_length=min_length,
        max_length=max_length,
        symbols=symbol_pool,
        p_prior=0.0,
        seed=seed,
    ):
        steps = _reference_add_trusted(problem.alphabet, problem.a, problem.b)
        trace = build_ar_trace_tokens(
            steps, step_order=AdditionStepOrder.SUM_FIRST, use_query_tokens=False
        )
        tokens = (
            (bos,)
            + problem.alphabet
            + (sep,)
            + problem.a
            + (sep,)
            + problem.b
            + (sep,)
            + trace
            + (eos,)
        )
        # In SUM_FIRST without query tokens, trace alternates (sum_digit, carry) pairs.
        trace_labels = tuple(6 if i % 2 == 0 else 7 for i in range(len(trace)))
        labels = (
            (0,)
            + (3,) * len(problem.alphabet)
            + (1,)
            + (4,) * len(problem.a)
            + (1,)
            + (5,) * len(problem.b)
            + (1,)
            + trace_labels
            + (2,)
        )
        yield StructureExample(tokens=tokens, group_labels=labels, group_names=names)


def iter_dataset(
    name: DatasetName | str,
    *,
    seed: int = 0,
    variable_lengths: bool = False,
) -> Iterator[StructureExample]:
    """Return an infinite deterministic stream for a named dataset.

    When `variable_lengths=True`, datasets that otherwise use a fixed count/length
    (`shuffled_bag`, `shuffled_bag_3`, `successor`) vary that length per example
    (holding out interior values for OOD interpolation checks):
    - `shuffled_bag` / `shuffled_bag_3`: `items_per_group in (3, 4, 6)` (holds out `5`).
    - `successor`: `x_length in (4, 6, 8, 10)` (holds out odd `5, 7, 9`).
    """
    dataset_name = DatasetName(name)
    if dataset_name == DatasetName.WHITE_NOISE:
        return iter_white_noise(seed=seed)
    if dataset_name == DatasetName.SHUFFLED_BAG:
        return iter_shuffled_bag(
            seed=seed,
            items_per_group=(3, 4, 6) if variable_lengths else 5,
        )
    if dataset_name == DatasetName.SHUFFLED_BAG_3:
        return iter_shuffled_bag(
            seed=seed,
            num_groups=3,
            group_vocab_size=10,
            items_per_group=(3, 4, 6) if variable_lengths else 5,
        )
    if dataset_name == DatasetName.INTERLEAVED:
        return iter_interleaved(seed=seed)
    if dataset_name == DatasetName.REGIME_BLOCKS:
        return iter_regime_blocks(seed=seed)
    if dataset_name == DatasetName.SUCCESSOR:
        return iter_successor_streams(
            seed=seed,
            x_length=(4, 6, 8, 10) if variable_lengths else 8,
        )
    if dataset_name == DatasetName.SUCCESSOR_PREFIX:
        return iter_successor_prefix_streams(
            seed=seed,
            x_length=(4, 6, 8, 10) if variable_lengths else 8,
        )
    if dataset_name == DatasetName.SUCCESSOR_PREFIX_OFFSET:
        return iter_successor_prefix_streams(
            seed=seed,
            alphabet_sizes=(8, 10, 12),
            offsets=(0, 1, 2, 4, 5, 7),
            include_offset=True,
            x_length=(4, 6, 8, 10) if variable_lengths else 8,
            symbol_pool_size=20,
        )
    if dataset_name == DatasetName.ADDITION:
        return iter_addition_streams(seed=seed)
    raise ValueError(f"unsupported dataset: {dataset_name}")


def sample_dataset(
    name: DatasetName | str,
    num_examples: int,
    *,
    seed: int = 0,
    variable_lengths: bool = False,
) -> list[StructureExample]:
    """Sample a deterministic list of `num_examples` examples from a named dataset."""
    if num_examples < 1:
        raise ValueError(f"num_examples must be >= 1, got {num_examples}")
    return list(
        itertools.islice(
            iter_dataset(name, seed=seed, variable_lengths=variable_lengths),
            num_examples,
        )
    )


def sample_ood_splits(
    name: DatasetName | str,
    num_examples: int,
    *,
    seed: int = 0,
    variable_lengths: bool = False,
) -> dict[str, list[StructureExample]]:
    """Sample zero-shot OOD evaluation splits (`OOD-interp` and/or `OOD-extrap`) for a dataset."""
    if num_examples < 1:
        raise ValueError(f"num_examples must be >= 1, got {num_examples}")
    dataset_name = DatasetName(name)
    splits: dict[str, list[StructureExample]] = {}

    if dataset_name == DatasetName.WHITE_NOISE:
        return splits
    if dataset_name == DatasetName.SHUFFLED_BAG:
        if variable_lengths:
            splits["OOD-interp"] = list(
                itertools.islice(
                    iter_shuffled_bag(seed=seed, items_per_group=5), num_examples
                )
            )
        splits["OOD-extrap"] = list(
            itertools.islice(
                iter_shuffled_bag(seed=seed + 100, items_per_group=7), num_examples
            )
        )
    elif dataset_name == DatasetName.SHUFFLED_BAG_3:
        if variable_lengths:
            splits["OOD-interp"] = list(
                itertools.islice(
                    iter_shuffled_bag(
                        seed=seed, num_groups=3, group_vocab_size=10, items_per_group=5
                    ),
                    num_examples,
                )
            )
        splits["OOD-extrap"] = list(
            itertools.islice(
                iter_shuffled_bag(
                    seed=seed + 100,
                    num_groups=3,
                    group_vocab_size=10,
                    items_per_group=7,
                ),
                num_examples,
            )
        )
    elif dataset_name == DatasetName.INTERLEAVED:
        splits["OOD-extrap"] = list(
            itertools.islice(
                iter_interleaved(seed=seed, n_pairs=16, vocab_a=10, vocab_b=2),
                num_examples,
            )
        )
    elif dataset_name == DatasetName.REGIME_BLOCKS:
        splits["OOD-extrap"] = list(
            itertools.islice(
                iter_regime_blocks(
                    seed=seed,
                    num_groups=2,
                    min_block_len=12,
                    max_block_len=18,
                    subset_size=4,
                    pool_size=24,
                ),
                num_examples,
            )
        )
    elif dataset_name == DatasetName.SUCCESSOR:
        if variable_lengths:
            splits["OOD-interp"] = list(
                itertools.islice(
                    iter_successor_streams(
                        seed=seed,
                        alphabet_sizes=(9, 11),
                        offsets=(0, 1, 2, 4, 5, 7),
                        x_length=(5, 7, 9),
                        symbol_pool_size=14,
                        resample_alphabet=True,
                    ),
                    num_examples,
                )
            )
        splits["OOD-extrap"] = list(
            itertools.islice(
                iter_successor_streams(
                    seed=seed + 100,
                    alphabet_sizes=(7, 9, 14),
                    offsets=(0, 1, 2, 4, 5, 6),
                    x_length=12,
                    symbol_pool_size=14,
                    resample_alphabet=True,
                ),
                num_examples,
            )
        )
    elif dataset_name == DatasetName.SUCCESSOR_PREFIX:
        # Zero-shot transfer to clean (uncorrupted) free-running `equipped-crawdad`
        # prefixes (`pool = 10`) at ID length and extrapolated OOD length `12`.
        splits["clean-prefix"] = list(
            itertools.islice(
                iter_successor_prefix_streams(
                    seed=seed,
                    x_length=(5, 7, 9) if variable_lengths else 8,
                    symbol_pool_size=10,
                    output_corruption_rate=0.0,
                ),
                num_examples,
            )
        )
        splits["OOD-extrap"] = list(
            itertools.islice(
                iter_successor_prefix_streams(
                    seed=seed + 100,
                    x_length=12,
                    symbol_pool_size=10,
                    output_corruption_rate=0.0,
                ),
                num_examples,
            )
        )
    elif dataset_name == DatasetName.SUCCESSOR_PREFIX_OFFSET:
        splits["clean-prefix"] = list(
            itertools.islice(
                iter_successor_prefix_streams(
                    seed=seed,
                    alphabet_sizes=(8, 10, 12),
                    offsets=(0, 1, 2, 4, 5, 7),
                    include_offset=True,
                    x_length=(5, 7, 9) if variable_lengths else 8,
                    symbol_pool_size=14,
                    output_corruption_rate=0.0,
                ),
                num_examples,
            )
        )
        splits["OOD-extrap"] = list(
            itertools.islice(
                iter_successor_prefix_streams(
                    seed=seed + 100,
                    alphabet_sizes=(9, 11, 14),
                    offsets=(3, 6),
                    include_offset=True,
                    x_length=12,
                    symbol_pool_size=14,
                    output_corruption_rate=0.0,
                ),
                num_examples,
            )
        )
    elif dataset_name == DatasetName.ADDITION:
        splits["OOD-interp"] = list(
            itertools.islice(
                iter_addition_streams(
                    seed=seed,
                    bases=(5, 7, 9),
                    min_length=3,
                    max_length=8,
                    symbol_pool_size=14,
                ),
                num_examples,
            )
        )
        splits["OOD-extrap"] = list(
            itertools.islice(
                iter_addition_streams(
                    seed=seed + 100,
                    bases=(5, 7, 12),
                    min_length=9,
                    max_length=12,
                    symbol_pool_size=14,
                ),
                num_examples,
            )
        )
    else:
        raise ValueError(f"unsupported dataset: {dataset_name}")
    return splits


def sample_ood_dataset(
    name: DatasetName | str,
    num_examples: int,
    *,
    seed: int = 0,
) -> list[StructureExample] | None:
    """Return the primary extrapolation OOD split for `name` (or `None` for `white_noise`)."""
    splits = sample_ood_splits(name, num_examples, seed=seed, variable_lengths=False)
    return splits.get("OOD-extrap")
