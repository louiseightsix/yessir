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
from experiments.successor.inputs import iter_problems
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


def iter_shuffled_bag(
    *,
    seed: int = 0,
    num_groups: int = 2,
    group_vocab_size: int = 10,
    items_per_group: int = 5,
) -> Iterator[StructureExample]:
    """Mixed-up bag of hidden disjoint groups with no delimiters and no order.

    Every example draws `items_per_group` distinct symbols without replacement
    from each of `num_groups` disjoint byte sets and randomly shuffles all
    drawn items into a single list. Marginal byte frequencies are identical
    across all groups; only within-bag co-occurrence separates them.
    """
    if num_groups < 2:
        raise ValueError(f"num_groups must be >= 2, got {num_groups}")
    if group_vocab_size < 2:
        raise ValueError(f"group_vocab_size must be >= 2, got {group_vocab_size}")
    if not (1 <= items_per_group < group_vocab_size):
        raise ValueError(
            f"items_per_group must be in 1..{group_vocab_size - 1}, got {items_per_group}"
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
        pairs: list[tuple[int, int]] = []
        for group_id, pool in enumerate(pools):
            for tok in rng.sample(pool, items_per_group):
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
    x_length: int = 8,
    symbol_pool_size: int = 14,
    resample_alphabet: bool = True,
) -> Iterator[StructureExample]:
    """Unlabelled full `successor` traces `[BOS] alphabet [SEP] s_n [SEP] x [SEP] o [EOS]`."""
    symbol_pool = tuple(SymbolSet.ALL[:symbol_pool_size])
    names = ("bos", "sep", "eos", "alphabet", "offset", "input", "output")
    bos, sep, eos = int(SpecialToken.BOS), int(SpecialToken.SEP), int(SpecialToken.EOS)

    for problem in iter_problems(
        alphabet_sizes=alphabet_sizes,
        offsets=offsets,
        x_length=x_length,
        symbol_pool=symbol_pool,
        seed=seed,
        resample_alphabet=resample_alphabet,
    ):
        offset_sym = problem.alphabet[problem.offset]
        outputs = tuple(
            reference_step(problem.alphabet, problem.x, k, offset=problem.offset)[0]
            for k in range(len(problem.x))
        )
        tokens = (
            (bos,)
            + problem.alphabet
            + (sep, offset_sym, sep)
            + problem.x
            + (sep,)
            + outputs
            + (eos,)
        )
        labels = (
            (0,)
            + (3,) * len(problem.alphabet)
            + (1, 4, 1)
            + (5,) * len(problem.x)
            + (1,)
            + (6,) * len(outputs)
            + (2,)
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
) -> Iterator[StructureExample]:
    """Return an infinite deterministic stream for a named dataset."""
    dataset_name = DatasetName(name)
    if dataset_name == DatasetName.WHITE_NOISE:
        return iter_white_noise(seed=seed)
    if dataset_name == DatasetName.SHUFFLED_BAG:
        return iter_shuffled_bag(seed=seed)
    if dataset_name == DatasetName.SHUFFLED_BAG_3:
        return iter_shuffled_bag(
            seed=seed, num_groups=3, group_vocab_size=10, items_per_group=5
        )
    if dataset_name == DatasetName.INTERLEAVED:
        return iter_interleaved(seed=seed)
    if dataset_name == DatasetName.REGIME_BLOCKS:
        return iter_regime_blocks(seed=seed)
    if dataset_name == DatasetName.SUCCESSOR:
        return iter_successor_streams(seed=seed)
    if dataset_name == DatasetName.ADDITION:
        return iter_addition_streams(seed=seed)
    raise ValueError(f"unsupported dataset: {dataset_name}")


def sample_dataset(
    name: DatasetName | str,
    num_examples: int,
    *,
    seed: int = 0,
) -> list[StructureExample]:
    """Sample a deterministic list of `num_examples` examples from a named dataset."""
    if num_examples < 1:
        raise ValueError(f"num_examples must be >= 1, got {num_examples}")
    return list(itertools.islice(iter_dataset(name, seed=seed), num_examples))


def sample_ood_dataset(
    name: DatasetName | str,
    num_examples: int,
    *,
    seed: int = 0,
) -> list[StructureExample] | None:
    """Sample unseen OOD length/size evaluation examples for a named dataset (or `None` for `white_noise`)."""
    if num_examples < 1:
        raise ValueError(f"num_examples must be >= 1, got {num_examples}")
    dataset_name = DatasetName(name)
    stream: Iterator[StructureExample]
    if dataset_name == DatasetName.WHITE_NOISE:
        return None
    if dataset_name == DatasetName.SHUFFLED_BAG:
        # Unseen larger bag size (7 per group instead of 5; total length 14 vs 10).
        stream = iter_shuffled_bag(
            seed=seed, num_groups=2, group_vocab_size=10, items_per_group=7
        )
    elif dataset_name == DatasetName.SHUFFLED_BAG_3:
        # Unseen larger 3-group bag size (7 per group instead of 5; total length 21 vs 15).
        stream = iter_shuffled_bag(
            seed=seed, num_groups=3, group_vocab_size=10, items_per_group=7
        )
    elif dataset_name == DatasetName.INTERLEAVED:
        # 2x unseen sequence length (16 pairs = length 32 vs 16).
        stream = iter_interleaved(seed=seed, n_pairs=16, vocab_a=10, vocab_b=2)
    elif dataset_name == DatasetName.REGIME_BLOCKS:
        # Strictly longer unseen block lengths (12..18 each vs 4..10).
        stream = iter_regime_blocks(
            seed=seed,
            num_groups=2,
            min_block_len=12,
            max_block_len=18,
            subset_size=4,
            pool_size=24,
        )
    elif dataset_name == DatasetName.SUCCESSOR:
        # Unseen alphabet sizes (7, 9, 14) AND unseen longer x_length (12 vs 8).
        stream = iter_successor_streams(
            seed=seed,
            alphabet_sizes=(7, 9, 14),
            offsets=(0, 1, 2, 4, 5, 6),
            x_length=12,
            symbol_pool_size=14,
            resample_alphabet=True,
        )
    elif dataset_name == DatasetName.ADDITION:
        # Unseen bases (5, 7, 12) AND unseen longer operands (9..12 vs 3..8).
        stream = iter_addition_streams(
            seed=seed,
            bases=(5, 7, 12),
            min_length=9,
            max_length=12,
            symbol_pool_size=14,
        )
    else:
        raise ValueError(f"unsupported dataset: {dataset_name}")
    return list(itertools.islice(stream, num_examples))
