"""Data generator (`SuccessorArDataset`) for the `ar` variant of `successor`."""

import argparse
import math
import random
from collections.abc import Iterator, Sequence
from typing import Literal

from experiments.successor.inputs import (
    OffsetSpec,
    OutputCorruptionType,
    add_common_dataset_args,
    iter_problems,
    parse_alphabet_sizes_csv,
    parse_offsets_spec,
    resolve_offsets_for_alphabet_size,
    resolve_symbol_pool,
)
from experiments.successor.variants.ar.inputs import build_ar_labelled_example
from yessir.alphabet import SymbolSet, resolve_symbol_pool_slice
from yessir.dataset import LabelledExample
from yessir.inspect_data import run_inspect_cli
from yessir.vocab import TokenSequence


class SuccessorArDataset:
    """Infinite deterministic stream of pure-LM (`input_ids`-only) `ar` `LabelledExample`s for `successor`.

    Each yielded `LabelledExample` is one complete problem `(alphabet, x, offset)` with
    `(o_0, ..., o_{L-1})` appended to the prompt prefix and next-token `labels`
    `(IGNORE_INDEX,) * (P - 1) + (o_0, ..., o_{L-1}, EOS)`.
    """

    def __init__(
        self,
        *,
        alphabet_size: int = 4,
        alphabet_sizes: Sequence[int] | None = None,
        offsets: Sequence[int] | Literal["all", "nonzero"] = (1,),
        include_offset: bool = False,
        x_length: int = 3,
        symbols: TokenSequence = SymbolSet.ALL,
        resample_alphabet: bool = True,
        output_corruption_rate: float = 0.0,
        output_corruption_type: OutputCorruptionType = OutputCorruptionType.WRONG_IN_ALPHABET,
        seed: int | str = 42,
    ) -> None:
        if alphabet_sizes is not None:
            if alphabet_size != 4:
                raise ValueError("specify only one of alphabet_size or alphabet_sizes")
            self._symbol_pool = resolve_symbol_pool(alphabet_sizes, x_length, symbols)
            self._alphabet_sizes = tuple(alphabet_sizes)
        else:
            self._symbol_pool = resolve_symbol_pool(alphabet_size, x_length, symbols)
            self._alphabet_sizes = (alphabet_size,)

        resolved_by_size = [
            resolve_offsets_for_alphabet_size(offsets, size)
            for size in self._alphabet_sizes
        ]
        if not include_offset and (
            isinstance(offsets, str) or any(len(r) > 1 for r in resolved_by_size)
        ):
            raise ValueError(
                "include_offset must be True when offsets specifies more than one offset"
            )

        corruption_type = OutputCorruptionType(output_corruption_type)
        if not math.isfinite(output_corruption_rate) or not (
            0.0 <= output_corruption_rate <= 1.0
        ):
            raise ValueError(
                f"output_corruption_rate must be in 0.0..1.0 and finite, got {output_corruption_rate}"
            )
        if output_corruption_rate == 0.0:
            if corruption_type != OutputCorruptionType.WRONG_IN_ALPHABET:
                raise ValueError(
                    "output_corruption_type is unused when output_corruption_rate == 0.0; "
                    f"leave output_corruption_type='wrong_in_alphabet', got {corruption_type.value!r}"
                )
        else:
            if x_length < 2:
                raise ValueError(
                    f"x_length must be >= 2 when output_corruption_rate > 0, got {x_length}"
                )
            if corruption_type == OutputCorruptionType.OUT_OF_ALPHABET and max(
                self._alphabet_sizes
            ) >= len(self._symbol_pool):
                raise ValueError(
                    f"output_corruption_type='out_of_alphabet' requires all alphabet sizes "
                    f"< {len(self._symbol_pool)} (len(symbol_pool)), got max {max(self._alphabet_sizes)}"
                )

        self._offsets: OffsetSpec
        if offsets == "all":
            self._offsets = "all"
        elif offsets == "nonzero":
            self._offsets = "nonzero"
        else:
            assert not isinstance(offsets, str)
            self._offsets = tuple(offsets)
        self._include_offset = include_offset
        self._x_length = x_length
        self._resample_alphabet = resample_alphabet
        self._output_corruption_rate = output_corruption_rate
        self._output_corruption_type = corruption_type
        self._seed = seed

    def __iter__(self) -> Iterator[LabelledExample]:
        """Yield one per-position `LabelledExample` per problem from `self._seed`."""
        corrupt_rng = (
            random.Random(f"{self._seed}:corrupt")
            if self._output_corruption_rate > 0.0
            else None
        )
        for problem in iter_problems(
            alphabet_sizes=self._alphabet_sizes,
            offsets=self._offsets,
            x_length=self._x_length,
            symbol_pool=self._symbol_pool,
            seed=self._seed,
            resample_alphabet=self._resample_alphabet,
        ):
            yield build_ar_labelled_example(
                problem.alphabet,
                problem.x,
                offset=problem.offset,
                include_offset=self._include_offset,
                output_corruption_rate=self._output_corruption_rate,
                output_corruption_type=self._output_corruption_type,
                symbol_pool=self._symbol_pool,
                rng=corrupt_rng,
            )


def _add_cli_args(parser: argparse.ArgumentParser) -> None:
    add_common_dataset_args(parser, include_embedding_mode=False)


def _build_from_args(args: argparse.Namespace) -> SuccessorArDataset:
    alphabet_sizes = (
        parse_alphabet_sizes_csv(args.alphabet_sizes, field_name="alphabet_sizes")
        if args.alphabet_sizes is not None
        else None
    )
    return SuccessorArDataset(
        alphabet_size=args.alphabet_size,
        alphabet_sizes=alphabet_sizes,
        offsets=parse_offsets_spec(args.offsets, field_name="offsets"),
        include_offset=args.include_offset,
        x_length=args.x_length,
        symbols=resolve_symbol_pool_slice(args.symbol_set, args.symbol_pool_size),
        resample_alphabet=args.resample_alphabet,
        output_corruption_rate=args.output_corruption_rate,
        output_corruption_type=args.output_corruption_type,
        seed=args.seed,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Generate, print, or dump `successor` (`ar`) training examples."""
    run_inspect_cli(
        description="Generate, print, or dump successor (ar) training examples.",
        add_dataset_args=_add_cli_args,
        build_dataset=_build_from_args,
        argv=argv,
    )


if __name__ == "__main__":
    main()
