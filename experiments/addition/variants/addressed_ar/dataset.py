"""Training data generator (`AdditionAddressedArDataset`) for the `addressed_ar` variant of `addition`."""

import argparse
import random
from collections.abc import Iterator, Sequence

from experiments.addition.inputs import (
    ADDITION_TOKEN_LABELS,
    StepOrder,
    add_common_dataset_args,
    iter_problems,
    resolve_exclude_length_range,
    sample_address_offset,
    sample_operand_orders,
    validate_sampling_params,
)
from experiments.addition.reference import _reference_add_trusted
from experiments.addition.variants.addressed_ar.inputs import (
    build_addressed_ar_labelled_example,
)
from yessir.alphabet import SymbolSet, resolve_symbol_pool_slice
from yessir.dataset import LabelledExample
from yessir.inspect_data import run_inspect_cli
from yessir.vocab import TokenSequence


class AdditionAddressedArDataset:
    """Infinite deterministic stream of pure-LM (`input_ids`-only) full-trace `addressed_ar` `LabelledExample`s.

    Each yielded `LabelledExample` represents one complete addition problem
    `(alphabet, a, b)` with pre-shifted next-token labels across all base-`B`
    addressed column entries (`[IDX] addr(k) ...`) and terminal `[EOS]`
    (`spec/variants/addressed_ar.md` §3).
    """

    def __init__(
        self,
        *,
        bases: Sequence[int] = (2, 4, 8, 10),
        min_length: int = 1,
        max_length: int = 20,
        exclude_length_range: tuple[int, int] | None = None,
        symbols: TokenSequence = SymbolSet.ALL,
        p_prior: float = 0.0,
        permuted_canonical: bool = False,
        p_chain: float = 0.25,
        step_order: StepOrder = StepOrder.SUM_FIRST,
        use_query_tokens: bool = False,
        include_alphabet: bool = True,
        use_value_token: bool = False,
        permute_operands: bool = False,
        max_address_width: int | None = None,
        seed: int = 42,
    ) -> None:
        if permute_operands and not include_alphabet:
            raise ValueError(
                "permute_operands=True requires include_alphabet=True "
                "(zero-preamble mode relies on addr(0)..addr(B-1) appearing in ascending order)"
            )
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
        if max_address_width is not None:
            if (
                isinstance(max_address_width, bool)
                or not isinstance(max_address_width, int)
                or max_address_width < 2
            ):
                raise ValueError(
                    f"max_address_width must be an int >= 2 or None, got {max_address_width!r}"
                )
            if not include_alphabet:
                raise ValueError(
                    "max_address_width requires include_alphabet=True "
                    "(zero-preamble mode relies on addr(0)..addr(B-1) appearing at the start)"
                )
            min_base = min(bases_tuple)
            if min_base**max_address_width <= max_length:
                raise ValueError(
                    f"max_address_width={max_address_width} is too small for "
                    f"base={min_base} and max_length={max_length} "
                    f"(need {min_base}**max_address_width > {max_length})"
                )
        self._bases = bases_tuple
        self._min_length = min_length
        self._max_length = max_length
        self._exclude_length_range = exclude_length_range
        self._symbol_pool = symbol_pool
        self._p_prior = p_prior
        self._permuted_canonical = permuted_canonical
        self._p_chain = p_chain
        self._step_order = StepOrder(step_order)
        self._use_query_tokens = use_query_tokens
        self._include_alphabet = include_alphabet
        self._use_value_token = use_value_token
        self._permute_operands = permute_operands
        self._max_address_width = max_address_width
        self._seed = seed

    def __iter__(self) -> Iterator[LabelledExample]:
        perm_rng = (
            random.Random(f"{self._seed}:permute_operands")
            if self._permute_operands
            else None
        )
        offset_rng = (
            random.Random(f"{self._seed}:address_offset")
            if self._max_address_width is not None
            else None
        )
        prompt_start_address = self._max_address_width is not None
        for problem in iter_problems(
            bases=self._bases,
            min_length=self._min_length,
            max_length=self._max_length,
            exclude_length_range=self._exclude_length_range,
            symbols=self._symbol_pool,
            p_prior=self._p_prior,
            permuted_canonical=self._permuted_canonical,
            p_chain=self._p_chain,
            include_alphabet=self._include_alphabet,
            seed=self._seed,
        ):
            steps = _reference_add_trusted(problem.alphabet, problem.a, problem.b)
            a_order, b_order = (
                sample_operand_orders(len(problem.a), len(problem.b), perm_rng)
                if perm_rng is not None
                else (None, None)
            )
            address_offset = (
                sample_address_offset(
                    len(problem.alphabet),
                    max(len(problem.a), len(problem.b)),
                    min_width=1,
                    max_width=self._max_address_width,
                    rng=offset_rng,
                )
                if (offset_rng is not None and self._max_address_width is not None)
                else 0
            )
            yield build_addressed_ar_labelled_example(
                problem.alphabet,
                problem.a,
                problem.b,
                steps=steps,
                step_order=self._step_order,
                use_query_tokens=self._use_query_tokens,
                include_alphabet=self._include_alphabet,
                use_value_token=self._use_value_token,
                a_order=a_order,
                b_order=b_order,
                address_offset=address_offset,
                prompt_start_address=prompt_start_address,
                validate=False,
            )


def _add_cli_args(parser: argparse.ArgumentParser) -> None:
    add_common_dataset_args(parser, include_embedding_mode=False)
    parser.add_argument(
        "--step-order",
        type=StepOrder,
        choices=tuple(StepOrder),
        default=StepOrder.SUM_FIRST,
        help="Within-step emission order: sum_first or carry_first (default: sum_first)",
    )
    parser.add_argument(
        "--use-query-tokens",
        action="store_true",
        default=False,
        help="Insert explicit [S], [C] query tokens before each column's sum and carry (default: False)",
    )
    parser.add_argument(
        "--include-alphabet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include explicit alphabet preamble after [BOS] (default: True; pass --no-include-alphabet for zero-preamble mode)",
    )
    parser.add_argument(
        "--use-value-token",
        action="store_true",
        default=False,
        help="Insert explicit [VAL] delimiter between each base-B address and its value token(s) (default: False)",
    )
    parser.add_argument(
        "--permute-operands",
        action="store_true",
        default=False,
        help="Randomly permute addressed column entries inside operands a and b (default: False; requires --include-alphabet)",
    )
    parser.add_argument(
        "--max-address-width",
        type=int,
        default=None,
        help="Sample random multi-width starting address offsets across widths 1..W (default: None; requires --include-alphabet and min_base**W > max_length)",
    )


def _build_from_args(args: argparse.Namespace) -> AdditionAddressedArDataset:
    return AdditionAddressedArDataset(
        bases=args.bases,
        min_length=args.min_length,
        max_length=args.max_length,
        exclude_length_range=resolve_exclude_length_range(
            args.exclude_min_length, args.exclude_max_length
        ),
        symbols=resolve_symbol_pool_slice(args.symbol_set, args.symbol_pool_size),
        p_prior=args.p_prior,
        permuted_canonical=args.permuted_canonical,
        p_chain=args.p_chain,
        step_order=args.step_order,
        use_query_tokens=args.use_query_tokens,
        include_alphabet=args.include_alphabet,
        use_value_token=args.use_value_token,
        permute_operands=args.permute_operands,
        max_address_width=args.max_address_width,
        seed=args.seed,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Generate, print, or dump `addition` (`addressed_ar`) training examples."""
    run_inspect_cli(
        description="Generate, print, or dump addition (addressed_ar) training examples.",
        add_dataset_args=_add_cli_args,
        build_dataset=_build_from_args,
        token_labels=ADDITION_TOKEN_LABELS,
        argv=argv,
    )


if __name__ == "__main__":
    main()
