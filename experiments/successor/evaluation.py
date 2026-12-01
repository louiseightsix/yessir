"""Shared evaluation metrics (`EvalMetrics`, `OutputCorruptionEvalMetrics`, `MetricAccumulator`) and prompt-prefix helpers (`parse_prompt_prefix`, `resolve_problem_offset`) for `successor`."""

from collections.abc import Sequence
from dataclasses import dataclass

from yessir.special_tokens import SpecialToken


@dataclass(frozen=True)
class OutputCorruptionEvalMetrics:
    """Step-`k` accuracy metrics for the forced-prefix output-corruption probe (`experiments/successor/spec/task.md` §2).

    Attributes:
        step_accuracy: Fraction of evaluated problems where the model predicts
            `o_k` directly at query index `P - 1 + k` without premature halting.
        wrap_around_accuracy: Fraction of wrap-around step-`k` problems
            (`rank(x_k) + n >= B`) where the model predicts `o_k`, or `None` if
            no evaluated problem wraps around at step `k`.
        flag_accuracy: Fraction of evaluated problems where `cls`'s halting head
            (`heads[1]`) predicts `flag_k` at step `k`, or `None` in `ar`.
    """

    step_accuracy: float
    wrap_around_accuracy: float | None = None
    flag_accuracy: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        """Serialise probe metrics to a JSON-compatible dictionary."""
        return {
            "step_accuracy": self.step_accuracy,
            "wrap_around_accuracy": self.wrap_around_accuracy,
            "flag_accuracy": self.flag_accuracy,
        }


@dataclass(frozen=True)
class EvalMetrics:
    """Evaluation metrics over `successor` problems (`experiments/successor/spec/task.md` §3).

    Attributes:
        exact_match: Fraction of problems in `0.0..1.0` where every prediction
            matches the ground truth (`o_0, ..., o_{L-1}, EOS` in `ar`;
            `(o_k, flag_k)` across all `k = 0 .. L - 1` in `cls`).
        step_accuracy: Fraction of the `L` input steps (`k` in `0 .. L - 1`)
            across all evaluated problems where step `k` was reached before
            halting and the predicted symbol matches `o_k`.
        halt_accuracy: Fraction of problems in `0.0..1.0` where the model halts
            at the exact right step (no premature halt for `k < L` and `EOS` at
            `k == L` in `ar`; `FLAG_CONTINUE` for `k < L - 1` and `FLAG_FINISHED`
            at `k == L - 1` in `cls`).
        wrap_around_accuracy: Fraction of wrap-around input steps
            (`rank(x_k) + n >= B`) reached before halting where the predicted
            symbol matches `o_k`, or `None` if no evaluated step wraps around.
    """

    exact_match: float
    step_accuracy: float
    halt_accuracy: float
    wrap_around_accuracy: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        """Serialise all four `EvalMetrics` fields in spec order."""
        return {
            "exact_match": self.exact_match,
            "step_accuracy": self.step_accuracy,
            "halt_accuracy": self.halt_accuracy,
            "wrap_around_accuracy": self.wrap_around_accuracy,
        }


@dataclass
class MetricAccumulator:
    """Running counters for `EvalMetrics` across one split or diagnostic slice."""

    num_problems: int = 0
    em_count: int = 0
    total_steps: int = 0
    step_ok_count: int = 0
    halt_ok_count: int = 0
    wrap_steps: int = 0
    wrap_ok_count: int = 0

    def record(
        self,
        *,
        exact_match: bool,
        n_steps: int,
        step_ok: int,
        halt_ok: bool,
        wrap_steps: int,
        wrap_ok: int,
    ) -> None:
        """Accumulate counts from a single evaluated problem."""
        self.num_problems += 1
        if exact_match:
            self.em_count += 1
        self.total_steps += n_steps
        self.step_ok_count += step_ok
        if halt_ok:
            self.halt_ok_count += 1
        self.wrap_steps += wrap_steps
        self.wrap_ok_count += wrap_ok

    def to_metrics(self) -> EvalMetrics:
        """Convert accumulated counts into `EvalMetrics`."""
        return EvalMetrics(
            exact_match=self.em_count / self.num_problems,
            step_accuracy=self.step_ok_count / self.total_steps,
            halt_accuracy=self.halt_ok_count / self.num_problems,
            wrap_around_accuracy=(
                self.wrap_ok_count / self.wrap_steps if self.wrap_steps > 0 else None
            ),
        )


def parse_prompt_prefix(
    prefix_input_ids: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...], int | None]:
    """Extract `(alphabet, x, offset)` from a `successor` prompt prefix.

    Supports both layouts (`experiments/successor/spec/task.md` §2):
    - `include_offset=False`: `[BOS] alphabet [SEP] x [SEP]` -> `(alphabet, x, None)`.
    - `include_offset=True`: `[BOS] alphabet [SEP] s_n [SEP] x [SEP]` -> `(alphabet, x, n)`.
    """
    sep = int(SpecialToken.SEP)
    sep_indices = [idx for idx, tok in enumerate(prefix_input_ids) if tok == sep]
    if (
        len(prefix_input_ids) < 5
        or prefix_input_ids[0] != int(SpecialToken.BOS)
        or len(sep_indices) not in (2, 3)
        or sep_indices[-1] != len(prefix_input_ids) - 1
    ):
        raise ValueError(
            "expected successor prompt prefix [BOS] alphabet [SEP] [s_n [SEP]] x [SEP]"
        )

    alphabet = tuple(prefix_input_ids[1 : sep_indices[0]])
    if len(sep_indices) == 2:
        x = tuple(prefix_input_ids[sep_indices[0] + 1 : sep_indices[1]])
        offset: int | None = None
    else:
        offset_section = prefix_input_ids[sep_indices[0] + 1 : sep_indices[1]]
        if len(offset_section) != 1:
            raise ValueError(
                f"expected single offset symbol s_n between [SEP] delimiters, got {len(offset_section)} tokens"
            )
        try:
            offset = alphabet.index(offset_section[0])
        except ValueError:
            raise ValueError(
                f"offset symbol 0x{offset_section[0]:02X} not found in prompt alphabet"
            ) from None
        x = tuple(prefix_input_ids[sep_indices[1] + 1 : sep_indices[2]])

    if not alphabet or not x:
        raise ValueError("alphabet and x in successor prompt prefix must be non-empty")
    return alphabet, x, offset


def resolve_problem_offset(
    alphabet: Sequence[int],
    x: Sequence[int],
    first_target: int,
    parsed_offset: int | None,
) -> int:
    """Resolve the problem's cyclic offset `n` (`0 <= n < B`) from its prompt and first target `o_0`."""
    try:
        x0_rank = alphabet.index(x[0])
        o0_rank = alphabet.index(first_target)
    except ValueError as exc:
        raise ValueError(
            "first input symbol and target symbol must belong to the prompt alphabet"
        ) from exc
    inferred = (o0_rank - x0_rank) % len(alphabet)
    if parsed_offset is not None and parsed_offset != inferred:
        raise ValueError(
            f"prompt offset {parsed_offset} disagrees with target offset {inferred}"
        )
    return inferred
