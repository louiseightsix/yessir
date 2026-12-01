"""Experiment runner (`run_successor_ar`) and `AR_VARIANT` descriptor for `successor`."""

from pathlib import Path
from typing import Any

from experiments.successor.config import (
    AR_DESCRIPTION,
    EvalSplit,
    SuccessorArConfig,
)
from experiments.successor.train_and_evaluate import train_and_evaluate
from experiments.successor.variants.ar.dataset import SuccessorArDataset
from experiments.successor.variants.ar.evaluation import (
    evaluate_ar,
    evaluate_output_corruption_ar,
)
from yessir.experiment import ExperimentVariant
from yessir.heads import HeadType


def run_successor_ar(
    config: SuccessorArConfig,
    out_dir: Path | None = None,
    *,
    device: str | None = None,
    dtype: str | None = None,
) -> dict[str, Any]:
    """Train and evaluate the pure-LM `ar` variant of `successor` according to `config`."""
    train_dataset = SuccessorArDataset(
        alphabet_sizes=config.training_alphabet_sizes,
        offsets=config.parsed_offsets,
        include_offset=config.include_offset,
        x_length=config.x_length,
        symbols=config.symbol_pool,
        resample_alphabet=config.resample_alphabet,
        output_corruption_rate=config.output_corruption_rate,
        output_corruption_type=config.output_corruption_type,
        seed=config.seed,
    )

    def _build_eval_dataset(split: EvalSplit) -> SuccessorArDataset:
        return SuccessorArDataset(
            alphabet_sizes=split.alphabet_sizes,
            offsets=split.offsets,
            include_offset=config.include_offset,
            x_length=config.x_length,
            symbols=config.symbol_pool,
            resample_alphabet=config.resample_alphabet,
            seed=split.seed,
        )

    return train_and_evaluate(
        variant_name="ar",
        config=config,
        out_dir=out_dir,
        head_type=HeadType.SUBSPACE_LM,
        train_dataset=train_dataset,
        build_eval_dataset=_build_eval_dataset,
        evaluate_fn=evaluate_ar,
        evaluate_corruption_fn=evaluate_output_corruption_ar,
        device=device,
        dtype=dtype,
    )


AR_VARIANT = ExperimentVariant(
    name="ar",
    description=AR_DESCRIPTION,
    config_cls=SuccessorArConfig,
    run=run_successor_ar,
)
