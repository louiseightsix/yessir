"""Experiment runner (`run_successor_cls`) and `CLS_VARIANT` descriptor for `successor`."""

import functools
from pathlib import Path
from typing import Any

from experiments.successor.config import (
    CLS_DESCRIPTION,
    ClsSupervision,
    EvalSplit,
    SuccessorClsConfig,
)
from experiments.successor.train_and_evaluate import train_and_evaluate
from experiments.successor.variants.cls.dataset import SuccessorClsDataset
from experiments.successor.variants.cls.evaluation import (
    evaluate_cls,
    evaluate_output_corruption_cls,
)
from yessir.experiment import ExperimentVariant
from yessir.heads import HeadType
from yessir.vocab import VOCAB_SIZE


def run_successor_cls(
    config: SuccessorClsConfig,
    out_dir: Path | None = None,
    *,
    device: str | None = None,
    dtype: str | None = None,
) -> dict[str, Any]:
    """Train and evaluate the `cls` variant of `successor` according to `config`."""
    train_dataset = SuccessorClsDataset(
        alphabet_sizes=config.training_alphabet_sizes,
        offsets=config.parsed_offsets,
        include_offset=config.include_offset,
        x_length=config.x_length,
        symbols=config.symbol_pool,
        resample_alphabet=config.resample_alphabet,
        supervision=config.supervision,
        embedding_mode=config.embedding_mode,
        output_corruption_rate=config.output_corruption_rate,
        output_corruption_type=config.output_corruption_type,
        seed=config.seed,
    )

    def _build_eval_dataset(split: EvalSplit) -> SuccessorClsDataset:
        return SuccessorClsDataset(
            alphabet_sizes=split.alphabet_sizes,
            offsets=split.offsets,
            include_offset=config.include_offset,
            x_length=config.x_length,
            symbols=config.symbol_pool,
            resample_alphabet=config.resample_alphabet,
            supervision=ClsSupervision.SINGLE_PASS,
            embedding_mode=config.embedding_mode,
            seed=split.seed,
        )

    return train_and_evaluate(
        variant_name="cls",
        config=config,
        out_dir=out_dir,
        head_type=HeadType.PARALLEL_CLASSIFICATION,
        num_classes=(VOCAB_SIZE, VOCAB_SIZE),
        train_dataset=train_dataset,
        build_eval_dataset=_build_eval_dataset,
        evaluate_fn=evaluate_cls,
        evaluate_corruption_fn=functools.partial(
            evaluate_output_corruption_cls,
            embedding_mode=config.embedding_mode,
        ),
        device=device,
        dtype=dtype,
    )


CLS_VARIANT = ExperimentVariant(
    name="cls",
    description=CLS_DESCRIPTION,
    config_cls=SuccessorClsConfig,
    run=run_successor_cls,
)
