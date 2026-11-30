"""Top-level `Experiment` descriptor (`SUCCESSOR_EXPERIMENT`) and CLI entry point for `successor`."""

from collections.abc import Sequence

from experiments.successor.config import SUCCESSOR_DESCRIPTION
from experiments.successor.variants.ar.run import AR_VARIANT
from experiments.successor.variants.cls.run import CLS_VARIANT
from yessir.experiment import Experiment, run_experiment_cli

SUCCESSOR_EXPERIMENT = Experiment(
    name="successor",
    description=SUCCESSOR_DESCRIPTION,
    variants=(CLS_VARIANT, AR_VARIANT),
)


def main(argv: Sequence[str] | None = None) -> None:
    """Run `successor` from the command line."""
    run_experiment_cli(SUCCESSOR_EXPERIMENT, argv)


if __name__ == "__main__":
    main()
