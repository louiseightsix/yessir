"""CLI runner for growing and inspecting MDL structure trees.

Example:
    ./yessir.sh uv run python -m experiments.structure_discovery.cli --dataset all
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence

import torch

from experiments.structure_discovery.datasets import (
    DatasetName,
    iter_dataset,
    sample_dataset,
    sample_ood_dataset,
)
from experiments.structure_discovery.tree import (
    TreeGrowthConfig,
    format_tree_report,
    grow_mdl_tree,
)


def _select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Grow a top-down MDL structure tree with parallel fwd/bwd context encoders."
    )
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", *[d.value for d in DatasetName]],
        help="Dataset to run (default: all).",
    )
    parser.add_argument("--train-examples", type=int, default=800)
    parser.add_argument("--val-examples", type=int, default=600)
    parser.add_argument("--split-steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--max-leaves", type=int, default=16)
    parser.add_argument("--min-z-score", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    device = _select_device(args.device)
    print(f"Running structure_discovery (dual-context unified) on device={device}")

    datasets = (
        list(DatasetName) if args.dataset == "all" else [DatasetName(args.dataset)]
    )
    config = TreeGrowthConfig(
        split_steps=args.split_steps,
        batch_size=args.batch_size,
        max_depth=args.max_depth,
        max_leaves=args.max_leaves,
        min_z_score=args.min_z_score,
        seed=args.seed,
    )

    for ds in datasets:
        t0 = time.perf_counter()
        print(f"\n=== {ds.value} ===")
        train_ex = sample_dataset(ds, args.train_examples, seed=args.seed + 1)
        val_ex = sample_dataset(ds, args.val_examples, seed=args.seed + 2)
        stream = iter_dataset(ds, seed=args.seed + 10_000)
        tree = grow_mdl_tree(
            train_ex,
            val_ex,
            train_stream=stream,
            config=config,
            device=device,
            verbose=True,
        )
        print(format_tree_report(tree, val_ex, device=device, split_label="ID"))
        ood_ex = sample_ood_dataset(ds, args.val_examples, seed=args.seed + 3)
        if ood_ex is not None:
            print(format_tree_report(tree, ood_ex, device=device, split_label="OOD"))
        print(f"Elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
