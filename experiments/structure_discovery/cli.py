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
    sample_ood_splits,
)
from experiments.structure_discovery.tree import (
    TreeGrowthConfig,
    format_tree_report,
    grow_mdl_tree,
    save_tree,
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
    parser.add_argument(
        "--use-ssmax",
        action="store_true",
        help="Enable learned per-head Scalable Softmax (s * log(n)) in the splitter encoders.",
    )
    parser.add_argument(
        "--variable-lengths",
        action="store_true",
        help="Vary bag sizes (`3,4,6`) and successor `x_length` (`4,6,8,10`) during training to separate fixed-length memorisation from extrapolation.",
    )
    parser.add_argument(
        "--save-tree",
        default=None,
        help="Optional path to save the grown MDLStructureTree checkpoint (requires a single --dataset).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    if args.save_tree is not None and args.dataset == "all":
        parser.error("--save-tree requires a single --dataset (not 'all')")

    device = _select_device(args.device)
    mode_tag = "variable-lengths" if args.variable_lengths else "default"
    print(
        f"Running structure_discovery (dual-context unified, {mode_tag}) on device={device}"
    )

    datasets = (
        list(DatasetName) if args.dataset == "all" else [DatasetName(args.dataset)]
    )
    config = TreeGrowthConfig(
        use_ssmax=args.use_ssmax,
        split_steps=args.split_steps,
        batch_size=args.batch_size,
        max_depth=args.max_depth,
        max_leaves=args.max_leaves,
        min_z_score=args.min_z_score,
        seed=args.seed,
    )

    for ds in datasets:
        t0 = time.perf_counter()
        print(f"\n=== {ds.value} ({mode_tag}) ===")
        train_ex = sample_dataset(
            ds,
            args.train_examples,
            seed=args.seed + 1,
            variable_lengths=args.variable_lengths,
        )
        val_ex = sample_dataset(
            ds,
            args.val_examples,
            seed=args.seed + 2,
            variable_lengths=args.variable_lengths,
        )
        stream = iter_dataset(
            ds, seed=args.seed + 10_000, variable_lengths=args.variable_lengths
        )
        tree = grow_mdl_tree(
            train_ex,
            val_ex,
            train_stream=stream,
            config=config,
            device=device,
            verbose=True,
        )
        print(format_tree_report(tree, val_ex, device=device, split_label="ID"))
        ood_splits = sample_ood_splits(
            ds,
            args.val_examples,
            seed=args.seed + 3,
            variable_lengths=args.variable_lengths,
        )
        for split_label, ood_ex in ood_splits.items():
            print(
                format_tree_report(tree, ood_ex, device=device, split_label=split_label)
            )
        if args.save_tree is not None:
            saved_path = save_tree(tree, args.save_tree)
            print(f"Saved tree checkpoint to {saved_path}")
        print(f"Elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
