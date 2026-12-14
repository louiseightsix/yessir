"""Shared training, periodic/final multi-split evaluation, and artefact-recording loop (`train_and_evaluate`) for `successor` variants."""

import itertools
import json
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from experiments.successor.config import EvalSplit, SuccessorConfig
from experiments.successor.evaluation import EvalMetrics, OutputCorruptionEvalMetrics
from experiments.successor.inputs import iter_problems
from yessir.artefacts import write_config_json, write_eval_json
from yessir.dataset import LabelledExample
from yessir.heads import HeadType
from yessir.metrics import MetricsLogger, json_safe
from yessir.model import Transformer
from yessir.training import (
    build_lr_scheduler,
    build_optimizer,
    dtype_name,
    resolve_device,
    resolve_dtype,
    seed_everything,
    train,
)


def write_eval_splits_json(
    out_dir: Path,
    eval_splits: dict[str, dict[str, float | None]],
) -> Path:
    """Write the full `EvalMetrics` diagnostic breakdown per split to `out_dir / 'eval_splits.json'`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "eval_splits.json"
    path.write_text(
        json.dumps(json_safe(eval_splits), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def write_eval_corruption_json(
    out_dir: Path,
    eval_corruption: dict[str, Any],
) -> Path:
    """Write final output-corruption probe results to `out_dir / 'eval_corruption.json'`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "eval_corruption.json"
    path.write_text(
        json.dumps(json_safe(eval_corruption), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


class _SlicedEvalDataset:
    """Re-iterable evaluation stream drawing a fixed quota of problems per sub-split."""

    def __init__(
        self,
        sub_datasets: Sequence[Iterable[LabelledExample]],
        *,
        problems_per_slice: int,
    ) -> None:
        self._sub_datasets = tuple(sub_datasets)
        self._problems_per_slice = problems_per_slice

    def __iter__(self) -> Iterator[LabelledExample]:
        for sub_dataset in self._sub_datasets:
            yield from itertools.islice(iter(sub_dataset), self._problems_per_slice)


def _prepare_eval_split(
    split: EvalSplit,
    *,
    build_eval_dataset: Callable[[EvalSplit], Iterable[LabelledExample]],
    num_eval_problems: int,
) -> tuple[Iterable[LabelledExample], int]:
    """Build the re-iterable dataset and total problem count for one `EvalSplit`.

    Unsliced splits (`id`) draw `num_eval_problems` from `split`. Sliced OOD
    splits (`slice_by == 'alphabet_size'` or `'offset'`) allocate exactly
    `num_eval_problems` to each OOD value using a deterministic domain-separated
    seed (`f"{split.seed}:b{b}"` or `f"{split.seed}:n{n}"`), so every per-value
    slice is balanced and guaranteed non-empty while the parent split remains
    their exact micro-average.
    """
    if split.slice_by == "alphabet_size":
        sub_splits = [
            replace(
                split,
                alphabet_sizes=(b,),
                seed=f"{split.seed}:b{b}",
                slice_by=None,
            )
            for b in split.alphabet_sizes
        ]
        sub_datasets = [build_eval_dataset(sub_split) for sub_split in sub_splits]
        return (
            _SlicedEvalDataset(sub_datasets, problems_per_slice=num_eval_problems),
            len(sub_splits) * num_eval_problems,
        )
    if split.slice_by == "offset" and isinstance(split.offsets, tuple):
        sub_splits = [
            replace(
                split,
                offsets=(n,),
                seed=f"{split.seed}:n{n}",
                slice_by=None,
            )
            for n in split.offsets
        ]
        sub_datasets = [build_eval_dataset(sub_split) for sub_split in sub_splits]
        return (
            _SlicedEvalDataset(sub_datasets, problems_per_slice=num_eval_problems),
            len(sub_splits) * num_eval_problems,
        )
    return build_eval_dataset(split), num_eval_problems


def train_and_evaluate(
    *,
    variant_name: str,
    config: SuccessorConfig,
    out_dir: Path | None,
    head_type: HeadType,
    num_classes: Sequence[int] | None = None,
    train_dataset: Iterable[LabelledExample],
    build_eval_dataset: Callable[[EvalSplit], Iterable[LabelledExample]],
    evaluate_fn: Callable[..., EvalMetrics],
    evaluate_corruption_fn: Callable[..., OutputCorruptionEvalMetrics] | None = None,
    device: str | torch.device | None = None,
    dtype: str | torch.dtype | None = None,
) -> dict[str, Any]:
    """Run training, periodic/final evaluation across `config.eval_splits()`, and artefact logging for one `successor` variant."""
    resolved_device = resolve_device(device)
    resolved_dtype = resolve_dtype(resolved_device, dtype)
    resolved_dtype_name = dtype_name(resolved_dtype)
    tag = f"[successor:{variant_name}]"
    dest = str(out_dir) if out_dir is not None else "no-save"
    interval = config.effective_eval_every
    eval_every_str = str(interval) if interval is not None else "final"
    b_str = (
        config.alphabet_sizes
        if config.alphabet_sizes is not None
        else str(config.alphabet_size)
    )
    rope_str = ", rope=True" if config.use_rope else ""
    print(
        f"{tag} Starting run: B={b_str}, L={config.x_length}, "
        f"mode={config.embedding_mode_label}, layers={config.n_layers}, heads={config.n_heads}, "
        f"d_model={config.d_model}{rope_str}, max_steps={config.max_steps}, eval_every={eval_every_str}, "
        f"batch_size={config.batch_size}, accum={config.grad_accum_steps}, lr={config.lr}, "
        f"wd={config.weight_decay}, warmup={config.warmup_steps}, seed={config.seed}, "
        f"device={resolved_device}, dtype={resolved_dtype_name} -> {dest}",
        flush=True,
    )

    train_logger: MetricsLogger | None = None
    eval_logger: MetricsLogger | None = None
    if out_dir is not None:
        write_config_json(
            out_dir,
            experiment_name="successor",
            variant_name=variant_name,
            config=config,
            device=str(resolved_device),
            dtype=resolved_dtype_name,
        )
        run_start = time.monotonic()
        train_logger = MetricsLogger(out_dir / "train.jsonl", start_time=run_start)
        eval_logger = MetricsLogger(out_dir / "eval.jsonl", start_time=run_start)

    seed_everything(config.seed)

    model = Transformer(
        head_type=head_type,
        num_classes=num_classes,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        d_ff=config.d_ff,
        use_token_type=config.use_token_type,
        d_position=config.effective_d_position,
        d_scratch=config.effective_d_scratch,
        use_rope=config.use_rope,
    ).to(resolved_device)

    optimizer = build_optimizer(model, lr=config.lr, weight_decay=config.weight_decay)
    scheduler = build_lr_scheduler(
        optimizer,
        max_steps=config.max_steps,
        warmup_steps=config.warmup_steps,
        min_lr_ratio=config.min_lr_ratio,
    )
    train_stream = iter(train_dataset)
    splits = config.eval_splits()
    has_ood_splits = len(splits) > 1
    prepared_eval_splits = {
        split.name: _prepare_eval_split(
            split,
            build_eval_dataset=build_eval_dataset,
            num_eval_problems=config.num_eval_problems,
        )
        for split in splits
    }

    tokens_seen = 0

    def _make_on_step(step_offset: int) -> Callable[[int, float, int], None]:
        def _on_step(local_step: int, step_loss: float, step_tokens: int) -> None:
            nonlocal tokens_seen
            tokens_seen += step_tokens
            global_step = step_offset + local_step
            if (
                global_step == 1
                or global_step % config.log_every == 0
                or global_step == config.max_steps
            ):
                current_lr = float(optimizer.param_groups[0]["lr"])
                if train_logger is not None:
                    train_logger.log(
                        global_step,
                        {
                            "train_elapsed_sec": train_logger.active_elapsed_sec(),
                            "loss": step_loss,
                            "lr": current_lr,
                            "tokens_seen": tokens_seen,
                        },
                    )
                print(
                    f"{tag} step={global_step}/{config.max_steps} "
                    f"loss={step_loss:.4f} lr={current_lr:.2e} tokens={tokens_seen}",
                    flush=True,
                )

        return _on_step

    completed_steps = 0
    eval_results: dict[str, Any] = {}
    eval_splits_results: dict[str, dict[str, float | None]] = {}
    while completed_steps < config.max_steps:
        remaining = config.max_steps - completed_steps
        chunk_steps = remaining if interval is None else min(interval, remaining)
        train(
            model,
            train_stream,
            max_steps=chunk_steps,
            batch_size=config.batch_size,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_accum_steps=config.grad_accum_steps,
            max_grad_norm=config.max_grad_norm,
            dtype=resolved_dtype,
            on_step_tokens=_make_on_step(completed_steps),
        )
        completed_steps += chunk_steps

        with train_logger.paused() if train_logger is not None else nullcontext():
            eval_results = {}
            eval_splits_results = {}
            for split in splits:
                eval_dataset, total_problems = prepared_eval_splits[split.name]
                per_size: dict[int, EvalMetrics] | None = (
                    {} if split.slice_by == "alphabet_size" else None
                )
                per_offset: dict[int, EvalMetrics] | None = (
                    {} if split.slice_by == "offset" else None
                )
                metrics = evaluate_fn(
                    model,
                    eval_dataset,
                    num_problems=total_problems,
                    batch_size=config.eval_batch_size,
                    per_alphabet_size_metrics=per_size,
                    per_offset_metrics=per_offset,
                    dtype=resolved_dtype,
                )
                eval_results[f"{split.prefix}exact_match"] = metrics.exact_match
                eval_results[f"{split.prefix}step_accuracy"] = metrics.step_accuracy
                eval_results[f"{split.prefix}halt_accuracy"] = metrics.halt_accuracy
                eval_results[f"{split.prefix}wrap_around_accuracy"] = (
                    metrics.wrap_around_accuracy
                )
                eval_splits_results[split.name] = metrics.to_dict()

                if per_size is not None:
                    for b in split.alphabet_sizes:
                        if b in per_size:
                            eval_splits_results[f"{split.name}_b{b}"] = per_size[
                                b
                            ].to_dict()
                if per_offset is not None and isinstance(split.offsets, tuple):
                    for n in split.offsets:
                        if n in per_offset:
                            eval_splits_results[f"{split.name}_n{n}"] = per_offset[
                                n
                            ].to_dict()

                split_label = f"eval[{split.name}]" if has_ood_splits else "eval"
                problems_desc = (
                    f"{total_problems} problems, {config.num_eval_problems}/slice"
                    if total_problems != config.num_eval_problems
                    else f"{total_problems} problems"
                )
                wrap_str = (
                    f"{metrics.wrap_around_accuracy:.2%}"
                    if metrics.wrap_around_accuracy is not None
                    else "n/a"
                )
                print(
                    f"{tag} {split_label} ({problems_desc}): "
                    f"step={completed_steps}/{config.max_steps} "
                    f"exact_match={metrics.exact_match:.2%} "
                    f"step_acc={metrics.step_accuracy:.2%} "
                    f"halt_acc={metrics.halt_accuracy:.2%} "
                    f"wrap_acc={wrap_str}",
                    flush=True,
                )

            if eval_logger is not None:
                eval_record: dict[str, Any] = {
                    **eval_results,
                    "splits": eval_splits_results,
                }
                if train_logger is not None:
                    eval_record = {
                        "train_elapsed_sec": train_logger.active_elapsed_sec(),
                        **eval_record,
                    }
                eval_logger.log(completed_steps, eval_record)

    eval_corruption_payload: dict[str, Any] | None = None
    corruption_types = config.parsed_eval_output_corruption_types
    if corruption_types:
        with train_logger.paused() if train_logger is not None else nullcontext():
            if evaluate_corruption_fn is None:
                raise ValueError(
                    "evaluate_corruption_fn must be provided when eval_output_corruption_types is set"
                )
            id_split = splits[0]
            step_k = config.x_length - 1
            corrupt_positions = config.parsed_eval_output_corruption_positions
            num_corrupt_positions = config.eval_output_corruption_count
            id_problems = list(
                itertools.islice(
                    iter_problems(
                        alphabet_sizes=id_split.alphabet_sizes,
                        offsets=id_split.offsets,
                        x_length=config.x_length,
                        symbol_pool=tuple(config.symbol_pool),
                        seed=id_split.seed,
                        resample_alphabet=config.resample_alphabet,
                    ),
                    config.num_eval_problems,
                )
            )
            probe_desc = (
                f"positions={list(corrupt_positions)}"
                if corrupt_positions is not None
                else f"count={num_corrupt_positions}"
            )
            corruption_results: dict[str, dict[str, float | None]] = {}
            for ctype in corruption_types:
                probe_metrics = evaluate_corruption_fn(
                    model,
                    id_problems,
                    step_k=step_k,
                    corrupt_positions=corrupt_positions,
                    num_corrupt_positions=num_corrupt_positions,
                    corruption_type=ctype,
                    include_offset=config.include_offset,
                    symbol_pool=config.symbol_pool,
                    num_problems=config.num_eval_problems,
                    batch_size=config.eval_batch_size,
                    seed=f"{config.eval_seed}:eval:corrupt:{ctype.value}",
                    dtype=resolved_dtype,
                )
                corruption_results[ctype.value] = probe_metrics.to_dict()
                flag_str = (
                    f" flag_acc={probe_metrics.flag_accuracy:.2%}"
                    if probe_metrics.flag_accuracy is not None
                    else ""
                )
                print(
                    f"{tag} eval_corruption[{ctype.value}] "
                    f"(step_k={step_k}, {probe_desc}, {config.num_eval_problems} problems): "
                    f"step_acc={probe_metrics.step_accuracy:.2%}{flag_str}",
                    flush=True,
                )
            eval_corruption_payload = {
                "step_k": step_k,
                "num_problems": config.num_eval_problems,
                "corrupt_positions": (
                    list(corrupt_positions) if corrupt_positions is not None else None
                ),
                "num_corrupt_positions": num_corrupt_positions,
                "results": corruption_results,
            }

    if out_dir is not None:
        write_eval_json(out_dir, eval_results)
        write_eval_splits_json(out_dir, eval_splits_results)
        if eval_corruption_payload is not None:
            write_eval_corruption_json(out_dir, eval_corruption_payload)
        if config.save_checkpoint:
            torch.save(model.state_dict(), out_dir / "model.pt")
        print(f"{tag} artefacts written to {out_dir}", flush=True)
    return eval_results
