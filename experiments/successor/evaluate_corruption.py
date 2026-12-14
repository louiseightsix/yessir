"""Post-hoc output-corruption probing (`load_successor_model_from_run_dir`, `probe_run_dir`, CLI) for saved `successor` checkpoints."""

import argparse
import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from experiments.successor.config import (
    SuccessorArConfig,
    SuccessorClsConfig,
    SuccessorConfig,
)
from experiments.successor.evaluation import OutputCorruptionEvalMetrics
from experiments.successor.inputs import (
    OutputCorruptionType,
    iter_problems,
    parse_corrupt_positions_csv,
    parse_corruption_types_csv,
)
from experiments.successor.variants.ar.evaluation import evaluate_output_corruption_ar
from experiments.successor.variants.cls.evaluation import evaluate_output_corruption_cls
from yessir.heads import HeadType
from yessir.metrics import json_safe
from yessir.model import Transformer
from yessir.training import resolve_device, resolve_dtype
from yessir.vocab import VOCAB_SIZE


def load_successor_model_from_run_dir(
    run_dir: Path,
    *,
    device: str | torch.device | None = None,
) -> tuple[Transformer, SuccessorConfig, str]:
    """Reconstruct a trained `successor` `Transformer` and `SuccessorConfig` from `run_dir` (`config.json` + `model.pt`)."""
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing run config: {config_path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"expected JSON object in {config_path}")
    if raw.get("experiment") != "successor":
        raise ValueError(
            f"expected experiment='successor' in {config_path}, got {raw.get('experiment')!r}"
        )
    variant = raw.get("variant")
    if variant not in ("ar", "cls"):
        raise ValueError(
            f"expected variant in {{'ar', 'cls'}} in {config_path}, got {variant!r}"
        )
    cfg_dict = raw.get("config")
    if not isinstance(cfg_dict, dict):
        raise TypeError(f"missing 'config' dictionary in {config_path}")

    config: SuccessorConfig
    if variant == "ar":
        config = SuccessorArConfig.from_dict(cfg_dict)
        head_type = HeadType.SUBSPACE_LM
        num_classes: tuple[int, ...] | None = None
    else:
        config = SuccessorClsConfig.from_dict(cfg_dict)
        head_type = HeadType.PARALLEL_CLASSIFICATION
        num_classes = (VOCAB_SIZE, VOCAB_SIZE)

    checkpoint_path = run_dir / "model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"missing model checkpoint: {checkpoint_path} "
            "(re-run training with --save-checkpoint to save weights)"
        )

    resolved_device = resolve_device(device)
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
    state_dict = torch.load(
        checkpoint_path, map_location=resolved_device, weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model, config, variant


def probe_run_dir(
    run_dir: Path,
    *,
    corruption_types: Sequence[OutputCorruptionType],
    step_k: int | None = None,
    corrupt_positions: Sequence[int] | None = None,
    num_corrupt_positions: int | None = None,
    num_problems: int | None = None,
    batch_size: int | None = None,
    seed: int | str | None = None,
    device: str | torch.device | None = None,
    dtype: str | torch.dtype | None = None,
) -> dict[str, Any]:
    """Load `run_dir` (`config.json` + `model.pt`) and probe each corruption type on `id` problems."""
    if not corruption_types:
        raise ValueError("corruption_types must contain at least 1 corruption type")
    if corrupt_positions is not None and num_corrupt_positions is not None:
        raise ValueError(
            "specify at most one of corrupt_positions or num_corrupt_positions"
        )
    if corrupt_positions is None and num_corrupt_positions is None:
        corrupt_positions = (0,)

    model, config, variant = load_successor_model_from_run_dir(run_dir, device=device)
    resolved_step_k = config.x_length - 1 if step_k is None else step_k
    resolved_num_problems = (
        config.num_eval_problems if num_problems is None else num_problems
    )
    if resolved_num_problems < 1:
        raise ValueError(f"num_problems must be >= 1, got {resolved_num_problems}")
    resolved_batch_size = config.eval_batch_size if batch_size is None else batch_size
    resolved_seed: int | str = config.eval_seed if seed is None else seed
    resolved_dtype = resolve_dtype(model.device, dtype)

    id_split = config.eval_splits()[0]
    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_sizes=id_split.alphabet_sizes,
                offsets=id_split.offsets,
                x_length=config.x_length,
                symbol_pool=tuple(config.symbol_pool),
                seed=resolved_seed,
                resample_alphabet=config.resample_alphabet,
            ),
            resolved_num_problems,
        )
    )

    results: dict[str, dict[str, float | None]] = {}
    for ctype in corruption_types:
        kind = OutputCorruptionType(ctype)
        probe_seed = f"{resolved_seed}:eval:corrupt:{kind.value}"
        metrics: OutputCorruptionEvalMetrics
        if variant == "ar":
            metrics = evaluate_output_corruption_ar(
                model,
                problems,
                step_k=resolved_step_k,
                corrupt_positions=corrupt_positions,
                num_corrupt_positions=num_corrupt_positions,
                corruption_type=kind,
                include_offset=config.include_offset,
                symbol_pool=config.symbol_pool,
                num_problems=resolved_num_problems,
                batch_size=resolved_batch_size,
                seed=probe_seed,
                dtype=resolved_dtype,
            )
        else:
            assert isinstance(config, SuccessorClsConfig)
            metrics = evaluate_output_corruption_cls(
                model,
                problems,
                step_k=resolved_step_k,
                corrupt_positions=corrupt_positions,
                num_corrupt_positions=num_corrupt_positions,
                corruption_type=kind,
                include_offset=config.include_offset,
                embedding_mode=config.embedding_mode,
                symbol_pool=config.symbol_pool,
                num_problems=resolved_num_problems,
                batch_size=resolved_batch_size,
                seed=probe_seed,
                dtype=resolved_dtype,
            )
        results[kind.value] = metrics.to_dict()

    return {
        "run_dir": str(run_dir),
        "variant": variant,
        "step_k": resolved_step_k,
        "num_problems": resolved_num_problems,
        "corrupt_positions": (
            list(corrupt_positions) if corrupt_positions is not None else None
        ),
        "num_corrupt_positions": num_corrupt_positions,
        "results": results,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.successor.evaluate_corruption",
        description="Run forced-prefix output-corruption probes on a saved successor checkpoint.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Path to a saved successor run directory containing config.json and model.pt",
    )
    parser.add_argument(
        "--types",
        type=str,
        default="wrong_in_alphabet,out_of_alphabet,sep",
        help="Comma-separated corruption types: wrong_in_alphabet, out_of_alphabet, sep",
    )
    pos_group = parser.add_mutually_exclusive_group()
    pos_group.add_argument(
        "--positions",
        type=str,
        default=None,
        help="Comma-separated prefix positions in 0..step_k-1 (or empty string '' for clean baseline; default: '0')",
    )
    pos_group.add_argument(
        "--count",
        type=int,
        default=None,
        help="Number of randomly sampled distinct corrupted positions m in 1..step_k",
    )
    parser.add_argument(
        "--step-k",
        type=int,
        default=None,
        help="Target output step k in 1..x_length-1 (default: x_length - 1)",
    )
    parser.add_argument(
        "--num-problems",
        type=int,
        default=None,
        help="Number of id problems to probe (default: config.num_eval_problems)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Evaluation batch size (default: config.eval_batch_size)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Problem stream seed (default: config.eval_seed)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cpu, mps, cuda (default: auto)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Compute dtype: auto, float32, bfloat16 (default: auto)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path to write JSON probe results to",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entry point for post-hoc output-corruption probing of a saved `successor` run."""
    args = _build_parser().parse_args(argv)
    corruption_types = parse_corruption_types_csv(args.types, field_name="--types")

    corrupt_positions: tuple[int, ...] | None = None
    if args.positions is not None:
        if args.positions.strip() == "":
            corrupt_positions = ()
        else:
            corrupt_positions = parse_corrupt_positions_csv(
                args.positions, field_name="--positions"
            )

    payload = probe_run_dir(
        args.run_dir,
        corruption_types=corruption_types,
        step_k=args.step_k,
        corrupt_positions=corrupt_positions,
        num_corrupt_positions=args.count,
        num_problems=args.num_problems,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
    )
    rendered = json.dumps(json_safe(payload), indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="", flush=True)
    return payload


if __name__ == "__main__":
    main()
