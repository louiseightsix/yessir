"""Free-running rollout evaluation (`evaluate_ar`) and forced-prefix output-corruption probe (`evaluate_output_corruption_ar`) for the `ar` variant of `successor`."""

import itertools
import random
from collections.abc import Iterable, Sequence

import torch

from experiments.successor.evaluation import (
    EvalMetrics,
    MetricAccumulator,
    OutputCorruptionEvalMetrics,
    parse_prompt_prefix,
    resolve_problem_offset,
)
from experiments.successor.inputs import (
    EmbeddingMode,
    OutputCorruptionType,
    SuccessorProblem,
    build_example,
    corrupt_output_tokens,
)
from experiments.successor.reference import reference_step
from yessir.alphabet import SymbolSet, create_alphabet
from yessir.batch import collate, collate_left_padded
from yessir.dataset import IGNORE_INDEX, LabelledExample
from yessir.example import Example
from yessir.model import Transformer
from yessir.special_tokens import SpecialToken
from yessir.training import autocast_context
from yessir.vocab import TokenSequence


def _validate_ar_item(item: LabelledExample) -> list[int]:
    """Validate an `ar` per-position `LabelledExample` and return its `L + 1` target tokens."""
    if len(item.labels) != len(item.example):
        raise ValueError(
            f"expected per-position labels ({len(item.example)}), got {len(item.labels)}"
        )
    target_tokens: list[int] = []
    seen_supervised = False
    for pos, tok in enumerate(item.labels):
        if isinstance(tok, bool) or not isinstance(tok, int):
            raise TypeError(
                f"expected integer per-position labels for ar evaluation, got {tok!r} at position {pos}"
            )
        if tok != IGNORE_INDEX:
            seen_supervised = True
            target_tokens.append(tok)
        elif seen_supervised:
            raise ValueError(
                "expected non-ignored AR labels to form a contiguous suffix"
            )
    if len(target_tokens) < 2:
        raise ValueError(
            f"expected non-ignored AR target length >= 2 (L >= 1 symbols + EOS), got {len(target_tokens)}"
        )
    if target_tokens[-1] != SpecialToken.EOS:
        raise ValueError(
            f"expected final AR target token to be EOS ({int(SpecialToken.EOS)}), "
            f"got {target_tokens[-1]!r}"
        )
    for k, tok in enumerate(target_tokens[:-1]):
        if tok == SpecialToken.EOS:
            raise ValueError(f"unexpected EOS at non-final target step k={k}")
    return target_tokens


def _slice_prefix_example(example: Example, prefix_len: int) -> Example:
    """Slice `example` down to its `[BOS] alphabet [SEP] x [SEP]` pure `input_ids` prompt prefix."""
    return Example(input_ids=example.input_ids[:prefix_len])


def _extend_prefix_example(prefix: Example, emitted_symbols: Sequence[int]) -> Example:
    """Append `emitted_symbols` directly to `prefix.input_ids`."""
    if not emitted_symbols:
        return prefix
    return Example(input_ids=prefix.input_ids + tuple(emitted_symbols))


@torch.no_grad()
def _rollout_ar_chunk(
    model: Transformer,
    prefixes_chunk: Sequence[Example],
    max_tokens_chunk: Sequence[int],
    *,
    device: torch.device,
) -> list[list[int]]:
    """Run batched pure-LM (`input_ids`-only) `ar` rollout on `prefixes_chunk` using `KVCache`."""
    eos = int(SpecialToken.EOS)
    pad = int(SpecialToken.PAD)
    chunk_size = len(prefixes_chunk)
    emitted: list[list[int]] = [[] for _ in range(chunk_size)]
    done: list[bool] = [False] * chunk_size

    if isinstance(model, Transformer):
        prefill = collate_left_padded(prefixes_chunk).to(device)
        kv_cache = model.init_kv_cache(
            int(prefill.input_ids.size(1)) + max(max_tokens_chunk)
        )
        logits = model(
            prefill.input_ids,
            key_padding_mask=prefill.key_padding_mask,
            kv_cache=kv_cache,
        )
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
            raise ValueError("evaluate_ar requires a Transformer with SubspaceLMHead")

        next_tokens = logits[:, -1, :].argmax(dim=-1).tolist()
        for b_idx, tok in enumerate(next_tokens):
            emitted[b_idx].append(tok)
            if tok == eos or len(emitted[b_idx]) >= max_tokens_chunk[b_idx]:
                done[b_idx] = True

        while not all(done):
            step_ids = torch.tensor(
                [
                    [pad if done[b_idx] else emitted[b_idx][-1]]
                    for b_idx in range(chunk_size)
                ],
                dtype=torch.long,
                device=device,
            )
            logits = model(step_ids, kv_cache=kv_cache)
            assert isinstance(logits, torch.Tensor)
            next_tokens = logits[:, -1, :].argmax(dim=-1).tolist()
            for b_idx, tok in enumerate(next_tokens):
                if not done[b_idx]:
                    emitted[b_idx].append(tok)
                    if tok == eos or len(emitted[b_idx]) >= max_tokens_chunk[b_idx]:
                        done[b_idx] = True
        return emitted

    while not all(done):
        active = [b_idx for b_idx, is_done in enumerate(done) if not is_done]
        step_examples = [
            _extend_prefix_example(prefixes_chunk[b_idx], emitted[b_idx])
            for b_idx in active
        ]
        batch = collate(step_examples).to(device)
        logits = model(batch.input_ids, batch.lengths)
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
            raise ValueError("evaluate_ar requires a Transformer with SubspaceLMHead")
        row_indices = torch.arange(len(active), device=device)
        next_tokens = logits[row_indices, batch.lengths - 1].argmax(dim=-1).tolist()
        for b_idx, tok in zip(active, next_tokens, strict=True):
            emitted[b_idx].append(tok)
            if tok == eos or len(emitted[b_idx]) >= max_tokens_chunk[b_idx]:
                done[b_idx] = True
    return emitted


@torch.no_grad()
def evaluate_ar(
    model: Transformer,
    dataset: Iterable[LabelledExample],
    *,
    num_problems: int,
    batch_size: int = 64,
    per_alphabet_size_metrics: dict[int, EvalMetrics] | None = None,
    per_offset_metrics: dict[int, EvalMetrics] | None = None,
    dtype: str | torch.dtype | None = None,
) -> EvalMetrics:
    """Evaluate `model` via batched KV-cached free-running rollout on `num_problems` `ar` problems.

    Starting from each problem's prompt prefix (`[BOS] alphabet [SEP] [s_n [SEP]] x [SEP]`),
    generates up to `L + 1` tokens autoregressively (`KVCache`-accelerated) and stops per
    problem as soon as `SpecialToken.EOS` is emitted (`experiments/successor/spec/variants/ar.md`
    §3–§4), matching `greedy_generate_ar`.
    """
    if num_problems < 1:
        raise ValueError(f"num_problems must be >= 1, got {num_problems}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    device = model.device
    amp_ctx = autocast_context(device, dtype)

    items = list(itertools.islice(dataset, num_problems))
    if len(items) < num_problems:
        raise ValueError(
            f"dataset exhausted early: needed {num_problems} problems, got {len(items)}"
        )

    eos = int(SpecialToken.EOS)
    targets_per_problem: list[list[int]] = []
    prefixes: list[Example] = []
    problems_meta: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []
    max_tokens_all: list[int] = []
    for item in items:
        targets = _validate_ar_item(item)
        n_steps = len(targets) - 1
        prefix_len = len(item.example) - n_steps
        prefix = _slice_prefix_example(item.example, prefix_len)
        alphabet, x, parsed_offset = parse_prompt_prefix(prefix.input_ids)
        if n_steps != len(x):
            raise ValueError(
                f"expected {len(x)} AR symbol targets matching len(x), got {n_steps}"
            )
        offset = resolve_problem_offset(alphabet, x, targets[0], parsed_offset)
        targets_per_problem.append(targets)
        prefixes.append(prefix)
        problems_meta.append((alphabet, x, offset))
        max_tokens_all.append(len(targets))

    model.eval()
    overall = MetricAccumulator()
    by_size: dict[int, MetricAccumulator] = {}
    by_offset: dict[int, MetricAccumulator] = {}

    with amp_ctx:
        for start in range(0, num_problems, batch_size):
            emitted_chunk = _rollout_ar_chunk(
                model,
                prefixes[start : start + batch_size],
                max_tokens_all[start : start + batch_size],
                device=device,
            )
            targets_chunk = targets_per_problem[start : start + batch_size]
            meta_chunk = problems_meta[start : start + batch_size]

            for emitted, targets, (alphabet, x, offset) in zip(
                emitted_chunk, targets_chunk, meta_chunk, strict=True
            ):
                n_steps = len(targets) - 1
                base = len(alphabet)
                rank_by_symbol = {sym: idx for idx, sym in enumerate(alphabet)}
                symbol_preds = (
                    emitted[:-1]
                    if (emitted and emitted[-1] == eos)
                    else emitted[:n_steps]
                )
                step_ok = 0
                wrap_steps = 0
                wrap_ok = 0
                for k in range(n_steps):
                    is_wrap = rank_by_symbol[x[k]] + offset >= base
                    if is_wrap:
                        wrap_steps += 1
                    if k < len(symbol_preds) and symbol_preds[k] == targets[k]:
                        step_ok += 1
                        if is_wrap:
                            wrap_ok += 1

                halt_ok = (len(emitted) == n_steps + 1) and (emitted[-1] == eos)
                exact_match = emitted == targets
                overall.record(
                    exact_match=exact_match,
                    n_steps=n_steps,
                    step_ok=step_ok,
                    halt_ok=halt_ok,
                    wrap_steps=wrap_steps,
                    wrap_ok=wrap_ok,
                )
                if per_alphabet_size_metrics is not None:
                    by_size.setdefault(base, MetricAccumulator()).record(
                        exact_match=exact_match,
                        n_steps=n_steps,
                        step_ok=step_ok,
                        halt_ok=halt_ok,
                        wrap_steps=wrap_steps,
                        wrap_ok=wrap_ok,
                    )
                if per_offset_metrics is not None:
                    by_offset.setdefault(offset, MetricAccumulator()).record(
                        exact_match=exact_match,
                        n_steps=n_steps,
                        step_ok=step_ok,
                        halt_ok=halt_ok,
                        wrap_steps=wrap_steps,
                        wrap_ok=wrap_ok,
                    )

    if per_alphabet_size_metrics is not None:
        per_alphabet_size_metrics.clear()
        for size, acc in by_size.items():
            per_alphabet_size_metrics[size] = acc.to_metrics()
    if per_offset_metrics is not None:
        per_offset_metrics.clear()
        for off, acc in by_offset.items():
            per_offset_metrics[off] = acc.to_metrics()

    return overall.to_metrics()


@torch.no_grad()
def evaluate_output_corruption_ar(
    model: Transformer,
    problems: Iterable[SuccessorProblem],
    *,
    step_k: int,
    corrupt_positions: Sequence[int] | None = None,
    num_corrupt_positions: int | None = None,
    corruption_type: OutputCorruptionType = OutputCorruptionType.WRONG_IN_ALPHABET,
    include_offset: bool,
    symbol_pool: TokenSequence = SymbolSet.ALL,
    num_problems: int,
    batch_size: int = 64,
    seed: int | str = 0,
    dtype: str | torch.dtype | None = None,
) -> OutputCorruptionEvalMetrics:
    """Probe step-`k` (`1 <= k < L`) accuracy on a forced output prefix with selected positions corrupted.

    Constructs the clean forced prefix `output = (o_0, ..., o_{k-1})` for each problem,
    mutates `input_ids` at either fixed `corrupt_positions` (`< step_k`) or a per-problem
    random subset of size `num_corrupt_positions` (`1 <= m <= step_k`) according to
    `corruption_type`, and scores step-`k` accuracy directly at query index `P - 1 + k`
    without premature halting (`experiments/successor/spec/task.md` §2).
    """
    if isinstance(step_k, bool) or not isinstance(step_k, int) or step_k < 1:
        raise ValueError(f"step_k must be an int >= 1, got {step_k!r}")
    if (corrupt_positions is None) == (num_corrupt_positions is None):
        raise ValueError(
            "specify exactly one of corrupt_positions or num_corrupt_positions"
        )
    if num_corrupt_positions is not None and (
        isinstance(num_corrupt_positions, bool)
        or not isinstance(num_corrupt_positions, int)
        or not (1 <= num_corrupt_positions <= step_k)
    ):
        raise ValueError(
            f"num_corrupt_positions must be an int in 1..{step_k} (step_k), "
            f"got {num_corrupt_positions!r}"
        )
    if num_problems < 1:
        raise ValueError(f"num_problems must be >= 1, got {num_problems}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    kind = OutputCorruptionType(corruption_type)
    validated_pool = create_alphabet(symbol_pool)
    sampled = list(itertools.islice(problems, num_problems))
    if len(sampled) < num_problems:
        raise ValueError(
            f"problems stream exhausted early: needed {num_problems}, got {len(sampled)}"
        )

    rng = random.Random(f"{seed}:corrupt_probe")
    examples: list[Example] = []
    targets: list[int] = []
    is_wraps: list[bool] = []
    for problem in sampled:
        if step_k >= len(problem.x):
            raise ValueError(f"step_k ({step_k}) must be < len(x) ({len(problem.x)})")
        clean_prefix = tuple(
            reference_step(problem.alphabet, problem.x, j, offset=problem.offset)[0]
            for j in range(step_k)
        )
        if num_corrupt_positions is not None:
            positions: Sequence[int] = sorted(
                rng.sample(range(step_k), num_corrupt_positions)
            )
        else:
            assert corrupt_positions is not None
            positions = corrupt_positions
        corrupted_prefix = corrupt_output_tokens(
            clean_prefix,
            problem.alphabet,
            corruption_type=kind,
            symbol_pool=validated_pool,
            positions=positions,
            rng=rng,
        )
        examples.append(
            build_example(
                problem.alphabet,
                problem.x,
                output=corrupted_prefix,
                offset=problem.offset if include_offset else None,
                embedding_mode=EmbeddingMode.NOPE,
            )
        )
        target_o_k, _ = reference_step(
            problem.alphabet, problem.x, step_k, offset=problem.offset
        )
        targets.append(target_o_k)
        is_wraps.append(
            problem.alphabet.index(problem.x[step_k]) + problem.offset
            >= len(problem.alphabet)
        )

    device = model.device
    amp_ctx = autocast_context(device, dtype)
    model.eval()
    step_ok = 0
    wrap_total = 0
    wrap_ok = 0

    with amp_ctx:
        for start in range(0, num_problems, batch_size):
            chunk_examples = examples[start : start + batch_size]
            chunk_targets = targets[start : start + batch_size]
            chunk_wraps = is_wraps[start : start + batch_size]
            batch = collate(chunk_examples).to(device)
            logits = model(batch.input_ids, batch.lengths)
            if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
                raise ValueError(
                    "evaluate_output_corruption_ar requires a Transformer with SubspaceLMHead"
                )
            row_indices = torch.arange(len(chunk_examples), device=device)
            preds = logits[row_indices, batch.lengths - 1].argmax(dim=-1).tolist()
            for pred, target, is_wrap in zip(
                preds, chunk_targets, chunk_wraps, strict=True
            ):
                if is_wrap:
                    wrap_total += 1
                if pred == target:
                    step_ok += 1
                    if is_wrap:
                        wrap_ok += 1

    return OutputCorruptionEvalMetrics(
        step_accuracy=step_ok / num_problems,
        wrap_around_accuracy=(wrap_ok / wrap_total if wrap_total > 0 else None),
        flag_accuracy=None,
    )
