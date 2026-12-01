"""Free-running rollout evaluation (`evaluate_cls`) and forced-prefix output-corruption probe (`evaluate_output_corruption_cls`) for the `cls` variant of `successor`."""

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
    TokenType,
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


def _validate_cls_item(item: LabelledExample) -> list[tuple[int, int]]:
    """Validate a single-pass `cls` `LabelledExample` and return its `L` `(o_k, flag_k)` targets."""
    if len(item.labels) != len(item.example):
        raise ValueError(
            f"expected per-position labels ({len(item.example)}), got {len(item.labels)}"
        )
    target_steps: list[tuple[int, int]] = []
    seen_supervised = False
    for pos, step in enumerate(item.labels):
        if (
            not isinstance(step, tuple)
            or len(step) != 2
            or isinstance(step[0], bool)
            or not isinstance(step[0], int)
            or isinstance(step[1], bool)
            or not isinstance(step[1], int)
        ):
            raise ValueError(
                "expected per-position 2-tuple labels (o_k, flag_k) for cls evaluation"
            )
        if (step[0] == IGNORE_INDEX) != (step[1] == IGNORE_INDEX):
            raise ValueError(
                f"cls step labels at position {pos} must both be IGNORE_INDEX or both supervised, got {step!r}"
            )
        if step[0] != IGNORE_INDEX:
            seen_supervised = True
            target_steps.append((step[0], step[1]))
        elif seen_supervised:
            raise ValueError(
                "expected non-ignored cls labels to form a contiguous suffix"
            )
    if not target_steps:
        raise ValueError("expected at least 1 non-ignored step in cls LabelledExample")
    if target_steps[-1][1] != SpecialToken.FLAG_FINISHED:
        raise ValueError(
            f"expected final cls step flag to be FLAG_FINISHED ({int(SpecialToken.FLAG_FINISHED)}), "
            f"got {target_steps[-1][1]!r}"
        )
    for k, (_, flag) in enumerate(target_steps[:-1]):
        if flag != SpecialToken.FLAG_CONTINUE:
            raise ValueError(
                f"expected non-final cls step {k} flag to be FLAG_CONTINUE ({int(SpecialToken.FLAG_CONTINUE)}), "
                f"got {flag!r}"
            )
    return target_steps


def _slice_prefix_example(example: Example, prefix_len: int) -> Example:
    """Slice `example` down to its `[BOS] alphabet [SEP] x [SEP]` prompt prefix."""
    return Example(
        input_ids=example.input_ids[:prefix_len],
        token_type_ids=(
            example.token_type_ids[:prefix_len]
            if example.token_type_ids is not None
            else None
        ),
        position_ids=(
            example.position_ids[:prefix_len]
            if example.position_ids is not None
            else None
        ),
    )


def _extend_prefix_example(prefix: Example, emitted_symbols: Sequence[int]) -> Example:
    """Append `emitted_symbols` (`TokenType.OUTPUT`, `position_ids = 1..k`) to `prefix`."""
    if not emitted_symbols:
        return prefix
    k = len(emitted_symbols)
    return Example(
        input_ids=prefix.input_ids + tuple(emitted_symbols),
        token_type_ids=(
            prefix.token_type_ids + (int(TokenType.OUTPUT),) * k
            if prefix.token_type_ids is not None
            else None
        ),
        position_ids=(
            prefix.position_ids + tuple(range(1, k + 1))
            if prefix.position_ids is not None
            else None
        ),
    )


@torch.no_grad()
def _rollout_cls_chunk(
    model: Transformer,
    prefixes_chunk: Sequence[Example],
    max_steps_chunk: Sequence[int],
    *,
    device: torch.device,
) -> list[list[tuple[int, int]]]:
    """Run batched free-running `cls` rollout on `prefixes_chunk` using `KVCache` for `Transformer`."""
    fin_tok = int(SpecialToken.FLAG_FINISHED)
    pad = int(SpecialToken.PAD)
    chunk_size = len(prefixes_chunk)
    emitted: list[list[tuple[int, int]]] = [[] for _ in range(chunk_size)]
    done: list[bool] = [False] * chunk_size

    if isinstance(model, Transformer):
        prefill = collate_left_padded(prefixes_chunk).to(device)
        prefill_len = int(prefill.input_ids.size(1))
        kv_cache = model.init_kv_cache(prefill_len + max(max_steps_chunk))
        prefill_lengths = torch.full(
            (chunk_size,), prefill_len, dtype=torch.long, device=device
        )
        out = model(
            prefill.input_ids,
            prefill_lengths,
            token_type_ids=prefill.token_type_ids,
            position_ids=prefill.position_ids,
            key_padding_mask=prefill.key_padding_mask,
            kv_cache=kv_cache,
        )
        if not isinstance(out, tuple) or len(out) != 2:
            raise ValueError(
                "evaluate_cls requires a Transformer with a 2-head ParallelClassificationHead"
            )
        logits_o, logits_flag = out
        preds_o = logits_o.argmax(dim=-1).tolist()
        preds_flag = logits_flag.argmax(dim=-1).tolist()
        for b_idx, (o_k, flag_k) in enumerate(zip(preds_o, preds_flag, strict=True)):
            emitted[b_idx].append((o_k, flag_k))
            if flag_k == fin_tok or len(emitted[b_idx]) >= max_steps_chunk[b_idx]:
                done[b_idx] = True

        use_tt = prefill.token_type_ids is not None
        use_pe = prefill.position_ids is not None
        step_lengths = torch.ones((chunk_size,), dtype=torch.long, device=device)
        slot_idx = 0

        while not all(done):
            step_ids = torch.tensor(
                [
                    [pad if done[b_idx] else emitted[b_idx][-1][0]]
                    for b_idx in range(chunk_size)
                ],
                dtype=torch.long,
                device=device,
            )
            step_tt = (
                torch.full(
                    (chunk_size, 1),
                    int(TokenType.OUTPUT),
                    dtype=torch.long,
                    device=device,
                )
                if use_tt
                else None
            )
            step_pos = (
                torch.full(
                    (chunk_size, 1), slot_idx + 1, dtype=torch.long, device=device
                )
                if use_pe
                else None
            )
            out = model(
                step_ids,
                step_lengths,
                token_type_ids=step_tt,
                position_ids=step_pos,
                kv_cache=kv_cache,
            )
            assert isinstance(out, tuple) and len(out) == 2
            logits_o, logits_flag = out
            preds_o = logits_o.argmax(dim=-1).tolist()
            preds_flag = logits_flag.argmax(dim=-1).tolist()
            for b_idx, (o_k, flag_k) in enumerate(
                zip(preds_o, preds_flag, strict=True)
            ):
                if not done[b_idx]:
                    emitted[b_idx].append((o_k, flag_k))
                    if (
                        flag_k == fin_tok
                        or len(emitted[b_idx]) >= max_steps_chunk[b_idx]
                    ):
                        done[b_idx] = True
            slot_idx += 1
        return emitted

    while not all(done):
        active = [b_idx for b_idx, is_done in enumerate(done) if not is_done]
        step_examples = [
            _extend_prefix_example(
                prefixes_chunk[b_idx], [step[0] for step in emitted[b_idx]]
            )
            for b_idx in active
        ]
        batch = collate(step_examples).to(device)
        out = model(
            batch.input_ids,
            batch.lengths,
            token_type_ids=batch.token_type_ids,
            position_ids=batch.position_ids,
        )
        if not isinstance(out, tuple) or len(out) != 2:
            raise ValueError(
                "evaluate_cls requires a Transformer with a 2-head ParallelClassificationHead"
            )
        logits_o, logits_flag = out
        preds_o = logits_o.argmax(dim=-1).tolist()
        preds_flag = logits_flag.argmax(dim=-1).tolist()
        for b_idx, o_k, flag_k in zip(active, preds_o, preds_flag, strict=True):
            emitted[b_idx].append((o_k, flag_k))
            if flag_k == fin_tok or len(emitted[b_idx]) >= max_steps_chunk[b_idx]:
                done[b_idx] = True
    return emitted


@torch.no_grad()
def evaluate_cls(
    model: Transformer,
    dataset: Iterable[LabelledExample],
    *,
    num_problems: int,
    batch_size: int = 64,
    per_alphabet_size_metrics: dict[int, EvalMetrics] | None = None,
    per_offset_metrics: dict[int, EvalMetrics] | None = None,
    dtype: str | torch.dtype | None = None,
) -> EvalMetrics:
    """Evaluate `model` via batched free-running rollout on `num_problems` problems from `dataset`.

    Starting from each problem's prompt prefix (`[BOS] alphabet [SEP] [s_n [SEP]] x [SEP]`),
    feeds the model's own predicted `o_k` tokens forward step by step (`KVCache`-accelerated)
    and stops per problem as soon as `pred_flag == FLAG_FINISHED` or `L` steps have been
    emitted (`experiments/successor/spec/variants/cls.md` §3–§4), matching `greedy_generate_cls`
    and preventing unreached post-halt steps from scoring in `step_accuracy`.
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

    targets_per_problem: list[list[tuple[int, int]]] = []
    prefixes: list[Example] = []
    problems_meta: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []
    max_steps_all: list[int] = []
    for item in items:
        target_steps = _validate_cls_item(item)
        n_steps = len(target_steps)
        prefix_len = len(item.example) - n_steps + 1
        prefix = _slice_prefix_example(item.example, prefix_len)
        alphabet, x, parsed_offset = parse_prompt_prefix(prefix.input_ids)
        if n_steps != len(x):
            raise ValueError(
                f"expected {len(x)} cls target steps matching len(x), got {n_steps}"
            )
        offset = resolve_problem_offset(alphabet, x, target_steps[0][0], parsed_offset)
        targets_per_problem.append(target_steps)
        prefixes.append(prefix)
        problems_meta.append((alphabet, x, offset))
        max_steps_all.append(n_steps)

    model.eval()
    overall = MetricAccumulator()
    by_size: dict[int, MetricAccumulator] = {}
    by_offset: dict[int, MetricAccumulator] = {}

    with amp_ctx:
        for start in range(0, num_problems, batch_size):
            emitted_chunk = _rollout_cls_chunk(
                model,
                prefixes[start : start + batch_size],
                max_steps_all[start : start + batch_size],
                device=device,
            )
            targets_chunk = targets_per_problem[start : start + batch_size]
            meta_chunk = problems_meta[start : start + batch_size]

            for emitted_steps, target_steps, (alphabet, x, offset) in zip(
                emitted_chunk, targets_chunk, meta_chunk, strict=True
            ):
                n_steps = len(target_steps)
                base = len(alphabet)
                rank_by_symbol = {sym: idx for idx, sym in enumerate(alphabet)}
                step_ok = 0
                wrap_steps = 0
                wrap_ok = 0
                for k in range(n_steps):
                    is_wrap = rank_by_symbol[x[k]] + offset >= base
                    if is_wrap:
                        wrap_steps += 1
                    if (
                        k < len(emitted_steps)
                        and emitted_steps[k][0] == target_steps[k][0]
                    ):
                        step_ok += 1
                        if is_wrap:
                            wrap_ok += 1

                halt_ok = (len(emitted_steps) == n_steps) and all(
                    emitted_steps[k][1] == target_steps[k][1] for k in range(n_steps)
                )
                exact_match = emitted_steps == target_steps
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
def evaluate_output_corruption_cls(
    model: Transformer,
    problems: Iterable[SuccessorProblem],
    *,
    step_k: int,
    corrupt_positions: Sequence[int] | None = None,
    num_corrupt_positions: int | None = None,
    corruption_type: OutputCorruptionType = OutputCorruptionType.WRONG_IN_ALPHABET,
    include_offset: bool,
    embedding_mode: EmbeddingMode = EmbeddingMode.TOKEN_TYPE_PE,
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
    `corruption_type` while preserving `TokenType.OUTPUT` and `position_ids`, and scores
    step-`k` accuracy directly at query index `P - 1 + k` without premature halting
    (`experiments/successor/spec/task.md` §2).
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
    mode = EmbeddingMode(embedding_mode)
    validated_pool = create_alphabet(symbol_pool)
    sampled = list(itertools.islice(problems, num_problems))
    if len(sampled) < num_problems:
        raise ValueError(
            f"problems stream exhausted early: needed {num_problems}, got {len(sampled)}"
        )

    rng = random.Random(f"{seed}:corrupt_probe")
    examples: list[Example] = []
    target_symbols: list[int] = []
    target_flags: list[int] = []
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
                embedding_mode=mode,
            )
        )
        target_o_k, target_flag_k = reference_step(
            problem.alphabet, problem.x, step_k, offset=problem.offset
        )
        target_symbols.append(target_o_k)
        target_flags.append(int(target_flag_k))
        is_wraps.append(
            problem.alphabet.index(problem.x[step_k]) + problem.offset
            >= len(problem.alphabet)
        )

    device = model.device
    amp_ctx = autocast_context(device, dtype)
    model.eval()
    step_ok = 0
    flag_ok = 0
    wrap_total = 0
    wrap_ok = 0

    with amp_ctx:
        for start in range(0, num_problems, batch_size):
            chunk_examples = examples[start : start + batch_size]
            chunk_symbols = target_symbols[start : start + batch_size]
            chunk_flags = target_flags[start : start + batch_size]
            chunk_wraps = is_wraps[start : start + batch_size]
            batch = collate(chunk_examples).to(device)
            out = model(
                batch.input_ids,
                batch.lengths,
                token_type_ids=batch.token_type_ids,
                position_ids=batch.position_ids,
            )
            if not isinstance(out, tuple) or len(out) != 2:
                raise ValueError(
                    "evaluate_output_corruption_cls requires a Transformer with a 2-head ParallelClassificationHead"
                )
            logits_o, logits_flag = out
            preds_o = logits_o.argmax(dim=-1).tolist()
            preds_flag = logits_flag.argmax(dim=-1).tolist()
            for pred_o, pred_flag, tgt_o, tgt_flag, is_wrap in zip(
                preds_o,
                preds_flag,
                chunk_symbols,
                chunk_flags,
                chunk_wraps,
                strict=True,
            ):
                if is_wrap:
                    wrap_total += 1
                if pred_o == tgt_o:
                    step_ok += 1
                    if is_wrap:
                        wrap_ok += 1
                if pred_flag == tgt_flag:
                    flag_ok += 1

    return OutputCorruptionEvalMetrics(
        step_accuracy=step_ok / num_problems,
        wrap_around_accuracy=(wrap_ok / wrap_total if wrap_total > 0 else None),
        flag_accuracy=flag_ok / num_problems,
    )
