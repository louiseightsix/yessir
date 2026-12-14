"""Causal circuit discovery (counterfactual activation patching, mean-ablation pruning, and Q/K/V path patching) for `successor`.

Provides read-only causal interventions over a loaded `Transformer`:
1. Counterfactual pair generators (`swap_xk`, `swap_target`, `interior_vs_wrap`, `corrupt_out_prev`).
2. Single-component activation patching (every `(layer, head)` and `(layer, ffn)`).
3. Leave-one-out semantic-section mean ablation and minimal-circuit faithfulness sweep.
4. Pairwise Wang et al. path patching (`(L1, H1) -> (L2, H2)` via `Q`, `K`, `V`, plus direct `-> logits`)
   over the causally active head subset, producing a directed circuit graph.
"""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from experiments.successor.circuit import (
    NUM_TOKEN_SECTIONS,
    apply_ssmax_q_scale,
    build_forced_example,
    build_teacher_forced_example,
    decompose_layer_attention,
    sequence_layout,
    token_section_ids,
    trace_forward,
)
from experiments.successor.inputs import (
    EmbeddingMode,
    OutputCorruptionType,
    SuccessorProblem,
    corrupt_output_token,
)
from experiments.successor.reference import reference_step
from yessir.alphabet import SymbolSet
from yessir.batch import Batch, collate
from yessir.blocks import TransformerBlock, apply_rope
from yessir.example import Example
from yessir.heads import SubspaceLMHead
from yessir.model import Transformer
from yessir.special_tokens import SpecialToken
from yessir.vocab import VOCAB_SIZE

INTERVENTION_NAMES = (
    "swap_xk",
    "swap_target",
    "interior_vs_wrap",
    "corrupt_out_prev",
)

# Minimum |clean - corrupt| logit difference required before normalising recovery.
_INVARIANT_DELTA_THRESHOLD = 0.25


@dataclass(frozen=True)
class CounterfactualPair:
    """One paired `(clean, corrupt)` teacher-forced input differing only by a single targeted edit."""

    clean_example: Example
    corrupt_example: Example
    query_pos: int
    clean_target: int
    corrupt_target: int | None  # None for invariance probes (`corrupt_out_prev`)
    alphabet: tuple[int, ...]


def _reference_outputs(problem: SuccessorProblem) -> tuple[int, ...]:
    return tuple(
        reference_step(problem.alphabet, problem.x, k, offset=problem.offset)[0]
        for k in range(len(problem.x))
    )


def _prompt_prefix_len(base: int, x_len: int, *, include_offset: bool) -> int:
    _, sep_input_pos = sequence_layout(base, x_len, include_offset=include_offset)
    return sep_input_pos + 1


def build_counterfactual_pairs(
    problems: Sequence[SuccessorProblem],
    intervention: str,
    *,
    variant: str,
    include_offset: bool,
    embedding_mode: EmbeddingMode,
    symbol_pool: Sequence[int] = SymbolSet.ALL,
    max_pairs: int = 24,
    seed: int | str = 0,
) -> list[CounterfactualPair]:
    """Generate valid `(clean, corrupt)` counterfactual pairs for `intervention`."""
    if intervention not in INTERVENTION_NAMES:
        raise ValueError(
            f"unknown intervention {intervention!r}; expected one of {INTERVENTION_NAMES}"
        )

    rng = random.Random(f"{seed}:causal:{intervention}")
    pool = tuple(symbol_pool)
    pairs: list[CounterfactualPair] = []

    for prob_idx, prob in enumerate(problems):
        if len(pairs) >= max_pairs:
            break
        base = len(prob.alphabet)
        x_len = len(prob.x)
        offset = prob.offset
        if base < 2 or x_len < 1:
            continue

        clean_outputs = _reference_outputs(prob)
        prefix_len = _prompt_prefix_len(base, x_len, include_offset=include_offset)

        if intervention == "swap_xk":
            interior_ranks = [r for r in range(base) if r + offset < base]
            if len(interior_ranks) < 2:
                # Fall back to any two distinct ranks when fewer than 2 interior ranks exist.
                candidate_ranks = list(range(base))
            else:
                candidate_ranks = interior_ranks
            if len(candidate_ranks) < 2:
                continue

            # Prefer an interior step k (cycling across steps for positional diversity).
            preferred_ks = [(prob_idx + shift) % x_len for shift in range(x_len)]
            chosen_k = next(
                (
                    k
                    for k in preferred_ks
                    if prob.alphabet.index(prob.x[k]) in candidate_ranks
                ),
                preferred_ks[0],
            )
            clean_x = list(prob.x)
            clean_rank = prob.alphabet.index(clean_x[chosen_k])
            if clean_rank not in candidate_ranks:
                clean_rank = rng.choice(candidate_ranks)
                clean_x[chosen_k] = prob.alphabet[clean_rank]
            alt_ranks = [r for r in candidate_ranks if r != clean_rank]
            corrupt_rank = rng.choice(alt_ranks)
            corrupt_x = list(clean_x)
            corrupt_x[chosen_k] = prob.alphabet[corrupt_rank]

            # Build sequences up to query_pos = prefix_len - 1 + chosen_k (identical output prefix o_{<k}).
            shared_prefix_out = tuple(
                reference_step(prob.alphabet, clean_x, j, offset=offset)[0]
                for j in range(chosen_k)
            )
            clean_target = prob.alphabet[(clean_rank + offset) % base]
            corrupt_target = prob.alphabet[(corrupt_rank + offset) % base]
            if clean_target == corrupt_target:
                continue

            pairs.append(
                CounterfactualPair(
                    clean_example=build_forced_example(
                        prob.alphabet,
                        clean_x,
                        shared_prefix_out,
                        variant=variant,
                        offset=offset,
                        include_offset=include_offset,
                        embedding_mode=embedding_mode,
                    ),
                    corrupt_example=build_forced_example(
                        prob.alphabet,
                        corrupt_x,
                        shared_prefix_out,
                        variant=variant,
                        offset=offset,
                        include_offset=include_offset,
                        embedding_mode=embedding_mode,
                    ),
                    query_pos=prefix_len - 1 + chosen_k,
                    clean_target=int(clean_target),
                    corrupt_target=int(corrupt_target),
                    alphabet=prob.alphabet,
                )
            )

        elif intervention == "swap_target":
            if base < 3:
                continue
            # Pick a step k where editing alphabet[target_rank] preserves:
            # 1. the prompt offset token alphabet[offset] when include_offset=True,
            # 2. x_k's rank and every earlier teacher-forced output o_{<k}.
            alphabet_set = set(prob.alphabet)
            external_pool = [sym for sym in pool if sym not in alphabet_set]
            chosen: tuple[int, int, int, tuple[int, ...], tuple[int, ...]] | None = None
            preferred_ks = [(prob_idx + shift) % x_len for shift in range(x_len)]

            # Pass 1: strongest isolation — target (and any swap partner u) absent from all of x and o_{<k}.
            for k in preferred_ks:
                rank = prob.alphabet.index(prob.x[k])
                target_rank = (rank + offset) % base
                if target_rank == rank:
                    continue
                if include_offset and target_rank == offset:
                    continue
                target_sym = prob.alphabet[target_rank]
                prefix_out = clean_outputs[:k]
                if target_sym in prob.x or target_sym in prefix_out:
                    continue
                if external_pool:
                    alt_sym = rng.choice(external_pool)
                    corrupt_alpha = list(prob.alphabet)
                    corrupt_alpha[target_rank] = alt_sym
                    chosen = (
                        k,
                        target_sym,
                        alt_sym,
                        tuple(corrupt_alpha),
                        prefix_out,
                    )
                    break
                swap_candidates = [
                    u
                    for u in range(base)
                    if u != rank
                    and u != target_rank
                    and (not include_offset or u != offset)
                    and prob.alphabet[u] not in prob.x
                    and prob.alphabet[u] not in prefix_out
                ]
                if swap_candidates:
                    u = rng.choice(swap_candidates)
                    corrupt_alpha = list(prob.alphabet)
                    corrupt_alpha[target_rank], corrupt_alpha[u] = (
                        corrupt_alpha[u],
                        corrupt_alpha[target_rank],
                    )
                    chosen = (
                        k,
                        target_sym,
                        corrupt_alpha[target_rank],
                        tuple(corrupt_alpha),
                        prefix_out,
                    )
                    break

            if chosen is None:
                # Pass 2: prefix-safe in-alphabet swap — neither target_sym nor alphabet[u]
                # appears in x_{<k} or o_{<k}, so set(alphabet) and o_{<k} remain exact.
                for k in preferred_ks:
                    rank = prob.alphabet.index(prob.x[k])
                    target_rank = (rank + offset) % base
                    if target_rank == rank:
                        continue
                    if include_offset and target_rank == offset:
                        continue
                    target_sym = prob.alphabet[target_rank]
                    prefix_out = clean_outputs[:k]
                    locked_syms = set(prob.x[:k]) | set(prefix_out)
                    if target_sym in locked_syms:
                        continue
                    swap_candidates = [
                        u
                        for u in range(base)
                        if u != rank
                        and u != target_rank
                        and (not include_offset or u != offset)
                        and prob.alphabet[u] not in locked_syms
                    ]
                    if swap_candidates:
                        u = rng.choice(swap_candidates)
                        corrupt_alpha = list(prob.alphabet)
                        corrupt_alpha[target_rank], corrupt_alpha[u] = (
                            corrupt_alpha[u],
                            corrupt_alpha[target_rank],
                        )
                        chosen = (
                            k,
                            target_sym,
                            corrupt_alpha[target_rank],
                            tuple(corrupt_alpha),
                            prefix_out,
                        )
                        break

            if chosen is None:
                continue
            chosen_k, clean_target, corrupt_target, corrupt_alpha, prefix_out = chosen
            assert (
                tuple(
                    reference_step(corrupt_alpha, prob.x, j, offset=offset)[0]
                    for j in range(chosen_k)
                )
                == prefix_out
            )
            pairs.append(
                CounterfactualPair(
                    clean_example=build_forced_example(
                        prob.alphabet,
                        prob.x,
                        prefix_out,
                        variant=variant,
                        offset=offset,
                        include_offset=include_offset,
                        embedding_mode=embedding_mode,
                    ),
                    corrupt_example=build_forced_example(
                        corrupt_alpha,
                        prob.x,
                        prefix_out,
                        variant=variant,
                        offset=offset,
                        include_offset=include_offset,
                        embedding_mode=embedding_mode,
                    ),
                    query_pos=prefix_len - 1 + chosen_k,
                    clean_target=int(clean_target),
                    corrupt_target=int(corrupt_target),
                    alphabet=prob.alphabet,
                )
            )

        elif intervention == "interior_vs_wrap":
            if offset == 0:
                continue
            interior_ranks = [r for r in range(base) if r + offset < base]
            wrap_ranks = [r for r in range(base) if r + offset >= base]
            if not interior_ranks or not wrap_ranks:
                continue
            chosen_k = prob_idx % x_len
            wrap_rank = base - 1  # s_{B-1} always wraps for offset >= 1
            int_rank = rng.choice(interior_ranks)
            clean_x = list(prob.x)
            clean_x[chosen_k] = prob.alphabet[wrap_rank]
            corrupt_x = list(prob.x)
            corrupt_x[chosen_k] = prob.alphabet[int_rank]
            shared_prefix_out = tuple(
                reference_step(prob.alphabet, clean_x, j, offset=offset)[0]
                for j in range(chosen_k)
            )
            clean_target = prob.alphabet[(wrap_rank + offset) % base]
            corrupt_target = prob.alphabet[(int_rank + offset) % base]
            if clean_target == corrupt_target:
                continue

            pairs.append(
                CounterfactualPair(
                    clean_example=build_forced_example(
                        prob.alphabet,
                        clean_x,
                        shared_prefix_out,
                        variant=variant,
                        offset=offset,
                        include_offset=include_offset,
                        embedding_mode=embedding_mode,
                    ),
                    corrupt_example=build_forced_example(
                        prob.alphabet,
                        corrupt_x,
                        shared_prefix_out,
                        variant=variant,
                        offset=offset,
                        include_offset=include_offset,
                        embedding_mode=embedding_mode,
                    ),
                    query_pos=prefix_len - 1 + chosen_k,
                    clean_target=int(clean_target),
                    corrupt_target=int(corrupt_target),
                    alphabet=prob.alphabet,
                )
            )

        elif intervention == "corrupt_out_prev":
            if x_len < 2:
                continue
            # Corrupt o_{k-1} (the immediately preceding emitted output token).
            chosen_k = 1 + (prob_idx % (x_len - 1))
            prefix_out = list(clean_outputs[:chosen_k])
            corrupt_prefix = list(prefix_out)
            corrupt_prefix[chosen_k - 1] = corrupt_output_token(
                prefix_out[chosen_k - 1],
                prob.alphabet,
                OutputCorruptionType.WRONG_IN_ALPHABET,
                rng,
                symbol_pool=pool,
            )
            pairs.append(
                CounterfactualPair(
                    clean_example=build_forced_example(
                        prob.alphabet,
                        prob.x,
                        prefix_out,
                        variant=variant,
                        offset=offset,
                        include_offset=include_offset,
                        embedding_mode=embedding_mode,
                    ),
                    corrupt_example=build_forced_example(
                        prob.alphabet,
                        prob.x,
                        corrupt_prefix,
                        variant=variant,
                        offset=offset,
                        include_offset=include_offset,
                        embedding_mode=embedding_mode,
                    ),
                    query_pos=prefix_len - 1 + chosen_k,
                    clean_target=int(clean_outputs[chosen_k]),
                    corrupt_target=None,
                    alphabet=prob.alphabet,
                )
            )

    return pairs


def _extract_symbol_logits(
    logits: torch.Tensor | tuple[torch.Tensor, ...],
) -> torch.Tensor:
    if isinstance(logits, torch.Tensor):
        return logits.float()
    return logits[0].float()


@dataclass(frozen=True)
class _PairEvalIndex:
    """Precomputed device index tensors for fast vectorised counterfactual pair scoring."""

    b_idx: torch.Tensor  # (P,)
    q_pos: torch.Tensor  # (P,)
    clean_target: torch.Tensor  # (P,)
    corrupt_target: torch.Tensor | None  # (P,) when all pairs have a corrupt_target
    other_mask: torch.Tensor | None  # (P, VOCAB_SIZE) bool when corrupt_target is None


def _build_pair_eval_index(
    pairs: Sequence[CounterfactualPair],
    device: torch.device,
) -> _PairEvalIndex:
    n_pairs = len(pairs)
    b_idx = torch.arange(n_pairs, dtype=torch.long, device=device)
    q_pos = torch.tensor([p.query_pos for p in pairs], dtype=torch.long, device=device)
    clean_target = torch.tensor(
        [p.clean_target for p in pairs], dtype=torch.long, device=device
    )
    if all(p.corrupt_target is not None for p in pairs):
        corrupt_target = torch.tensor(
            [int(p.corrupt_target) for p in pairs if p.corrupt_target is not None],
            dtype=torch.long,
            device=device,
        )
        return _PairEvalIndex(
            b_idx=b_idx,
            q_pos=q_pos,
            clean_target=clean_target,
            corrupt_target=corrupt_target,
            other_mask=None,
        )

    other_mask = torch.zeros((n_pairs, VOCAB_SIZE), dtype=torch.bool)
    for i, pair in enumerate(pairs):
        for sym in pair.alphabet:
            if sym != pair.clean_target:
                other_mask[i, sym] = True
    return _PairEvalIndex(
        b_idx=b_idx,
        q_pos=q_pos,
        clean_target=clean_target,
        corrupt_target=None,
        other_mask=other_mask.to(device),
    )


def _score_pairs_metric(
    sym_logits: torch.Tensor,
    eval_index: _PairEvalIndex,
) -> float:
    """Mean logit-difference (or clean-vs-runner-up margin when `corrupt_target is None`)."""
    rows = sym_logits[eval_index.b_idx, eval_index.q_pos]  # (P, VOCAB_SIZE)
    clean_vals = rows.gather(1, eval_index.clean_target.unsqueeze(1)).squeeze(1)
    if eval_index.corrupt_target is not None:
        corrupt_vals = rows.gather(1, eval_index.corrupt_target.unsqueeze(1)).squeeze(1)
        return float((clean_vals - corrupt_vals).mean().item())
    assert eval_index.other_mask is not None
    other_rows = rows.masked_fill(~eval_index.other_mask, float("-inf"))
    runner_up_vals = other_rows.max(dim=1).values
    return float((clean_vals - runner_up_vals).mean().item())


@torch.no_grad()
def _forward_from_layer(
    model: Transformer,
    x: torch.Tensor,
    *,
    start_layer: int,
    run_start_ffn: bool,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Continue a `Transformer` forward pass from an intermediate residual state `x`."""
    n_layers = len(model.layers)
    if run_start_ffn:
        layer = model.layers[start_layer]
        assert isinstance(layer, TransformerBlock)
        x = x + layer.ffn(layer.ffn_norm(x))
        first_full = start_layer + 1
    else:
        first_full = start_layer

    for layer_idx in range(first_full, n_layers):
        layer = model.layers[layer_idx]
        assert isinstance(layer, TransformerBlock)
        x = layer(x)

    if isinstance(model.head, SubspaceLMHead):
        return model.head(x)
    return model.head(x, lengths=None)


@torch.no_grad()
def _trace_batch_components(
    model: Transformer,
    batch: Batch,
) -> tuple[
    torch.Tensor,  # head_outputs: (L, B, T, H, d_model)
    torch.Tensor,  # ffn_outputs: (L, B, T, d_model)
    torch.Tensor,  # residual_states: (2*L + 1, B, T, d_model)
    torch.Tensor | tuple[torch.Tensor, ...],  # logits
]:
    """Run a traced forward pass returning component outputs and logits."""
    trace = trace_forward(
        model,
        batch.input_ids,
        token_type_ids=batch.token_type_ids,
        position_ids=batch.position_ids,
    )
    return (
        trace.head_outputs,
        trace.ffn_outputs,
        trace.residual_states,
        trace.logits,
    )


@torch.no_grad()
def run_activation_patching(
    model: Transformer,
    pairs: Sequence[CounterfactualPair],
    *,
    device: torch.device,
) -> dict[str, Any] | None:
    """Patch each `(layer, head)` and `(layer, ffn)` from clean into corrupt and record logit recovery."""
    if not pairs:
        return None

    clean_batch = collate([p.clean_example for p in pairs]).to(device)
    corrupt_batch = collate([p.corrupt_example for p in pairs]).to(device)
    pair_index = _build_pair_eval_index(pairs, device)

    clean_heads, clean_ffns, _, clean_logits = _trace_batch_components(
        model, clean_batch
    )
    corrupt_heads, corrupt_ffns, corrupt_res, corrupt_logits = _trace_batch_components(
        model, corrupt_batch
    )

    clean_metric = _score_pairs_metric(_extract_symbol_logits(clean_logits), pair_index)
    corrupt_metric = _score_pairs_metric(
        _extract_symbol_logits(corrupt_logits), pair_index
    )
    effect_delta = clean_metric - corrupt_metric
    is_invariant = abs(effect_delta) < _INVARIANT_DELTA_THRESHOLD

    n_layers = len(model.layers)
    first_block = model.layers[0]
    assert isinstance(first_block, TransformerBlock)
    n_heads = first_block.attn._n_heads
    model_dtype = next(model.parameters()).dtype

    heads_norm: list[list[float]] = []
    heads_raw: list[list[float]] = []
    ffns_norm: list[float] = []
    ffns_raw: list[float] = []

    for l_idx in range(n_layers):
        post_attn_corrupt = corrupt_res[2 * l_idx + 1]
        layer_norm_scores: list[float] = []
        layer_raw_scores: list[float] = []
        for h_idx in range(n_heads):
            # Swap only head (l_idx, h_idx) into the corrupt post-attention residual stream.
            patched_x = (
                post_attn_corrupt
                - corrupt_heads[l_idx, :, :, h_idx, :]
                + clean_heads[l_idx, :, :, h_idx, :]
            ).to(dtype=model_dtype)
            patched_logits = _forward_from_layer(
                model, patched_x, start_layer=l_idx, run_start_ffn=True
            )
            patched_metric = _score_pairs_metric(
                _extract_symbol_logits(patched_logits), pair_index
            )
            raw_shift = patched_metric - corrupt_metric
            norm_recovery = 0.0 if is_invariant else (raw_shift / effect_delta)
            layer_norm_scores.append(round(norm_recovery, 6))
            layer_raw_scores.append(round(raw_shift, 6))
        heads_norm.append(layer_norm_scores)
        heads_raw.append(layer_raw_scores)

        # Patch FFN l_idx directly into post-FFN residual stream.
        post_ffn_corrupt = corrupt_res[2 * l_idx + 2]
        patched_x_ffn = (post_ffn_corrupt - corrupt_ffns[l_idx] + clean_ffns[l_idx]).to(
            dtype=model_dtype
        )
        patched_logits_ffn = _forward_from_layer(
            model, patched_x_ffn, start_layer=l_idx + 1, run_start_ffn=False
        )
        patched_metric_ffn = _score_pairs_metric(
            _extract_symbol_logits(patched_logits_ffn), pair_index
        )
        raw_ffn = patched_metric_ffn - corrupt_metric
        norm_ffn = 0.0 if is_invariant else (raw_ffn / effect_delta)
        ffns_norm.append(round(norm_ffn, 6))
        ffns_raw.append(round(raw_ffn, 6))

    return {
        "num_pairs": len(pairs),
        "clean_metric": round(clean_metric, 6),
        "corrupt_metric": round(corrupt_metric, 6),
        "effect_delta": round(effect_delta, 6),
        "invariant": is_invariant,
        "heads": heads_norm,
        "ffns": ffns_norm,
        "heads_raw_delta": heads_raw,
        "ffns_raw_delta": ffns_raw,
    }


@dataclass(frozen=True)
class _ProblemEvalIndex:
    """Precomputed device index tensors for vectorised teacher-forced evaluation across ablations."""

    num_problems: int
    total_steps: int
    total_wraps: int
    sym_b: torch.Tensor  # (N_steps,)
    sym_q: torch.Tensor  # (N_steps,)
    sym_target: torch.Tensor  # (N_steps,)
    sym_is_wrap: torch.Tensor  # (N_steps,) bool
    sym_other_mask: torch.Tensor  # (N_steps, VOCAB_SIZE) bool
    sym_alpha_mask: torch.Tensor  # (N_steps, VOCAB_SIZE) bool
    sym_prob_idx: torch.Tensor  # (N_steps,)
    flag_target: torch.Tensor | None  # (N_steps,) for cls
    flag_is_final: torch.Tensor | None  # (N_steps,) bool for cls
    eos_b: torch.Tensor | None  # (P,) for ar
    eos_q: torch.Tensor | None  # (P,) for ar
    eos_alpha_mask: torch.Tensor | None  # (P, VOCAB_SIZE) bool for ar


def _build_problem_eval_index(
    problems: Sequence[SuccessorProblem],
    outputs_list: Sequence[tuple[int, ...]],
    *,
    variant: str,
    include_offset: bool,
    device: torch.device,
) -> _ProblemEvalIndex:
    fin_id = int(SpecialToken.FLAG_FINISHED)
    cont_id = int(SpecialToken.FLAG_CONTINUE)

    sym_b: list[int] = []
    sym_q: list[int] = []
    sym_target: list[int] = []
    sym_is_wrap: list[bool] = []
    sym_prob_idx: list[int] = []
    flag_target: list[int] = []
    flag_is_final: list[bool] = []
    eos_b: list[int] = []
    eos_q: list[int] = []

    step_alphabets: list[tuple[int, ...]] = []
    for b_idx, (prob, outs) in enumerate(zip(problems, outputs_list, strict=True)):
        base = len(prob.alphabet)
        x_len = len(prob.x)
        _, sep_input = sequence_layout(base, x_len, include_offset=include_offset)
        rank_by_sym = {sym: idx for idx, sym in enumerate(prob.alphabet)}
        for k in range(x_len):
            sym_b.append(b_idx)
            sym_q.append(sep_input + k)
            sym_target.append(int(outs[k]))
            sym_is_wrap.append(rank_by_sym[prob.x[k]] + prob.offset >= base)
            sym_prob_idx.append(b_idx)
            step_alphabets.append(prob.alphabet)
            if variant == "cls":
                is_fin = k == x_len - 1
                flag_is_final.append(is_fin)
                flag_target.append(fin_id if is_fin else cont_id)
        if variant == "ar":
            eos_b.append(b_idx)
            eos_q.append(sep_input + x_len)

    n_steps = len(sym_b)
    sym_alpha_mask = torch.zeros((n_steps, VOCAB_SIZE), dtype=torch.bool)
    sym_other_mask = torch.zeros((n_steps, VOCAB_SIZE), dtype=torch.bool)
    for i, (alpha, tgt) in enumerate(zip(step_alphabets, sym_target, strict=True)):
        for sym in alpha:
            sym_alpha_mask[i, sym] = True
            if sym != tgt:
                sym_other_mask[i, sym] = True

    eos_alpha_mask: torch.Tensor | None = None
    if variant == "ar":
        eos_alpha_mask = torch.zeros((len(problems), VOCAB_SIZE), dtype=torch.bool)
        for b_idx, prob in enumerate(problems):
            for sym in prob.alphabet:
                eos_alpha_mask[b_idx, sym] = True

    return _ProblemEvalIndex(
        num_problems=len(problems),
        total_steps=n_steps,
        total_wraps=sum(sym_is_wrap),
        sym_b=torch.tensor(sym_b, dtype=torch.long, device=device),
        sym_q=torch.tensor(sym_q, dtype=torch.long, device=device),
        sym_target=torch.tensor(sym_target, dtype=torch.long, device=device),
        sym_is_wrap=torch.tensor(sym_is_wrap, dtype=torch.bool, device=device),
        sym_other_mask=sym_other_mask.to(device),
        sym_alpha_mask=sym_alpha_mask.to(device),
        sym_prob_idx=torch.tensor(sym_prob_idx, dtype=torch.long, device=device),
        flag_target=(
            torch.tensor(flag_target, dtype=torch.long, device=device)
            if variant == "cls"
            else None
        ),
        flag_is_final=(
            torch.tensor(flag_is_final, dtype=torch.bool, device=device)
            if variant == "cls"
            else None
        ),
        eos_b=(
            torch.tensor(eos_b, dtype=torch.long, device=device)
            if variant == "ar"
            else None
        ),
        eos_q=(
            torch.tensor(eos_q, dtype=torch.long, device=device)
            if variant == "ar"
            else None
        ),
        eos_alpha_mask=eos_alpha_mask.to(device)
        if eos_alpha_mask is not None
        else None,
    )


def _evaluate_logits_on_problems(
    logits: torch.Tensor | tuple[torch.Tensor, ...],
    eval_index: _ProblemEvalIndex,
    *,
    variant: str,
) -> dict[str, float | None]:
    """Vectorised teacher-forced step, wrap, all-step halt accuracy, exact match, and margins."""
    eos_id = int(SpecialToken.EOS)
    fin_id = int(SpecialToken.FLAG_FINISHED)
    cont_id = int(SpecialToken.FLAG_CONTINUE)

    if variant == "ar":
        assert isinstance(logits, torch.Tensor)
        sym_logits = logits.float()
        flag_logits = None
    else:
        assert isinstance(logits, tuple) and len(logits) == 2
        sym_logits = logits[0].float()
        flag_logits = logits[1].float()

    device = sym_logits.device
    num_problems = eval_index.num_problems
    sym_rows = sym_logits[eval_index.sym_b, eval_index.sym_q]  # (N_steps, VOCAB_SIZE)
    sym_preds = sym_rows.argmax(dim=-1)
    sym_ok = sym_preds == eval_index.sym_target

    target_vals = sym_rows.gather(1, eval_index.sym_target.unsqueeze(1)).squeeze(1)
    other_max = (
        sym_rows.masked_fill(~eval_index.sym_other_mask, float("-inf"))
        .max(dim=1)
        .values
    )
    mean_sym_margin = float((target_vals - other_max).mean().item())

    # Track per-problem exactness and all-step halt accuracy without premature halts.
    prob_sym_bad = torch.zeros(num_problems, dtype=torch.bool, device=device)
    prob_sym_bad.scatter_reduce_(
        0, eval_index.sym_prob_idx, ~sym_ok, reduce="amax", include_self=True
    )

    if variant == "cls":
        assert (
            flag_logits is not None
            and eval_index.flag_target is not None
            and eval_index.flag_is_final is not None
        )
        flag_rows = flag_logits[
            eval_index.sym_b, eval_index.sym_q
        ]  # (N_steps, VOCAB_SIZE)
        flag_preds = flag_rows.argmax(dim=-1)
        flag_bad = flag_preds != eval_index.flag_target

        prob_halt_bad = torch.zeros(num_problems, dtype=torch.bool, device=device)
        prob_halt_bad.scatter_reduce_(
            0, eval_index.sym_prob_idx, flag_bad, reduce="amax", include_self=True
        )
        # Signed halt margin: positive when predicting FIN on final step or CONT on earlier steps.
        fin_minus_cont = flag_rows[:, fin_id] - flag_rows[:, cont_id]
        signed_halt_margin = torch.where(
            eval_index.flag_is_final, fin_minus_cont, -fin_minus_cont
        )
        mean_halt_margin = float(signed_halt_margin.mean().item())
    else:
        assert (
            eval_index.eos_b is not None
            and eval_index.eos_q is not None
            and eval_index.eos_alpha_mask is not None
        )
        premature_eos = sym_preds == eos_id
        prob_halt_bad = torch.zeros(num_problems, dtype=torch.bool, device=device)
        prob_halt_bad.scatter_reduce_(
            0, eval_index.sym_prob_idx, premature_eos, reduce="amax", include_self=True
        )
        eos_rows = sym_logits[eval_index.eos_b, eval_index.eos_q]  # (P, VOCAB_SIZE)
        eos_preds = eos_rows.argmax(dim=-1)
        prob_halt_bad = prob_halt_bad | (eos_preds != eos_id)

        # Signed halt margin across continue steps (top_alpha - eos) and final halt step (eos - top_alpha).
        cont_top_alpha = (
            sym_rows.masked_fill(~eval_index.sym_alpha_mask, float("-inf"))
            .max(dim=1)
            .values
        )
        cont_margin = cont_top_alpha - sym_rows[:, eos_id]
        eos_top_alpha = (
            eos_rows.masked_fill(~eval_index.eos_alpha_mask, float("-inf"))
            .max(dim=1)
            .values
        )
        halt_margin = eos_rows[:, eos_id] - eos_top_alpha
        mean_halt_margin = float(
            torch.cat([cont_margin, halt_margin], dim=0).mean().item()
        )

    ok_steps = int(sym_ok.sum().item())
    ok_wraps = int((sym_ok & eval_index.sym_is_wrap).sum().item())
    ok_halts = int((~prob_halt_bad).sum().item())
    exact_ok = int((~(prob_sym_bad | prob_halt_bad)).sum().item())

    return {
        "step_accuracy": round(ok_steps / max(1, eval_index.total_steps), 6),
        "wrap_accuracy": (
            round(ok_wraps / eval_index.total_wraps, 6)
            if eval_index.total_wraps > 0
            else None
        ),
        "halt_accuracy": round(ok_halts / max(1, num_problems), 6),
        "exact_match": round(exact_ok / max(1, num_problems), 6),
        "mean_symbol_margin": round(mean_sym_margin, 6),
        "mean_halt_margin": round(mean_halt_margin, 6),
    }


def _compute_section_ablation_means(
    head_outputs: torch.Tensor,  # (L, B, T, H, d_model)
    problems: Sequence[SuccessorProblem],
    lengths: torch.Tensor,  # (B,)
    *,
    include_offset: bool,
) -> torch.Tensor:
    """Compute per-section semantic mean head outputs and broadcast them back to `(L, B, T, H, d_model)`.

    Averaging by token section (`bos`, `alphabet`, `sep_alpha`, `offset`, `sep_offset`,
    `input`, `sep_input`, `output`) avoids mixing incompatible token types across
    variable-layout batches and avoids leaking fixed sequence indices into halt steps.
    """
    n_layers, batch_size, seq_len, n_heads, d_model = head_outputs.shape
    device = head_outputs.device

    sec_ids = torch.full((batch_size, seq_len), -1, dtype=torch.long)
    for b_idx, prob in enumerate(problems):
        length = int(lengths[b_idx].item())
        secs = token_section_ids(
            len(prob.alphabet),
            len(prob.x),
            length,
            include_offset=include_offset,
        )
        sec_ids[b_idx, :length] = torch.tensor(secs, dtype=torch.long)
    sec_ids = sec_ids.to(device)

    section_means = torch.zeros(
        (n_layers, NUM_TOKEN_SECTIONS, n_heads, d_model),
        dtype=head_outputs.dtype,
        device=device,
    )
    for sec in range(NUM_TOKEN_SECTIONS):
        mask = sec_ids == sec  # (B, T)
        count = int(mask.sum().item())
        if count > 0:
            section_means[:, sec, :, :] = head_outputs[:, mask, :, :].mean(dim=1)

    valid_mask = sec_ids >= 0
    clamped = sec_ids.clamp(min=0)
    # Gather (L, B, T, H, d_model) from section_means (L, S, H, d_model).
    gathered = section_means[:, clamped, :, :]
    return gathered * valid_mask[None, :, :, None, None].to(dtype=head_outputs.dtype)


@torch.no_grad()
def _forward_with_mean_ablation(
    model: Transformer,
    batch: Batch,
    keep_mask: torch.Tensor,
    mean_head_outputs: torch.Tensor,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Run forward pass replacing every head with `keep_mask[l, h] == False` by its ablation mean.

    `mean_head_outputs` may have shape `(L, B, T, H, d_model)` (per-example semantic
    section means) or `(L, T, H, d_model)` (shared per-position means).
    """
    _, seq_len = batch.input_ids.shape
    first_block = model.layers[0]
    assert isinstance(first_block, TransformerBlock)
    n_heads = first_block.attn._n_heads

    x = model.embedding(
        batch.input_ids,
        token_type_ids=batch.token_type_ids,
        position_ids=batch.position_ids,
    )
    causal_mask = torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device),
        diagonal=1,
    )

    for l_idx, layer in enumerate(model.layers):
        assert isinstance(layer, TransformerBlock)
        keep_layer = keep_mask[l_idx]  # (H,) bool
        if bool(keep_layer.all()):
            x = layer(x)
            continue

        _, head_out = decompose_layer_attention(layer, x, causal_mask)

        # Replace ablated heads with their semantic-section mean output.
        mean_l = mean_head_outputs[l_idx]
        if mean_l.ndim == 3:
            mean_l = mean_l.unsqueeze(0).expand_as(head_out)
        mask_view = keep_layer.view(1, 1, n_heads, 1)
        mixed_out = torch.where(mask_view, head_out, mean_l)
        x = x + mixed_out.sum(dim=2).to(dtype=x.dtype)
        x = x + layer.ffn(layer.ffn_norm(x))

    if isinstance(model.head, SubspaceLMHead):
        return model.head(x)
    return model.head(x, lengths=None)


@torch.no_grad()
def run_minimal_circuit_pruning(
    model: Transformer,
    problems: Sequence[SuccessorProblem],
    *,
    variant: str,
    include_offset: bool,
    embedding_mode: EmbeddingMode,
    patch_results: dict[str, dict[str, Any] | None],
    device: torch.device,
) -> dict[str, Any]:
    """Run leave-one-out semantic-section mean ablation and evaluate a minimal-circuit faithfulness curve."""
    examples: list[Example] = []
    outputs_list: list[tuple[int, ...]] = []
    for prob in problems:
        ex, outs = build_teacher_forced_example(
            prob,
            variant=variant,
            include_offset=include_offset,
            embedding_mode=embedding_mode,
        )
        examples.append(ex)
        outputs_list.append(outs)

    batch = collate(examples).to(device)
    eval_index = _build_problem_eval_index(
        problems,
        outputs_list,
        variant=variant,
        include_offset=include_offset,
        device=device,
    )
    head_outputs, _, residual_states, baseline_logits = _trace_batch_components(
        model, batch
    )
    baseline = _evaluate_logits_on_problems(
        baseline_logits, eval_index, variant=variant
    )
    baseline_margin = float(baseline["mean_symbol_margin"] or 0.0)
    baseline_halt_margin = float(baseline["mean_halt_margin"] or 0.0)

    n_layers = len(model.layers)
    first_block = model.layers[0]
    assert isinstance(first_block, TransformerBlock)
    n_heads = first_block.attn._n_heads
    total_heads = n_layers * n_heads
    model_dtype = next(model.parameters()).dtype

    ablation_means = _compute_section_ablation_means(
        head_outputs,
        problems,
        batch.lengths,
        include_offset=include_offset,
    )  # (L, B, T, H, d_model)

    # Leave-one-out mean ablation for each head (fast via suffix forward from layer l).
    loo_margin_drop: list[list[float]] = []
    loo_step_acc: list[list[float]] = []
    loo_halt_acc: list[list[float]] = []
    loo_halt_margin_drop: list[list[float]] = []
    for l_idx in range(n_layers):
        post_attn = residual_states[2 * l_idx + 1]
        row_drop: list[float] = []
        row_acc: list[float] = []
        row_halt_acc: list[float] = []
        row_halt_drop: list[float] = []
        for h_idx in range(n_heads):
            mean_h = ablation_means[l_idx, :, :, h_idx, :]
            ablated_x = (post_attn - head_outputs[l_idx, :, :, h_idx, :] + mean_h).to(
                dtype=model_dtype
            )
            ablated_logits = _forward_from_layer(
                model, ablated_x, start_layer=l_idx, run_start_ffn=True
            )
            metrics = _evaluate_logits_on_problems(
                ablated_logits, eval_index, variant=variant
            )
            drop = baseline_margin - float(metrics["mean_symbol_margin"] or 0.0)
            halt_drop = baseline_halt_margin - float(metrics["mean_halt_margin"] or 0.0)
            row_drop.append(round(drop, 6))
            row_acc.append(float(metrics["step_accuracy"] or 0.0))
            row_halt_acc.append(float(metrics["halt_accuracy"] or 0.0))
            row_halt_drop.append(round(halt_drop, 6))
        loo_margin_drop.append(row_drop)
        loo_step_acc.append(row_acc)
        loo_halt_acc.append(row_halt_acc)
        loo_halt_margin_drop.append(row_halt_drop)

    # Rank heads by causal patching recovery + leave-one-out symbol and halt drops.
    max_drop = max(
        1e-6,
        max(abs(v) for row in loo_margin_drop for v in row),
    )
    max_halt_drop = max(
        0.0,
        max(max(0.0, v) for row in loo_halt_margin_drop for v in row),
    )
    scored: list[tuple[float, int, int]] = []
    for l_idx in range(n_layers):
        for h_idx in range(n_heads):
            patch_score = 0.0
            for name in ("swap_xk", "swap_target", "interior_vs_wrap"):
                res = patch_results.get(name)
                if res is not None and not res["invariant"]:
                    patch_score = max(
                        patch_score, abs(float(res["heads"][l_idx][h_idx]))
                    )
            drop_norm = max(0.0, loo_margin_drop[l_idx][h_idx]) / max_drop
            acc_drop = max(
                0.0,
                float(baseline["step_accuracy"] or 0.0) - loo_step_acc[l_idx][h_idx],
            )
            halt_acc_drop = max(
                0.0,
                float(baseline["halt_accuracy"] or 0.0) - loo_halt_acc[l_idx][h_idx],
            )
            halt_drop_norm = (
                max(0.0, loo_halt_margin_drop[l_idx][h_idx]) / max_halt_drop
                if max_halt_drop > 1e-3
                else 0.0
            )
            combined = (
                patch_score
                + 0.5 * drop_norm
                + 2.0 * acc_drop
                + 0.5 * halt_drop_norm
                + 2.0 * halt_acc_drop
            )
            scored.append((combined, l_idx, h_idx))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    ranked_heads = [f"L{l}H{h}" for _, l, h in scored]
    ranked_coords = [(l, h) for _, l, h in scored]

    # Faithfulness sweep over candidate subset sizes k.
    candidate_ks = sorted(
        {
            k
            for k in (1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32, total_heads)
            if 1 <= k <= total_heads
        }
    )
    curve: list[dict[str, Any]] = []
    for k in candidate_ks:
        if k == total_heads:
            curve.append(
                {
                    "num_kept_heads": total_heads,
                    "total_heads": total_heads,
                    "ablated_step_accuracy": baseline["step_accuracy"],
                    "ablated_wrap_accuracy": baseline["wrap_accuracy"],
                    "ablated_halt_accuracy": baseline["halt_accuracy"],
                    "ablated_exact_match": baseline["exact_match"],
                }
            )
            continue
        keep_mask = torch.zeros((n_layers, n_heads), dtype=torch.bool, device=device)
        for l_i, h_i in ranked_coords[:k]:
            keep_mask[l_i, h_i] = True
        ablated_logits = _forward_with_mean_ablation(
            model, batch, keep_mask, ablation_means
        )
        m = _evaluate_logits_on_problems(ablated_logits, eval_index, variant=variant)
        curve.append(
            {
                "num_kept_heads": k,
                "total_heads": total_heads,
                "ablated_step_accuracy": m["step_accuracy"],
                "ablated_wrap_accuracy": m["wrap_accuracy"],
                "ablated_halt_accuracy": m["halt_accuracy"],
                "ablated_exact_match": m["exact_match"],
            }
        )

    # Select minimal faithful subset (>= 95% of baseline step accuracy & >= 90% of baseline EM).
    base_step = float(baseline["step_accuracy"] or 0.0)
    base_em = float(baseline["exact_match"] or 0.0)
    chosen_point = curve[-1]
    if base_step > 0.2:
        for pt in curve:
            step_ok = float(pt["ablated_step_accuracy"] or 0.0) >= 0.95 * base_step
            em_ok = (
                base_em == 0.0
                or float(pt["ablated_exact_match"] or 0.0) >= 0.90 * base_em
            )
            if step_ok and em_ok:
                chosen_point = pt
                break
    else:
        # For collapsed models, keep a small fixed subset for reporting.
        fallback_k = min(8, total_heads)
        chosen_point = min(curve, key=lambda pt: abs(pt["num_kept_heads"] - fallback_k))

    k_min = int(chosen_point["num_kept_heads"])
    return {
        "leave_one_out_margin_drop": loo_margin_drop,
        "leave_one_out_step_acc": loo_step_acc,
        "leave_one_out_halt_acc": loo_halt_acc,
        "ranked_heads": ranked_heads,
        "baseline": {
            "step_accuracy": baseline["step_accuracy"],
            "wrap_accuracy": baseline["wrap_accuracy"],
            "halt_accuracy": baseline["halt_accuracy"],
            "exact_match": baseline["exact_match"],
        },
        "faithfulness_curve": curve,
        "minimal_circuit": {
            "kept_heads": ranked_heads[:k_min],
            "num_kept_heads": k_min,
            "total_heads": total_heads,
            "ablated_step_accuracy": chosen_point["ablated_step_accuracy"],
            "ablated_wrap_accuracy": chosen_point["ablated_wrap_accuracy"],
            "ablated_halt_accuracy": chosen_point["ablated_halt_accuracy"],
            "ablated_exact_match": chosen_point["ablated_exact_match"],
        },
    }


@torch.no_grad()
def run_path_patching_graph(
    model: Transformer,
    pairs: Sequence[CounterfactualPair],
    *,
    active_heads: Sequence[tuple[int, int]],
    head_roles_data: dict[str, Any],
    dla_data: dict[str, Any],
    patch_results: dict[str, dict[str, Any] | None],
    ablation_data: dict[str, Any],
    source_intervention: str,
    device: torch.device,
    edge_threshold: float = 0.03,
) -> dict[str, Any]:
    """Measure pairwise `(L1, H1) -> (L2, H2)` Q/K/V composition edges and direct `-> logits` edges."""
    n_layers = len(model.layers)
    first_block = model.layers[0]
    assert isinstance(first_block, TransformerBlock)
    n_heads = first_block.attn._n_heads
    d_head = first_block.attn._d_head
    d_model = model.d_model
    scale = 1.0 / math.sqrt(d_head)
    model_dtype = next(model.parameters()).dtype

    minimal_set = set(ablation_data["minimal_circuit"]["kept_heads"])
    roles_list: list[str] = head_roles_data["roles"]
    role_mean = (
        head_roles_data["slices"]["all_symbol_steps"]["mean"]
        if head_roles_data["slices"].get("all_symbol_steps") is not None
        else None
    )
    dla_int = dla_data["metrics"]["symbol_margin"].get("interior")
    dla_wrap = dla_data["metrics"]["symbol_margin"].get("wrap_around")
    dla_halt = dla_data["metrics"]["halt_margin"].get("halt")
    loo_drop = ablation_data["leave_one_out_margin_drop"]

    nodes: list[dict[str, Any]] = []
    for l_idx, h_idx in active_heads:
        dom_role = "mixed"
        dom_weight = 0.0
        if role_mean is not None:
            vec = role_mean[l_idx][h_idx]
            best_i = max(range(len(vec)), key=lambda idx: vec[idx])
            dom_role = roles_list[best_i]
            dom_weight = float(vec[best_i])
        node_id = f"L{l_idx}H{h_idx}"
        swap_xk_res = patch_results.get("swap_xk")
        swap_target_res = patch_results.get("swap_target")
        boundary_res = patch_results.get("interior_vs_wrap")
        nodes.append(
            {
                "id": node_id,
                "layer": l_idx,
                "head": h_idx,
                "kind": "head",
                "dominant_role": dom_role,
                "dominant_role_weight": round(dom_weight, 4),
                "patch_swap_xk": (
                    swap_xk_res["heads"][l_idx][h_idx]
                    if swap_xk_res is not None
                    else None
                ),
                "patch_swap_target": (
                    swap_target_res["heads"][l_idx][h_idx]
                    if swap_target_res is not None
                    else None
                ),
                "patch_interior_vs_wrap": (
                    boundary_res["heads"][l_idx][h_idx]
                    if boundary_res is not None
                    else None
                ),
                "dla_interior": (
                    dla_int["heads"][l_idx][h_idx] if dla_int is not None else None
                ),
                "dla_wrap": (
                    dla_wrap["heads"][l_idx][h_idx] if dla_wrap is not None else None
                ),
                "dla_halt": (
                    dla_halt["heads"][l_idx][h_idx] if dla_halt is not None else None
                ),
                "loo_margin_drop": loo_drop[l_idx][h_idx],
                "in_minimal_circuit": node_id in minimal_set,
            }
        )

    edges: list[dict[str, Any]] = []
    if not pairs or not active_heads:
        return {
            "source_intervention": source_intervention,
            "edge_threshold": edge_threshold,
            "nodes": nodes,
            "edges": edges,
        }

    clean_batch = collate([p.clean_example for p in pairs]).to(device)
    corrupt_batch = collate([p.corrupt_example for p in pairs]).to(device)
    pair_index = _build_pair_eval_index(pairs, device)
    batch_size, seq_len = clean_batch.input_ids.shape
    causal_mask = torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
        diagonal=1,
    )

    clean_heads, _, clean_res, clean_logits = _trace_batch_components(
        model, clean_batch
    )
    corrupt_heads, _, _, corrupt_logits = _trace_batch_components(model, corrupt_batch)

    clean_metric = _score_pairs_metric(_extract_symbol_logits(clean_logits), pair_index)
    corrupt_metric = _score_pairs_metric(
        _extract_symbol_logits(corrupt_logits), pair_index
    )
    denom = clean_metric - corrupt_metric
    if abs(denom) < _INVARIANT_DELTA_THRESHOLD:
        return {
            "source_intervention": source_intervention,
            "edge_threshold": edge_threshold,
            "nodes": nodes,
            "edges": edges,
        }

    # Precompute clean per-layer attn_norm outputs and clean Q, K, V per layer.
    clean_q: list[torch.Tensor] = []
    clean_k: list[torch.Tensor] = []
    clean_v: list[torch.Tensor] = []
    clean_attn_totals: list[torch.Tensor] = []
    head_shape = (batch_size, seq_len, n_heads, d_head)
    rope_positions = torch.arange(seq_len, device=device).unsqueeze(0)
    for l_idx in range(n_layers):
        layer = model.layers[l_idx]
        assert isinstance(layer, TransformerBlock)
        h_clean = layer.attn_norm(clean_res[2 * l_idx].to(dtype=model_dtype))
        q_l = layer.attn.q_proj(h_clean).view(head_shape).transpose(1, 2)
        k_l = layer.attn.k_proj(h_clean).view(head_shape).transpose(1, 2)
        if layer.attn.use_rope:
            q_l, k_l = apply_rope(q_l, k_l, rope_positions)
        q_l = apply_ssmax_q_scale(q_l, layer.attn)
        clean_q.append(q_l.float())
        clean_k.append(k_l.float())
        clean_v.append(
            layer.attn.v_proj(h_clean).view(head_shape).transpose(1, 2).float()
        )
        clean_attn_totals.append(clean_heads[l_idx].sum(dim=2))  # (B, T, d_model)

    x_final_clean = clean_res[-1]

    # For each active sender (l1, h1):
    # 1. Measure direct edge (l1, h1) -> logits.
    # 2. Propagate sender corruption through intermediate FFNs (freezing all other attention heads at clean),
    #    then path-patch into every downstream active receiver (l2, h2) via Q, K, and V.
    for l1, h1 in active_heads:
        # Direct path to logits (corrupt only (l1, h1) directly in x_final).
        x_direct = (
            x_final_clean
            - clean_heads[l1, :, :, h1, :]
            + corrupt_heads[l1, :, :, h1, :]
        ).to(dtype=model_dtype)
        direct_logits = (
            model.head(x_direct)
            if isinstance(model.head, SubspaceLMHead)
            else model.head(x_direct, lengths=None)
        )
        direct_metric = _score_pairs_metric(
            _extract_symbol_logits(direct_logits), pair_index
        )
        direct_strength = (clean_metric - direct_metric) / denom
        if abs(direct_strength) >= edge_threshold:
            edges.append(
                {
                    "source": f"L{l1}H{h1}",
                    "target": "logits",
                    "channel": "direct",
                    "strength": round(direct_strength, 4),
                }
            )

        receivers = [(l2, h2) for (l2, h2) in active_heads if l2 > l1]
        if not receivers:
            continue

        max_recv_layer = max(l2 for l2, _ in receivers)
        # Forward pass with ONLY sender (l1, h1) corrupted; intermediate heads frozen at clean, FFNs free.
        x = (
            clean_res[2 * l1 + 1]
            - clean_heads[l1, :, :, h1, :]
            + corrupt_heads[l1, :, :, h1, :]
        ).to(dtype=model_dtype)
        layer_l1 = model.layers[l1]
        assert isinstance(layer_l1, TransformerBlock)
        x = x + layer_l1.ffn(layer_l1.ffn_norm(x))

        sender_pre_attn: dict[int, torch.Tensor] = {}
        for m in range(l1 + 1, max_recv_layer + 1):
            sender_pre_attn[m] = x
            if m < max_recv_layer:
                x = x + clean_attn_totals[m].to(dtype=model_dtype)
                layer_m = model.layers[m]
                assert isinstance(layer_m, TransformerBlock)
                x = x + layer_m.ffn(layer_m.ffn_norm(x))

        # Precompute attn_norm(sender_pre_attn[l2]) once per unique receiver layer.
        normed_by_layer: dict[int, torch.Tensor] = {}
        for l2 in {r_l for r_l, _ in receivers}:
            layer_l2 = model.layers[l2]
            assert isinstance(layer_l2, TransformerBlock)
            normed_by_layer[l2] = layer_l2.attn_norm(sender_pre_attn[l2])

        for l2, h2 in receivers:
            layer_l2 = model.layers[l2]
            assert isinstance(layer_l2, TransformerBlock)
            h_sender = normed_by_layer[l2]

            w_q_h2 = layer_l2.attn.q_proj.weight.view(n_heads, d_head, d_model)[h2]
            w_k_h2 = layer_l2.attn.k_proj.weight.view(n_heads, d_head, d_model)[h2]
            w_v_h2 = layer_l2.attn.v_proj.weight.view(n_heads, d_head, d_model)[h2]
            w_o_h2 = layer_l2.attn.out_proj.weight.float().view(
                d_model, n_heads, d_head
            )[:, h2, :]  # (d_model, d_head)

            q_clean = clean_q[l2][:, h2, :, :]  # (B, T, d_head)
            k_clean = clean_k[l2][:, h2, :, :]
            v_clean = clean_v[l2][:, h2, :, :]

            q_send = torch.matmul(h_sender, w_q_h2.transpose(0, 1))
            k_send = torch.matmul(h_sender, w_k_h2.transpose(0, 1))
            if layer_l2.attn.use_rope:
                q_send, k_send = apply_rope(q_send, k_send, rope_positions)
            q_send = apply_ssmax_q_scale(q_send, layer_l2.attn, head_idx=h2).float()
            k_send = k_send.float()
            v_send = torch.matmul(h_sender, w_v_h2.transpose(0, 1)).float()

            for channel, (q_use, k_use, v_use) in (
                ("Q", (q_send, k_clean, v_clean)),
                ("K", (q_clean, k_send, v_clean)),
                ("V", (q_clean, k_clean, v_send)),
            ):
                scores = torch.matmul(q_use, k_use.transpose(-2, -1)) * scale
                scores = scores.masked_fill(causal_mask, float("-inf"))
                weights = torch.softmax(scores, dim=-1)
                ctx = torch.matmul(weights, v_use)  # (B, T, d_head)
                patched_r_out = torch.matmul(
                    ctx, w_o_h2.transpose(0, 1)
                )  # (B, T, d_model)

                x_post_l2 = (
                    clean_res[2 * l2 + 1] - clean_heads[l2, :, :, h2, :] + patched_r_out
                ).to(dtype=model_dtype)
                patched_logits = _forward_from_layer(
                    model, x_post_l2, start_layer=l2, run_start_ffn=True
                )
                patched_metric = _score_pairs_metric(
                    _extract_symbol_logits(patched_logits), pair_index
                )
                strength = (clean_metric - patched_metric) / denom
                if abs(strength) >= edge_threshold:
                    edges.append(
                        {
                            "source": f"L{l1}H{h1}",
                            "target": f"L{l2}H{h2}",
                            "channel": channel,
                            "strength": round(strength, 4),
                        }
                    )

    edges.sort(key=lambda e: (-abs(float(e["strength"])), e["source"], e["target"]))
    return {
        "source_intervention": source_intervention,
        "edge_threshold": edge_threshold,
        "nodes": nodes,
        "edges": edges,
    }


@torch.no_grad()
def analyse_causal_circuit(
    model: Transformer,
    problems: Sequence[SuccessorProblem],
    *,
    variant: str,
    include_offset: bool,
    embedding_mode: EmbeddingMode,
    head_roles_data: dict[str, Any],
    dla_data: dict[str, Any],
    symbol_pool: Sequence[int] = SymbolSet.ALL,
    num_pairs: int = 24,
    max_active_heads: int = 12,
    edge_threshold: float = 0.03,
    seed: int | str = 0,
) -> dict[str, Any]:
    """Run causal analyses (activation patching, mean-ablation pruning, and path-patching DAG)."""
    device = model.device
    model.eval()

    pairs_by_name: dict[str, list[CounterfactualPair]] = {}
    patch_results: dict[str, dict[str, Any] | None] = {}
    for name in INTERVENTION_NAMES:
        pairs = build_counterfactual_pairs(
            problems,
            name,
            variant=variant,
            include_offset=include_offset,
            embedding_mode=embedding_mode,
            symbol_pool=symbol_pool,
            max_pairs=num_pairs,
            seed=seed,
        )
        pairs_by_name[name] = pairs
        patch_results[name] = run_activation_patching(model, pairs, device=device)

    ablation_data = run_minimal_circuit_pruning(
        model,
        problems,
        variant=variant,
        include_offset=include_offset,
        embedding_mode=embedding_mode,
        patch_results=patch_results,
        device=device,
    )

    # Select active heads for pairwise path patching: minimal circuit heads capped at max_active_heads,
    # padded up to at least min(8, total_heads) from the ranked list so DAG shows key interactions.
    ranked_heads: list[str] = ablation_data["ranked_heads"]
    min_k = ablation_data["minimal_circuit"]["num_kept_heads"]
    n_active = min(max_active_heads, max(min(8, len(ranked_heads)), min_k))
    active_coords: list[tuple[int, int]] = []
    for head_id in ranked_heads[:n_active]:
        l_str, h_str = head_id[1:].split("H")
        active_coords.append((int(l_str), int(h_str)))
    active_coords.sort()

    # Choose the strongest non-invariant intervention (defaulting to swap_xk) for path patching.
    source_name = "swap_xk"
    default_res = patch_results.get(source_name)
    if default_res is None or default_res["invariant"]:
        for candidate in ("swap_target", "interior_vs_wrap", "swap_xk"):
            res = patch_results.get(candidate)
            if res is not None and not res["invariant"]:
                source_name = candidate
                break

    graph_data = run_path_patching_graph(
        model,
        pairs_by_name.get(source_name, []),
        active_heads=active_coords,
        head_roles_data=head_roles_data,
        dla_data=dla_data,
        patch_results=patch_results,
        ablation_data=ablation_data,
        source_intervention=source_name,
        device=device,
        edge_threshold=edge_threshold,
    )

    return {
        "num_pairs": num_pairs,
        "interventions": patch_results,
        "ablation": ablation_data,
        "graph": graph_data,
    }
