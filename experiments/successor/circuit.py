"""Activation tracing, Level 1–3 circuit analysis, and `circuit.json` CLI for saved `successor` checkpoints.

Traces a trained `successor` `Transformer` in read-only mode, producing a
self-contained `circuit.json` artefact with:
- Level 1 semantic head-role attention matrices (`head_roles`)
- Level 2a exact additive Direct Logit Attribution (`dla`)
- Level 2b orthogonal subspace read/write energy (`subspace_flow`)
- Level 2c showcase examples with per-sublayer logit lens and attention matrices (`examples`)
- Level 3 causal patching, mean-ablation pruning, and Q/K/V path-patching DAG (`causal`)
"""

import argparse
import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from experiments.successor.config import SuccessorClsConfig
from experiments.successor.evaluate_corruption import load_successor_model_from_run_dir
from experiments.successor.inputs import (
    EmbeddingMode,
    SuccessorProblem,
    TokenType,
    build_example,
    iter_problems,
)
from experiments.successor.reference import reference_step
from yessir.alphabet import SymbolSet
from yessir.batch import collate
from yessir.blocks import TransformerBlock, apply_rope
from yessir.embedding import SubspaceEmbedding
from yessir.example import Example
from yessir.heads import HeadType, ParallelClassificationHead, SubspaceLMHead
from yessir.metrics import json_safe
from yessir.model import Transformer
from yessir.special_tokens import SpecialToken
from yessir.training import autocast_context, resolve_dtype
from yessir.vocab import MAX_TOKEN_TYPES, VOCAB_SIZE

SCHEMA_VERSION = 2
NUM_TOKEN_SECTIONS = 8

_SPECIAL_SHORT_LABELS: dict[int, str] = {
    int(SpecialToken.BOS): "[BOS]",
    int(SpecialToken.SEP): "[SEP]",
    int(SpecialToken.EOS): "[EOS]",
    int(SpecialToken.PAD): "[PAD]",
    int(SpecialToken.FLAG_CONTINUE): "[CONT]",
    int(SpecialToken.FLAG_FINISHED): "[FIN]",
}

_SECTION_NAMES: dict[int, str] = {
    int(TokenType.SPECIAL): "special",
    int(TokenType.ALPHABET): "alphabet",
    int(TokenType.INPUT): "input",
    int(TokenType.OUTPUT): "output",
    int(TokenType.OFFSET): "offset",
}


@dataclass(frozen=True)
class ForwardTrace:
    """Intermediate activations and outputs captured during a traced `Transformer` forward pass.

    Attributes:
        attn_weights: Float32 tensor `(n_layers, B, n_heads, T, T)` of causal attention weights.
        head_outputs: Float32 tensor `(n_layers, B, T, n_heads, d_model)` of per-head
            contributions to the residual stream (`sum_h head_outputs == attn(norm(x))`).
        ffn_outputs: Float32 tensor `(n_layers, B, T, d_model)` of FFN residual contributions.
        residual_states: Float32 tensor `(2 * n_layers + 1, B, T, d_model)` capturing the
            residual stream after embedding (`0`), after each layer's attention (`2 * l + 1`),
            and after each layer's FFN (`2 * l + 2`).
        final_rms_inv: Float32 tensor `(B, T, 1)` holding the exact reciprocal RMS denominator
            `rsqrt(mean(x_final^2) + eps)` at `model.head.norm`.
        logits: Final head logits matching `model.forward(..., lengths=None)`.
    """

    attn_weights: torch.Tensor
    head_outputs: torch.Tensor
    ffn_outputs: torch.Tensor
    residual_states: torch.Tensor
    final_rms_inv: torch.Tensor
    logits: torch.Tensor | tuple[torch.Tensor, ...]


def format_circuit_token(token_id: int) -> str:
    """Format a byte token id for compact display in `circuit.json` and visualisations."""
    if token_id in _SPECIAL_SHORT_LABELS:
        return _SPECIAL_SHORT_LABELS[token_id]
    if 0x21 <= token_id <= 0x7E:
        return chr(token_id)
    return f"0x{token_id:02x}"


def get_subspace_slices(embedding: SubspaceEmbedding) -> dict[str, tuple[int, int]]:
    """Return active orthogonal subspace `[start, end)` coordinate boundaries for `embedding`."""
    slices: dict[str, tuple[int, int]] = {"symbol": (0, VOCAB_SIZE)}
    cursor = VOCAB_SIZE
    if embedding._use_token_type:
        slices["token_type"] = (cursor, cursor + MAX_TOKEN_TYPES)
        cursor += MAX_TOKEN_TYPES
    if embedding._d_position > 0:
        slices["position"] = (cursor, cursor + embedding._d_position)
        cursor += embedding._d_position
    if embedding._d_scratch > 0:
        slices["scratch"] = (cursor, cursor + embedding._d_scratch)
        cursor += embedding._d_scratch
    if cursor != embedding.d_model:
        raise RuntimeError(
            f"subspace slice total ({cursor}) does not match d_model ({embedding.d_model})"
        )
    return slices


def sequence_layout(base: int, x_len: int, *, include_offset: bool) -> tuple[int, int]:
    """Return `(x_start, sep_input_pos)` for a `successor` prompt with `base` and `x_len`."""
    x_start = base + 4 if include_offset else base + 2
    sep_input_pos = x_start + x_len
    return x_start, sep_input_pos


def token_section_ids(
    base: int, x_len: int, seq_len: int, *, include_offset: bool
) -> list[int]:
    """Assign each position in `0 .. seq_len - 1` to its semantic section id in `0 .. NUM_TOKEN_SECTIONS - 1`.

    Sections: 0=bos, 1=alphabet, 2=sep_alpha, 3=offset, 4=sep_offset,
    5=input, 6=sep_input, 7=output.
    """
    x_start, sep_input_pos = sequence_layout(base, x_len, include_offset=include_offset)
    sections: list[int] = []
    for pos in range(seq_len):
        if pos == 0:
            sections.append(0)
        elif 1 <= pos <= base:
            sections.append(1)
        elif pos == base + 1:
            sections.append(2)
        elif include_offset and pos == base + 2:
            sections.append(3)
        elif include_offset and pos == base + 3:
            sections.append(4)
        elif x_start <= pos < sep_input_pos:
            sections.append(5)
        elif pos == sep_input_pos:
            sections.append(6)
        else:
            sections.append(7)
    return sections


def apply_ssmax_q_scale(
    q: torch.Tensor,
    attn: Any,
    *,
    head_idx: int | None = None,
) -> torch.Tensor:
    """Apply optional `ssmax_scale * log(n_visible)` scaling to query tensor `q`.

    Supports both multi-head `(B, H, T, d_head)` (`head_idx=None`) and single-head
    `(B, T, d_head)` (`head_idx=<int>`). Returns `q` unchanged when `attn` has no
    `ssmax_scale` parameter.
    """
    ssmax_scale = getattr(attn, "ssmax_scale", None)
    if ssmax_scale is None:
        return q
    seq_len = int(q.size(-2))
    log_n = torch.log(
        torch.arange(1, seq_len + 1, device=q.device, dtype=torch.float32)
    )
    if head_idx is None:
        scale = ssmax_scale.float().view(1, -1, 1, 1) * log_n.view(1, 1, seq_len, 1)
    else:
        scale = ssmax_scale.float()[head_idx] * log_n.view(1, seq_len, 1)
    return (q.float() * scale).to(dtype=q.dtype)


def decompose_layer_attention(
    layer: TransformerBlock,
    x: torch.Tensor,
    causal_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `layer.attn` on `layer.attn_norm(x)` and return `(attn_weights, head_outputs)`.

    `attn_weights` has shape `(B, H, T, T)` (float32) and `head_outputs` has shape
    `(B, T, H, d_model)` (float32) such that `head_outputs.sum(dim=2)` matches
    `layer.attn(layer.attn_norm(x))`.
    """
    batch_size, seq_len, d_model = x.shape
    n_heads = layer.attn._n_heads
    d_head = layer.attn._d_head
    scale = 1.0 / math.sqrt(d_head)
    head_shape = (batch_size, seq_len, n_heads, d_head)

    h_attn = layer.attn_norm(x)
    q = layer.attn.q_proj(h_attn).view(head_shape).transpose(1, 2)
    k = layer.attn.k_proj(h_attn).view(head_shape).transpose(1, 2)
    v = layer.attn.v_proj(h_attn).view(head_shape).transpose(1, 2)
    if layer.attn.use_rope:
        positions = torch.arange(seq_len, device=q.device).unsqueeze(0)
        q, k = apply_rope(q, k, positions)
    q = apply_ssmax_q_scale(q, layer.attn)

    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    scores = scores.masked_fill(causal_mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)  # (B, H, T, T) float32
    ctx = torch.matmul(weights, v.float())  # (B, H, T, d_head) float32

    # Decompose out_proj(concat(ctx_h)) into exact per-head additive contributions.
    w_out = layer.attn.out_proj.weight.float().view(d_model, n_heads, d_head)
    head_out = torch.einsum("bhtd,mhd->bthm", ctx, w_out)  # (B, T, H, d_model)
    return weights, head_out


@torch.no_grad()
def trace_forward(
    model: Transformer,
    input_ids: torch.Tensor,
    token_type_ids: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> ForwardTrace:
    """Run a read-only traced forward pass recording attention weights, per-head outputs, FFNs, and residual states."""
    _, seq_len = input_ids.shape

    x = model.embedding(
        input_ids,
        token_type_ids=token_type_ids,
        position_ids=position_ids,
    )
    causal_mask = torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device),
        diagonal=1,
    )

    attn_weights_list: list[torch.Tensor] = []
    head_outputs_list: list[torch.Tensor] = []
    ffn_outputs_list: list[torch.Tensor] = []
    residual_states_list: list[torch.Tensor] = [x.float()]

    for layer in model.layers:
        assert isinstance(layer, TransformerBlock)
        weights, head_out = decompose_layer_attention(layer, x, causal_mask)
        attn_out = head_out.sum(dim=2).to(dtype=x.dtype)

        x = x + attn_out
        attn_weights_list.append(weights)
        head_outputs_list.append(head_out)
        residual_states_list.append(x.float())

        ffn_out = layer.ffn(layer.ffn_norm(x))
        x = x + ffn_out
        ffn_outputs_list.append(ffn_out.float())
        residual_states_list.append(x.float())

    x_final_fp32 = x.float()
    final_rms_inv = torch.rsqrt(
        x_final_fp32.pow(2).mean(dim=-1, keepdim=True) + model.head.norm._eps
    )

    logits: torch.Tensor | tuple[torch.Tensor, ...]
    if isinstance(model.head, SubspaceLMHead):
        logits = (x_final_fp32 * final_rms_inv)[:, :, :VOCAB_SIZE].to(dtype=x.dtype)
    else:
        assert isinstance(model.head, ParallelClassificationHead)
        assert model.head.norm.weight is not None
        h_norm = (x_final_fp32 * final_rms_inv * model.head.norm.weight.float()).to(
            dtype=x.dtype
        )
        logits = tuple(head(h_norm) for head in model.head.heads)

    return ForwardTrace(
        attn_weights=torch.stack(attn_weights_list, dim=0),
        head_outputs=torch.stack(head_outputs_list, dim=0),
        ffn_outputs=torch.stack(ffn_outputs_list, dim=0),
        residual_states=torch.stack(residual_states_list, dim=0),
        final_rms_inv=final_rms_inv,
        logits=logits,
    )


def project_residual_with_fixed_rms(
    model: Transformer,
    component: torch.Tensor,
    rms_inv: torch.Tensor,
    *,
    head_index: int = 0,
) -> torch.Tensor:
    """Project residual vector(s) `component` `(..., d_model)` to logits using fixed `rms_inv` `(..., 1)`.

    Because both `SubspaceLMHead` and `ParallelClassificationHead` are bias-free linear maps
    after RMS scaling, holding `rms_inv` fixed from the full forward pass makes logit
    projection strictly additive across residual components.
    """
    scaled = component.float() * rms_inv.float()
    if isinstance(model.head, SubspaceLMHead):
        if head_index != 0:
            raise IndexError(f"SubspaceLMHead only has head_index=0, got {head_index}")
        return scaled[..., :VOCAB_SIZE]
    assert isinstance(model.head, ParallelClassificationHead)
    assert model.head.norm.weight is not None
    normed = scaled * model.head.norm.weight.float()
    head = model.head.heads[head_index]
    assert isinstance(head, torch.nn.Linear)
    return torch.matmul(normed, head.weight.float().transpose(0, 1))


def semantic_role_names(*, include_offset: bool) -> tuple[str, ...]:
    """Return the ordered tuple of mutually exclusive semantic key roles."""
    if include_offset:
        return (
            "bos",
            "alpha_match",
            "alpha_target",
            "alpha_other",
            "sep_alpha",
            "offset",
            "sep_offset",
            "x_curr",
            "x_prev",
            "x_other",
            "sep_input",
            "out_prev",
            "out_other",
        )
    return (
        "bos",
        "alpha_match",
        "alpha_target",
        "alpha_other",
        "sep_alpha",
        "x_curr",
        "x_prev",
        "x_other",
        "sep_input",
        "out_prev",
        "out_other",
    )


def classify_key_roles(
    problem: SuccessorProblem,
    step_k: int,
    *,
    include_offset: bool,
) -> list[str]:
    """Assign a mutually exclusive semantic role to every key position `0 .. query_pos`.

    For `0 <= step_k < L`, predicts `o_{step_k} = s_{(i + n) mod B}` from `x_{step_k} = s_i`.
    When `n == 0`, the alphabet slot `1 + i` is both match and target; it is labelled
    `"alpha_target"` so roles stay mutually exclusive and attention weights sum to `1.0`.
    For `step_k == L` (the `ar` `[EOS]` halt step), there is no active `x_k` or alphabet target,
    and `x_{L-1}` is labelled `"x_prev"`.
    """
    base = len(problem.alphabet)
    x_len = len(problem.x)
    if not (0 <= step_k <= x_len):
        raise ValueError(f"step_k ({step_k}) must lie in 0..{x_len}")

    x_start, sep_input_pos = sequence_layout(base, x_len, include_offset=include_offset)
    query_pos = sep_input_pos + step_k

    alpha_match_pos: int | None = None
    alpha_target_pos: int | None = None
    x_curr_pos: int | None = None
    x_prev_pos: int | None = (x_start + step_k - 1) if step_k > 0 else None

    if step_k < x_len:
        rank = problem.alphabet.index(problem.x[step_k])
        target_rank = (rank + problem.offset) % base
        alpha_target_pos = 1 + target_rank
        if target_rank != rank:
            alpha_match_pos = 1 + rank
        x_curr_pos = x_start + step_k

    roles: list[str] = []
    for pos in range(query_pos + 1):
        if pos == 0:
            roles.append("bos")
        elif 1 <= pos <= base:
            if pos == alpha_target_pos:
                roles.append("alpha_target")
            elif pos == alpha_match_pos:
                roles.append("alpha_match")
            else:
                roles.append("alpha_other")
        elif pos == base + 1:
            roles.append("sep_alpha")
        elif include_offset and pos == base + 2:
            roles.append("offset")
        elif include_offset and pos == base + 3:
            roles.append("sep_offset")
        elif x_start <= pos < sep_input_pos:
            if pos == x_curr_pos:
                roles.append("x_curr")
            elif pos == x_prev_pos:
                roles.append("x_prev")
            else:
                roles.append("x_other")
        elif pos == sep_input_pos:
            roles.append("sep_input")
        elif pos == query_pos:
            roles.append("out_prev")
        else:
            roles.append("out_other")
    return roles


def build_forced_example(
    alphabet: Sequence[int],
    x: Sequence[int],
    output: Sequence[int],
    *,
    variant: str,
    offset: int,
    include_offset: bool,
    embedding_mode: EmbeddingMode,
) -> Example:
    """Build a single teacher-forced `Example` for `ar` or `cls`."""
    return build_example(
        alphabet,
        x,
        output=output,
        offset=offset if include_offset else None,
        embedding_mode=EmbeddingMode.NOPE if variant == "ar" else embedding_mode,
    )


def build_teacher_forced_example(
    problem: SuccessorProblem,
    *,
    variant: str,
    include_offset: bool,
    embedding_mode: EmbeddingMode,
) -> tuple[Example, tuple[int, ...]]:
    """Build the full teacher-forced `Example` and reference `o_0 .. o_{L-1}` tuple."""
    outputs = tuple(
        reference_step(problem.alphabet, problem.x, k, offset=problem.offset)[0]
        for k in range(len(problem.x))
    )
    # `ar` needs o_0..o_{L-1} in the input so the final position predicts [EOS];
    # `cls` needs o_0..o_{L-2} so query positions P-1..P+L-2 predict steps 0..L-1.
    input_outputs = outputs if variant == "ar" else outputs[:-1]
    ex = build_forced_example(
        problem.alphabet,
        problem.x,
        input_outputs,
        variant=variant,
        offset=problem.offset,
        include_offset=include_offset,
        embedding_mode=embedding_mode,
    )
    return ex, outputs


def _energy_fractions(
    tensor: torch.Tensor,
    slices: dict[str, tuple[int, int]],
    *,
    dim: int,
) -> dict[str, float]:
    """Compute squared-norm fractions along `dim` across orthogonal `slices` (summing to 1.0)."""
    fp32 = tensor.float()
    total_energy = float(fp32.pow(2).sum().item())
    if total_energy <= 0.0:
        return {name: 0.0 for name in slices}
    result: dict[str, float] = {}
    for name, (start, end) in slices.items():
        part = fp32.narrow(dim, start, end - start)
        result[name] = float(part.pow(2).sum().item()) / total_energy
    return result


@torch.no_grad()
def compute_static_subspace_weights(
    model: Transformer,
    slices: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    """Compute per-layer/per-head static weight energy fractions across orthogonal subspaces."""
    n_layers = len(model.layers)
    first_block = model.layers[0]
    assert isinstance(first_block, TransformerBlock)
    n_heads = first_block.attn._n_heads
    d_head = first_block.attn._d_head
    d_model = model.d_model

    q_read: list[list[dict[str, float]]] = []
    k_read: list[list[dict[str, float]]] = []
    v_read: list[list[dict[str, float]]] = []
    o_write: list[list[dict[str, float]]] = []
    ffn_gate_read: list[dict[str, float]] = []
    ffn_up_read: list[dict[str, float]] = []
    ffn_down_write: list[dict[str, float]] = []

    for layer_idx in range(n_layers):
        layer = model.layers[layer_idx]
        assert isinstance(layer, TransformerBlock)

        wq = layer.attn.q_proj.weight.detach().view(n_heads, d_head, d_model)
        wk = layer.attn.k_proj.weight.detach().view(n_heads, d_head, d_model)
        wv = layer.attn.v_proj.weight.detach().view(n_heads, d_head, d_model)
        wo = layer.attn.out_proj.weight.detach().view(d_model, n_heads, d_head)

        q_read.append([_energy_fractions(wq[h], slices, dim=1) for h in range(n_heads)])
        k_read.append([_energy_fractions(wk[h], slices, dim=1) for h in range(n_heads)])
        v_read.append([_energy_fractions(wv[h], slices, dim=1) for h in range(n_heads)])
        o_write.append(
            [_energy_fractions(wo[:, h, :], slices, dim=0) for h in range(n_heads)]
        )

        ffn_gate_read.append(
            _energy_fractions(layer.ffn.gate_proj.weight.detach(), slices, dim=1)
        )
        ffn_up_read.append(
            _energy_fractions(layer.ffn.up_proj.weight.detach(), slices, dim=1)
        )
        ffn_down_write.append(
            _energy_fractions(layer.ffn.down_proj.weight.detach(), slices, dim=0)
        )

    head_read: dict[str, dict[str, float]] = {}
    if isinstance(model.head, SubspaceLMHead):
        head_read["lm"] = {name: (1.0 if name == "symbol" else 0.0) for name in slices}
    else:
        assert isinstance(model.head, ParallelClassificationHead)
        head_names = ("symbol", "flag")
        for idx, head in enumerate(model.head.heads):
            assert isinstance(head, torch.nn.Linear)
            label = head_names[idx] if idx < len(head_names) else f"head_{idx}"
            head_read[label] = _energy_fractions(head.weight.detach(), slices, dim=1)

    return {
        "q_read": q_read,
        "k_read": k_read,
        "v_read": v_read,
        "o_write": o_write,
        "ffn_gate_read": ffn_gate_read,
        "ffn_up_read": ffn_up_read,
        "ffn_down_write": ffn_down_write,
        "head_read": head_read,
    }


def _round_num(value: float, digits: int = 4) -> float | int:
    rounded = round(float(value), digits)
    return 0 if rounded == 0.0 else rounded


def _round_matrix_4d(tensor: torch.Tensor, digits: int = 4) -> list[Any]:
    """Convert a 4D `(L, H, T, T)` float tensor into a compact rounded nested list."""
    raw = tensor.detach().cpu().tolist()
    return [
        [
            [[_round_num(val, digits) for val in row] for row in head_mat]
            for head_mat in layer_mat
        ]
        for layer_mat in raw
    ]


class _DlaAccumulator:
    """Running sum of exact additive DLA contributions across residual components."""

    def __init__(self, n_layers: int, n_heads: int) -> None:
        self.count = 0
        self.emb = 0.0
        self.heads = torch.zeros((n_layers, n_heads), dtype=torch.float64)
        self.ffns = torch.zeros((n_layers,), dtype=torch.float64)

    def add(
        self,
        emb_val: float,
        head_vals: torch.Tensor,
        ffn_vals: torch.Tensor,
    ) -> None:
        self.count += 1
        self.emb += emb_val
        self.heads += head_vals.to(dtype=torch.float64, device="cpu")
        self.ffns += ffn_vals.to(dtype=torch.float64, device="cpu")

    def to_dict(self) -> dict[str, Any] | None:
        if self.count == 0:
            return None
        inv = 1.0 / self.count
        emb_mean = self.emb * inv
        heads_mean = (self.heads * inv).tolist()
        ffns_mean = (self.ffns * inv).tolist()
        total = (
            emb_mean
            + float(self.heads.sum().item()) * inv
            + float(self.ffns.sum().item()) * inv
        )
        return {
            "count": self.count,
            "emb": round(emb_mean, 6),
            "heads": [[round(v, 6) for v in row] for row in heads_mean],
            "ffns": [round(v, 6) for v in ffns_mean],
            "total": round(total, 6),
        }


class _RoleAccumulator:
    """Running sum of `(n_layers, n_heads, n_roles)` semantic attention weights."""

    def __init__(self, n_layers: int, n_heads: int, n_roles: int) -> None:
        self.count = 0
        self.totals = torch.zeros((n_layers, n_heads, n_roles), dtype=torch.float64)

    def add(self, role_weights: torch.Tensor) -> None:
        self.count += 1
        self.totals += role_weights.to(dtype=torch.float64, device="cpu")

    def to_dict(self) -> dict[str, Any] | None:
        if self.count == 0:
            return None
        mean = (self.totals / self.count).tolist()
        return {
            "count": self.count,
            "mean": [
                [[round(val, 6) for val in head_vec] for head_vec in layer_mat]
                for layer_mat in mean
            ],
        }


def _select_showcase_indices(
    outcomes: Sequence[bool],
    wrap_counts: Sequence[int],
    error_counts: Sequence[int],
    *,
    num_examples: int,
) -> list[int]:
    """Deterministically pick showcase problem indices (2 passing with wrap-around + 1 failing when available)."""
    total = len(outcomes)
    target_n = min(max(0, num_examples), total)
    if target_n == 0:
        return []

    passing = [idx for idx, ok in enumerate(outcomes) if ok]
    failing = [idx for idx, ok in enumerate(outcomes) if not ok]

    passing.sort(key=lambda idx: (-wrap_counts[idx], idx))
    # Prefer a clean failing example with the fewest errors (> 0) and high wrap count.
    failing.sort(key=lambda idx: (error_counts[idx], -wrap_counts[idx], idx))

    chosen: list[int] = []
    if failing and target_n >= 2:
        n_pass = min(len(passing), target_n - 1)
        chosen.extend(passing[:n_pass])
        n_fail = min(len(failing), target_n - len(chosen))
        chosen.extend(failing[:n_fail])
        if len(chosen) < target_n:
            chosen.extend(passing[n_pass : n_pass + (target_n - len(chosen))])
    elif passing:
        chosen.extend(passing[:target_n])
        if len(chosen) < target_n:
            chosen.extend(failing[: target_n - len(chosen)])
    else:
        chosen.extend(failing[:target_n])
    return chosen


@torch.no_grad()
def _build_showcase_example(
    model: Transformer,
    problem: SuccessorProblem,
    problem_index: int,
    *,
    variant: str,
    include_offset: bool,
    embedding_mode: EmbeddingMode,
    device: torch.device,
) -> dict[str, Any]:
    """Trace a single showcase problem and build its token metadata, logit lens, and attention payload."""
    example, outputs = build_teacher_forced_example(
        problem,
        variant=variant,
        include_offset=include_offset,
        embedding_mode=embedding_mode,
    )
    batch = collate([example]).to(device)
    trace = trace_forward(
        model,
        batch.input_ids,
        token_type_ids=batch.token_type_ids,
        position_ids=batch.position_ids,
    )

    base = len(problem.alphabet)
    x_len = len(problem.x)
    x_start, sep_input_pos = sequence_layout(base, x_len, include_offset=include_offset)
    seq_len = len(example.input_ids)
    rank_by_sym = {sym: idx for idx, sym in enumerate(problem.alphabet)}

    # Build token metadata for the sequence ribbon.
    tokens_meta: list[dict[str, Any]] = []
    for pos, tok in enumerate(example.input_ids):
        if (
            pos == 0
            or pos == base + 1
            or pos == sep_input_pos
            or (include_offset and pos == base + 3)
        ):
            section = "special"
            pos_id = 0
        elif 1 <= pos <= base:
            section = "alphabet"
            pos_id = pos - 1
        elif include_offset and pos == base + 2:
            section = "offset"
            pos_id = 0
        elif x_start <= pos < sep_input_pos:
            section = "input"
            pos_id = pos - x_start
        else:
            section = "output"
            pos_id = pos - sep_input_pos
        tokens_meta.append(
            {
                "pos": pos,
                "id": int(tok),
                "hex": f"0x{int(tok):02x}",
                "label": format_circuit_token(int(tok)),
                "section": section,
                "position_id": (
                    int(example.position_ids[pos])
                    if example.position_ids is not None
                    else pos_id
                ),
                "token_type": (
                    _SECTION_NAMES.get(int(example.token_type_ids[pos]), section)
                    if example.token_type_ids is not None
                    else section
                ),
                "alphabet_rank": (
                    rank_by_sym[int(tok)]
                    if section != "special" and int(tok) in rank_by_sym
                    else None
                ),
            }
        )

    # Extract logits for predictions at supervised steps.
    if variant == "ar":
        assert isinstance(trace.logits, torch.Tensor)
        sym_logits_final = trace.logits[0].float()  # (T, 256)
        flag_logits_final = None
        n_query_steps = x_len + 1
    else:
        assert isinstance(trace.logits, tuple) and len(trace.logits) == 2
        sym_logits_final = trace.logits[0][0].float()
        flag_logits_final = trace.logits[1][0].float()
        n_query_steps = x_len

    steps_meta: list[dict[str, Any]] = []
    all_correct = True
    for k in range(n_query_steps):
        query_pos = sep_input_pos + k
        key_roles = classify_key_roles(problem, k, include_offset=include_offset)
        if k < x_len:
            rank = rank_by_sym[problem.x[k]]
            target_rank = (rank + problem.offset) % base
            is_wrap = rank + problem.offset >= base
            target_id = int(outputs[k])
            pred_id = int(sym_logits_final[query_pos].argmax().item())
            step_ok = pred_id == target_id
            step_record: dict[str, Any] = {
                "k": k,
                "query_pos": query_pos,
                "kind": "wrap_around" if is_wrap else "interior",
                "x_pos": x_start + k,
                "x_id": int(problem.x[k]),
                "x_label": format_circuit_token(int(problem.x[k])),
                "alpha_match_pos": (1 + rank) if target_rank != rank else None,
                "alpha_target_pos": 1 + target_rank,
                "target_id": target_id,
                "target_label": format_circuit_token(target_id),
                "pred_id": pred_id,
                "pred_label": format_circuit_token(pred_id),
                "correct": step_ok,
                "key_roles": key_roles,
            }
            if flag_logits_final is not None:
                target_flag = int(
                    SpecialToken.FLAG_FINISHED
                    if k == x_len - 1
                    else SpecialToken.FLAG_CONTINUE
                )
                pred_flag = int(flag_logits_final[query_pos].argmax().item())
                flag_ok = pred_flag == target_flag
                step_record["target_flag_id"] = target_flag
                step_record["target_flag_label"] = format_circuit_token(target_flag)
                step_record["pred_flag_id"] = pred_flag
                step_record["pred_flag_label"] = format_circuit_token(pred_flag)
                step_record["flag_correct"] = flag_ok
                step_ok = step_ok and flag_ok
            all_correct = all_correct and step_ok
            steps_meta.append(step_record)
        else:
            # AR halt step k == L predicting [EOS]
            target_id = int(SpecialToken.EOS)
            pred_id = int(sym_logits_final[query_pos].argmax().item())
            step_ok = pred_id == target_id
            all_correct = all_correct and step_ok
            steps_meta.append(
                {
                    "k": k,
                    "query_pos": query_pos,
                    "kind": "halt",
                    "x_pos": None,
                    "x_id": None,
                    "x_label": None,
                    "alpha_match_pos": None,
                    "alpha_target_pos": None,
                    "target_id": target_id,
                    "target_label": format_circuit_token(target_id),
                    "pred_id": pred_id,
                    "pred_label": format_circuit_token(pred_id),
                    "correct": step_ok,
                    "key_roles": key_roles,
                }
            )

    # Logit lens across all 2 * n_layers + 1 residual checkpoints.
    n_layers = len(model.layers)
    stage_names = ["emb"]
    for layer_idx in range(n_layers):
        stage_names.append(f"L{layer_idx}_attn")
        stage_names.append(f"L{layer_idx}_ffn")

    query_positions = [step["query_pos"] for step in steps_meta]
    query_idx = torch.tensor(query_positions, dtype=torch.long, device=device)

    model_dtype = next(model.parameters()).dtype
    logit_lens: list[dict[str, Any]] = []
    for stage_idx, stage_name in enumerate(stage_names):
        res_q = trace.residual_states[stage_idx, 0, query_idx, :]  # (S, d_model)
        res_in = res_q.unsqueeze(0).to(dtype=model_dtype)
        # Apply model.head directly (using the stage's own RMSNorm) for standard logit lens.
        if isinstance(model.head, SubspaceLMHead):
            stage_sym_logits = model.head(res_in).squeeze(0).float()
            stage_flag_probs = None
        else:
            assert isinstance(model.head, ParallelClassificationHead)
            head_outs = model.head(res_in, lengths=None)
            stage_sym_logits = head_outs[0].squeeze(0).float()
            stage_flag_probs = torch.softmax(head_outs[1].squeeze(0).float(), dim=-1)

        stage_sym_probs = torch.softmax(stage_sym_logits, dim=-1)  # (S, 256)
        top_probs, top_ids = torch.topk(stage_sym_probs, k=5, dim=-1)

        stage_steps: list[dict[str, Any]] = []
        for s_idx, step_info in enumerate(steps_meta):
            target_id = int(step_info["target_id"])
            x_id = step_info["x_id"]
            top5 = [
                [
                    int(top_ids[s_idx, rank_i].item()),
                    format_circuit_token(int(top_ids[s_idx, rank_i].item())),
                    _round_num(float(top_probs[s_idx, rank_i].item()), 4),
                ]
                for rank_i in range(5)
            ]
            p_target = float(stage_sym_probs[s_idx, target_id].item())
            p_x_curr = (
                float(stage_sym_probs[s_idx, int(x_id)].item())
                if x_id is not None
                else None
            )
            if stage_flag_probs is not None:
                p_halt = float(
                    stage_flag_probs[s_idx, int(SpecialToken.FLAG_FINISHED)].item()
                )
            else:
                p_halt = float(stage_sym_probs[s_idx, int(SpecialToken.EOS)].item())

            stage_steps.append(
                {
                    "k": step_info["k"],
                    "top5": top5,
                    "p_target": _round_num(p_target, 4),
                    "p_x_curr": _round_num(p_x_curr, 4)
                    if p_x_curr is not None
                    else None,
                    "p_halt": _round_num(p_halt, 4),
                }
            )
        logit_lens.append({"stage": stage_name, "steps": stage_steps})

    # Slice attention tensor to exact sequence length (single-example batch has no padding).
    attn_single = trace.attn_weights[:, 0, :, :seq_len, :seq_len]

    return {
        "problem_index": problem_index,
        "outcome": "pass" if all_correct else "fail",
        "alphabet": [int(sym) for sym in problem.alphabet],
        "x": [int(sym) for sym in problem.x],
        "offset": int(problem.offset),
        "tokens": tokens_meta,
        "steps": steps_meta,
        "logit_lens": logit_lens,
        "attn": _round_matrix_4d(attn_single, digits=4),
    }


@torch.no_grad()
def analyse_model(
    model: Transformer,
    problems: Sequence[SuccessorProblem],
    *,
    variant: str,
    include_offset: bool,
    embedding_mode: EmbeddingMode,
    run_name: str = "unknown",
    seed: int | str = 0,
    batch_size: int = 64,
    num_showcase_examples: int = 3,
    dtype: str | torch.dtype | None = "float32",
    include_causal: bool = True,
    symbol_pool: Sequence[int] = SymbolSet.ALL,
    causal_num_pairs: int = 24,
    causal_max_active_heads: int = 12,
    causal_edge_threshold: float = 0.03,
) -> dict[str, Any]:
    """Run full Level 1–3 circuit analysis on `model` over `problems` and return a `circuit.json` dict."""
    if variant not in ("ar", "cls"):
        raise ValueError(f"variant must be 'ar' or 'cls', got {variant!r}")
    if not problems:
        raise ValueError("problems must contain at least 1 problem")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    device = model.device
    resolved_dtype = resolve_dtype(device, dtype)
    model.eval()

    n_layers = len(model.layers)
    first_block = model.layers[0]
    assert isinstance(first_block, TransformerBlock)
    n_heads = first_block.attn._n_heads
    d_model = model.d_model
    d_ff = int(first_block.ffn.gate_proj.out_features)
    subspaces = get_subspace_slices(model.embedding)
    subspace_names = tuple(subspaces.keys())

    roles = semantic_role_names(include_offset=include_offset)
    role_to_idx = {role: idx for idx, role in enumerate(roles)}
    n_roles = len(roles)

    role_slices: dict[str, _RoleAccumulator] = {
        "all_symbol_steps": _RoleAccumulator(n_layers, n_heads, n_roles),
        "interior": _RoleAccumulator(n_layers, n_heads, n_roles),
        "wrap_around": _RoleAccumulator(n_layers, n_heads, n_roles),
        "halt": _RoleAccumulator(n_layers, n_heads, n_roles),
    }

    dla_symbol_margin: dict[str, _DlaAccumulator] = {
        "all_symbol_steps": _DlaAccumulator(n_layers, n_heads),
        "interior": _DlaAccumulator(n_layers, n_heads),
        "wrap_around": _DlaAccumulator(n_layers, n_heads),
    }
    dla_symbol_vs_mean: dict[str, _DlaAccumulator] = {
        "all_symbol_steps": _DlaAccumulator(n_layers, n_heads),
        "interior": _DlaAccumulator(n_layers, n_heads),
        "wrap_around": _DlaAccumulator(n_layers, n_heads),
    }
    dla_halt_margin: dict[str, _DlaAccumulator] = {
        "halt": _DlaAccumulator(n_layers, n_heads),
        "continue": _DlaAccumulator(n_layers, n_heads),
    }

    # Activation subspace write-energy accumulators over all supervised query steps.
    head_subspace_energy = torch.zeros(
        (n_layers, n_heads, len(subspace_names)), dtype=torch.float64
    )
    ffn_subspace_energy = torch.zeros(
        (n_layers, len(subspace_names)), dtype=torch.float64
    )
    supervised_query_count = 0

    total_symbol_steps = 0
    correct_symbol_steps = 0
    total_wrap_steps = 0
    correct_wrap_steps = 0
    total_halt_steps = 0
    correct_halt_steps = 0
    exact_match_count = 0

    problem_outcomes: list[bool] = []
    problem_wrap_counts: list[int] = []
    problem_error_counts: list[int] = []

    eos_id = int(SpecialToken.EOS)
    fin_id = int(SpecialToken.FLAG_FINISHED)
    cont_id = int(SpecialToken.FLAG_CONTINUE)

    for start in range(0, len(problems), batch_size):
        chunk_problems = problems[start : start + batch_size]
        chunk_examples: list[Example] = []
        chunk_outputs: list[tuple[int, ...]] = []
        for problem in chunk_problems:
            ex, outs = build_teacher_forced_example(
                problem,
                variant=variant,
                include_offset=include_offset,
                embedding_mode=embedding_mode,
            )
            chunk_examples.append(ex)
            chunk_outputs.append(outs)

        batch = collate(chunk_examples).to(device)
        with autocast_context(device, resolved_dtype):
            trace = trace_forward(
                model,
                batch.input_ids,
                token_type_ids=batch.token_type_ids,
                position_ids=batch.position_ids,
            )

        # Precompute component projections on CPU/device only at supervised positions.
        if variant == "ar":
            assert isinstance(trace.logits, torch.Tensor)
            final_sym_logits = trace.logits.float()  # (B, T, 256)
            final_flag_logits = None
        else:
            assert isinstance(trace.logits, tuple) and len(trace.logits) == 2
            final_sym_logits = trace.logits[0].float()
            final_flag_logits = trace.logits[1].float()

        for b_idx, (problem, outputs) in enumerate(
            zip(chunk_problems, chunk_outputs, strict=True)
        ):
            base = len(problem.alphabet)
            x_len = len(problem.x)
            _, sep_input_pos = sequence_layout(
                base, x_len, include_offset=include_offset
            )
            rank_by_sym = {sym: idx for idx, sym in enumerate(problem.alphabet)}
            alpha_tensor = torch.tensor(
                problem.alphabet, dtype=torch.long, device=device
            )

            n_query_steps = x_len + 1 if variant == "ar" else x_len
            query_positions = [sep_input_pos + k for k in range(n_query_steps)]
            q_idx = torch.tensor(query_positions, dtype=torch.long, device=device)

            # Gather residual components at this problem's query positions:
            # emb: (S, d_model), heads: (L, S, H, d_model), ffns: (L, S, d_model)
            rms_inv_q = trace.final_rms_inv[b_idx, q_idx, :]  # (S, 1)
            emb_q = trace.residual_states[0, b_idx, q_idx, :]
            heads_q = trace.head_outputs[:, b_idx, q_idx, :, :]
            ffns_q = trace.ffn_outputs[:, b_idx, q_idx, :]

            # Accumulate subspace write energies across all query positions of this problem.
            supervised_query_count += n_query_steps
            for s_idx, (_, (c0, c1)) in enumerate(subspaces.items()):
                head_subspace_energy[:, :, s_idx] += (
                    heads_q[:, :, :, c0:c1]
                    .pow(2)
                    .sum(dim=(1, 3))
                    .to(dtype=torch.float64, device="cpu")
                )
                ffn_subspace_energy[:, s_idx] += (
                    ffns_q[:, :, c0:c1]
                    .pow(2)
                    .sum(dim=(1, 2))
                    .to(dtype=torch.float64, device="cpu")
                )

            # Project components into symbol logits (and flag logits for cls).
            emb_sym = project_residual_with_fixed_rms(
                model, emb_q, rms_inv_q, head_index=0
            )  # (S, 256)
            heads_sym = project_residual_with_fixed_rms(
                model, heads_q, rms_inv_q[None, :, None, :], head_index=0
            )  # (L, S, H, 256)
            ffns_sym = project_residual_with_fixed_rms(
                model, ffns_q, rms_inv_q[None, :, :], head_index=0
            )  # (L, S, 256)

            if variant == "cls":
                emb_flag = project_residual_with_fixed_rms(
                    model, emb_q, rms_inv_q, head_index=1
                )
                heads_flag = project_residual_with_fixed_rms(
                    model, heads_q, rms_inv_q[None, :, None, :], head_index=1
                )
                ffns_flag = project_residual_with_fixed_rms(
                    model, ffns_q, rms_inv_q[None, :, :], head_index=1
                )
            else:
                emb_flag = None
                heads_flag = None
                ffns_flag = None

            prob_errors = 0
            prob_wraps = 0
            prob_halt_ok = True

            for k in range(n_query_steps):
                query_pos = sep_input_pos + k
                key_roles = classify_key_roles(
                    problem, k, include_offset=include_offset
                )
                role_ids = torch.tensor(
                    [role_to_idx[r] for r in key_roles],
                    dtype=torch.long,
                    device=device,
                )
                attn_row = trace.attn_weights[
                    :, b_idx, :, query_pos, : query_pos + 1
                ]  # (L, H, q + 1)
                role_weights = torch.zeros(
                    (n_layers, n_heads, n_roles), dtype=torch.float32, device=device
                )
                role_weights.scatter_add_(
                    2,
                    role_ids.view(1, 1, -1).expand(n_layers, n_heads, -1),
                    attn_row,
                )

                if k < x_len:
                    is_wrap = rank_by_sym[problem.x[k]] + problem.offset >= base
                    slice_key = "wrap_around" if is_wrap else "interior"
                    role_slices["all_symbol_steps"].add(role_weights)
                    role_slices[slice_key].add(role_weights)
                    if variant == "cls" and k == x_len - 1:
                        role_slices["halt"].add(role_weights)

                    target_id = int(outputs[k])
                    final_row = final_sym_logits[b_idx, query_pos]
                    pred_id = int(final_row.argmax().item())
                    total_symbol_steps += 1
                    if is_wrap:
                        total_wrap_steps += 1
                        prob_wraps += 1
                    if pred_id == target_id:
                        correct_symbol_steps += 1
                        if is_wrap:
                            correct_wrap_steps += 1
                    else:
                        prob_errors += 1

                    # Runner-up symbol in alphabet \ {target_id} from full model logits.
                    other_alpha = [s for s in problem.alphabet if s != target_id]
                    other_tensor = torch.tensor(
                        other_alpha, dtype=torch.long, device=device
                    )
                    runner_up = int(
                        other_alpha[int(final_row[other_tensor].argmax().item())]
                    )

                    # Exact additive symbol margin DLA: logit(o_k) - logit(runner_up).
                    emb_margin = float(
                        (emb_sym[k, target_id] - emb_sym[k, runner_up]).item()
                    )
                    heads_margin = (
                        heads_sym[:, k, :, target_id] - heads_sym[:, k, :, runner_up]
                    )
                    ffns_margin = ffns_sym[:, k, target_id] - ffns_sym[:, k, runner_up]
                    dla_symbol_margin["all_symbol_steps"].add(
                        emb_margin, heads_margin, ffns_margin
                    )
                    dla_symbol_margin[slice_key].add(
                        emb_margin, heads_margin, ffns_margin
                    )

                    # Exact additive symbol vs alphabet mean DLA.
                    emb_mean_dla = float(
                        (emb_sym[k, target_id] - emb_sym[k, alpha_tensor].mean()).item()
                    )
                    heads_mean_dla = heads_sym[:, k, :, target_id] - heads_sym[
                        :, k, :, :
                    ].index_select(2, alpha_tensor).mean(dim=2)
                    ffns_mean_dla = ffns_sym[:, k, target_id] - ffns_sym[
                        :, k, :
                    ].index_select(1, alpha_tensor).mean(dim=1)
                    dla_symbol_vs_mean["all_symbol_steps"].add(
                        emb_mean_dla, heads_mean_dla, ffns_mean_dla
                    )
                    dla_symbol_vs_mean[slice_key].add(
                        emb_mean_dla, heads_mean_dla, ffns_mean_dla
                    )

                    # Halt margin on continue / halt steps.
                    if variant == "ar":
                        if pred_id == eos_id:
                            prob_halt_ok = False
                        top_sym = int(
                            problem.alphabet[
                                int(final_row[alpha_tensor].argmax().item())
                            ]
                        )
                        emb_h = float((emb_sym[k, eos_id] - emb_sym[k, top_sym]).item())
                        heads_h = (
                            heads_sym[:, k, :, eos_id] - heads_sym[:, k, :, top_sym]
                        )
                        ffns_h = ffns_sym[:, k, eos_id] - ffns_sym[:, k, top_sym]
                        dla_halt_margin["continue"].add(emb_h, heads_h, ffns_h)
                    else:
                        assert (
                            final_flag_logits is not None
                            and emb_flag is not None
                            and heads_flag is not None
                            and ffns_flag is not None
                        )
                        target_flag = fin_id if k == x_len - 1 else cont_id
                        pred_flag = int(
                            final_flag_logits[b_idx, query_pos].argmax().item()
                        )
                        if pred_flag != target_flag:
                            prob_errors += 1
                            prob_halt_ok = False

                        emb_h = float(
                            (emb_flag[k, fin_id] - emb_flag[k, cont_id]).item()
                        )
                        heads_h = (
                            heads_flag[:, k, :, fin_id] - heads_flag[:, k, :, cont_id]
                        )
                        ffns_h = ffns_flag[:, k, fin_id] - ffns_flag[:, k, cont_id]
                        halt_slice = "halt" if k == x_len - 1 else "continue"
                        dla_halt_margin[halt_slice].add(emb_h, heads_h, ffns_h)
                else:
                    # AR halt step k == L predicting [EOS].
                    role_slices["halt"].add(role_weights)
                    final_row = final_sym_logits[b_idx, query_pos]
                    pred_id = int(final_row.argmax().item())
                    if pred_id != eos_id:
                        prob_errors += 1
                        prob_halt_ok = False

                    top_sym = int(
                        problem.alphabet[int(final_row[alpha_tensor].argmax().item())]
                    )
                    emb_h = float((emb_sym[k, eos_id] - emb_sym[k, top_sym]).item())
                    heads_h = heads_sym[:, k, :, eos_id] - heads_sym[:, k, :, top_sym]
                    ffns_h = ffns_sym[:, k, eos_id] - ffns_sym[:, k, top_sym]
                    dla_halt_margin["halt"].add(emb_h, heads_h, ffns_h)

            total_halt_steps += 1
            if prob_halt_ok:
                correct_halt_steps += 1
            is_exact = prob_errors == 0
            if is_exact:
                exact_match_count += 1
            problem_outcomes.append(is_exact)
            problem_wrap_counts.append(prob_wraps)
            problem_error_counts.append(prob_errors)

    # Finalise activation write subspace fractions and RMS magnitudes.
    act_heads_frac: list[list[dict[str, float]]] = []
    act_heads_rms: list[list[float]] = []
    act_ffns_frac: list[dict[str, float]] = []
    act_ffns_rms: list[float] = []
    denom_steps = max(1, supervised_query_count)

    for l_idx in range(n_layers):
        layer_head_fracs: list[dict[str, float]] = []
        layer_head_rms: list[float] = []
        for h_idx in range(n_heads):
            energies = head_subspace_energy[l_idx, h_idx]
            total_e = float(energies.sum().item())
            if total_e > 0.0:
                frac = {
                    name: round(float(energies[s_i].item()) / total_e, 6)
                    for s_i, name in enumerate(subspace_names)
                }
            else:
                frac = {name: 0.0 for name in subspace_names}
            layer_head_fracs.append(frac)
            layer_head_rms.append(round(math.sqrt(total_e / denom_steps), 6))
        act_heads_frac.append(layer_head_fracs)
        act_heads_rms.append(layer_head_rms)

        f_energies = ffn_subspace_energy[l_idx]
        f_total = float(f_energies.sum().item())
        if f_total > 0.0:
            f_frac = {
                name: round(float(f_energies[s_i].item()) / f_total, 6)
                for s_i, name in enumerate(subspace_names)
            }
        else:
            f_frac = {name: 0.0 for name in subspace_names}
        act_ffns_frac.append(f_frac)
        act_ffns_rms.append(round(math.sqrt(f_total / denom_steps), 6))

    showcase_indices = _select_showcase_indices(
        problem_outcomes,
        problem_wrap_counts,
        problem_error_counts,
        num_examples=num_showcase_examples,
    )
    with autocast_context(device, resolved_dtype):
        showcase_examples = [
            _build_showcase_example(
                model,
                problems[idx],
                idx,
                variant=variant,
                include_offset=include_offset,
                embedding_mode=embedding_mode,
                device=device,
            )
            for idx in showcase_indices
        ]

    head_type = (
        HeadType.SUBSPACE_LM.value
        if isinstance(model.head, SubspaceLMHead)
        else HeadType.PARALLEL_CLASSIFICATION.value
    )

    head_roles_payload = {
        "roles": list(roles),
        "slices": {name: acc.to_dict() for name, acc in role_slices.items()},
    }
    dla_payload = {
        "metrics": {
            "symbol_margin": {
                name: acc.to_dict() for name, acc in dla_symbol_margin.items()
            },
            "symbol_vs_alphabet_mean": {
                name: acc.to_dict() for name, acc in dla_symbol_vs_mean.items()
            },
            "halt_margin": {
                name: acc.to_dict() for name, acc in dla_halt_margin.items()
            },
        }
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "successor",
        "variant": variant,
        "run_name": run_name,
        "model": {
            "n_layers": n_layers,
            "n_heads": n_heads,
            "d_model": d_model,
            "d_ff": d_ff,
            "head_type": head_type,
            "embedding_mode": (
                EmbeddingMode.NOPE.value if variant == "ar" else embedding_mode.value
            ),
            "use_rope": bool(first_block.attn.use_rope),
            "include_offset": include_offset,
            "subspaces": {name: [s0, s1] for name, (s0, s1) in subspaces.items()},
        },
        "analysis": {
            "num_problems": len(problems),
            "seed": seed,
            "teacher_forced_exact_match": round(exact_match_count / len(problems), 6),
            "teacher_forced_step_accuracy": round(
                correct_symbol_steps / max(1, total_symbol_steps), 6
            ),
            "teacher_forced_wrap_accuracy": (
                round(correct_wrap_steps / total_wrap_steps, 6)
                if total_wrap_steps > 0
                else None
            ),
            "teacher_forced_halt_accuracy": round(
                correct_halt_steps / max(1, total_halt_steps), 6
            ),
        },
        "head_roles": head_roles_payload,
        "dla": dla_payload,
        "subspace_flow": {
            "subspaces": list(subspace_names),
            "weights": compute_static_subspace_weights(model, subspaces),
            "activations": {
                "query_steps": supervised_query_count,
                "head_write": act_heads_frac,
                "head_rms": act_heads_rms,
                "ffn_write": act_ffns_frac,
                "ffn_rms": act_ffns_rms,
            },
        },
        "examples": showcase_examples,
    }
    if include_causal:
        from experiments.successor.circuit_causal import analyse_causal_circuit

        with autocast_context(device, resolved_dtype):
            payload["causal"] = analyse_causal_circuit(
                model,
                problems,
                variant=variant,
                include_offset=include_offset,
                embedding_mode=embedding_mode,
                head_roles_data=head_roles_payload,
                dla_data=dla_payload,
                symbol_pool=symbol_pool,
                num_pairs=causal_num_pairs,
                max_active_heads=causal_max_active_heads,
                edge_threshold=causal_edge_threshold,
                seed=seed,
            )
    return payload


def analyse_run_dir(
    run_dir: Path,
    *,
    num_problems: int = 64,
    batch_size: int = 64,
    num_showcase_examples: int = 3,
    seed: int | str | None = None,
    device: str | torch.device | None = None,
    dtype: str | torch.dtype | None = "float32",
    include_causal: bool = True,
    causal_num_pairs: int = 24,
    causal_max_active_heads: int = 12,
    causal_edge_threshold: float = 0.03,
) -> dict[str, Any]:
    """Load a saved `successor` run directory (`config.json` + `model.pt`) and build its `circuit.json` payload."""
    if num_problems < 1:
        raise ValueError(f"num_problems must be >= 1, got {num_problems}")

    model, config, variant = load_successor_model_from_run_dir(run_dir, device=device)
    resolved_seed: int | str = config.eval_seed if seed is None else seed
    id_split = config.eval_splits()[0]
    pool = tuple(config.symbol_pool)
    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_sizes=id_split.alphabet_sizes,
                offsets=id_split.offsets,
                x_length=config.x_length,
                symbol_pool=pool,
                seed=resolved_seed,
                resample_alphabet=config.resample_alphabet,
            ),
            num_problems,
        )
    )
    embedding_mode = (
        config.embedding_mode
        if isinstance(config, SuccessorClsConfig)
        else EmbeddingMode.NOPE
    )
    return analyse_model(
        model,
        problems,
        variant=variant,
        include_offset=config.include_offset,
        embedding_mode=embedding_mode,
        run_name=run_dir.resolve().name,
        seed=resolved_seed,
        batch_size=batch_size,
        num_showcase_examples=num_showcase_examples,
        dtype=dtype,
        include_causal=include_causal,
        symbol_pool=pool,
        causal_num_pairs=causal_num_pairs,
        causal_max_active_heads=causal_max_active_heads,
        causal_edge_threshold=causal_edge_threshold,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.successor.circuit",
        description="Trace a saved successor checkpoint and write a circuit.json analysis artefact.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Path to a saved successor run directory containing config.json and model.pt",
    )
    parser.add_argument(
        "--num-problems",
        type=int,
        default=64,
        help="Number of ID problems to trace (default: 64)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for traced forward passes (default: 64)",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=3,
        help="Number of showcase examples with full attention & logit lens (default: 3)",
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
        default="float32",
        help="Compute dtype: float32, bfloat16, auto (default: float32)",
    )
    parser.add_argument(
        "--causal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run causal patching, ablation pruning, and Q/K/V path-patching DAG (default: True)",
    )
    parser.add_argument(
        "--causal-pairs",
        type=int,
        default=24,
        help="Number of counterfactual pairs per causal intervention (default: 24)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: <run-dir>/circuit.json)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entry point for generating `circuit.json` from a saved `successor` run."""
    args = _build_parser().parse_args(argv)
    payload = analyse_run_dir(
        args.run_dir,
        num_problems=args.num_problems,
        batch_size=args.batch_size,
        num_showcase_examples=args.num_examples,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        include_causal=args.causal,
        causal_num_pairs=args.causal_pairs,
    )
    out_path = args.out if args.out is not None else (args.run_dir / "circuit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Compact JSON keeps showcase attention matrices well under ~300 KB.
    rendered = (
        json.dumps(json_safe(payload), separators=(",", ":"), allow_nan=False) + "\n"
    )
    out_path.write_text(rendered, encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    causal_suffix = ""
    if "causal" in payload:
        mc = payload["causal"]["ablation"]["minimal_circuit"]
        n_edges = len(payload["causal"]["graph"]["edges"])
        causal_suffix = (
            f", min-circuit={mc['num_kept_heads']}/{mc['total_heads']} "
            f"(step={mc['ablated_step_accuracy']:.1%}, EM={mc['ablated_exact_match']:.1%}), "
            f"DAG edges={n_edges}"
        )
    print(
        f"Wrote {out_path} ({size_kb:.1f} KB, "
        f"TF EM={payload['analysis']['teacher_forced_exact_match']:.1%}, "
        f"TF step={payload['analysis']['teacher_forced_step_accuracy']:.1%}{causal_suffix})"
    )
    return payload


if __name__ == "__main__":
    main()
