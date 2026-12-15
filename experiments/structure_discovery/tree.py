"""Greedy top-down binary MDL tree with parallel forward/backward context encoders.

Architecture (`DualContextSplitter`):
  1. Two parallel causal RoPE encoders read raw `input_ids`:
     - `fwd_enc` (left-to-right): `h_fwd[j]` sees only `x_0 .. x_j`.
     - `bwd_enc` (right-to-left): `h_bwd[j]` sees only `x_j .. x_{L-1}`.
  2. Shifted context gathering at every position `t`:
     - `h_left[t]  = h_fwd[t - 1]` (or learned `start_vec` at `t == 0`), strictly `< t`.
     - `h_right[t] = h_bwd[t + 1]` (or learned `end_vec` at `t == L - 1`), strictly `> t`.
  3. One unified per-position segmentation MLP reads `[h_left[t], h_right[t], parent_q[t]]`
     and outputs a single binary split logit `s_t` for position `t`.

Because `fwd_enc` and `bwd_enc` never read `parent_q` and the segmentation MLP never
mixes across positions, `q_t` depends strictly on `(x_{<t}, x_{>t})` at every tree
depth: zero self-leakage on `white_noise`, zero `[MASK]` token, and one unified
segmentation (no `fwd` vs. `bwd` disagreement).
"""

from __future__ import annotations

import itertools
import math
import random
from collections import deque
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from experiments.structure_discovery.datasets import StructureExample
from experiments.structure_discovery.metrics import (
    adjusted_rand_index,
    delimiter_scoped_positions,
    format_cluster_table,
    leaf_purity,
    v_measure,
    within_group_ranks,
)
from experiments.structure_discovery.predictor import (
    LeafCrossPredictor,
    PredictorEvalResult,
    RawContextHistograms,
    SequenceBatch,
    collate_examples,
    extract_raw_histograms,
    fit_predictor_on_fixed_leaves,
    nll_bits,
)
from yessir.blocks import SSMAX_INIT, RMSNorm, SwiGLUFeedForward, apply_rope
from yessir.vocab import VOCAB_SIZE


def _build_directional_causal_mask(
    lengths: torch.Tensor,
    max_len: int,
    *,
    reverse: bool,
) -> torch.Tensor:
    """Build `(B, 1, T, T)` bool causal mask (forward `k <= q` or reverse `k >= q`)."""
    device = lengths.device
    pos = torch.arange(max_len, device=device)
    valid = pos.unsqueeze(0) < lengths.unsqueeze(1)
    q_pos = pos[:, None]
    k_pos = pos[None, :]
    order = (k_pos >= q_pos) if reverse else (k_pos <= q_pos)
    diag = k_pos == q_pos
    mask = (
        order.unsqueeze(0) & valid.unsqueeze(2) & valid.unsqueeze(1)
    ) | diag.unsqueeze(0)
    return mask.unsqueeze(1)


class _CausalRoPEBlock(nn.Module):
    """Pre-LN causal Transformer block with 1D RoPE, optional SSMax, and SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        use_ssmax: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        if self.d_head % 2 != 0:
            raise ValueError(f"d_head ({self.d_head}) must be even for RoPE")

        self.attn_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ssmax_scale: nn.Parameter | None
        if use_ssmax:
            self.ssmax_scale = nn.Parameter(torch.full((n_heads,), SSMAX_INIT))
        else:
            self.register_parameter("ssmax_scale", None)

        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLUFeedForward(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        h = self.attn_norm(x)
        q = (
            self.q_proj(h)
            .view(batch_size, seq_len, self.n_heads, self.d_head)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(h)
            .view(batch_size, seq_len, self.n_heads, self.d_head)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(h)
            .view(batch_size, seq_len, self.n_heads, self.d_head)
            .transpose(1, 2)
        )
        q, k = apply_rope(q, k, positions)
        if self.ssmax_scale is not None:
            n_visible = attn_mask.sum(dim=-1, keepdim=True).to(torch.float32)
            scale = self.ssmax_scale.float().view(1, self.n_heads, 1, 1) * torch.log(
                n_visible
            )
            q = (q.float() * scale).to(dtype=q.dtype)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        )
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class _CausalContextEncoder(nn.Module):
    """Directional causal RoPE Transformer mapping `input_ids` to `(B, T, d_model)` features."""

    def __init__(
        self,
        *,
        reverse: bool,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 176,
        use_ssmax: bool = False,
    ) -> None:
        super().__init__()
        self.reverse = reverse
        self.use_ssmax = use_ssmax
        self.token_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.layers = nn.ModuleList(
            [
                _CausalRoPEBlock(d_model, n_heads, d_ff, use_ssmax=use_ssmax)
                for _ in range(n_layers)
            ]
        )
        self.out_norm = RMSNorm(d_model)
        self._reset_parameters()

    @torch.no_grad()
    def _reset_parameters(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.5)
        scale = 1.0 / math.sqrt(2 * len(self.layers))
        for block in self.layers:
            assert isinstance(block, _CausalRoPEBlock)
            for proj in (block.q_proj, block.k_proj, block.v_proj, block.out_proj):
                nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            for proj in (block.ffn.gate_proj, block.ffn.up_proj, block.ffn.down_proj):
                nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            block.out_proj.weight.mul_(scale)
            block.ffn.down_proj.weight.mul_(scale)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        _, max_len = input_ids.shape
        device = input_ids.device
        attn_mask = _build_directional_causal_mask(
            lengths, max_len, reverse=self.reverse
        )
        base_pos = torch.arange(max_len, device=device).unsqueeze(0)
        positions = (
            (lengths.unsqueeze(1) - 1 - base_pos).clamp(min=0)
            if self.reverse
            else base_pos
        )
        x = self.token_emb(input_ids.clamp(0, VOCAB_SIZE - 1))
        for block in self.layers:
            assert isinstance(block, _CausalRoPEBlock)
            x = block(x, attn_mask=attn_mask, positions=positions)
        return self.out_norm(x)


class DualContextSplitter(nn.Module):
    """Parallel forward/backward causal encoders feeding one unified shifted segmentation layer."""

    def __init__(
        self,
        num_parent_leaves: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 176,
        use_ssmax: bool = False,
    ) -> None:
        super().__init__()
        if num_parent_leaves < 1:
            raise ValueError(f"num_parent_leaves must be >= 1, got {num_parent_leaves}")
        self.num_parent_leaves = num_parent_leaves
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.use_ssmax = use_ssmax

        self.fwd_enc = _CausalContextEncoder(
            reverse=False,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            use_ssmax=use_ssmax,
        )
        self.bwd_enc = _CausalContextEncoder(
            reverse=True,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            use_ssmax=use_ssmax,
        )
        # Boundary tokens when t == 0 (no left context) or t == length - 1 (no right context).
        self.start_vec = nn.Parameter(torch.randn(d_model) * 0.2)
        self.end_vec = nn.Parameter(torch.randn(d_model) * 0.2)

        # Strictly per-position segmentation MLP: sees [h_fwd[t-1], h_bwd[t+1], parent_q[t]].
        self.seg_fc1 = nn.Linear(2 * d_model + num_parent_leaves, d_model)
        self.seg_fc2 = nn.Linear(d_model, 1)
        nn.init.zeros_(self.seg_fc2.bias)

    def forward_with_hidden(
        self,
        input_ids: torch.Tensor,
        parent_leaf_probs: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits, seg_hidden)` strictly blind to `input_ids[b, t]`.

        `logits` has shape `(B, T)` and `seg_hidden = silu(seg_fc1([h_left, h_right, parent_q]))`
        has shape `(B, T, d_model)`.
        """
        batch_size, max_len = input_ids.shape
        device = input_ids.device

        h_fwd = self.fwd_enc(input_ids, lengths)  # (B, T, d_model)
        h_bwd = self.bwd_enc(input_ids, lengths)  # (B, T, d_model)

        # Shift forward features right by 1 so position t sees h_fwd[t - 1] (< t).
        h_left = self.start_vec.view(1, 1, -1).expand(batch_size, max_len, -1).clone()
        if max_len > 1:
            h_left[:, 1:, :] = h_fwd[:, :-1, :]

        # Shift backward features left by 1 so position t sees h_bwd[t + 1] (> t).
        # At t >= length - 1, replace with end_vec so padding never leaks in.
        h_right = self.end_vec.view(1, 1, -1).expand(batch_size, max_len, -1).clone()
        if max_len > 1:
            pos = torch.arange(max_len, device=device).unsqueeze(0)
            has_right = pos < (lengths.unsqueeze(1) - 1)
            shifted_bwd = torch.zeros_like(h_bwd)
            shifted_bwd[:, :-1, :] = h_bwd[:, 1:, :]
            h_right = torch.where(has_right.unsqueeze(-1), shifted_bwd, h_right)

        fused = torch.cat((h_left, h_right, parent_leaf_probs), dim=-1)
        hidden = F.silu(self.seg_fc1(fused))
        logits = self.seg_fc2(hidden).squeeze(-1)
        return logits, hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        parent_leaf_probs: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Return `(B, T)` unified split logits strictly blind to `input_ids[b, t]`."""
        logits, _ = self.forward_with_hidden(input_ids, parent_leaf_probs, lengths)
        return logits


def apply_binary_split(
    parent_leaf_probs: torch.Tensor,
    logits: torch.Tensor,
    *,
    split_leaf: int,
    lengths: torch.Tensor,
    hard: bool = False,
    tau: float = 1.0,
) -> torch.Tensor:
    """Split `split_leaf` into `(split_leaf, num_parent_leaves)` using soft or hard gating."""
    batch_size, max_len, num_parent = parent_leaf_probs.shape
    if not (0 <= split_leaf < num_parent):
        raise IndexError(f"split_leaf {split_leaf} out of range 0..{num_parent - 1}")

    valid = (
        torch.arange(max_len, device=parent_leaf_probs.device).unsqueeze(0)
        < lengths.unsqueeze(1)
    ).to(dtype=parent_leaf_probs.dtype)

    gate = (
        (logits >= 0.0).to(dtype=parent_leaf_probs.dtype)
        if hard
        else torch.sigmoid(logits / tau)
    )

    parent_mass = parent_leaf_probs[:, :, split_leaf]
    out = torch.empty(
        (batch_size, max_len, num_parent + 1),
        device=parent_leaf_probs.device,
        dtype=parent_leaf_probs.dtype,
    )
    out[:, :, :num_parent] = parent_leaf_probs
    out[:, :, split_leaf] = parent_mass * gate
    out[:, :, num_parent] = parent_mass * (1.0 - gate)
    return out * valid.unsqueeze(-1)


@dataclass
class SplitRecord:
    """Audit record for one attempted (accepted or rejected) binary split."""

    parent_leaf: int
    left_leaf: int
    right_leaf: int
    depth: int
    parent_bits: float
    child_bits: float
    gain_bits: float
    bic_cost_bits: float
    net_gain_bits: float
    z_score: float
    left_fraction: float
    right_fraction: float
    accepted: bool
    reason: str
    splitter: DualContextSplitter | None = None


def leaf_bic_cost_bits(active_vocab_size: int, num_eval_tokens: int) -> float:
    """Exact Schwarz BIC description cost (in bits/token) for adding one `LeafCrossPredictor` leaf.

    One added leaf introduces `(active_vocab_size - 1)` free unigram parameters
    (softmax shift-invariance removes 1 degree of freedom; unobserved bytes have 0)
    plus `4` histogram weights (`w_lp, w_lf, w_rp, w_rf`), giving
    `k_leaf = active_vocab_size + 3` effective parameters and
    `(k_leaf / 2) * log2(N) / N` bits per token.
    """
    if active_vocab_size < 2:
        raise ValueError(f"active_vocab_size must be >= 2, got {active_vocab_size}")
    if num_eval_tokens < 2:
        raise ValueError(f"num_eval_tokens must be >= 2, got {num_eval_tokens}")
    k_leaf = (active_vocab_size - 1) + 4
    return 0.5 * k_leaf * math.log2(num_eval_tokens) / num_eval_tokens


@dataclass(frozen=True)
class TreeGrowthConfig:
    """Hyperparameters for growing a top-down MDL structure tree."""

    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 176
    use_ssmax: bool = False
    split_steps: int = 400
    batch_size: int = 64
    split_lr: float = 3e-3
    predictor_eval_steps: int = 250
    predictor_eval_lr: float = 1e-1
    weight_decay: float = 1e-4
    tau_start: float = 1.0
    tau_end: float = 0.25
    min_z_score: float = 3.0
    min_child_fraction: float = 0.01
    min_leaf_tokens: int = 25
    max_depth: int = 6
    max_leaves: int = 16
    seed: int = 0


DEFAULT_DELIMITER_MAX_BITS: float = 0.1


@dataclass(frozen=True)
class StructuredEncoding:
    """Structural encoder output for a batch of raw token sequences.

    All tensors have shape `(B, T)` and dtype `torch.long`, with padded positions zeroed:
    - `leaf_ids`: MDL-discovered distributional type (`0 .. num_leaves - 1`).
    - `chunk_ids`: cumulative count of low-entropy delimiter leaves (`0, 1, 2, ...`).
    - `scoped_group_ids`: canonical `(chunk_id, leaf_id)` id (`chunk_id * num_leaves + leaf_id`).
    - `within_group_positions`: squashed `0, 1, 2, ...` ordinal position within each
      `(chunk_id, leaf_id)` in original sequence order.
    - `chunk_group_ids`: compact per-chunk delimiter/body id (`chunk_id * 2` on delimiters,
      `chunk_id * 2 + 1` on non-delimiter tokens), keeping contiguous chunks unified even
      when MDL subdivides a chunk's interior into multiple leaves.
    - `within_chunk_positions`: `0` on delimiters and continuous `0, 1, 2, ...` across all
      non-delimiter tokens within each chunk.
    """

    leaf_ids: torch.Tensor
    chunk_ids: torch.Tensor
    scoped_group_ids: torch.Tensor
    within_group_positions: torch.Tensor
    chunk_group_ids: torch.Tensor
    within_chunk_positions: torch.Tensor


class MDLStructureTree:
    """Frozen hierarchy of accepted `DualContextSplitter`s mapping raw sequences to unified leaves."""

    def __init__(self) -> None:
        self.num_leaves: int = 1
        self.leaf_depths: dict[int, int] = {0: 0}
        self.leaf_bits: dict[int, float] = {}
        self.accepted_splits: list[SplitRecord] = []
        self.history: list[SplitRecord] = []
        self.root_bits: float = float("nan")
        self.final_bits: float = float("nan")

    def delimiter_leaves(
        self, *, max_bits: float = DEFAULT_DELIMITER_MAX_BITS
    ) -> frozenset[int]:
        """Return leaves whose held-out validation entropy is below `max_bits` (constant markers)."""
        return frozenset(
            leaf
            for leaf, bits in self.leaf_bits.items()
            if math.isfinite(bits) and bits < max_bits
        )

    def assign_leaf_probs(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
        *,
        hard: bool = True,
    ) -> torch.Tensor:
        """Replay all accepted splits to produce unified `(B, T, num_leaves)` probabilities."""
        _, max_len = input_ids.shape
        device = input_ids.device
        valid = (
            torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        ).to(dtype=torch.float32)
        probs = valid.unsqueeze(-1)

        for record in self.accepted_splits:
            assert record.splitter is not None
            record.splitter.eval()
            logits = record.splitter(input_ids, probs, lengths)
            probs = apply_binary_split(
                probs,
                logits,
                split_leaf=record.parent_leaf,
                lengths=lengths,
                hard=hard,
            )
        return probs

    @property
    def residual_dim(self) -> int:
        """Total channel dimension returned by `encode_tree_residual` across all accepted splits."""
        total = 0
        for record in self.accepted_splits:
            assert record.splitter is not None
            total += record.splitter.d_model
        return total

    @torch.no_grad()
    def encode_tree_residual(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
        *,
        hard: bool = True,
    ) -> torch.Tensor:
        """Return concatenated penultimate segmentation hidden states `(B, T, residual_dim)`.

        Padded positions (`j >= lengths[b]`) are zeroed. Returns shape `(B, T, 0)` when
        the tree has no accepted splits.
        """
        batch_size, max_len = input_ids.shape
        device = input_ids.device
        valid = (
            torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        ).to(dtype=torch.float32)
        probs = valid.unsqueeze(-1)

        if not self.accepted_splits:
            return torch.zeros(
                (batch_size, max_len, 0), device=device, dtype=torch.float32
            )

        hiddens: list[torch.Tensor] = []
        for record in self.accepted_splits:
            assert record.splitter is not None
            record.splitter.eval()
            logits, hidden = record.splitter.forward_with_hidden(
                input_ids, probs, lengths
            )
            hiddens.append(hidden * valid.unsqueeze(-1))
            probs = apply_binary_split(
                probs,
                logits,
                split_leaf=record.parent_leaf,
                lengths=lengths,
                hard=hard,
            )
        return torch.cat(hiddens, dim=-1)

    @torch.no_grad()
    def encode_structure(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
        *,
        delimiter_max_bits: float = DEFAULT_DELIMITER_MAX_BITS,
    ) -> StructuredEncoding:
        """Run the frozen structural encoder to produce leaves, chunks, and within-group positions."""
        probs = self.assign_leaf_probs(input_ids, lengths, hard=True)
        leaf_ids = probs.argmax(dim=-1)
        return delimiter_scoped_structure_from_leaf_ids(
            leaf_ids,
            lengths,
            delimiter_leaves=self.delimiter_leaves(max_bits=delimiter_max_bits),
            num_leaves=self.num_leaves,
        )

    @torch.no_grad()
    def predict_leaf_ids(
        self,
        examples: Sequence[StructureExample],
        *,
        device: torch.device | str = "cpu",
    ) -> list[tuple[int, ...]]:
        """Assign unified hard integer leaf ids to every token of `examples`."""
        if not examples:
            return []
        batch = collate_examples(examples).to(device)
        probs = self.assign_leaf_probs(batch.input_ids, batch.lengths, hard=True)
        leaf_ids = probs.argmax(dim=-1).cpu()
        return [
            tuple(int(leaf_ids[b, j].item()) for j in range(len(ex.tokens)))
            for b, ex in enumerate(examples)
        ]


def _train_candidate_splitter(
    tree: MDLStructureTree,
    split_leaf: int,
    parent_predictor: LeafCrossPredictor,
    train_examples: Sequence[StructureExample],
    *,
    train_stream: Iterator[StructureExample] | None = None,
    config: TreeGrowthConfig,
    device: torch.device,
    seed: int,
) -> DualContextSplitter:
    """Jointly train a candidate `DualContextSplitter` + warm-started `LeafCrossPredictor`."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    num_parent = tree.num_leaves
    splitter = DualContextSplitter(
        num_parent_leaves=num_parent,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
        use_ssmax=config.use_ssmax,
    ).to(device)
    predictor = LeafCrossPredictor(num_leaves=num_parent + 1).to(device)
    # Linde-Buzo-Gray warm-start: copy all parent leaf parameters and perturb the
    # split leaf symmetrically (+/- eps) so step 0 starts at the parent optimum
    # with immediate non-zero symmetry-breaking gradients and no rich-get-richer collapse.
    with torch.no_grad():
        predictor.unigram[:num_parent].copy_(parent_predictor.unigram)
        predictor.w_hist[:num_parent].copy_(parent_predictor.w_hist)
        u_eps = torch.randn_like(parent_predictor.unigram[split_leaf]) * 0.05
        w_eps = torch.randn_like(parent_predictor.w_hist[split_leaf]) * 0.05
        predictor.unigram[split_leaf].add_(u_eps)
        predictor.unigram[num_parent].copy_(
            parent_predictor.unigram[split_leaf] - u_eps
        )
        predictor.w_hist[split_leaf].add_(w_eps)
        predictor.w_hist[num_parent].copy_(parent_predictor.w_hist[split_leaf] - w_eps)

    optimizer = torch.optim.AdamW(
        [
            {"params": splitter.parameters(), "lr": config.split_lr},
            {"params": predictor.parameters(), "lr": config.split_lr * 10.0},
        ],
        weight_decay=config.weight_decay,
    )

    n_train = len(train_examples)
    batch_size = (
        config.batch_size
        if train_stream is not None
        else min(config.batch_size, n_train)
    )

    splitter.train()
    predictor.train()
    for step in range(config.split_steps):
        frac = step / max(config.split_steps - 1, 1)
        tau = config.tau_start * ((config.tau_end / config.tau_start) ** frac)

        if train_stream is not None:
            mini_examples = list(itertools.islice(train_stream, batch_size))
        else:
            mini_examples = [
                train_examples[rng.randrange(n_train)] for _ in range(batch_size)
            ]
        batch = collate_examples(mini_examples).to(device)

        with torch.no_grad():
            parent_probs = tree.assign_leaf_probs(
                batch.input_ids, batch.lengths, hard=True
            )

        optimizer.zero_grad(set_to_none=True)
        logits = splitter(batch.input_ids, parent_probs, batch.lengths)
        child_probs = apply_binary_split(
            parent_probs,
            logits,
            split_leaf=split_leaf,
            lengths=batch.lengths,
            hard=False,
            tau=tau,
        )
        byte_logits, targets, _ = predictor(batch, child_probs)
        loss = nll_bits(byte_logits, targets).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(splitter.parameters()) + list(predictor.parameters()), max_norm=1.0
        )
        optimizer.step()

    splitter.eval()
    return splitter


def _evaluate_hard_tree(
    train_batch: SequenceBatch,
    val_batch: SequenceBatch,
    train_probs: torch.Tensor,
    val_probs: torch.Tensor,
    *,
    num_leaves: int,
    train_hists: RawContextHistograms,
    val_hists: RawContextHistograms,
    config: TreeGrowthConfig,
    seed: int,
) -> tuple[LeafCrossPredictor, PredictorEvalResult]:
    return fit_predictor_on_fixed_leaves(
        train_batch,
        train_probs,
        val_batch,
        val_probs,
        num_leaves=num_leaves,
        train_hists=train_hists,
        val_hists=val_hists,
        steps=config.predictor_eval_steps,
        lr=config.predictor_eval_lr,
        weight_decay=config.weight_decay,
        seed=seed,
    )


def grow_mdl_tree(
    train_examples: Sequence[StructureExample],
    val_examples: Sequence[StructureExample],
    *,
    train_stream: Iterator[StructureExample] | None = None,
    config: TreeGrowthConfig | None = None,
    device: torch.device | str = "cpu",
    verbose: bool = False,
) -> MDLStructureTree:
    """Grow a greedy top-down MDL structure tree with parallel fwd/bwd context encoders."""
    cfg = config if config is not None else TreeGrowthConfig()
    dev = torch.device(device)
    tree = MDLStructureTree()

    train_batch = collate_examples(train_examples).to(dev)
    val_batch = collate_examples(val_examples).to(dev)
    with torch.no_grad():
        train_hists = extract_raw_histograms(train_batch)
        val_hists = extract_raw_histograms(val_batch)
        curr_train_probs = tree.assign_leaf_probs(
            train_batch.input_ids, train_batch.lengths, hard=True
        )
        curr_val_probs = tree.assign_leaf_probs(
            val_batch.input_ids, val_batch.lengths, hard=True
        )

    curr_predictor, curr_eval = _evaluate_hard_tree(
        train_batch,
        val_batch,
        curr_train_probs,
        curr_val_probs,
        num_leaves=1,
        train_hists=train_hists,
        val_hists=val_hists,
        config=cfg,
        seed=cfg.seed,
    )
    tree.root_bits = curr_eval.mean_bits
    tree.final_bits = curr_eval.mean_bits

    val_valid_tokens = int(val_batch.valid_mask.sum().item())
    active_vocab_size = int(
        torch.unique(train_batch.input_ids[train_batch.valid_mask]).numel()
    )
    bic_cost_bits = leaf_bic_cost_bits(
        max(active_vocab_size, 2), max(val_valid_tokens, 2)
    )

    if verbose:
        print(
            f"[root] M=1 | val_bits={curr_eval.mean_bits:.4f} +/- {curr_eval.stderr_bits:.4f} "
            f"| active_vocab={active_vocab_size}, bic_cost={bic_cost_bits:.4f} bits/tok"
        )

    queue: deque[int] = deque([0])
    attempt_idx = 0

    while queue and tree.num_leaves < cfg.max_leaves:
        leaf = queue.popleft()
        depth = tree.leaf_depths[leaf]
        if depth >= cfg.max_depth:
            continue

        leaf_val_count = float(curr_val_probs[:, :, leaf].sum().item())
        if leaf_val_count < 2 * cfg.min_leaf_tokens:
            continue

        attempt_idx += 1
        split_seed = cfg.seed + 100 * attempt_idx
        splitter = _train_candidate_splitter(
            tree,
            leaf,
            curr_predictor,
            train_examples,
            train_stream=train_stream,
            config=cfg,
            device=dev,
            seed=split_seed,
        )

        with torch.no_grad():
            tr_logits = splitter(
                train_batch.input_ids, curr_train_probs, train_batch.lengths
            )
            va_logits = splitter(val_batch.input_ids, curr_val_probs, val_batch.lengths)
            cand_train_probs = apply_binary_split(
                curr_train_probs,
                tr_logits,
                split_leaf=leaf,
                lengths=train_batch.lengths,
                hard=True,
            )
            cand_val_probs = apply_binary_split(
                curr_val_probs,
                va_logits,
                split_leaf=leaf,
                lengths=val_batch.lengths,
                hard=True,
            )

        right_leaf = tree.num_leaves
        left_count = float(cand_val_probs[:, :, leaf].sum().item())
        right_count = float(cand_val_probs[:, :, right_leaf].sum().item())
        left_frac = left_count / max(val_valid_tokens, 1.0)
        right_frac = right_count / max(val_valid_tokens, 1.0)

        degenerate = (
            left_count < cfg.min_leaf_tokens
            or right_count < cfg.min_leaf_tokens
            or left_frac < cfg.min_child_fraction
            or right_frac < cfg.min_child_fraction
        )

        if degenerate:
            record = SplitRecord(
                parent_leaf=leaf,
                left_leaf=leaf,
                right_leaf=right_leaf,
                depth=depth + 1,
                parent_bits=curr_eval.mean_bits,
                child_bits=curr_eval.mean_bits,
                gain_bits=0.0,
                bic_cost_bits=bic_cost_bits,
                net_gain_bits=-bic_cost_bits,
                z_score=0.0,
                left_fraction=left_frac,
                right_fraction=right_frac,
                accepted=False,
                reason="degenerate_child_size",
                splitter=None,
            )
            tree.history.append(record)
            if verbose:
                print(
                    f"[depth {depth + 1}] leaf {leaf}: REJECT (degenerate: "
                    f"L={left_frac:.1%}, R={right_frac:.1%})"
                )
            continue

        cand_predictor, cand_eval = _evaluate_hard_tree(
            train_batch,
            val_batch,
            cand_train_probs,
            cand_val_probs,
            num_leaves=tree.num_leaves + 1,
            train_hists=train_hists,
            val_hists=val_hists,
            config=cfg,
            seed=split_seed,
        )

        paired_diff = curr_eval.per_sequence_bits - cand_eval.per_sequence_bits
        gain_bits = float(paired_diff.mean().item())
        net_gain_bits = gain_bits - bic_cost_bits
        paired_se = (
            float(paired_diff.std(unbiased=True).item() / math.sqrt(len(paired_diff)))
            if len(paired_diff) > 1
            else 0.0
        )
        z_score = net_gain_bits / paired_se if paired_se > 0.0 else 0.0
        accepted = net_gain_bits > 0.0 and z_score >= cfg.min_z_score
        if accepted:
            reason = "accepted"
        elif net_gain_bits <= 0.0:
            reason = f"gain={gain_bits:+.4f}<=bic={bic_cost_bits:.4f}"
        else:
            reason = f"net_z={z_score:.2f}<{cfg.min_z_score:.1f}"

        record = SplitRecord(
            parent_leaf=leaf,
            left_leaf=leaf,
            right_leaf=right_leaf,
            depth=depth + 1,
            parent_bits=curr_eval.mean_bits,
            child_bits=cand_eval.mean_bits,
            gain_bits=gain_bits,
            bic_cost_bits=bic_cost_bits,
            net_gain_bits=net_gain_bits,
            z_score=z_score,
            left_fraction=left_frac,
            right_fraction=right_frac,
            accepted=accepted,
            reason=reason,
            splitter=splitter if accepted else None,
        )
        tree.history.append(record)

        if verbose:
            status = "ACCEPT" if accepted else f"REJECT ({reason})"
            print(
                f"[depth {depth + 1}] leaf {leaf} -> ({leaf}, {right_leaf}): {status} | "
                f"{curr_eval.mean_bits:.4f} -> {cand_eval.mean_bits:.4f} bits "
                f"(gain={gain_bits:+.4f}, net={net_gain_bits:+.4f}, net_z={z_score:+.2f}, "
                f"L={left_frac:.1%}, R={right_frac:.1%})"
            )

        if accepted:
            tree.accepted_splits.append(record)
            tree.num_leaves += 1
            tree.leaf_depths[leaf] = depth + 1
            tree.leaf_depths[right_leaf] = depth + 1
            curr_train_probs = cand_train_probs
            curr_val_probs = cand_val_probs
            curr_predictor = cand_predictor
            curr_eval = cand_eval
            tree.final_bits = curr_eval.mean_bits
            queue.append(leaf)
            queue.append(right_leaf)

    tree.leaf_bits = _compute_leaf_val_bits(
        curr_predictor, val_batch, curr_val_probs, val_hists
    )
    return tree


@torch.no_grad()
def _compute_leaf_val_bits(
    predictor: LeafCrossPredictor,
    val_batch: SequenceBatch,
    val_probs: torch.Tensor,
    val_hists: RawContextHistograms,
) -> dict[int, float]:
    """Compute mean held-out validation NLL (in bits/token) per leaf."""
    predictor.eval()
    byte_logits, targets, _ = predictor(val_batch, val_probs, hists=val_hists)
    token_bits = nll_bits(byte_logits, targets)
    valid_leaves = val_probs[val_batch.valid_mask].argmax(dim=-1)
    num_leaves = int(val_probs.size(-1))
    leaf_bits: dict[int, float] = {}
    for leaf in range(num_leaves):
        mask = valid_leaves == leaf
        leaf_bits[leaf] = (
            float(token_bits[mask].mean().item()) if bool(mask.any()) else float("nan")
        )
    return leaf_bits


def format_tree_report(
    tree: MDLStructureTree,
    eval_examples: Sequence[StructureExample],
    *,
    device: torch.device | str = "cpu",
    split_label: str = "ID",
    delimiter_max_bits: float = DEFAULT_DELIMITER_MAX_BITS,
) -> str:
    """Evaluate a grown `MDLStructureTree` post-hoc on examples and format a summary."""
    pred_seqs = tree.predict_leaf_ids(eval_examples, device=device)
    flat_true = [g for ex in eval_examples for g in ex.group_labels]
    flat_pred = [p for seq in pred_seqs for p in seq]
    true_names = eval_examples[0].group_names

    ari = adjusted_rand_index(flat_true, flat_pred)
    hom, comp, v = v_measure(flat_true, flat_pred)
    purity = leaf_purity(flat_true, flat_pred)
    delims = tree.delimiter_leaves(max_bits=delimiter_max_bits)

    lines: list[str] = []
    if split_label == "ID":
        lines.append(
            f"Leaves: {tree.num_leaves} | bits: {tree.root_bits:.4f} -> {tree.final_bits:.4f} "
            f"(total gain: {tree.root_bits - tree.final_bits:+.4f} bits)"
        )
        if tree.leaf_bits:
            bits_summary = ", ".join(
                f"L{leaf}={tree.leaf_bits[leaf]:.2f}{'*' if leaf in delims else ''}"
                for leaf in sorted(tree.leaf_bits)
            )
            lines.append(
                f"Leaf val bits: {bits_summary} (* delimiter < {delimiter_max_bits:.2f} bits)"
            )
    lines.extend(
        [
            (
                f"Post-hoc eval ({split_label}): ARI={ari:.4f} | V={v:.4f} "
                f"(hom={hom:.4f}, comp={comp:.4f}) | purity={purity:.1%}"
            ),
            format_cluster_table(flat_true, flat_pred, true_names),
        ]
    )

    sample_ex = eval_examples[0]
    sample_pred = pred_seqs[0]
    sample_ranks = within_group_ranks(sample_pred)
    preview = " ".join(
        f"{tok:02x}:L{leaf}#{rank}"
        for tok, leaf, rank in zip(
            sample_ex.tokens[:24], sample_pred[:24], sample_ranks[:24], strict=True
        )
    )
    if len(sample_ex.tokens) > 24:
        preview += " ..."
    lines.append(f"Sample ({split_label}, hex:Leaf#pos): {preview}")

    sample_chunks, sample_scoped_pos = delimiter_scoped_positions(sample_pred, delims)
    scoped_preview = " ".join(
        f"{tok:02x}:C{chunk}.L{leaf}#{pos}"
        for tok, chunk, leaf, pos in zip(
            sample_ex.tokens[:24],
            sample_chunks[:24],
            sample_pred[:24],
            sample_scoped_pos[:24],
            strict=True,
        )
    )
    if len(sample_ex.tokens) > 24:
        scoped_preview += " ..."
    max_chunks = max(
        (
            delimiter_scoped_positions(seq, delims)[0][-1] + 1
            for seq in pred_seqs
            if seq
        ),
        default=0,
    )
    lines.append(
        f"Sample ({split_label}, hex:Chunk.Leaf#pos, max_chunks={max_chunks}): {scoped_preview}"
    )
    return "\n".join(lines)


def delimiter_scoped_structure_from_leaf_ids(
    leaf_ids: torch.Tensor,
    lengths: torch.Tensor,
    *,
    delimiter_leaves: Collection[int],
    num_leaves: int,
) -> StructuredEncoding:
    """Compute batched delimiter-scoped chunks, canonical group ids, and squashed within-group positions.

    Every token whose leaf belongs to `delimiter_leaves` starts a new chunk (`chunk_id = cumsum(is_delim)`).
    Within each canonical `(chunk_id, leaf_id)` group, tokens are indexed `0, 1, 2, ...` in original
    sequence order via a single cumulative sum—handling contiguous spans and sparse interleaved
    streams uniformly. Padded positions (`j >= lengths[b]`) are set to `0`.
    """
    if num_leaves < 1:
        raise ValueError(f"num_leaves must be >= 1, got {num_leaves}")
    batch_size, max_len = leaf_ids.shape
    device = leaf_ids.device
    zeros = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    if max_len == 0:
        return StructuredEncoding(
            leaf_ids=zeros,
            chunk_ids=zeros.clone(),
            scoped_group_ids=zeros.clone(),
            within_group_positions=zeros.clone(),
            chunk_group_ids=zeros.clone(),
            within_chunk_positions=zeros.clone(),
        )

    valid = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    valid_long = valid.long()
    clean_leaf_ids = leaf_ids.long() * valid_long

    if delimiter_leaves:
        delim_mask = torch.zeros((num_leaves,), dtype=torch.bool, device=device)
        for leaf in delimiter_leaves:
            if 0 <= leaf < num_leaves:
                delim_mask[leaf] = True
        is_delim = delim_mask[clean_leaf_ids] & valid
        chunk_ids = torch.cumsum(is_delim.long(), dim=1) * valid_long
    else:
        is_delim = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
        chunk_ids = zeros.clone()

    scoped_group_ids = (chunk_ids * num_leaves + clean_leaf_ids) * valid_long
    num_scoped = int(scoped_group_ids.max().item()) + 1
    one_hot = F.one_hot(scoped_group_ids, num_classes=num_scoped).to(
        dtype=torch.long
    ) * valid_long.unsqueeze(-1)
    cum_counts = torch.cumsum(one_hot, dim=1)
    within_group_positions = (
        cum_counts.gather(dim=2, index=scoped_group_ids.unsqueeze(-1)).squeeze(-1) - 1
    ) * valid_long

    non_delim = (~is_delim) & valid
    non_delim_long = non_delim.long()
    chunk_group_ids = (chunk_ids * 2 + non_delim_long) * valid_long
    num_chunks = int(chunk_ids.max().item()) + 1
    chunk_one_hot = F.one_hot(chunk_ids, num_classes=num_chunks).to(
        dtype=torch.long
    ) * non_delim_long.unsqueeze(-1)
    chunk_cum_counts = torch.cumsum(chunk_one_hot, dim=1)
    within_chunk_positions = (
        chunk_cum_counts.gather(dim=2, index=chunk_ids.unsqueeze(-1)).squeeze(-1) - 1
    ) * non_delim_long
    return StructuredEncoding(
        leaf_ids=clean_leaf_ids,
        chunk_ids=chunk_ids,
        scoped_group_ids=scoped_group_ids,
        within_group_positions=within_group_positions,
        chunk_group_ids=chunk_group_ids,
        within_chunk_positions=within_chunk_positions,
    )


def contiguous_runs_from_leaf_ids(
    leaf_ids: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute batched `(run_ids, run_ranks)` tensors of shape `(B, T)` from hard `leaf_ids`.

    Padded positions (`j >= lengths[b]`) are set to `0`.
    """
    batch_size, max_len = leaf_ids.shape
    device = leaf_ids.device
    run_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    run_ranks = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    if max_len == 0:
        return run_ids, run_ranks

    valid = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    # A new run starts wherever valid position j > 0 changes leaf id from j - 1.
    changes = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    if max_len > 1:
        changes[:, 1:] = (leaf_ids[:, 1:] != leaf_ids[:, :-1]).long()
    run_ids = torch.cumsum(changes, dim=1) * valid.long()

    # Within-run rank = position j minus the start index of j's current run.
    positions = torch.arange(max_len, device=device).unsqueeze(0).expand(batch_size, -1)
    is_run_start = torch.ones((batch_size, max_len), dtype=torch.bool, device=device)
    if max_len > 1:
        is_run_start[:, 1:] = leaf_ids[:, 1:] != leaf_ids[:, :-1]
    start_markers = torch.where(is_run_start, positions, torch.zeros_like(positions))
    run_starts = torch.cummax(start_markers, dim=1).values
    run_ranks = (positions - run_starts) * valid.long()
    return run_ids, run_ranks


def save_tree(tree: MDLStructureTree, path: Path | str) -> Path:
    """Persist a frozen `MDLStructureTree` (metadata and all accepted splitter weights) to `path`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    splits_payload: list[dict[str, Any]] = []
    for rec in tree.accepted_splits:
        assert rec.splitter is not None
        splits_payload.append(
            {
                "parent_leaf": rec.parent_leaf,
                "left_leaf": rec.left_leaf,
                "right_leaf": rec.right_leaf,
                "depth": rec.depth,
                "parent_bits": rec.parent_bits,
                "child_bits": rec.child_bits,
                "gain_bits": rec.gain_bits,
                "bic_cost_bits": rec.bic_cost_bits,
                "net_gain_bits": rec.net_gain_bits,
                "z_score": rec.z_score,
                "left_fraction": rec.left_fraction,
                "right_fraction": rec.right_fraction,
                "reason": rec.reason,
                "splitter_cfg": {
                    "num_parent_leaves": rec.splitter.num_parent_leaves,
                    "d_model": rec.splitter.d_model,
                    "n_heads": rec.splitter.n_heads,
                    "n_layers": rec.splitter.n_layers,
                    "d_ff": rec.splitter.d_ff,
                    "use_ssmax": rec.splitter.use_ssmax,
                },
                "splitter_state": {
                    k: v.detach().cpu() for k, v in rec.splitter.state_dict().items()
                },
            }
        )
    payload = {
        "num_leaves": tree.num_leaves,
        "leaf_depths": dict(tree.leaf_depths),
        "leaf_bits": {int(k): float(v) for k, v in tree.leaf_bits.items()},
        "root_bits": tree.root_bits,
        "final_bits": tree.final_bits,
        "accepted_splits": splits_payload,
    }
    torch.save(payload, out_path)
    return out_path


def load_tree(
    path: Path | str,
    *,
    device: torch.device | str = "cpu",
) -> MDLStructureTree:
    """Load a persisted `MDLStructureTree` from `path` onto `device` in eval mode."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    tree = MDLStructureTree()
    tree.num_leaves = int(payload["num_leaves"])
    tree.leaf_depths = {int(k): int(v) for k, v in payload["leaf_depths"].items()}
    tree.leaf_bits = {int(k): float(v) for k, v in payload.get("leaf_bits", {}).items()}
    tree.root_bits = float(payload["root_bits"])
    tree.final_bits = float(payload["final_bits"])
    for item in payload["accepted_splits"]:
        scfg = item["splitter_cfg"]
        splitter = DualContextSplitter(
            num_parent_leaves=int(scfg["num_parent_leaves"]),
            d_model=int(scfg["d_model"]),
            n_heads=int(scfg["n_heads"]),
            n_layers=int(scfg["n_layers"]),
            d_ff=int(scfg["d_ff"]),
            use_ssmax=bool(scfg.get("use_ssmax", False)),
        ).to(device)
        splitter.load_state_dict(item["splitter_state"])
        splitter.eval()
        rec = SplitRecord(
            parent_leaf=int(item["parent_leaf"]),
            left_leaf=int(item["left_leaf"]),
            right_leaf=int(item["right_leaf"]),
            depth=int(item["depth"]),
            parent_bits=float(item["parent_bits"]),
            child_bits=float(item["child_bits"]),
            gain_bits=float(item["gain_bits"]),
            bic_cost_bits=float(item["bic_cost_bits"]),
            net_gain_bits=float(item["net_gain_bits"]),
            z_score=float(item["z_score"]),
            left_fraction=float(item["left_fraction"]),
            right_fraction=float(item["right_fraction"]),
            accepted=True,
            reason=str(item["reason"]),
            splitter=splitter,
        )
        tree.accepted_splits.append(rec)
        tree.history.append(rec)
    return tree
