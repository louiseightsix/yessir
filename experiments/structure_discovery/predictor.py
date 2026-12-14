"""Bottlenecked leave-one-out cross-predictor for unsupervised structure discovery.

Given a batch of sequences with one masked target position `t` per sequence and
soft (or hard) leaf assignments `q_j` (`(B, T, M)`), `BottleneckedCrossPredictor`
predicts the masked byte `x_t` using ONLY:
  - `q_t` (leaf probabilities at the masked position `t`),
  - `q_{t-1}` and `q_{t+1}` (immediate left/right leaf probabilities, plus explicit
    start/end indicators when `t == 0` or `t == length - 1`),
  - leave-one-out per-leaf counts `N_m^{(-t)}`, and
  - leave-one-out per-leaf symbol histograms `C_m^{(-t)}(v)` (`j != t`).

The target token `x_t` is physically masked out of `masked_input_ids` and excluded
from all leave-one-out sums, guaranteeing zero self-leakage and `0.0` expected
held-out bit gain on pure white noise.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum, unique

import torch
import torch.nn.functional as F
from torch import nn

from experiments.structure_discovery.datasets import StructureExample
from yessir.special_tokens import SpecialToken
from yessir.vocab import VOCAB_SIZE

_LN2 = math.log(2.0)


@unique
class StructureToken(IntEnum):
    """Experiment-specific special tokens in `vocab.EXPERIMENT_SPECIAL_RANGE`."""

    MASK = 0xF8  # [MASK]: replaces the held-out target token x_t


@dataclass(frozen=True)
class MaskedBatch:
    """Right-padded batch with one masked target position per sequence."""

    masked_input_ids: (
        torch.Tensor
    )  # (B, T) long, with MASK at target_pos and PAD after length
    lengths: torch.Tensor  # (B,) long, unpadded sequence lengths
    target_pos: torch.Tensor  # (B,) long, masked index in 0..lengths[b]-1
    target_tokens: torch.Tensor  # (B,) long, ground-truth byte id x_t in 0..255
    true_labels: torch.Tensor  # (B, T) long, eval-only group labels (-1 at PAD)

    def to(self, device: torch.device | str) -> MaskedBatch:
        """Move all tensors in the batch to `device`."""
        return MaskedBatch(
            masked_input_ids=self.masked_input_ids.to(device),
            lengths=self.lengths.to(device),
            target_pos=self.target_pos.to(device),
            target_tokens=self.target_tokens.to(device),
            true_labels=self.true_labels.to(device),
        )


def collate_masked_examples(
    examples: Sequence[StructureExample],
    *,
    rng: random.Random | None = None,
    target_positions: Sequence[int] | None = None,
) -> MaskedBatch:
    """Collate `StructureExample`s into a right-padded `MaskedBatch`.

    Each sequence has exactly one position `t` masked with `StructureToken.MASK`
    in `masked_input_ids`, while its true byte is stored in `target_tokens`.
    """
    if not examples:
        raise ValueError("examples must be non-empty")
    if target_positions is not None and len(target_positions) != len(examples):
        raise ValueError(
            f"target_positions length ({len(target_positions)}) != examples length ({len(examples)})"
        )

    batch_size = len(examples)
    max_len = max(len(ex.tokens) for ex in examples)
    pad_id = int(SpecialToken.PAD)
    mask_id = int(StructureToken.MASK)

    masked_input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    lengths = torch.empty(batch_size, dtype=torch.long)
    target_pos = torch.empty(batch_size, dtype=torch.long)
    target_tokens = torch.empty(batch_size, dtype=torch.long)
    true_labels = torch.full((batch_size, max_len), -1, dtype=torch.long)

    sampler = rng if rng is not None else random.Random(0)
    for b, ex in enumerate(examples):
        seq_len = len(ex.tokens)
        lengths[b] = seq_len
        t = (
            target_positions[b]
            if target_positions is not None
            else sampler.randrange(seq_len)
        )
        if not (0 <= t < seq_len):
            raise IndexError(
                f"target position {t} out of range for sequence {b} of length {seq_len}"
            )
        masked_input_ids[b, :seq_len] = torch.tensor(ex.tokens, dtype=torch.long)
        masked_input_ids[b, t] = mask_id
        target_pos[b] = t
        target_tokens[b] = ex.tokens[t]
        true_labels[b, :seq_len] = torch.tensor(ex.group_labels, dtype=torch.long)

    return MaskedBatch(
        masked_input_ids=masked_input_ids,
        lengths=lengths,
        target_pos=target_pos,
        target_tokens=target_tokens,
        true_labels=true_labels,
    )


def one_hot_leaf_probs(
    labels: torch.Tensor,
    num_leaves: int,
    *,
    lengths: torch.Tensor,
    mask_target_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert `(B, T)` integer leaf ids into `(B, T, M)` probabilities.

    Padded positions (`j >= lengths[b]`) are zeroed. When `mask_target_pos` is
    provided, position `target_pos[b]` is set to uniform `1 / M` (useful for
    evaluating bag-style oracles where context cannot reveal `label[t]`).
    """
    if num_leaves < 1:
        raise ValueError(f"num_leaves must be >= 1, got {num_leaves}")
    batch_size, max_len = labels.shape
    device = labels.device
    valid = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    safe_labels = labels.clamp(min=0, max=num_leaves - 1)
    probs = F.one_hot(safe_labels, num_classes=num_leaves).to(dtype=torch.float32)
    probs = probs * valid.unsqueeze(-1)
    if mask_target_pos is not None:
        batch_idx = torch.arange(batch_size, device=device)
        probs[batch_idx, mask_target_pos] = 1.0 / num_leaves
    return probs


@dataclass(frozen=True)
class PredictorFeatures:
    """Pre-extracted bottleneck features for `BottleneckedCrossPredictor`."""

    ctx: torch.Tensor  # (B, 4*M + 2) or (B, 5*M + 2)
    c_present: torch.Tensor  # (B, M, 256)
    c_freq: torch.Tensor  # (B, M, 256)


class BottleneckedCrossPredictor(nn.Module):
    """Predicts a masked byte `x_t` strictly through visible-token leaf assignments and leave-one-out leaf stats."""

    def __init__(
        self,
        num_leaves: int,
        *,
        hidden_dim: int = 32,
        include_curr_leaf: bool = False,
    ) -> None:
        super().__init__()
        if num_leaves < 1:
            raise ValueError(f"num_leaves must be >= 1, got {num_leaves}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")

        self.num_leaves = num_leaves
        self.hidden_dim = hidden_dim
        self.include_curr_leaf = include_curr_leaf
        # Context features from visible tokens j != t:
        #   q_left (M + 1) + q_right (M + 1) + count_frac (M) + count_log1p (M)
        #   plus optional q_curr (M) when include_curr_leaf=True.
        ctx_dim = (5 if include_curr_leaf else 4) * num_leaves + 2

        self.ctx_proj = nn.Linear(ctx_dim, hidden_dim)
        self.global_head = nn.Linear(hidden_dim, VOCAB_SIZE)
        # Per-leaf weights for presence (`1 - exp(-2 * count)`) and empirical frequency (`count / N`).
        self.in_context_head = nn.Linear(hidden_dim, 2 * num_leaves)

    def extract_features(
        self,
        masked_input_ids: torch.Tensor,
        leaf_probs: torch.Tensor,
        target_pos: torch.Tensor,
        lengths: torch.Tensor,
    ) -> PredictorFeatures:
        """Extract strictly bottlenecked features for `target_pos` without reading `masked_input_ids[b, target_pos[b]]`."""
        batch_size, max_len = masked_input_ids.shape
        if leaf_probs.shape != (batch_size, max_len, self.num_leaves):
            raise ValueError(
                f"expected leaf_probs shape {(batch_size, max_len, self.num_leaves)}, "
                f"got {tuple(leaf_probs.shape)}"
            )

        device = masked_input_ids.device
        dtype = leaf_probs.dtype
        batch_idx = torch.arange(batch_size, device=device)
        positions = torch.arange(max_len, device=device).unsqueeze(0)

        # Leave-one-out mask: strictly excludes target_pos and all padded positions.
        valid_mask = positions < lengths.unsqueeze(1)
        other_mask = valid_mask & (positions != target_pos.unsqueeze(1))
        other_q = leaf_probs * other_mask.unsqueeze(-1).to(dtype=dtype)  # (B, T, M)

        # Immediate left leaf probabilities, with slot M indicating start of sequence.
        has_left = target_pos > 0
        left_idx = (target_pos - 1).clamp(min=0)
        q_left_leaf = leaf_probs[batch_idx, left_idx] * has_left.unsqueeze(-1).to(
            dtype=dtype
        )
        is_start = (~has_left).unsqueeze(-1).to(dtype=dtype)
        q_left = torch.cat((q_left_leaf, is_start), dim=-1)  # (B, M + 1)

        # Immediate right leaf probabilities, with slot M indicating end of sequence.
        has_right = target_pos < (lengths - 1)
        right_idx = (target_pos + 1).clamp(max=max_len - 1)
        q_right_leaf = leaf_probs[batch_idx, right_idx] * has_right.unsqueeze(-1).to(
            dtype=dtype
        )
        is_end = (~has_right).unsqueeze(-1).to(dtype=dtype)
        q_right = torch.cat((q_right_leaf, is_end), dim=-1)  # (B, M + 1)

        # Leave-one-out per-leaf counts and symbol histograms (via fast scatter_add_).
        counts = other_q.sum(dim=1)  # (B, M)
        denom_len = (lengths - 1).clamp(min=1).unsqueeze(-1).to(dtype=dtype)
        count_frac = counts / denom_len
        count_log = torch.log1p(counts)

        safe_ids = masked_input_ids.clamp(min=0, max=VOCAB_SIZE - 1)
        # Scatter other_q (B, T, M) -> c_count (B, M, 256) without allocating (B, T, 256).
        c_count = torch.zeros(
            (batch_size, self.num_leaves, VOCAB_SIZE), device=device, dtype=dtype
        )
        index = safe_ids.unsqueeze(1).expand(-1, self.num_leaves, -1)  # (B, M, T)
        c_count.scatter_add_(2, index, other_q.transpose(1, 2))
        c_present = 1.0 - torch.exp(-2.0 * c_count)
        c_freq = c_count / (counts.unsqueeze(-1) + 1e-6)

        parts: list[torch.Tensor] = [q_left, q_right, count_frac, count_log]
        if self.include_curr_leaf:
            q_curr = leaf_probs[batch_idx, target_pos]
            parts.insert(0, q_curr)
        ctx = torch.cat(parts, dim=-1)
        return PredictorFeatures(ctx=ctx, c_present=c_present, c_freq=c_freq)

    def predict_from_features(self, features: PredictorFeatures) -> torch.Tensor:
        """Compute `(B, 256)` byte logits from pre-extracted `PredictorFeatures`."""
        hidden = F.silu(self.ctx_proj(features.ctx))  # (B, hidden_dim)
        logits_global = self.global_head(hidden)  # (B, 256)
        w_in_ctx = self.in_context_head(hidden)  # (B, 2 * M)
        w_present, w_freq = w_in_ctx.chunk(2, dim=-1)
        logits_in_ctx = torch.bmm(w_present.unsqueeze(1), features.c_present).squeeze(
            1
        ) + torch.bmm(w_freq.unsqueeze(1), features.c_freq).squeeze(1)
        return logits_global + logits_in_ctx

    def forward(
        self,
        masked_input_ids: torch.Tensor,
        leaf_probs: torch.Tensor,
        target_pos: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `(B, 256)` byte logits for `target_pos` without reading `masked_input_ids[b, target_pos[b]]`."""
        features = self.extract_features(
            masked_input_ids, leaf_probs, target_pos, lengths
        )
        return self.predict_from_features(features)


def nll_bits(logits: torch.Tensor, target_tokens: torch.Tensor) -> torch.Tensor:
    """Return per-example cross-entropy in bits (`(B,)`)."""
    return F.cross_entropy(logits, target_tokens, reduction="none") / _LN2


@dataclass(frozen=True)
class PredictorEvalResult:
    """Held-out compression score for a fitted `BottleneckedCrossPredictor`."""

    mean_bits: float
    stderr_bits: float
    per_example_bits: torch.Tensor


def fit_predictor_on_fixed_leaves(
    train_batch: MaskedBatch,
    train_leaf_probs: torch.Tensor,
    val_batch: MaskedBatch,
    val_leaf_probs: torch.Tensor,
    *,
    num_leaves: int,
    hidden_dim: int = 32,
    include_curr_leaf: bool = False,
    steps: int = 300,
    lr: float = 2e-2,
    weight_decay: float = 1e-3,
    seed: int = 0,
) -> tuple[BottleneckedCrossPredictor, PredictorEvalResult]:
    """Fit a fresh `BottleneckedCrossPredictor` on fixed leaf probabilities and evaluate held-out bits."""
    torch.manual_seed(seed)
    device = train_batch.masked_input_ids.device
    predictor = BottleneckedCrossPredictor(
        num_leaves=num_leaves,
        hidden_dim=hidden_dim,
        include_curr_leaf=include_curr_leaf,
    ).to(device)
    optimizer = torch.optim.AdamW(
        predictor.parameters(), lr=lr, weight_decay=weight_decay
    )

    # Pre-extract fixed bottleneck features once instead of recomputing every step.
    with torch.no_grad():
        train_features = predictor.extract_features(
            train_batch.masked_input_ids,
            train_leaf_probs,
            train_batch.target_pos,
            train_batch.lengths,
        )
        val_features = predictor.extract_features(
            val_batch.masked_input_ids,
            val_leaf_probs,
            val_batch.target_pos,
            val_batch.lengths,
        )

    predictor.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = predictor.predict_from_features(train_features)
        loss = nll_bits(logits, train_batch.target_tokens).mean()
        loss.backward()
        optimizer.step()

    predictor.eval()
    with torch.no_grad():
        val_logits = predictor.predict_from_features(val_features)
        per_example = nll_bits(val_logits, val_batch.target_tokens).detach().cpu()
    mean_bits = float(per_example.mean().item())
    stderr_bits = (
        float(per_example.std(unbiased=True).item() / math.sqrt(len(per_example)))
        if len(per_example) > 1
        else 0.0
    )
    return predictor, PredictorEvalResult(
        mean_bits=mean_bits,
        stderr_bits=stderr_bits,
        per_example_bits=per_example,
    )
