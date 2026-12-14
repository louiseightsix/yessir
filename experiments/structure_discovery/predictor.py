"""Linear per-leaf cross-predictor conditioned on raw leave-one-out left/right histograms.

Given a unified leaf assignment `q_t` (`(B, T, M)`) that is strictly blind to `x_t`,
`LeafCrossPredictor` predicts byte logits `(N_valid, 256)` for every token `x_t` via:

    logits[t, v] = sum_m q[t, m] * (
        U[m, v]
        + w_lp[m] * c_left_pres[t, v]
        + w_lf[m] * c_left_freq[t, v]
        + w_rp[m] * c_right_pres[t, v]
        + w_rf[m] * c_right_freq[t, v]
    )

where `c_left` summarises strictly `x_{<t}` and `c_right` summarises strictly `x_{>t}`.
Because neither `q_t`, `c_left[t]`, nor `c_right[t]` ever observes `x_t`, self-leakage
is mathematically impossible (`0.0` expected held-out bit gain on white noise), and
for fixed `q_t` the predictor is a tiny convex model (`260 * M` parameters).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from experiments.structure_discovery.datasets import StructureExample
from yessir.special_tokens import SpecialToken
from yessir.vocab import VOCAB_SIZE

_LN2 = math.log(2.0)


@dataclass(frozen=True)
class SequenceBatch:
    """Right-padded batch of unmasked token sequences."""

    input_ids: torch.Tensor  # (B, T) long, PAD after lengths[b]
    lengths: torch.Tensor  # (B,) long, unpadded sequence lengths
    true_labels: torch.Tensor  # (B, T) long, eval-only group labels (-1 at PAD)

    @property
    def valid_mask(self) -> torch.Tensor:
        """Boolean `(B, T)` mask that is `True` at unpadded positions `j < lengths[b]`."""
        max_len = int(self.input_ids.size(1))
        return torch.arange(max_len, device=self.input_ids.device).unsqueeze(
            0
        ) < self.lengths.unsqueeze(1)

    def to(self, device: torch.device | str) -> SequenceBatch:
        """Move all tensors in the batch to `device`."""
        return SequenceBatch(
            input_ids=self.input_ids.to(device),
            lengths=self.lengths.to(device),
            true_labels=self.true_labels.to(device),
        )


def collate_examples(examples: Sequence[StructureExample]) -> SequenceBatch:
    """Collate `StructureExample`s into a right-padded unmasked `SequenceBatch`."""
    if not examples:
        raise ValueError("examples must be non-empty")

    batch_size = len(examples)
    max_len = max(len(ex.tokens) for ex in examples)
    pad_id = int(SpecialToken.PAD)

    input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    lengths = torch.empty(batch_size, dtype=torch.long)
    true_labels = torch.full((batch_size, max_len), -1, dtype=torch.long)

    for b, ex in enumerate(examples):
        seq_len = len(ex.tokens)
        lengths[b] = seq_len
        input_ids[b, :seq_len] = torch.tensor(ex.tokens, dtype=torch.long)
        true_labels[b, :seq_len] = torch.tensor(ex.group_labels, dtype=torch.long)

    return SequenceBatch(
        input_ids=input_ids,
        lengths=lengths,
        true_labels=true_labels,
    )


def one_hot_leaf_probs(
    labels: torch.Tensor,
    num_leaves: int,
    *,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Convert `(B, T)` integer leaf ids into `(B, T, M)` probabilities (zeroed at PAD)."""
    if num_leaves < 1:
        raise ValueError(f"num_leaves must be >= 1, got {num_leaves}")
    max_len = int(labels.size(1))
    valid = torch.arange(max_len, device=labels.device).unsqueeze(
        0
    ) < lengths.unsqueeze(1)
    safe_labels = labels.clamp(min=0, max=num_leaves - 1)
    probs = F.one_hot(safe_labels, num_classes=num_leaves).to(dtype=torch.float32)
    return probs * valid.unsqueeze(-1)


@dataclass(frozen=True)
class RawContextHistograms:
    """Precomputed strictly leave-one-out (`< t` and `> t`) byte histograms for valid positions."""

    c_left_pres: torch.Tensor  # (N_valid, 256)
    c_left_freq: torch.Tensor  # (N_valid, 256)
    c_right_pres: torch.Tensor  # (N_valid, 256)
    c_right_freq: torch.Tensor  # (N_valid, 256)
    targets: torch.Tensor  # (N_valid,) long
    seq_indices: torch.Tensor  # (N_valid,) long


def extract_raw_histograms(batch: SequenceBatch) -> RawContextHistograms:
    """Compute leave-one-out left (`< t`) and right (`> t`) byte histograms across all valid positions."""
    input_ids = batch.input_ids
    lengths = batch.lengths
    batch_size, max_len = input_ids.shape
    device = input_ids.device

    positions = torch.arange(max_len, device=device).unsqueeze(0)  # (1, T)
    valid_mask = positions < lengths.unsqueeze(1)  # (B, T)
    valid_f = valid_mask.unsqueeze(-1).to(dtype=torch.float32)

    safe_ids = input_ids.clamp(min=0, max=VOCAB_SIZE - 1)
    one_hot_x = F.one_hot(safe_ids, num_classes=VOCAB_SIZE).to(dtype=torch.float32)
    one_hot_x = one_hot_x * valid_f  # Zero out padded positions

    left_count = torch.zeros_like(one_hot_x)
    right_count = torch.zeros_like(one_hot_x)
    if max_len > 1:
        left_count[:, 1:, :] = one_hot_x[:, :-1, :].cumsum(dim=1)
        right_count[:, :-1, :] = one_hot_x[:, 1:, :].flip(1).cumsum(dim=1).flip(1)

    left_len = positions.expand(batch_size, -1).to(dtype=torch.float32).unsqueeze(-1)
    right_len = (
        (lengths.unsqueeze(1) - 1 - positions)
        .clamp(min=0)
        .to(dtype=torch.float32)
        .unsqueeze(-1)
    )

    c_left_pres = 1.0 - torch.exp(-2.0 * left_count)
    c_left_freq = left_count / (left_len + 1e-6)
    c_right_pres = 1.0 - torch.exp(-2.0 * right_count)
    c_right_freq = right_count / (right_len + 1e-6)

    seq_ids = (
        torch.arange(batch_size, device=device).unsqueeze(1).expand(batch_size, max_len)
    )
    return RawContextHistograms(
        c_left_pres=c_left_pres[valid_mask],
        c_left_freq=c_left_freq[valid_mask],
        c_right_pres=c_right_pres[valid_mask],
        c_right_freq=c_right_freq[valid_mask],
        targets=safe_ids[valid_mask],
        seq_indices=seq_ids[valid_mask],
    )


class LeafCrossPredictor(nn.Module):
    """Linear per-leaf predictor (`260 * M` params) combining per-leaf unigrams with raw `< t` / `> t` histograms."""

    def __init__(self, num_leaves: int) -> None:
        super().__init__()
        if num_leaves < 1:
            raise ValueError(f"num_leaves must be >= 1, got {num_leaves}")
        self.num_leaves = num_leaves
        self.unigram = nn.Parameter(torch.zeros(num_leaves, VOCAB_SIZE))
        # Columns: [w_left_pres, w_left_freq, w_right_pres, w_right_freq]
        self.w_hist = nn.Parameter(torch.zeros(num_leaves, 4))

    def predict_from_histograms(
        self,
        flat_leaf_probs: torch.Tensor,
        hists: RawContextHistograms,
    ) -> torch.Tensor:
        """Compute `(N_valid, 256)` byte logits from flattened `(N_valid, M)` leaf probabilities."""
        logits_global = flat_leaf_probs @ self.unigram  # (N_valid, 256)
        w = flat_leaf_probs @ self.w_hist  # (N_valid, 4)
        logits_hist = (
            w[:, 0:1] * hists.c_left_pres
            + w[:, 1:2] * hists.c_left_freq
            + w[:, 2:3] * hists.c_right_pres
            + w[:, 3:4] * hists.c_right_freq
        )
        return logits_global + logits_hist

    def forward(
        self,
        batch: SequenceBatch,
        leaf_probs: torch.Tensor,
        *,
        hists: RawContextHistograms | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(logits, targets, seq_indices)` across all valid token positions."""
        batch_size, max_len = batch.input_ids.shape
        expected = (batch_size, max_len, self.num_leaves)
        if leaf_probs.shape != expected:
            raise ValueError(
                f"expected leaf_probs shape {expected}, got {tuple(leaf_probs.shape)}"
            )
        raw_hists = hists if hists is not None else extract_raw_histograms(batch)
        flat_q = leaf_probs[batch.valid_mask]
        logits = self.predict_from_histograms(flat_q, raw_hists)
        return logits, raw_hists.targets, raw_hists.seq_indices


def nll_bits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return per-token cross-entropy in bits (`(N,)`)."""
    return F.cross_entropy(logits, targets, reduction="none") / _LN2


def per_sequence_mean_bits(
    token_bits: torch.Tensor,
    seq_indices: torch.Tensor,
    num_sequences: int,
) -> torch.Tensor:
    """Average per-token bits within each independent sequence `0 .. num_sequences - 1`."""
    device = token_bits.device
    sums = torch.zeros(num_sequences, device=device, dtype=token_bits.dtype)
    counts = torch.zeros(num_sequences, device=device, dtype=token_bits.dtype)
    sums.scatter_add_(0, seq_indices, token_bits)
    counts.scatter_add_(0, seq_indices, torch.ones_like(token_bits))
    return sums / counts.clamp(min=1.0)


@dataclass(frozen=True)
class PredictorEvalResult:
    """Held-out compression score measured at the independent-sequence level."""

    mean_bits: float
    stderr_bits: float
    per_sequence_bits: torch.Tensor  # (num_sequences,) on CPU


def fit_predictor_on_fixed_leaves(
    train_batch: SequenceBatch,
    train_leaf_probs: torch.Tensor,
    val_batch: SequenceBatch,
    val_leaf_probs: torch.Tensor,
    *,
    num_leaves: int,
    train_hists: RawContextHistograms | None = None,
    val_hists: RawContextHistograms | None = None,
    steps: int = 200,
    lr: float = 1e-1,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> tuple[LeafCrossPredictor, PredictorEvalResult]:
    """Fit a fresh `LeafCrossPredictor` on fixed leaf probabilities and evaluate held-out bits."""
    torch.manual_seed(seed)
    device = train_batch.input_ids.device
    predictor = LeafCrossPredictor(num_leaves=num_leaves).to(device)
    optimizer = torch.optim.AdamW(
        predictor.parameters(), lr=lr, weight_decay=weight_decay
    )

    with torch.no_grad():
        tr_h = (
            train_hists
            if train_hists is not None
            else extract_raw_histograms(train_batch)
        )
        va_h = val_hists if val_hists is not None else extract_raw_histograms(val_batch)
        tr_q = train_leaf_probs[train_batch.valid_mask].detach()
        va_q = val_leaf_probs[val_batch.valid_mask].detach()

    predictor.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = predictor.predict_from_histograms(tr_q, tr_h)
        loss = nll_bits(logits, tr_h.targets).mean()
        loss.backward()
        optimizer.step()

    predictor.eval()
    num_val_seq = int(val_batch.input_ids.size(0))
    with torch.no_grad():
        val_logits = predictor.predict_from_histograms(va_q, va_h)
        val_token_bits = nll_bits(val_logits, va_h.targets)
        seq_bits = (
            per_sequence_mean_bits(val_token_bits, va_h.seq_indices, num_val_seq)
            .detach()
            .cpu()
        )

    mean_bits = float(seq_bits.mean().item())
    stderr_bits = (
        float(seq_bits.std(unbiased=True).item() / math.sqrt(num_val_seq))
        if num_val_seq > 1
        else 0.0
    )
    return predictor, PredictorEvalResult(
        mean_bits=mean_bits,
        stderr_bits=stderr_bits,
        per_sequence_bits=seq_bits,
    )
