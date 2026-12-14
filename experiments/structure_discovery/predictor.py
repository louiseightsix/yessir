"""Two-way causal (`fwd` + `bwd`) bottlenecked cross-predictor for structure discovery.

Predicts every token `x_t` (`t = 0 .. T - 1`) in an unmasked sequence simultaneously
using strictly leak-free left-of-`t` (`fwd`) and right-of-`t` (`bwd`) leaf assignments:
  - `q_left[t]   = fwd_leaf_probs[t - 1]`  (or `<START>` at `t == 0`),
  - `q_right[t]  = bwd_leaf_probs[t + 1]`  (or `<END>` at `t == length - 1`),
  - `N_m^{(-t)}  = sum_{j < t} fwd_q[j, m]              + sum_{j > t} bwd_q[j, m]`,
  - `C_m^{(-t)}  = sum_{j < t} fwd_q[j, m] * one_hot(j) + sum_{j > t} bwd_q[j, m] * one_hot(j)`.

Because no `[MASK]` token exists and `fwd` only sees `<= j` while `bwd` only sees `>= j`,
`x_t` is mathematically absent from its own predictor inputs, guaranteeing `0.0` expected
held-out bit gain on pure white noise and exact train/eval input parity.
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
class CausalPredictorFeatures:
    """Flattened bottleneck features across all valid token positions `N_valid`."""

    ctx: torch.Tensor  # (N_valid, 4*M + 2)
    c_present: torch.Tensor  # (N_valid, M, 256)
    c_freq: torch.Tensor  # (N_valid, M, 256)
    targets: torch.Tensor  # (N_valid,) long
    seq_indices: (
        torch.Tensor
    )  # (N_valid,) long, maps each valid token back to sequence b


class DualCausalCrossPredictor(nn.Module):
    """Predicts every token `x_t` strictly from `< t` (`fwd`) and `> t` (`bwd`) leaf assignments."""

    def __init__(self, num_leaves: int, *, hidden_dim: int = 32) -> None:
        super().__init__()
        if num_leaves < 1:
            raise ValueError(f"num_leaves must be >= 1, got {num_leaves}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")

        self.num_leaves = num_leaves
        self.hidden_dim = hidden_dim
        # q_left (M + 1) + q_right (M + 1) + count_frac (M) + count_log1p (M) = 4*M + 2
        ctx_dim = 4 * num_leaves + 2

        self.ctx_proj = nn.Linear(ctx_dim, hidden_dim)
        self.global_head = nn.Linear(hidden_dim, VOCAB_SIZE)
        self.in_context_head = nn.Linear(hidden_dim, 2 * num_leaves)

    def extract_valid_features(
        self,
        input_ids: torch.Tensor,
        fwd_leaf_probs: torch.Tensor,
        bwd_leaf_probs: torch.Tensor,
        lengths: torch.Tensor,
    ) -> CausalPredictorFeatures:
        """Build strictly leave-one-out `(fwd < t, bwd > t)` features for all valid positions."""
        batch_size, max_len = input_ids.shape
        expected_shape = (batch_size, max_len, self.num_leaves)
        if (
            fwd_leaf_probs.shape != expected_shape
            or bwd_leaf_probs.shape != expected_shape
        ):
            raise ValueError(
                f"expected fwd/bwd leaf_probs shape {expected_shape}, "
                f"got {tuple(fwd_leaf_probs.shape)} and {tuple(bwd_leaf_probs.shape)}"
            )

        device = input_ids.device
        dtype = fwd_leaf_probs.dtype
        positions = torch.arange(max_len, device=device).unsqueeze(0)  # (1, T)
        valid_mask = positions < lengths.unsqueeze(1)  # (B, T)
        valid_f = valid_mask.unsqueeze(-1).to(dtype=dtype)

        fwd_q = fwd_leaf_probs * valid_f  # (B, T, M)
        bwd_q = bwd_leaf_probs * valid_f  # (B, T, M)

        # Left neighbour leaf q_left[t] = fwd_q[t - 1], with slot M = <START> at t == 0.
        q_left_leaf = torch.zeros_like(fwd_q)
        if max_len > 1:
            q_left_leaf[:, 1:, :] = fwd_q[:, :-1, :]
        is_start = (positions == 0).expand(batch_size, -1).unsqueeze(-1).to(dtype=dtype)
        q_left = torch.cat((q_left_leaf, is_start), dim=-1)  # (B, T, M + 1)

        # Right neighbour leaf q_right[t] = bwd_q[t + 1], with slot M = <END> at t == L - 1.
        q_right_leaf = torch.zeros_like(bwd_q)
        if max_len > 1:
            q_right_leaf[:, :-1, :] = bwd_q[:, 1:, :]
        is_end = (positions == (lengths.unsqueeze(1) - 1)).unsqueeze(-1).to(dtype=dtype)
        q_right = torch.cat((q_right_leaf, is_end), dim=-1)  # (B, T, M + 1)

        # Leave-one-out leaf counts: prefix (< t) from fwd_q + suffix (> t) from bwd_q.
        prefix_n = torch.zeros_like(fwd_q)
        suffix_n = torch.zeros_like(bwd_q)
        if max_len > 1:
            prefix_n[:, 1:, :] = fwd_q[:, :-1, :].cumsum(dim=1)
            suffix_n[:, :-1, :] = bwd_q[:, 1:, :].flip(1).cumsum(dim=1).flip(1)
        counts = prefix_n + suffix_n  # (B, T, M)
        denom_len = (lengths - 1).clamp(min=1).view(batch_size, 1, 1).to(dtype=dtype)
        count_frac = counts / denom_len
        count_log = torch.log1p(counts)

        # Leave-one-out leaf symbol histograms: prefix (< t) from fwd + suffix (> t) from bwd.
        safe_ids = input_ids.clamp(min=0, max=VOCAB_SIZE - 1)
        one_hot_x = F.one_hot(safe_ids, num_classes=VOCAB_SIZE).to(
            dtype=dtype
        )  # (B, T, 256)
        fwd_tok = fwd_q.unsqueeze(-1) * one_hot_x.unsqueeze(2)  # (B, T, M, 256)
        bwd_tok = bwd_q.unsqueeze(-1) * one_hot_x.unsqueeze(2)  # (B, T, M, 256)

        prefix_c = torch.zeros_like(fwd_tok)
        suffix_c = torch.zeros_like(bwd_tok)
        if max_len > 1:
            prefix_c[:, 1:, :, :] = fwd_tok[:, :-1, :, :].cumsum(dim=1)
            suffix_c[:, :-1, :, :] = bwd_tok[:, 1:, :, :].flip(1).cumsum(dim=1).flip(1)
        c_count = prefix_c + suffix_c  # (B, T, M, 256)
        c_present = 1.0 - torch.exp(-2.0 * c_count)
        c_freq = c_count / (counts.unsqueeze(-1) + 1e-6)

        ctx = torch.cat(
            (q_left, q_right, count_frac, count_log), dim=-1
        )  # (B, T, 4M+2)
        seq_ids = (
            torch.arange(batch_size, device=device)
            .unsqueeze(1)
            .expand(batch_size, max_len)
        )

        return CausalPredictorFeatures(
            ctx=ctx[valid_mask],
            c_present=c_present[valid_mask],
            c_freq=c_freq[valid_mask],
            targets=safe_ids[valid_mask],
            seq_indices=seq_ids[valid_mask],
        )

    def predict_from_features(self, features: CausalPredictorFeatures) -> torch.Tensor:
        """Compute `(N_valid, 256)` byte logits from extracted `CausalPredictorFeatures`."""
        hidden = F.silu(self.ctx_proj(features.ctx))
        logits_global = self.global_head(hidden)
        w_in_ctx = self.in_context_head(hidden)
        w_present, w_freq = w_in_ctx.chunk(2, dim=-1)
        logits_in_ctx = torch.bmm(w_present.unsqueeze(1), features.c_present).squeeze(
            1
        ) + torch.bmm(w_freq.unsqueeze(1), features.c_freq).squeeze(1)
        return logits_global + logits_in_ctx

    def forward(
        self,
        input_ids: torch.Tensor,
        fwd_leaf_probs: torch.Tensor,
        bwd_leaf_probs: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(logits, targets, seq_indices)` across all valid token positions."""
        features = self.extract_valid_features(
            input_ids, fwd_leaf_probs, bwd_leaf_probs, lengths
        )
        logits = self.predict_from_features(features)
        return logits, features.targets, features.seq_indices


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


def _extract_features_chunked(
    predictor: DualCausalCrossPredictor,
    batch: SequenceBatch,
    fwd_probs: torch.Tensor,
    bwd_probs: torch.Tensor,
    *,
    chunk_size: int = 128,
) -> CausalPredictorFeatures:
    """Extract features in sequence chunks to bound peak memory on large batches."""
    num_seq = int(batch.input_ids.size(0))
    ctx_list: list[torch.Tensor] = []
    present_list: list[torch.Tensor] = []
    freq_list: list[torch.Tensor] = []
    target_list: list[torch.Tensor] = []
    seq_idx_list: list[torch.Tensor] = []

    for start in range(0, num_seq, chunk_size):
        end = min(start + chunk_size, num_seq)
        feats = predictor.extract_valid_features(
            batch.input_ids[start:end],
            fwd_probs[start:end],
            bwd_probs[start:end],
            batch.lengths[start:end],
        )
        ctx_list.append(feats.ctx)
        present_list.append(feats.c_present)
        freq_list.append(feats.c_freq)
        target_list.append(feats.targets)
        seq_idx_list.append(feats.seq_indices + start)

    return CausalPredictorFeatures(
        ctx=torch.cat(ctx_list, dim=0),
        c_present=torch.cat(present_list, dim=0),
        c_freq=torch.cat(freq_list, dim=0),
        targets=torch.cat(target_list, dim=0),
        seq_indices=torch.cat(seq_idx_list, dim=0),
    )


def fit_predictor_on_fixed_leaves(
    train_batch: SequenceBatch,
    train_fwd_probs: torch.Tensor,
    train_bwd_probs: torch.Tensor,
    val_batch: SequenceBatch,
    val_fwd_probs: torch.Tensor,
    val_bwd_probs: torch.Tensor,
    *,
    num_leaves: int,
    hidden_dim: int = 32,
    steps: int = 200,
    token_batch_size: int = 4096,
    lr: float = 2e-2,
    weight_decay: float = 1e-3,
    seed: int = 0,
) -> tuple[DualCausalCrossPredictor, PredictorEvalResult]:
    """Fit a fresh `DualCausalCrossPredictor` on fixed `(fwd, bwd)` leaves and evaluate held-out bits."""
    torch.manual_seed(seed)
    device = train_batch.input_ids.device
    predictor = DualCausalCrossPredictor(
        num_leaves=num_leaves, hidden_dim=hidden_dim
    ).to(device)
    optimizer = torch.optim.AdamW(
        predictor.parameters(), lr=lr, weight_decay=weight_decay
    )

    with torch.no_grad():
        train_feats = _extract_features_chunked(
            predictor, train_batch, train_fwd_probs, train_bwd_probs
        )
        val_feats = _extract_features_chunked(
            predictor, val_batch, val_fwd_probs, val_bwd_probs
        )

    n_train_tokens = int(train_feats.targets.size(0))
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)

    predictor.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        if n_train_tokens <= token_batch_size:
            sub_feats = train_feats
        else:
            idx = torch.randint(
                0, n_train_tokens, (token_batch_size,), generator=gen
            ).to(device)
            sub_feats = CausalPredictorFeatures(
                ctx=train_feats.ctx[idx],
                c_present=train_feats.c_present[idx],
                c_freq=train_feats.c_freq[idx],
                targets=train_feats.targets[idx],
                seq_indices=train_feats.seq_indices[idx],
            )
        logits = predictor.predict_from_features(sub_feats)
        loss = nll_bits(logits, sub_feats.targets).mean()
        loss.backward()
        optimizer.step()

    predictor.eval()
    num_val_seq = int(val_batch.input_ids.size(0))
    with torch.no_grad():
        val_token_bits_parts: list[torch.Tensor] = []
        n_val_tokens = int(val_feats.targets.size(0))
        for start in range(0, n_val_tokens, token_batch_size):
            end = min(start + token_batch_size, n_val_tokens)
            sub = CausalPredictorFeatures(
                ctx=val_feats.ctx[start:end],
                c_present=val_feats.c_present[start:end],
                c_freq=val_feats.c_freq[start:end],
                targets=val_feats.targets[start:end],
                seq_indices=val_feats.seq_indices[start:end],
            )
            val_token_bits_parts.append(
                nll_bits(predictor.predict_from_features(sub), sub.targets)
            )
        val_token_bits = torch.cat(val_token_bits_parts, dim=0)
        seq_bits = (
            per_sequence_mean_bits(val_token_bits, val_feats.seq_indices, num_val_seq)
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
