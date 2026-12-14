"""Greedy top-down binary MDL tree with two-way causal (`fwd` + `bwd`) splitters.

Each tree node splits leaf `L` into `(L, new_leaf)` using two strictly causal
RoPE Transformers (`DualCausalSplitter`):
  - `fwd_net` (left-to-right): `logits_fwd[j]` sees only `input_ids[0..j]` and
    `parent_fwd_probs[0..j]`.
  - `bwd_net` (right-to-left): `logits_bwd[j]` sees only `input_ids[j..L-1]` and
    `parent_bwd_probs[j..L-1]`.

Because the two causal streams stay strictly separated across every tree depth
and no `[MASK]` token exists:
  1. Predicting `x_t` from `fwd` (`< t`) and `bwd` (`> t`) can never leak `x_t`
     (`0.0` expected held-out bit gain on pure white noise).
  2. Train and evaluation inputs are identical unmasked sequences, eliminating
     any `[MASK]`-pointer shortcut.
  3. Sharing leaf slot indices `m` inside `DualCausalCrossPredictor` forces
     `fwd` and `bwd` to align on the same semantic groups.
"""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from experiments.structure_discovery.datasets import StructureExample
from experiments.structure_discovery.metrics import (
    adjusted_rand_index,
    format_cluster_table,
    leaf_purity,
    v_measure,
    within_group_ranks,
)
from experiments.structure_discovery.predictor import (
    DualCausalCrossPredictor,
    PredictorEvalResult,
    SequenceBatch,
    collate_examples,
    fit_predictor_on_fixed_leaves,
    nll_bits,
)
from yessir.blocks import RMSNorm, SwiGLUFeedForward, apply_rope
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
    valid = pos.unsqueeze(0) < lengths.unsqueeze(1)  # (B, T)
    q_pos = pos[:, None]
    k_pos = pos[None, :]
    order = (k_pos >= q_pos) if reverse else (k_pos <= q_pos)
    diag = k_pos == q_pos
    mask = (
        order.unsqueeze(0) & valid.unsqueeze(2) & valid.unsqueeze(1)
    ) | diag.unsqueeze(0)
    return mask.unsqueeze(1)


class _CausalRoPEBlock(nn.Module):
    """Pre-LN Transformer block with 1D RoPE and SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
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
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        )
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class _SingleDirectionCausalNet(nn.Module):
    """Lightweight causal RoPE Transformer running either forward or backward."""

    def __init__(
        self,
        num_parent_leaves: int,
        *,
        reverse: bool,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 176,
    ) -> None:
        super().__init__()
        self.reverse = reverse
        self.token_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.leaf_proj = nn.Linear(num_parent_leaves, d_model, bias=False)
        self.layers = nn.ModuleList(
            [_CausalRoPEBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.out_norm = RMSNorm(d_model)
        self.out_head = nn.Linear(d_model, 1, bias=True)
        self._reset_parameters()

    @torch.no_grad()
    def _reset_parameters(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.5)
        nn.init.normal_(self.leaf_proj.weight, mean=0.0, std=0.2)
        scale = 1.0 / math.sqrt(2 * len(self.layers))
        for block in self.layers:
            assert isinstance(block, _CausalRoPEBlock)
            for proj in (block.q_proj, block.k_proj, block.v_proj, block.out_proj):
                nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            for proj in (block.ffn.gate_proj, block.ffn.up_proj, block.ffn.down_proj):
                nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            block.out_proj.weight.mul_(scale)
            block.ffn.down_proj.weight.mul_(scale)
        nn.init.normal_(self.out_head.weight, mean=0.0, std=0.2)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        parent_leaf_probs: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        _, max_len = input_ids.shape
        device = input_ids.device
        attn_mask = _build_directional_causal_mask(
            lengths, max_len, reverse=self.reverse
        )
        base_pos = torch.arange(max_len, device=device).unsqueeze(0)
        if self.reverse:
            # 0 at the last valid token (lengths[b] - 1), increasing leftward.
            positions = (lengths.unsqueeze(1) - 1 - base_pos).clamp(min=0)
        else:
            positions = base_pos

        x = self.token_emb(input_ids.clamp(0, VOCAB_SIZE - 1)) + self.leaf_proj(
            parent_leaf_probs
        )
        for block in self.layers:
            assert isinstance(block, _CausalRoPEBlock)
            x = block(x, attn_mask=attn_mask, positions=positions)
        return self.out_head(self.out_norm(x)).squeeze(-1)


class DualCausalSplitter(nn.Module):
    """Pair of independent forward (`<= j`) and backward (`>= j`) causal splitters."""

    def __init__(
        self,
        num_parent_leaves: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 176,
    ) -> None:
        super().__init__()
        if num_parent_leaves < 1:
            raise ValueError(f"num_parent_leaves must be >= 1, got {num_parent_leaves}")
        self.num_parent_leaves = num_parent_leaves
        self.fwd_net = _SingleDirectionCausalNet(
            num_parent_leaves,
            reverse=False,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
        )
        self.bwd_net = _SingleDirectionCausalNet(
            num_parent_leaves,
            reverse=True,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        parent_fwd_probs: torch.Tensor,
        parent_bwd_probs: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits_fwd, logits_bwd)`, each of shape `(B, T)`."""
        logits_fwd = self.fwd_net(input_ids, parent_fwd_probs, lengths)
        logits_bwd = self.bwd_net(input_ids, parent_bwd_probs, lengths)
        return logits_fwd, logits_bwd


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
    z_score: float
    left_fraction: float
    right_fraction: float
    fwd_bwd_agreement: float
    accepted: bool
    reason: str
    splitter: DualCausalSplitter | None = None


@dataclass(frozen=True)
class TreeGrowthConfig:
    """Hyperparameters for growing a top-down two-way causal MDL structure tree."""

    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 176
    predictor_hidden_dim: int = 32
    split_steps: int = 300
    batch_size: int = 64
    split_lr: float = 3e-3
    predictor_eval_steps: int = 200
    predictor_eval_lr: float = 2e-2
    weight_decay: float = 1e-3
    tau_start: float = 1.0
    tau_end: float = 0.25
    min_z_score: float = 3.0
    min_child_fraction: float = 0.01
    min_leaf_tokens: int = 25
    max_depth: int = 6
    max_leaves: int = 16
    seed: int = 0


class MDLStructureTree:
    """Frozen hierarchy of accepted two-way causal splitters mapping sequences to leaves."""

    def __init__(self) -> None:
        self.num_leaves: int = 1
        self.leaf_depths: dict[int, int] = {0: 0}
        self.accepted_splits: list[SplitRecord] = []
        self.history: list[SplitRecord] = []
        self.root_bits: float = float("nan")
        self.final_bits: float = float("nan")

    def assign_dual_leaf_probs(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
        *,
        hard: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replay all accepted splits to produce strictly separated `(fwd_probs, bwd_probs)`."""
        _, max_len = input_ids.shape
        device = input_ids.device
        valid = (
            torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        ).to(dtype=torch.float32)
        fwd_probs = valid.unsqueeze(-1)
        bwd_probs = valid.unsqueeze(-1)

        for record in self.accepted_splits:
            assert record.splitter is not None
            record.splitter.eval()
            logits_fwd, logits_bwd = record.splitter(
                input_ids, fwd_probs, bwd_probs, lengths
            )
            fwd_probs = apply_binary_split(
                fwd_probs,
                logits_fwd,
                split_leaf=record.parent_leaf,
                lengths=lengths,
                hard=hard,
            )
            bwd_probs = apply_binary_split(
                bwd_probs,
                logits_bwd,
                split_leaf=record.parent_leaf,
                lengths=lengths,
                hard=hard,
            )
        return fwd_probs, bwd_probs

    @torch.no_grad()
    def predict_leaf_ids(
        self,
        examples: Sequence[StructureExample],
        *,
        device: torch.device | str = "cpu",
        mode: str = "combined",
    ) -> list[tuple[int, ...]]:
        """Assign hard integer leaf ids (`combined`, `fwd`, or `bwd`) to every token."""
        if not examples:
            return []
        if mode not in ("combined", "fwd", "bwd"):
            raise ValueError(f"mode must be 'combined', 'fwd', or 'bwd', got {mode!r}")

        batch = collate_examples(examples).to(device)
        if mode in ("fwd", "bwd"):
            fwd_probs, bwd_probs = self.assign_dual_leaf_probs(
                batch.input_ids, batch.lengths, hard=True
            )
            chosen = (fwd_probs if mode == "fwd" else bwd_probs).argmax(dim=-1).cpu()
        else:
            # Combine both causal directions at each split node via summed logits
            # (`logits_fwd + logits_bwd`) so each token uses full left + right context.
            valid = batch.valid_mask.to(dtype=torch.float32)
            fwd_probs = valid.unsqueeze(-1)
            bwd_probs = valid.unsqueeze(-1)
            comb_probs = valid.unsqueeze(-1)
            for record in self.accepted_splits:
                assert record.splitter is not None
                record.splitter.eval()
                logits_fwd, logits_bwd = record.splitter(
                    batch.input_ids, fwd_probs, bwd_probs, batch.lengths
                )
                fwd_probs = apply_binary_split(
                    fwd_probs,
                    logits_fwd,
                    split_leaf=record.parent_leaf,
                    lengths=batch.lengths,
                    hard=True,
                )
                bwd_probs = apply_binary_split(
                    bwd_probs,
                    logits_bwd,
                    split_leaf=record.parent_leaf,
                    lengths=batch.lengths,
                    hard=True,
                )
                comb_probs = apply_binary_split(
                    comb_probs,
                    logits_fwd + logits_bwd,
                    split_leaf=record.parent_leaf,
                    lengths=batch.lengths,
                    hard=True,
                )
            chosen = comb_probs.argmax(dim=-1).cpu()

        return [
            tuple(int(chosen[b, j].item()) for j in range(len(ex.tokens)))
            for b, ex in enumerate(examples)
        ]


def _train_candidate_splitter(
    tree: MDLStructureTree,
    split_leaf: int,
    train_examples: Sequence[StructureExample],
    *,
    config: TreeGrowthConfig,
    device: torch.device,
    seed: int,
) -> DualCausalSplitter:
    """Jointly train a candidate `DualCausalSplitter` + `DualCausalCrossPredictor`."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    num_parent = tree.num_leaves
    splitter = DualCausalSplitter(
        num_parent_leaves=num_parent,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
    ).to(device)
    predictor = DualCausalCrossPredictor(
        num_leaves=num_parent + 1,
        hidden_dim=config.predictor_hidden_dim,
    ).to(device)

    params = list(splitter.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.AdamW(
        params, lr=config.split_lr, weight_decay=config.weight_decay
    )

    n_train = len(train_examples)
    batch_size = min(config.batch_size, n_train)

    splitter.train()
    predictor.train()
    for step in range(config.split_steps):
        frac = step / max(config.split_steps - 1, 1)
        tau = config.tau_start * ((config.tau_end / config.tau_start) ** frac)

        mini_examples = [
            train_examples[rng.randrange(n_train)] for _ in range(batch_size)
        ]
        batch = collate_examples(mini_examples).to(device)

        with torch.no_grad():
            parent_fwd, parent_bwd = tree.assign_dual_leaf_probs(
                batch.input_ids, batch.lengths, hard=True
            )

        optimizer.zero_grad(set_to_none=True)
        logits_fwd, logits_bwd = splitter(
            batch.input_ids, parent_fwd, parent_bwd, batch.lengths
        )
        child_fwd = apply_binary_split(
            parent_fwd,
            logits_fwd,
            split_leaf=split_leaf,
            lengths=batch.lengths,
            hard=False,
            tau=tau,
        )
        child_bwd = apply_binary_split(
            parent_bwd,
            logits_bwd,
            split_leaf=split_leaf,
            lengths=batch.lengths,
            hard=False,
            tau=tau,
        )
        byte_logits, targets, _ = predictor(
            batch.input_ids, child_fwd, child_bwd, batch.lengths
        )
        loss = nll_bits(byte_logits, targets).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()

    splitter.eval()
    return splitter


def _evaluate_hard_tree(
    train_batch: SequenceBatch,
    val_batch: SequenceBatch,
    train_fwd: torch.Tensor,
    train_bwd: torch.Tensor,
    val_fwd: torch.Tensor,
    val_bwd: torch.Tensor,
    *,
    num_leaves: int,
    config: TreeGrowthConfig,
    seed: int,
) -> PredictorEvalResult:
    _, result = fit_predictor_on_fixed_leaves(
        train_batch,
        train_fwd,
        train_bwd,
        val_batch,
        val_fwd,
        val_bwd,
        num_leaves=num_leaves,
        hidden_dim=config.predictor_hidden_dim,
        steps=config.predictor_eval_steps,
        lr=config.predictor_eval_lr,
        weight_decay=config.weight_decay,
        seed=seed,
    )
    return result


def grow_mdl_tree(
    train_examples: Sequence[StructureExample],
    val_examples: Sequence[StructureExample],
    *,
    config: TreeGrowthConfig | None = None,
    device: torch.device | str = "cpu",
    verbose: bool = False,
) -> MDLStructureTree:
    """Grow a greedy top-down two-way causal MDL structure tree on unlabelled examples."""
    cfg = config if config is not None else TreeGrowthConfig()
    dev = torch.device(device)
    tree = MDLStructureTree()

    train_batch = collate_examples(train_examples).to(dev)
    val_batch = collate_examples(val_examples).to(dev)

    with torch.no_grad():
        curr_tr_fwd, curr_tr_bwd = tree.assign_dual_leaf_probs(
            train_batch.input_ids, train_batch.lengths, hard=True
        )
        curr_va_fwd, curr_va_bwd = tree.assign_dual_leaf_probs(
            val_batch.input_ids, val_batch.lengths, hard=True
        )

    curr_eval = _evaluate_hard_tree(
        train_batch,
        val_batch,
        curr_tr_fwd,
        curr_tr_bwd,
        curr_va_fwd,
        curr_va_bwd,
        num_leaves=1,
        config=cfg,
        seed=cfg.seed,
    )
    tree.root_bits = curr_eval.mean_bits
    tree.final_bits = curr_eval.mean_bits

    if verbose:
        print(
            f"[root] M=1 | val_bits={curr_eval.mean_bits:.4f} +/- {curr_eval.stderr_bits:.4f}"
        )

    val_valid_mask = val_batch.valid_mask
    val_valid_tokens = float(val_valid_mask.sum().item())
    queue: deque[int] = deque([0])
    attempt_idx = 0

    while queue and tree.num_leaves < cfg.max_leaves:
        leaf = queue.popleft()
        depth = tree.leaf_depths[leaf]
        if depth >= cfg.max_depth:
            continue

        leaf_val_count = 0.5 * float(
            curr_va_fwd[:, :, leaf].sum().item() + curr_va_bwd[:, :, leaf].sum().item()
        )
        if leaf_val_count < 2 * cfg.min_leaf_tokens:
            continue

        attempt_idx += 1
        split_seed = cfg.seed + 100 * attempt_idx
        splitter = _train_candidate_splitter(
            tree,
            leaf,
            train_examples,
            config=cfg,
            device=dev,
            seed=split_seed,
        )

        with torch.no_grad():
            tr_lf, tr_lb = splitter(
                train_batch.input_ids, curr_tr_fwd, curr_tr_bwd, train_batch.lengths
            )
            va_lf, va_lb = splitter(
                val_batch.input_ids, curr_va_fwd, curr_va_bwd, val_batch.lengths
            )
            cand_tr_fwd = apply_binary_split(
                curr_tr_fwd,
                tr_lf,
                split_leaf=leaf,
                lengths=train_batch.lengths,
                hard=True,
            )
            cand_tr_bwd = apply_binary_split(
                curr_tr_bwd,
                tr_lb,
                split_leaf=leaf,
                lengths=train_batch.lengths,
                hard=True,
            )
            cand_va_fwd = apply_binary_split(
                curr_va_fwd,
                va_lf,
                split_leaf=leaf,
                lengths=val_batch.lengths,
                hard=True,
            )
            cand_va_bwd = apply_binary_split(
                curr_va_bwd,
                va_lb,
                split_leaf=leaf,
                lengths=val_batch.lengths,
                hard=True,
            )

        right_leaf = tree.num_leaves
        left_count = 0.5 * float(
            cand_va_fwd[:, :, leaf].sum().item() + cand_va_bwd[:, :, leaf].sum().item()
        )
        right_count = 0.5 * float(
            cand_va_fwd[:, :, right_leaf].sum().item()
            + cand_va_bwd[:, :, right_leaf].sum().item()
        )
        left_frac = left_count / max(val_valid_tokens, 1.0)
        right_frac = right_count / max(val_valid_tokens, 1.0)

        fwd_ids = cand_va_fwd.argmax(dim=-1)[val_valid_mask]
        bwd_ids = cand_va_bwd.argmax(dim=-1)[val_valid_mask]
        agreement = float((fwd_ids == bwd_ids).float().mean().item())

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
                z_score=0.0,
                left_fraction=left_frac,
                right_fraction=right_frac,
                fwd_bwd_agreement=agreement,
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

        cand_eval = _evaluate_hard_tree(
            train_batch,
            val_batch,
            cand_tr_fwd,
            cand_tr_bwd,
            cand_va_fwd,
            cand_va_bwd,
            num_leaves=tree.num_leaves + 1,
            config=cfg,
            seed=split_seed,
        )

        paired_diff = curr_eval.per_sequence_bits - cand_eval.per_sequence_bits
        gain_bits = float(paired_diff.mean().item())
        paired_se = (
            float(paired_diff.std(unbiased=True).item() / math.sqrt(len(paired_diff)))
            if len(paired_diff) > 1
            else 0.0
        )
        z_score = gain_bits / paired_se if paired_se > 0.0 else 0.0
        accepted = gain_bits > 0.0 and z_score >= cfg.min_z_score
        reason = "accepted" if accepted else f"z={z_score:.2f}<{cfg.min_z_score:.1f}"

        record = SplitRecord(
            parent_leaf=leaf,
            left_leaf=leaf,
            right_leaf=right_leaf,
            depth=depth + 1,
            parent_bits=curr_eval.mean_bits,
            child_bits=cand_eval.mean_bits,
            gain_bits=gain_bits,
            z_score=z_score,
            left_fraction=left_frac,
            right_fraction=right_frac,
            fwd_bwd_agreement=agreement,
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
                f"(gain={gain_bits:+.4f}, z={z_score:+.2f}, L={left_frac:.1%}, R={right_frac:.1%}, "
                f"fwd/bwd={agreement:.1%})"
            )

        if accepted:
            tree.accepted_splits.append(record)
            tree.num_leaves += 1
            tree.leaf_depths[leaf] = depth + 1
            tree.leaf_depths[right_leaf] = depth + 1
            curr_tr_fwd = cand_tr_fwd
            curr_tr_bwd = cand_tr_bwd
            curr_va_fwd = cand_va_fwd
            curr_va_bwd = cand_va_bwd
            curr_eval = cand_eval
            tree.final_bits = curr_eval.mean_bits
            queue.append(leaf)
            queue.append(right_leaf)

    return tree


def format_tree_report(
    tree: MDLStructureTree,
    eval_examples: Sequence[StructureExample],
    *,
    device: torch.device | str = "cpu",
) -> str:
    """Evaluate a grown `MDLStructureTree` post-hoc on examples and format a summary."""
    pred_comb = tree.predict_leaf_ids(eval_examples, device=device, mode="combined")
    pred_fwd = tree.predict_leaf_ids(eval_examples, device=device, mode="fwd")
    pred_bwd = tree.predict_leaf_ids(eval_examples, device=device, mode="bwd")

    flat_true = [g for ex in eval_examples for g in ex.group_labels]
    flat_comb = [p for seq in pred_comb for p in seq]
    flat_fwd = [p for seq in pred_fwd for p in seq]
    flat_bwd = [p for seq in pred_bwd for p in seq]
    true_names = eval_examples[0].group_names

    ari = adjusted_rand_index(flat_true, flat_comb)
    ari_fwd = adjusted_rand_index(flat_true, flat_fwd)
    ari_bwd = adjusted_rand_index(flat_true, flat_bwd)
    agreement = sum(1 for f, b in zip(flat_fwd, flat_bwd, strict=True) if f == b) / len(
        flat_true
    )
    hom, comp, v = v_measure(flat_true, flat_comb)
    purity = leaf_purity(flat_true, flat_comb)

    lines = [
        (
            f"Leaves: {tree.num_leaves} | bits: {tree.root_bits:.4f} -> {tree.final_bits:.4f} "
            f"(total gain: {tree.root_bits - tree.final_bits:+.4f} bits)"
        ),
        (
            f"Post-hoc eval: ARI={ari:.4f} (fwd={ari_fwd:.4f}, bwd={ari_bwd:.4f}, "
            f"agree={agreement:.1%}) | V={v:.4f} (hom={hom:.4f}, comp={comp:.4f}) | purity={purity:.1%}"
        ),
        format_cluster_table(flat_true, flat_comb, true_names),
    ]

    sample_ex = eval_examples[0]
    sample_pred = pred_comb[0]
    sample_ranks = within_group_ranks(sample_pred)
    preview = " ".join(
        f"{tok:02x}:L{leaf}#{rank}"
        for tok, leaf, rank in zip(
            sample_ex.tokens[:24], sample_pred[:24], sample_ranks[:24], strict=True
        )
    )
    if len(sample_ex.tokens) > 24:
        preview += " ..."
    lines.append(f"Sample (hex:Leaf#rank): {preview}")
    return "\n".join(lines)
