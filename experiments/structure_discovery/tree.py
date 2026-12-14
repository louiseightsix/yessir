"""Greedy top-down binary MDL tree for unsupervised structure discovery.

Starts from a single root leaf (`M = 1`) and recursively tests binary splits of
each active leaf using a lightweight 2-layer bidirectional RoPE Transformer
(`BinarySplitter`) paired with `BottleneckedCrossPredictor`:

1. Jointly train `(BinarySplitter, BottleneckedCrossPredictor)` with annealed
   soft sigmoid gating (`tau: 1.0 -> 0.25`) on fresh masked views of the
   training sequences.
2. Freeze the splitter, apply hard (`0 / 1`) leaf routing on training and
   held-out validation splits, and refit a fresh `BottleneckedCrossPredictor`
   so parent (`M` leaves) and candidate (`M + 1` leaves) are scored identically.
3. Accept the split iff both children are non-degenerate and paired per-example
   held-out compression strictly improves (`z_score >= min_z_score`).
4. Recurse on the two new children; stop when every leaf rejects splitting.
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
    BottleneckedCrossPredictor,
    MaskedBatch,
    PredictorEvalResult,
    collate_masked_examples,
    fit_predictor_on_fixed_leaves,
    nll_bits,
)
from yessir.blocks import RMSNorm, SwiGLUFeedForward, apply_rope
from yessir.special_tokens import SpecialToken
from yessir.vocab import VOCAB_SIZE


def _build_bidirectional_padding_mask(
    lengths: torch.Tensor, max_len: int
) -> torch.Tensor:
    """Build `(B, 1, T, T)` bool mask where valid queries attend to all valid keys and PAD attends to itself."""
    device = lengths.device
    valid = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    diag = torch.eye(max_len, dtype=torch.bool, device=device).unsqueeze(0)
    # Valid rows attend to all valid keys; PAD rows attend only to their diagonal to stay finite.
    mask = (valid.unsqueeze(2) & valid.unsqueeze(1)) | diag
    return mask.unsqueeze(1)


class _BidirectionalRoPEBlock(nn.Module):
    """Pre-LN bidirectional Transformer block with 1D RoPE and SwiGLU FFN."""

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


class BinarySplitter(nn.Module):
    """Lightweight bidirectional RoPE Transformer predicting a per-token binary split logit."""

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
        self.d_model = d_model

        self.token_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.leaf_proj = nn.Linear(num_parent_leaves, d_model, bias=False)
        self.layers = nn.ModuleList(
            [_BidirectionalRoPEBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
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
            assert isinstance(block, _BidirectionalRoPEBlock)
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
        """Return `(B, T)` binary split logits for each sequence position."""
        _, max_len = input_ids.shape
        device = input_ids.device
        attn_mask = _build_bidirectional_padding_mask(lengths, max_len)
        positions = torch.arange(max_len, device=device).unsqueeze(0)

        x = self.token_emb(input_ids.clamp(0, VOCAB_SIZE - 1)) + self.leaf_proj(
            parent_leaf_probs
        )
        for block in self.layers:
            assert isinstance(block, _BidirectionalRoPEBlock)
            x = block(x, attn_mask=attn_mask, positions=positions)
        return self.out_head(self.out_norm(x)).squeeze(-1)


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

    if hard:
        gate = (logits >= 0.0).to(dtype=parent_leaf_probs.dtype)
    else:
        gate = torch.sigmoid(logits / tau)

    parent_mass = parent_leaf_probs[:, :, split_leaf]
    left_mass = parent_mass * gate
    right_mass = parent_mass * (1.0 - gate)

    out = torch.empty(
        (batch_size, max_len, num_parent + 1),
        device=parent_leaf_probs.device,
        dtype=parent_leaf_probs.dtype,
    )
    out[:, :, :num_parent] = parent_leaf_probs
    out[:, :, split_leaf] = left_mass
    out[:, :, num_parent] = right_mass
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
    accepted: bool
    reason: str
    splitter: BinarySplitter | None = None


@dataclass(frozen=True)
class TreeGrowthConfig:
    """Hyperparameters for growing a top-down binary MDL structure tree."""

    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 176
    predictor_hidden_dim: int = 32
    split_steps: int = 300
    batch_size: int = 128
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
    """Frozen hierarchy of accepted binary splitters mapping raw sequences to leaf ids."""

    def __init__(self) -> None:
        self.num_leaves: int = 1
        self.leaf_depths: dict[int, int] = {0: 0}
        self.accepted_splits: list[SplitRecord] = []
        self.history: list[SplitRecord] = []
        self.root_bits: float = float("nan")
        self.final_bits: float = float("nan")

    def assign_leaf_probs(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
        *,
        hard: bool = True,
    ) -> torch.Tensor:
        """Replay all accepted splits to produce `(B, T, num_leaves)` leaf probabilities."""
        _, max_len = input_ids.shape
        device = input_ids.device
        valid = (
            torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        ).to(dtype=torch.float32)
        probs = valid.unsqueeze(-1)  # (B, T, 1)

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

    @torch.no_grad()
    def predict_leaf_ids(
        self,
        examples: Sequence[StructureExample],
        *,
        device: torch.device | str = "cpu",
    ) -> list[tuple[int, ...]]:
        """Assign hard integer leaf ids to every token of unmasked `examples`."""
        if not examples:
            return []
        max_len = max(len(ex.tokens) for ex in examples)
        pad_id = int(SpecialToken.PAD)
        input_ids = torch.full((len(examples), max_len), pad_id, dtype=torch.long)
        lengths = torch.empty(len(examples), dtype=torch.long)
        for b, ex in enumerate(examples):
            seq_len = len(ex.tokens)
            input_ids[b, :seq_len] = torch.tensor(ex.tokens, dtype=torch.long)
            lengths[b] = seq_len

        input_ids = input_ids.to(device)
        lengths = lengths.to(device)
        probs = self.assign_leaf_probs(input_ids, lengths, hard=True)
        leaf_ids = probs.argmax(dim=-1).cpu()
        return [
            tuple(int(leaf_ids[b, j].item()) for j in range(len(ex.tokens)))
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
) -> BinarySplitter:
    """Jointly train a candidate `BinarySplitter` + `BottleneckedCrossPredictor` for `split_leaf`."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    num_parent = tree.num_leaves
    splitter = BinarySplitter(
        num_parent_leaves=num_parent,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
    ).to(device)
    predictor = BottleneckedCrossPredictor(
        num_leaves=num_parent + 1,
        hidden_dim=config.predictor_hidden_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(splitter.parameters()) + list(predictor.parameters()),
        lr=config.split_lr,
        weight_decay=config.weight_decay,
    )

    n_train = len(train_examples)
    batch_size = min(config.batch_size, n_train)

    splitter.train()
    predictor.train()
    for step in range(config.split_steps):
        frac = step / max(config.split_steps - 1, 1)
        tau = config.tau_start * ((config.tau_end / config.tau_start) ** frac)

        indices = [rng.randrange(n_train) for _ in range(batch_size)]
        mini_examples = [train_examples[i] for i in indices]
        batch = collate_masked_examples(mini_examples, rng=rng).to(device)

        with torch.no_grad():
            parent_probs = tree.assign_leaf_probs(
                batch.masked_input_ids, batch.lengths, hard=True
            )

        optimizer.zero_grad(set_to_none=True)
        logits = splitter(batch.masked_input_ids, parent_probs, batch.lengths)
        child_probs = apply_binary_split(
            parent_probs,
            logits,
            split_leaf=split_leaf,
            lengths=batch.lengths,
            hard=False,
            tau=tau,
        )
        byte_logits = predictor(
            batch.masked_input_ids, child_probs, batch.target_pos, batch.lengths
        )
        loss = nll_bits(byte_logits, batch.target_tokens).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(splitter.parameters()) + list(predictor.parameters()), max_norm=1.0
        )
        optimizer.step()

    splitter.eval()
    return splitter


def _evaluate_hard_tree(
    train_eval_batch: MaskedBatch,
    val_batch: MaskedBatch,
    train_leaf_probs: torch.Tensor,
    val_leaf_probs: torch.Tensor,
    *,
    num_leaves: int,
    config: TreeGrowthConfig,
    seed: int,
) -> PredictorEvalResult:
    _, result = fit_predictor_on_fixed_leaves(
        train_eval_batch,
        train_leaf_probs,
        val_batch,
        val_leaf_probs,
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
    """Grow a greedy top-down binary MDL structure tree on unlabelled examples."""
    cfg = config if config is not None else TreeGrowthConfig()
    dev = torch.device(device)
    tree = MDLStructureTree()

    # Fixed masked batches for exact apples-to-apples hard-leaf evaluation.
    train_eval_batch = collate_masked_examples(
        train_examples, rng=random.Random(cfg.seed + 10_000)
    ).to(dev)
    val_batch = collate_masked_examples(
        val_examples, rng=random.Random(cfg.seed + 20_000)
    ).to(dev)

    with torch.no_grad():
        curr_train_probs = tree.assign_leaf_probs(
            train_eval_batch.masked_input_ids, train_eval_batch.lengths, hard=True
        )
        curr_val_probs = tree.assign_leaf_probs(
            val_batch.masked_input_ids, val_batch.lengths, hard=True
        )

    curr_eval = _evaluate_hard_tree(
        train_eval_batch,
        val_batch,
        curr_train_probs,
        curr_val_probs,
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

    val_valid_tokens = float(val_batch.lengths.sum().item())
    queue: deque[int] = deque([0])
    attempt_idx = 0

    while queue and tree.num_leaves < cfg.max_leaves:
        leaf = queue.popleft()
        depth = tree.leaf_depths[leaf]
        if depth >= cfg.max_depth:
            continue

        # Skip leaves with too few visible tokens on validation.
        leaf_val_count = float(curr_val_probs[:, :, leaf].sum().item())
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
            tr_logits = splitter(
                train_eval_batch.masked_input_ids,
                curr_train_probs,
                train_eval_batch.lengths,
            )
            va_logits = splitter(
                val_batch.masked_input_ids,
                curr_val_probs,
                val_batch.lengths,
            )
            cand_train_probs = apply_binary_split(
                curr_train_probs,
                tr_logits,
                split_leaf=leaf,
                lengths=train_eval_batch.lengths,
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

        cand_eval = _evaluate_hard_tree(
            train_eval_batch,
            val_batch,
            cand_train_probs,
            cand_val_probs,
            num_leaves=tree.num_leaves + 1,
            config=cfg,
            seed=split_seed,
        )

        paired_diff = curr_eval.per_example_bits - cand_eval.per_example_bits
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
                f"(gain={gain_bits:+.4f}, z={z_score:+.2f}, L={left_frac:.1%}, R={right_frac:.1%})"
            )

        if accepted:
            tree.accepted_splits.append(record)
            tree.num_leaves += 1
            tree.leaf_depths[leaf] = depth + 1
            tree.leaf_depths[right_leaf] = depth + 1
            curr_train_probs = cand_train_probs
            curr_val_probs = cand_val_probs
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
    """Evaluate a grown `MDLStructureTree` post-hoc on unmasked examples and format a summary."""
    pred_seqs = tree.predict_leaf_ids(eval_examples, device=device)
    flat_true = [g for ex in eval_examples for g in ex.group_labels]
    flat_pred = [p for seq in pred_seqs for p in seq]
    true_names = eval_examples[0].group_names

    ari = adjusted_rand_index(flat_true, flat_pred)
    hom, comp, v = v_measure(flat_true, flat_pred)
    purity = leaf_purity(flat_true, flat_pred)

    lines = [
        (
            f"Leaves: {tree.num_leaves} | bits: {tree.root_bits:.4f} -> {tree.final_bits:.4f} "
            f"(total gain: {tree.root_bits - tree.final_bits:+.4f} bits)"
        ),
        f"Post-hoc eval: ARI={ari:.4f} | V={v:.4f} (hom={hom:.4f}, comp={comp:.4f}) | purity={purity:.1%}",
        format_cluster_table(flat_true, flat_pred, true_names),
    ]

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
    lines.append(f"Sample (hex:Leaf#rank): {preview}")
    return "\n".join(lines)
