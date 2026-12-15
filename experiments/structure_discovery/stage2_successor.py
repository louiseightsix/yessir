"""Stage 2 controlled A/B runner bridging a frozen `MDLStructureTree` into `successor`.

Compares four input bridges on the exact `equipped-crawdad` pure `+2` task
(`B = 10`, `offset = 2`, `x_length = 8`, `pool = 10`, `corrupt = 0.9`, 6-layer
`d_model = 512` `SubspaceLMHead` causal `Transformer`):

- `scoped_rope`: frozen structural encoder's canonical `scoped_group_ids` in
  `SubspaceEmbedding` (`token_type_ids`) + `within_group_positions` passed into
  per-layer RoPE (`apply_rope`), making `o_{k-1} -> x_k` a constant `-1` relative
  rotation at every length.
- `scoped_pe`: frozen structural encoder's `(scoped_group_ids, within_group_positions)`
  passed directly into `SubspaceEmbedding` (unsupervised drop-in for `token_type_pe`).
- `tree_residual`: frozen tree's raw concatenated penultimate hidden states
  (`encode_tree_residual`, L2-normalised to norm `1.0`) placed alongside `0..255`
  frozen one-hot bytes with zero adapter and no explicit counting/position encoding.
- `none`: plain `ar NoPE` baseline (`256` one-hot bytes + `256` zero scratchpad).

Training uses random prefixes `[BOS] alphabet [SEP] x [SEP] o_0..o_{k-1}`
(`k ~ Uniform(0..L)`) and takes cross-entropy loss strictly at the final prefix
token `lengths[b] - 1` so `bwd_enc` inside the frozen tree never sees future
outputs (`100%` train/rollout parity).

Example:
    ./yessir.sh uv run python -m experiments.structure_discovery.stage2_successor \\
      --bridge scoped_rope \\
      --tree-ckpt /tmp/successor_prefix_tree.pt
"""

from __future__ import annotations

import argparse
import itertools
import random
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from experiments.structure_discovery.tree import (
    DEFAULT_DELIMITER_MAX_BITS,
    MDLStructureTree,
    load_tree,
)
from experiments.successor.evaluation import EvalMetrics, MetricAccumulator
from experiments.successor.inputs import (
    OffsetSpec,
    OutputCorruptionType,
    corrupt_output_tokens,
    iter_problems,
    parse_alphabet_sizes_csv,
    parse_offsets_spec,
)
from experiments.successor.reference import reference_step
from yessir.alphabet import SymbolSet
from yessir.blocks import TransformerBlock, apply_rope
from yessir.dataset import IGNORE_INDEX
from yessir.heads import HeadType, ParallelClassificationHead, SubspaceLMHead
from yessir.model import Transformer
from yessir.special_tokens import SpecialToken
from yessir.training import (
    autocast_context,
    build_lr_scheduler,
    build_optimizer,
    resolve_device,
    resolve_dtype,
    seed_everything,
)
from yessir.vocab import MAX_TOKEN_TYPES, VOCAB_SIZE


class BridgeMode(StrEnum):
    """How the frozen structural encoder connects to the Stage 2 Transformer backbone."""

    SCOPED_ROPE = "scoped_rope"
    SCOPED_PE = "scoped_pe"
    ORACLE_ROPE = "oracle_rope"
    ORACLE_PE = "oracle_pe"
    TREE_RESIDUAL = "tree_residual"
    NONE = "none"


_TREE_BRIDGES = frozenset(
    {BridgeMode.SCOPED_ROPE, BridgeMode.SCOPED_PE, BridgeMode.TREE_RESIDUAL}
)


class SupervisionMode(StrEnum):
    """Whether training supervises all `L + 1` output positions per sequence or 1 random prefix step."""

    AUTO = "auto"
    SINGLE_PASS = "single_pass"
    PREFIX = "prefix"


class RopeLayerSchedule(StrEnum):
    """Which Transformer layers apply custom within-group RoPE (hybrid RoPE + NoPE)."""

    ALL = "all"  # Every layer (0 .. n_layers - 1)
    EVEN = "even"  # Alternating even layers (0, 2, 4, ...); odd layers are pure NoPE
    FIRST = "first"  # Layer 0 only; Layers 1 .. n_layers - 1 are pure NoPE


class RopeHeadFraction(StrEnum):
    """Which attention heads within a RoPE layer apply custom within-group RoPE."""

    ALL = "all"  # All attention heads rotated
    HALF = "half"  # First half of heads rotated; second half are pure unrotated NoPE


class HeadMode(StrEnum):
    """Output head architecture for the Stage 2 Transformer backbone."""

    SUBSPACE_LM = (
        "subspace_lm"  # Parameter-free RMSNorm + 0..255 slice (+ [EOS] halting)
    )
    CLS = "cls"  # Learned ParallelClassificationHead((256, 2)) matching `novel-mink`


class PositionScope(StrEnum):
    """How `scoped_rope` / `scoped_pe` group tokens and count within-group positions."""

    SCOPED_LEAF = (
        "scoped_leaf"  # Reset per (chunk_id, leaf_id) (handles interleaved leaves)
    )
    CHUNK = "chunk"  # Continuous 0, 1, 2, ... per delimiter-delimited chunk (unifies split chunks)


class AttentionMaskMode(StrEnum):
    """Attention masking inside the Stage 2 Transformer backbone."""

    CAUSAL = "causal"  # Standard strictly causal mask across all tokens
    PREFIX_LM = (
        "prefix_lm"  # Bidirectional across prompt up to final [SEP], causal on outputs
    )


@dataclass(frozen=True)
class Stage2Config:
    """Configuration for the Stage 2 `successor` controlled bridge experiment."""

    bridge: BridgeMode = BridgeMode.SCOPED_ROPE
    position_scope: PositionScope = PositionScope.SCOPED_LEAF
    supervision: SupervisionMode = SupervisionMode.AUTO
    head: HeadMode = HeadMode.SUBSPACE_LM
    attention_mask: AttentionMaskMode = AttentionMaskMode.CAUSAL
    output_pos_start: int = 0
    rope_layers: RopeLayerSchedule = RopeLayerSchedule.ALL
    rope_heads: RopeHeadFraction = RopeHeadFraction.ALL
    tree_ckpt: str | None = None
    delimiter_max_bits: float = DEFAULT_DELIMITER_MAX_BITS
    alphabet_sizes: tuple[int, ...] = (10,)
    offsets: OffsetSpec = (2,)
    include_offset: bool = False
    x_lengths: tuple[int, ...] = (8,)
    ood_x_length: int = 12
    ood_alphabet_sizes: tuple[int, ...] | None = None
    ood_offsets: OffsetSpec | None = None
    symbol_pool_size: int = 10
    resample_alphabet: bool = True
    output_corruption_rate: float = 0.9
    output_corruption_type: OutputCorruptionType = (
        OutputCorruptionType.WRONG_IN_ALPHABET
    )
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1376
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 50
    min_lr_ratio: float = 0.1
    max_grad_norm: float = 1.0
    max_steps: int = 20000
    eval_every: int = 1000
    log_every: int = 200
    num_eval_problems: int = 200
    eval_batch_size: int = 64
    eval_seed: int = 999
    seed: int = 123


@dataclass(frozen=True)
class PrefixExample:
    """One leak-free prefix `(tokens, target, flag_target)` at rollout step `k`."""

    tokens: tuple[int, ...]
    target: int
    flag_target: int = 0  # Used only when head == HeadMode.CLS (0=continue, 1=finished)


@dataclass(frozen=True)
class PrefixBatch:
    """Right-padded batch of `PrefixExample`s."""

    input_ids: torch.Tensor  # (B, T) long
    lengths: torch.Tensor  # (B,) long
    targets: torch.Tensor  # (B,) long
    flag_targets: torch.Tensor  # (B,) long

    def to(self, device: torch.device | str) -> PrefixBatch:
        return PrefixBatch(
            input_ids=self.input_ids.to(device),
            lengths=self.lengths.to(device),
            targets=self.targets.to(device),
            flag_targets=self.flag_targets.to(device),
        )


def iter_prefix_examples(
    *,
    alphabet_sizes: Sequence[int] = (10,),
    offsets: OffsetSpec = (2,),
    include_offset: bool = False,
    x_length: int | Sequence[int] = 8,
    symbol_pool_size: int = 10,
    resample_alphabet: bool = True,
    output_corruption_rate: float = 0.9,
    output_corruption_type: OutputCorruptionType = (
        OutputCorruptionType.WRONG_IN_ALPHABET
    ),
    head: HeadMode = HeadMode.SUBSPACE_LM,
    seed: int = 123,
) -> Iterator[PrefixExample]:
    """Yield infinite `(prefix_tokens, next_target, flag_target)` examples matching rollout steps."""
    symbol_pool = tuple(SymbolSet.ALL[:symbol_pool_size])
    x_lengths = (x_length,) if isinstance(x_length, int) else tuple(x_length)
    max_x_len = max(x_lengths)
    bos, sep, eos = int(SpecialToken.BOS), int(SpecialToken.SEP), int(SpecialToken.EOS)
    step_rng = random.Random(f"{seed}:stage2_step")
    corrupt_rng = random.Random(f"{seed}:stage2_corrupt")
    is_cls = HeadMode(head) == HeadMode.CLS

    for problem in iter_problems(
        alphabet_sizes=alphabet_sizes,
        offsets=offsets,
        x_length=max_x_len,
        symbol_pool=symbol_pool,
        seed=seed,
        resample_alphabet=resample_alphabet,
    ):
        chosen_len = x_lengths[0] if len(x_lengths) == 1 else step_rng.choice(x_lengths)
        x = problem.x[:chosen_len]
        clean_out = tuple(
            reference_step(problem.alphabet, x, j, offset=problem.offset)[0]
            for j in range(chosen_len)
        )
        if output_corruption_rate > 0.0 and chosen_len >= 2:
            corrupted_out = corrupt_output_tokens(
                clean_out,
                problem.alphabet,
                corruption_type=output_corruption_type,
                symbol_pool=symbol_pool,
                rate=output_corruption_rate,
                rng=corrupt_rng,
            )
        else:
            corrupted_out = clean_out

        max_k = chosen_len - 1 if is_cls else chosen_len
        k = step_rng.randint(0, max_k)
        if include_offset:
            offset_sym = problem.alphabet[problem.offset]
            prompt = (bos,) + problem.alphabet + (sep, offset_sym, sep) + x + (sep,)
        else:
            prompt = (bos,) + problem.alphabet + (sep,) + x + (sep,)
        prefix = prompt + corrupted_out[:k]
        if is_cls:
            target = clean_out[k]
            flag_target = 1 if k == chosen_len - 1 else 0
        else:
            target = clean_out[k] if k < chosen_len else eos
            flag_target = 0
        yield PrefixExample(tokens=prefix, target=target, flag_target=flag_target)


def collate_prefix_batch(examples: Sequence[PrefixExample]) -> PrefixBatch:
    """Right-pad `PrefixExample`s with `SpecialToken.PAD` into a `PrefixBatch`."""
    if not examples:
        raise ValueError("examples must be non-empty")
    max_len = max(len(ex.tokens) for ex in examples)
    pad = int(SpecialToken.PAD)
    input_ids = torch.full((len(examples), max_len), pad, dtype=torch.long)
    lengths = torch.empty(len(examples), dtype=torch.long)
    targets = torch.empty(len(examples), dtype=torch.long)
    flag_targets = torch.empty(len(examples), dtype=torch.long)
    for idx, ex in enumerate(examples):
        seq_len = len(ex.tokens)
        input_ids[idx, :seq_len] = torch.tensor(ex.tokens, dtype=torch.long)
        lengths[idx] = seq_len
        targets[idx] = ex.target
        flag_targets[idx] = ex.flag_target
    return PrefixBatch(
        input_ids=input_ids,
        lengths=lengths,
        targets=targets,
        flag_targets=flag_targets,
    )


@dataclass(frozen=True)
class SinglePassExample:
    """One full `[BOS] alphabet [SEP] x [SEP] o_0'..` trace with per-position targets."""

    tokens: tuple[int, ...]
    targets: tuple[
        int, ...
    ]  # IGNORE_INDEX on prompt; clean o_0..o_{L-1} (+ [EOS] in LM mode)
    flag_targets: tuple[int, ...]  # IGNORE_INDEX on prompt; 0..0, 1 in CLS mode


@dataclass(frozen=True)
class SinglePassBatch:
    """Right-padded batch of `SinglePassExample`s."""

    input_ids: torch.Tensor  # (B, T) long
    lengths: torch.Tensor  # (B,) long
    targets: torch.Tensor  # (B, T) long (IGNORE_INDEX on prompt and padding)
    flag_targets: torch.Tensor  # (B, T) long (IGNORE_INDEX on prompt and padding)

    def to(self, device: torch.device | str) -> SinglePassBatch:
        return SinglePassBatch(
            input_ids=self.input_ids.to(device),
            lengths=self.lengths.to(device),
            targets=self.targets.to(device),
            flag_targets=self.flag_targets.to(device),
        )


def iter_single_pass_examples(
    *,
    alphabet_sizes: Sequence[int] = (10,),
    offsets: OffsetSpec = (2,),
    include_offset: bool = False,
    x_length: int | Sequence[int] = 8,
    symbol_pool_size: int = 10,
    resample_alphabet: bool = True,
    output_corruption_rate: float = 0.9,
    output_corruption_type: OutputCorruptionType = (
        OutputCorruptionType.WRONG_IN_ALPHABET
    ),
    head: HeadMode = HeadMode.SUBSPACE_LM,
    seed: int = 123,
) -> Iterator[SinglePassExample]:
    """Yield full-sequence traces supervising all output steps in parallel.

    - `subspace_lm`: `[BOS] alpha [SEP] [s_n [SEP]] x [SEP] o_0'..o_{L-1}'` (`L + 1` targets: `o_0..o_{L-1}, [EOS]`).
    - `cls`: `[BOS] alpha [SEP] [s_n [SEP]] x [SEP] o_0'..o_{L-2}'` (`L` targets: `o_0..o_{L-1}` + flags `0..0, 1`,
      matching `experiments/successor/variants/cls/inputs.py`).
    """
    symbol_pool = tuple(SymbolSet.ALL[:symbol_pool_size])
    x_lengths = (x_length,) if isinstance(x_length, int) else tuple(x_length)
    max_x_len = max(x_lengths)
    bos, sep, eos = int(SpecialToken.BOS), int(SpecialToken.SEP), int(SpecialToken.EOS)
    len_rng = random.Random(f"{seed}:stage2_sp_len")
    corrupt_rng = random.Random(f"{seed}:stage2_sp_corrupt")
    is_cls = HeadMode(head) == HeadMode.CLS

    for problem in iter_problems(
        alphabet_sizes=alphabet_sizes,
        offsets=offsets,
        x_length=max_x_len,
        symbol_pool=symbol_pool,
        seed=seed,
        resample_alphabet=resample_alphabet,
    ):
        chosen_len = x_lengths[0] if len(x_lengths) == 1 else len_rng.choice(x_lengths)
        x = problem.x[:chosen_len]
        clean_out = tuple(
            reference_step(problem.alphabet, x, j, offset=problem.offset)[0]
            for j in range(chosen_len)
        )
        input_out = clean_out[:-1] if is_cls else clean_out
        if output_corruption_rate > 0.0 and len(input_out) >= 1:
            corrupted_out = corrupt_output_tokens(
                input_out,
                problem.alphabet,
                corruption_type=output_corruption_type,
                symbol_pool=symbol_pool,
                rate=output_corruption_rate,
                rng=corrupt_rng,
            )
        else:
            corrupted_out = input_out

        if include_offset:
            offset_sym = problem.alphabet[problem.offset]
            prompt_before_final_sep = (
                (bos,) + problem.alphabet + (sep, offset_sym, sep) + x
            )
        else:
            prompt_before_final_sep = (bos,) + problem.alphabet + (sep,) + x
        tokens = prompt_before_final_sep + (sep,) + corrupted_out
        ignored = (IGNORE_INDEX,) * len(prompt_before_final_sep)
        if is_cls:
            targets = ignored + clean_out
            flag_targets = ignored + (0,) * (chosen_len - 1) + (1,)
        else:
            targets = ignored + clean_out + (eos,)
            flag_targets = (IGNORE_INDEX,) * len(tokens)
        yield SinglePassExample(
            tokens=tokens, targets=targets, flag_targets=flag_targets
        )


def collate_single_pass_batch(examples: Sequence[SinglePassExample]) -> SinglePassBatch:
    """Right-pad `SinglePassExample`s with `PAD` inputs and `IGNORE_INDEX` targets."""
    if not examples:
        raise ValueError("examples must be non-empty")
    max_len = max(len(ex.tokens) for ex in examples)
    pad = int(SpecialToken.PAD)
    input_ids = torch.full((len(examples), max_len), pad, dtype=torch.long)
    lengths = torch.empty(len(examples), dtype=torch.long)
    targets = torch.full((len(examples), max_len), IGNORE_INDEX, dtype=torch.long)
    flag_targets = torch.full((len(examples), max_len), IGNORE_INDEX, dtype=torch.long)
    for idx, ex in enumerate(examples):
        seq_len = len(ex.tokens)
        input_ids[idx, :seq_len] = torch.tensor(ex.tokens, dtype=torch.long)
        lengths[idx] = seq_len
        targets[idx, :seq_len] = torch.tensor(ex.targets, dtype=torch.long)
        flag_targets[idx, :seq_len] = torch.tensor(ex.flag_targets, dtype=torch.long)
    return SinglePassBatch(
        input_ids=input_ids,
        lengths=lengths,
        targets=targets,
        flag_targets=flag_targets,
    )


def resolve_supervision_mode(
    bridge: BridgeMode, supervision: SupervisionMode
) -> SupervisionMode:
    """Resolve `AUTO` supervision and reject leaky `tree_residual` + `single_pass`."""
    if supervision == SupervisionMode.AUTO:
        return (
            SupervisionMode.PREFIX
            if bridge == BridgeMode.TREE_RESIDUAL
            else SupervisionMode.SINGLE_PASS
        )
    if (
        bridge == BridgeMode.TREE_RESIDUAL
        and supervision == SupervisionMode.SINGLE_PASS
    ):
        raise ValueError(
            "single_pass supervision is not allowed with bridge='tree_residual' because "
            "continuous bwd_enc features see future tokens; use --supervision prefix"
        )
    return supervision


@torch.no_grad()
def check_tree_causal_parity(
    tree: MDLStructureTree,
    examples: Sequence[SinglePassExample],
    *,
    delimiter_max_bits: float = DEFAULT_DELIMITER_MAX_BITS,
    position_scope: PositionScope = PositionScope.SCOPED_LEAF,
    device: torch.device | str = "cpu",
) -> tuple[int, int]:
    """Compare full-sequence vs. prefix-by-prefix `(group_id, position)` under `position_scope`.

    Returns `(mismatches, total_checked)` across every supervised position `t` and every
    key `0..t` visible to causal attention from `t`. Zero mismatches confirms empirically
    that `single_pass` produces the exact same structural annotations as autoregressive rollout.
    """
    dev = torch.device(device)
    scope = PositionScope(position_scope)
    mismatches = 0
    total = 0
    for ex in examples:
        full_ids = torch.tensor([ex.tokens], dtype=torch.long, device=dev)
        full_len = torch.tensor([len(ex.tokens)], dtype=torch.long, device=dev)
        full_enc = tree.encode_structure(
            full_ids, full_len, delimiter_max_bits=delimiter_max_bits
        )
        full_groups = (
            full_enc.chunk_group_ids
            if scope == PositionScope.CHUNK
            else full_enc.scoped_group_ids
        )
        full_pos = (
            full_enc.within_chunk_positions
            if scope == PositionScope.CHUNK
            else full_enc.within_group_positions
        )
        supervised_positions = [
            idx for idx, tgt in enumerate(ex.targets) if tgt != IGNORE_INDEX
        ]
        for pos in supervised_positions:
            pref_ids = full_ids[:, : pos + 1]
            pref_len = torch.tensor([pos + 1], dtype=torch.long, device=dev)
            pref_enc = tree.encode_structure(
                pref_ids, pref_len, delimiter_max_bits=delimiter_max_bits
            )
            pref_groups = (
                pref_enc.chunk_group_ids
                if scope == PositionScope.CHUNK
                else pref_enc.scoped_group_ids
            )
            pref_pos = (
                pref_enc.within_chunk_positions
                if scope == PositionScope.CHUNK
                else pref_enc.within_group_positions
            )
            g_match = full_groups[0, : pos + 1] == pref_groups[0, : pos + 1]
            p_match = full_pos[0, : pos + 1] == pref_pos[0, : pos + 1]
            both_match = g_match & p_match
            total += pos + 1
            mismatches += int((~both_match).sum().item())
    return mismatches, total


def _layer_uses_rope(layer_idx: int, schedule: RopeLayerSchedule) -> bool:
    """Return True if layer `layer_idx` applies custom within-group RoPE under `schedule`."""
    if schedule == RopeLayerSchedule.ALL:
        return True
    if schedule == RopeLayerSchedule.EVEN:
        return layer_idx % 2 == 0
    if schedule == RopeLayerSchedule.FIRST:
        return layer_idx == 0
    raise ValueError(f"unsupported rope_layers schedule: {schedule}")


def _build_prefix_lm_attention_mask(
    input_ids: torch.Tensor,
    lengths: torch.Tensor,
    *,
    prompt_sep_index: int = 2,
) -> torch.Tensor:
    """Build `(B, 1, T, T)` bool Prefix-LM mask: bidirectional on prompt (`<= [SEP]_{prompt_sep_index}`), causal on outputs.

    Prompt tokens (`0 .. prompt_end`) attend bidirectionally to each other and never to
    output tokens (`> prompt_end`). Output tokens attend causally (`k <= q`). Padded keys
    (`k >= lengths[b]`) are masked out for every real query, while padded queries attend to
    their own diagonal so softmax stays finite.
    """
    _, max_len = input_ids.shape
    device = input_ids.device
    pos = torch.arange(max_len, device=device)
    valid = pos.unsqueeze(0) < lengths.unsqueeze(1)
    is_sep = (input_ids == int(SpecialToken.SEP)) & valid
    sep_count = torch.cumsum(is_sep.long(), dim=1)
    is_prompt_end = is_sep & (sep_count == prompt_sep_index)
    has_prompt_end = is_prompt_end.any(dim=1)
    prompt_end = torch.where(
        has_prompt_end,
        is_prompt_end.long().argmax(dim=1),
        torch.zeros_like(lengths),
    )

    q_pos = pos[:, None]  # (T, 1)
    k_pos = pos[None, :]  # (1, T)
    causal = k_pos <= q_pos  # (T, T)
    in_prompt_q = q_pos.unsqueeze(0) <= prompt_end[:, None, None]  # (B, T, 1)
    in_prompt_k = k_pos.unsqueeze(0) <= prompt_end[:, None, None]  # (B, 1, T)
    valid_k = valid[:, None, :]  # (B, 1, T)
    diag = q_pos == k_pos  # (T, T)
    allow = (
        valid_k & (causal.unsqueeze(0) | (in_prompt_q & in_prompt_k))
    ) | diag.unsqueeze(0)
    return allow.unsqueeze(1)


def _run_block_with_custom_rope(
    layer: TransformerBlock,
    x: torch.Tensor,
    rope_positions: torch.Tensor,
    *,
    rope_heads: RopeHeadFraction = RopeHeadFraction.ALL,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a `TransformerBlock` while applying RoPE with custom `(B, T)` positions.

    When `rope_heads=RopeHeadFraction.HALF`, only the first `n_heads // 2` heads are
    rotated; the remaining heads stay completely unrotated for pure content matching.
    """
    batch_size, seq_len, d_model = x.shape
    attn = layer.attn
    h = layer.attn_norm(x)
    head_shape = (batch_size, seq_len, attn._n_heads, attn._d_head)
    q = attn.q_proj(h).view(head_shape).transpose(1, 2)
    k = attn.k_proj(h).view(head_shape).transpose(1, 2)
    v = attn.v_proj(h).view(head_shape).transpose(1, 2)
    if rope_heads == RopeHeadFraction.ALL:
        q, k = apply_rope(q, k, rope_positions)
    elif rope_heads == RopeHeadFraction.HALF:
        n_rope = attn._n_heads // 2
        if n_rope < 1:
            raise ValueError(
                f"rope_heads='half' requires n_heads >= 2, got {attn._n_heads}"
            )
        q_rot, k_rot = apply_rope(q[:, :n_rope], k[:, :n_rope], rope_positions)
        q = torch.cat((q_rot, q[:, n_rope:]), dim=1)
        k = torch.cat((k_rot, k[:, n_rope:]), dim=1)
    else:
        raise ValueError(f"unsupported rope_heads mode: {rope_heads}")
    attn_out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None)
    )
    merged = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
    x = x + attn.out_proj(merged)
    x = x + layer.ffn(layer.ffn_norm(x))
    return x


def _oracle_successor_structure(
    input_ids: torch.Tensor,
    lengths: torch.Tensor,
    *,
    output_pos_start: int = 0,
    include_offset: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ground-truth `(section_ids, within_section_positions)` for `[BOS] alpha [SEP] [s_n [SEP]] x [SEP] o`."""
    if output_pos_start not in (0, 1):
        raise ValueError(f"output_pos_start must be 0 or 1, got {output_pos_start}")
    _, max_len = input_ids.shape
    device = input_ids.device
    valid = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    valid_long = valid.long()

    is_bos = (input_ids == int(SpecialToken.BOS)) & valid
    is_sep = (input_ids == int(SpecialToken.SEP)) & valid
    chunk_ids = torch.cumsum(is_sep.long(), dim=1) * valid_long

    # Without offset: 0=BOS, 1=alphabet, 2=[SEP]_1, 3=input, 4=[SEP]_2, 5=output.
    # With offset:    0=BOS, 1=alphabet, 2=[SEP]_1, 3=offset, 4=[SEP]_2, 5=input, 6=[SEP]_3, 7=output.
    section_ids = (
        torch.where(
            is_bos,
            torch.zeros_like(chunk_ids),
            torch.where(is_sep, chunk_ids * 2, chunk_ids * 2 + 1),
        )
        * valid_long
    )
    num_sections = int(section_ids.max().item()) + 1
    one_hot = F.one_hot(section_ids, num_classes=num_sections).to(
        dtype=torch.long
    ) * valid_long.unsqueeze(-1)
    cum = torch.cumsum(one_hot, dim=1)
    positions = (
        cum.gather(dim=2, index=section_ids.unsqueeze(-1)).squeeze(-1) - 1
    ) * valid_long
    if output_pos_start == 1:
        output_section_id = 7 if include_offset else 5
        positions = positions + ((section_ids == output_section_id) & valid).long()
    return section_ids, positions


class StructurallyBridgedTransformer(nn.Module):
    """Standard `yessir.model.Transformer` backbone bridged to a frozen `MDLStructureTree`.

    The frozen structural encoder is intentionally stored as a plain Python attribute
    (not a registered `nn.Module` submodule) so `parameters()` exposes only the
    exact `Transformer` backbone weights (`18,978,816` at default 6L / 512d).
    """

    def __init__(
        self,
        *,
        bridge: BridgeMode,
        tree: MDLStructureTree | None = None,
        position_scope: PositionScope = PositionScope.SCOPED_LEAF,
        delimiter_max_bits: float = DEFAULT_DELIMITER_MAX_BITS,
        head: HeadMode = HeadMode.SUBSPACE_LM,
        attention_mask: AttentionMaskMode = AttentionMaskMode.CAUSAL,
        output_pos_start: int = 0,
        include_offset: bool = False,
        rope_layers: RopeLayerSchedule = RopeLayerSchedule.ALL,
        rope_heads: RopeHeadFraction = RopeHeadFraction.ALL,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 1376,
    ) -> None:
        super().__init__()
        self.bridge = BridgeMode(bridge)
        self.position_scope = PositionScope(position_scope)
        self.delimiter_max_bits = delimiter_max_bits
        self.head_mode = HeadMode(head)
        self.attention_mask_mode = AttentionMaskMode(attention_mask)
        if output_pos_start not in (0, 1):
            raise ValueError(f"output_pos_start must be 0 or 1, got {output_pos_start}")
        self.output_pos_start = output_pos_start
        self.include_offset = include_offset
        self.rope_layers = RopeLayerSchedule(rope_layers)
        self.rope_heads = RopeHeadFraction(rope_heads)
        if self.bridge in _TREE_BRIDGES and tree is None:
            raise ValueError(f"bridge={self.bridge.value!r} requires a loaded tree")
        if self.bridge == BridgeMode.TREE_RESIDUAL:
            assert tree is not None
            if tree.residual_dim > 256:
                raise ValueError(
                    f"tree residual_dim ({tree.residual_dim}) exceeds available 256 dims "
                    f"in d_model=512 (256 symbol + <=256 tree residual)"
                )
        # Keep the frozen encoder outside nn.Module registration so it never receives
        # gradients or weight decay and never alters backbone parameter counts.
        self._frozen_tree: MDLStructureTree | None = tree

        if self.bridge in (BridgeMode.SCOPED_PE, BridgeMode.ORACLE_PE):
            use_token_type, d_position, d_scratch = True, 32, 208
        elif self.bridge in (BridgeMode.SCOPED_ROPE, BridgeMode.ORACLE_ROPE):
            use_token_type, d_position, d_scratch = True, 0, 240
        else:
            use_token_type, d_position, d_scratch = False, 0, 256

        if self.head_mode == HeadMode.CLS:
            head_type = HeadType.PARALLEL_CLASSIFICATION
            num_classes: tuple[int, ...] | None = (VOCAB_SIZE, 2)
        else:
            head_type = HeadType.SUBSPACE_LM
            num_classes = None

        self.backbone = Transformer(
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            head_type=head_type,
            num_classes=num_classes,
            use_token_type=use_token_type,
            d_position=d_position,
            d_scratch=d_scratch,
            use_rope=False,
        )

    def _build_initial_residual(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return `(x0, custom_rope_positions)` for the configured bridge mode."""
        if self.bridge == BridgeMode.NONE:
            return self.backbone.embedding(input_ids), None

        if self.bridge in (BridgeMode.ORACLE_PE, BridgeMode.ORACLE_ROPE):
            groups, positions = _oracle_successor_structure(
                input_ids,
                lengths,
                output_pos_start=self.output_pos_start,
                include_offset=self.include_offset,
            )
            clamped_groups = groups.clamp(0, MAX_TOKEN_TYPES - 1)
            if self.bridge == BridgeMode.ORACLE_PE:
                x0 = self.backbone.embedding(
                    input_ids,
                    token_type_ids=clamped_groups,
                    position_ids=positions,
                )
                return x0, None
            x0 = self.backbone.embedding(input_ids, token_type_ids=clamped_groups)
            return x0, positions

        assert self._frozen_tree is not None
        if self.bridge == BridgeMode.TREE_RESIDUAL:
            with torch.no_grad():
                tree_res = self._frozen_tree.encode_tree_residual(
                    input_ids, lengths, hard=True
                )
            valid = (
                torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
                < lengths.unsqueeze(1)
            ).unsqueeze(-1)
            out_dtype = self.backbone.embedding._dtype_tracker.dtype
            sym_slice = F.one_hot(input_ids, num_classes=VOCAB_SIZE).to(dtype=out_dtype)
            if tree_res.size(-1) > 0:
                normed_res = F.normalize(tree_res.float(), dim=-1, eps=1e-6)
                res_slice = (normed_res * valid.float()).to(dtype=out_dtype)
            else:
                res_slice = tree_res.to(dtype=out_dtype)
            scratch_dim = 256 - int(res_slice.size(-1))
            slices = [sym_slice, res_slice]
            if scratch_dim > 0:
                slices.append(
                    torch.zeros(
                        (*input_ids.shape, scratch_dim),
                        device=input_ids.device,
                        dtype=out_dtype,
                    )
                )
            return torch.cat(slices, dim=-1), None

        with torch.no_grad():
            enc = self._frozen_tree.encode_structure(
                input_ids, lengths, delimiter_max_bits=self.delimiter_max_bits
            )
        if self.position_scope == PositionScope.CHUNK:
            raw_groups = enc.chunk_group_ids
            positions = enc.within_chunk_positions
        else:
            raw_groups = enc.scoped_group_ids
            positions = enc.within_group_positions
        if self.output_pos_start == 1:
            valid = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(
                0
            ) < lengths.unsqueeze(1)
            delims = self._frozen_tree.delimiter_leaves(
                max_bits=self.delimiter_max_bits
            )
            delim_mask = torch.zeros(
                (self._frozen_tree.num_leaves,),
                dtype=torch.bool,
                device=input_ids.device,
            )
            for leaf in delims:
                if 0 <= leaf < self._frozen_tree.num_leaves:
                    delim_mask[leaf] = True
            is_delim = delim_mask[enc.leaf_ids] & valid
            batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
            last_chunk = enc.chunk_ids[batch_idx, lengths - 1].unsqueeze(1)
            # Non-delimiter tokens in the final chunk are strictly the output tokens o_0..o_{k-1}.
            is_output = (enc.chunk_ids == last_chunk) & (~is_delim) & valid
            positions = positions + is_output.long()

        clamped_groups = raw_groups.clamp(0, MAX_TOKEN_TYPES - 1)
        if self.bridge == BridgeMode.SCOPED_PE:
            x0 = self.backbone.embedding(
                input_ids,
                token_type_ids=clamped_groups,
                position_ids=positions,
            )
            return x0, None

        # BridgeMode.SCOPED_ROPE: group ID in embedding + within_group_positions into RoPE.
        x0 = self.backbone.embedding(input_ids, token_type_ids=clamped_groups)
        return x0, positions

    def _forward_hidden(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Run the bridge and all Transformer layers, returning `(B, T, d_model)` hidden states."""
        x, rope_positions = self._build_initial_residual(input_ids, lengths)
        attn_mask = (
            _build_prefix_lm_attention_mask(
                input_ids,
                lengths,
                prompt_sep_index=3 if self.include_offset else 2,
            )
            if self.attention_mask_mode == AttentionMaskMode.PREFIX_LM
            else None
        )
        for layer_idx, layer in enumerate(self.backbone.layers):
            assert isinstance(layer, TransformerBlock)
            if rope_positions is not None and _layer_uses_rope(
                layer_idx, self.rope_layers
            ):
                x = _run_block_with_custom_rope(
                    layer,
                    x,
                    rope_positions,
                    rope_heads=self.rope_heads,
                    attn_mask=attn_mask,
                )
            else:
                x = layer(x, attn_mask=attn_mask)
        return x

    def forward_all_positions(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Return `(B, T, 256)` next-token logits at every sequence position (`subspace_lm` head)."""
        x = self._forward_hidden(input_ids, lengths)
        assert isinstance(self.backbone.head, SubspaceLMHead)
        return self.backbone.head(x)

    def forward_all_positions_cls(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(sym_logits (B, T, 256), flag_logits (B, T, 2))` (`cls` head)."""
        x = self._forward_hidden(input_ids, lengths)
        assert isinstance(self.backbone.head, ParallelClassificationHead)
        sym_logits, flag_logits = self.backbone.head(x, lengths=None)
        return sym_logits, flag_logits

    def forward_cls(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(sym_logits (B, 256), flag_logits (B, 2))` at `lengths - 1` (`cls` head)."""
        x = self._forward_hidden(input_ids, lengths)
        assert isinstance(self.backbone.head, ParallelClassificationHead)
        sym_logits, flag_logits = self.backbone.head(x, lengths=lengths)
        return sym_logits, flag_logits

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Return `(B, 256)` next-token logits at `lengths - 1` (`subspace_lm` head)."""
        x = self._forward_hidden(input_ids, lengths)
        assert isinstance(self.backbone.head, SubspaceLMHead)
        last_indices = lengths - 1
        batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
        last_hidden = x[batch_indices, last_indices].unsqueeze(1)
        return self.backbone.head(last_hidden).squeeze(1)


@torch.no_grad()
def evaluate_stage2_rollout(
    model: StructurallyBridgedTransformer,
    *,
    alphabet_sizes: Sequence[int] = (10,),
    offsets: OffsetSpec = (2,),
    include_offset: bool = False,
    x_length: int,
    symbol_pool_size: int,
    resample_alphabet: bool = True,
    num_problems: int = 200,
    eval_batch_size: int = 64,
    seed: int = 999,
    device: torch.device | str = "cpu",
    compute_dtype: torch.dtype = torch.float32,
) -> EvalMetrics:
    """Free-running greedy autoregressive rollout scored with `successor`'s `MetricAccumulator`."""
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    bos, sep, eos, pad = (
        int(SpecialToken.BOS),
        int(SpecialToken.SEP),
        int(SpecialToken.EOS),
        int(SpecialToken.PAD),
    )
    symbol_pool = tuple(SymbolSet.ALL[:symbol_pool_size])
    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_sizes=alphabet_sizes,
                offsets=offsets,
                x_length=x_length,
                symbol_pool=symbol_pool,
                seed=seed,
                resample_alphabet=resample_alphabet,
            ),
            num_problems,
        )
    )

    acc = MetricAccumulator()
    is_cls = model.head_mode == HeadMode.CLS
    max_gen_steps = x_length + 2

    for batch_start in range(0, len(problems), eval_batch_size):
        chunk = problems[batch_start : batch_start + eval_batch_size]
        prefixes: list[list[int]] = [
            [bos, *p.alphabet, sep, p.alphabet[p.offset], sep, *p.x, sep]
            if include_offset
            else [bos, *p.alphabet, sep, *p.x, sep]
            for p in chunk
        ]
        generated: list[list[int]] = [[] for _ in chunk]
        generated_flags: list[list[int]] = [[] for _ in chunk]
        active: list[int] = list(range(len(chunk)))

        for _ in range(max_gen_steps):
            if not active:
                break
            max_len = max(len(prefixes[i]) for i in active)
            input_ids = torch.full((len(active), max_len), pad, dtype=torch.long)
            lengths_list: list[int] = []
            for row, i in enumerate(active):
                seq = prefixes[i]
                input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                lengths_list.append(len(seq))
            input_ids = input_ids.to(dev)
            lengths = torch.tensor(lengths_list, dtype=torch.long, device=dev)
            if is_cls:
                with autocast_context(dev, compute_dtype):
                    sym_logits, flag_logits = model.forward_cls(input_ids, lengths)
                sym_preds = sym_logits.argmax(dim=-1).tolist()
                flag_preds = flag_logits.argmax(dim=-1).tolist()
                next_active: list[int] = []
                for row_idx, pred, flag in zip(
                    active, sym_preds, flag_preds, strict=True
                ):
                    generated[row_idx].append(int(pred))
                    generated_flags[row_idx].append(int(flag))
                    if int(flag) == 0:
                        prefixes[row_idx].append(int(pred))
                        next_active.append(row_idx)
                active = next_active
            else:
                with autocast_context(dev, compute_dtype):
                    logits = model(input_ids, lengths)
                preds = logits.argmax(dim=-1).tolist()
                next_active = []
                for row_idx, pred in zip(active, preds, strict=True):
                    generated[row_idx].append(int(pred))
                    if int(pred) != eos:
                        prefixes[row_idx].append(int(pred))
                        next_active.append(row_idx)
                active = next_active

        for problem, gen_tokens, gen_flags in zip(
            chunk, generated, generated_flags, strict=True
        ):
            expected_out = [
                reference_step(problem.alphabet, problem.x, j, offset=problem.offset)[0]
                for j in range(x_length)
            ]
            base = len(problem.alphabet)
            step_ok = 0
            wrap_steps = 0
            wrap_ok = 0
            premature_halt = False
            for j in range(x_length):
                is_wrap = (
                    problem.alphabet.index(problem.x[j]) + problem.offset
                ) >= base
                if is_wrap:
                    wrap_steps += 1
                if j >= len(gen_tokens):
                    premature_halt = True
                    continue
                pred_tok = gen_tokens[j]
                if not is_cls and pred_tok == eos:
                    premature_halt = True
                    continue
                if pred_tok == expected_out[j]:
                    step_ok += 1
                    if is_wrap:
                        wrap_ok += 1

            if is_cls:
                halt_ok = (
                    len(gen_flags) == x_length
                    and all(f == 0 for f in gen_flags[:-1])
                    and gen_flags[-1] == 1
                )
            else:
                halt_ok = (
                    not premature_halt
                    and len(gen_tokens) == x_length + 1
                    and gen_tokens[x_length] == eos
                )
            exact_match = halt_ok and step_ok == x_length
            acc.record(
                exact_match=exact_match,
                n_steps=x_length,
                step_ok=step_ok,
                halt_ok=halt_ok,
                wrap_steps=wrap_steps,
                wrap_ok=wrap_ok,
            )

    if was_training:
        model.train()
    return acc.to_metrics()


def train_stage2(
    config: Stage2Config,
    *,
    tree: MDLStructureTree | None = None,
    device: str | torch.device | None = None,
    dtype: str | torch.dtype | None = None,
    verbose: bool = True,
) -> tuple[StructurallyBridgedTransformer, dict[str, EvalMetrics]]:
    """Train the Stage 2 `successor` backbone and evaluate on ID and OOD `x_length` splits."""
    dev = resolve_device(device)
    compute_dtype = resolve_dtype(dev, dtype)
    seed_everything(config.seed)
    supervision = resolve_supervision_mode(config.bridge, config.supervision)

    loaded_tree = tree
    if config.bridge in _TREE_BRIDGES and loaded_tree is None:
        if config.tree_ckpt is None:
            raise ValueError(
                f"--tree-ckpt is required for --bridge {config.bridge.value}"
            )
        loaded_tree = load_tree(config.tree_ckpt, device=dev)

    model = StructurallyBridgedTransformer(
        bridge=config.bridge,
        tree=loaded_tree,
        position_scope=config.position_scope,
        delimiter_max_bits=config.delimiter_max_bits,
        head=config.head,
        attention_mask=config.attention_mask,
        output_pos_start=config.output_pos_start,
        include_offset=config.include_offset,
        rope_layers=config.rope_layers,
        rope_heads=config.rope_heads,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        d_ff=config.d_ff,
    ).to(dev)
    optimizer = build_optimizer(model, lr=config.lr, weight_decay=config.weight_decay)
    scheduler = build_lr_scheduler(
        optimizer,
        max_steps=config.max_steps,
        warmup_steps=config.warmup_steps,
        min_lr_ratio=config.min_lr_ratio,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if verbose:
        tree_info = (
            f"leaves={loaded_tree.num_leaves}, delims={sorted(loaded_tree.delimiter_leaves(max_bits=config.delimiter_max_bits))}"
            if loaded_tree is not None
            else "none"
        )
        rope_info = (
            f" | rope=(layers={config.rope_layers.value}, heads={config.rope_heads.value})"
            if config.bridge in (BridgeMode.SCOPED_ROPE, BridgeMode.ORACLE_ROPE)
            else ""
        )
        scope_info = (
            f" | scope={config.position_scope.value}"
            if config.bridge in (BridgeMode.SCOPED_ROPE, BridgeMode.SCOPED_PE)
            else ""
        )
        print(
            f"Stage 2 successor | bridge={config.bridge.value}{scope_info}{rope_info} | "
            f"head={config.head.value} | mask={config.attention_mask.value} | "
            f"out_pos_start={config.output_pos_start} | supervision={supervision.value} | "
            f"bases={config.alphabet_sizes} | offsets={config.offsets} | "
            f"include_offset={config.include_offset} | pool={config.symbol_pool_size} | "
            f"x_lengths={config.x_lengths} | min_lr_ratio={config.min_lr_ratio} | "
            f"device={dev} | dtype={compute_dtype} | trainable_params={n_params:,} | tree=({tree_info})"
        )

    prefix_stream: Iterator[PrefixExample] | None = None
    single_pass_stream: Iterator[SinglePassExample] | None = None
    if supervision == SupervisionMode.SINGLE_PASS:
        single_pass_stream = iter_single_pass_examples(
            alphabet_sizes=config.alphabet_sizes,
            offsets=config.offsets,
            include_offset=config.include_offset,
            x_length=config.x_lengths,
            symbol_pool_size=config.symbol_pool_size,
            resample_alphabet=config.resample_alphabet,
            output_corruption_rate=config.output_corruption_rate,
            output_corruption_type=config.output_corruption_type,
            head=config.head,
            seed=config.seed,
        )
        if loaded_tree is not None and verbose:
            probe_examples = list(
                itertools.islice(
                    iter_single_pass_examples(
                        alphabet_sizes=config.alphabet_sizes,
                        offsets=config.offsets,
                        include_offset=config.include_offset,
                        x_length=config.x_lengths,
                        symbol_pool_size=config.symbol_pool_size,
                        resample_alphabet=config.resample_alphabet,
                        output_corruption_rate=config.output_corruption_rate,
                        output_corruption_type=config.output_corruption_type,
                        head=config.head,
                        seed=config.seed + 777,
                    ),
                    8,
                )
            )
            mismatches, checked = check_tree_causal_parity(
                loaded_tree,
                probe_examples,
                delimiter_max_bits=config.delimiter_max_bits,
                position_scope=config.position_scope,
                device=dev,
            )
            status = (
                "OK (0 mismatches)"
                if mismatches == 0
                else f"WARNING ({mismatches}/{checked} mismatches — consider --supervision prefix)"
            )
            print(f"  [parity check] full-sequence vs prefix-by-prefix: {status}")
    else:
        prefix_stream = iter_prefix_examples(
            alphabet_sizes=config.alphabet_sizes,
            offsets=config.offsets,
            include_offset=config.include_offset,
            x_length=config.x_lengths,
            symbol_pool_size=config.symbol_pool_size,
            resample_alphabet=config.resample_alphabet,
            output_corruption_rate=config.output_corruption_rate,
            output_corruption_type=config.output_corruption_type,
            head=config.head,
            seed=config.seed,
        )

    id_eval_len = 8 if 8 in config.x_lengths else config.x_lengths[0]

    def _fmt_metrics(label: str, metrics: EvalMetrics) -> str:
        wrap = (
            f"{metrics.wrap_around_accuracy:.1%}"
            if metrics.wrap_around_accuracy is not None
            else "n/a"
        )
        return (
            f"{label}: EM={metrics.exact_match:.1%} step={metrics.step_accuracy:.1%} "
            f"halt={metrics.halt_accuracy:.1%} wrap={wrap}"
        )

    def _run_evals(step_label: str) -> dict[str, EvalMetrics]:
        results: dict[str, EvalMetrics] = {}
        id_metrics = evaluate_stage2_rollout(
            model,
            alphabet_sizes=config.alphabet_sizes,
            offsets=config.offsets,
            include_offset=config.include_offset,
            x_length=id_eval_len,
            symbol_pool_size=config.symbol_pool_size,
            resample_alphabet=config.resample_alphabet,
            num_problems=config.num_eval_problems,
            eval_batch_size=config.eval_batch_size,
            seed=config.eval_seed,
            device=dev,
            compute_dtype=compute_dtype,
        )
        results["id"] = id_metrics
        ood_metrics = evaluate_stage2_rollout(
            model,
            alphabet_sizes=config.alphabet_sizes,
            offsets=config.offsets,
            include_offset=config.include_offset,
            x_length=config.ood_x_length,
            symbol_pool_size=config.symbol_pool_size,
            resample_alphabet=config.resample_alphabet,
            num_problems=config.num_eval_problems,
            eval_batch_size=config.eval_batch_size,
            seed=config.eval_seed + 1,
            device=dev,
            compute_dtype=compute_dtype,
        )
        results[f"ood_len_{config.ood_x_length}"] = ood_metrics
        parts = [
            _fmt_metrics(f"ID(L={id_eval_len})", id_metrics),
            _fmt_metrics(f"OOD(L={config.ood_x_length})", ood_metrics),
        ]
        if config.ood_alphabet_sizes is not None:
            ood_base_metrics = evaluate_stage2_rollout(
                model,
                alphabet_sizes=config.ood_alphabet_sizes,
                offsets=config.offsets,
                include_offset=config.include_offset,
                x_length=id_eval_len,
                symbol_pool_size=config.symbol_pool_size,
                resample_alphabet=config.resample_alphabet,
                num_problems=config.num_eval_problems,
                eval_batch_size=config.eval_batch_size,
                seed=config.eval_seed + 2,
                device=dev,
                compute_dtype=compute_dtype,
            )
            results["ood_bases"] = ood_base_metrics
            parts.append(
                _fmt_metrics(f"OOD(B={config.ood_alphabet_sizes})", ood_base_metrics)
            )
        if config.ood_offsets is not None:
            ood_off_metrics = evaluate_stage2_rollout(
                model,
                alphabet_sizes=config.alphabet_sizes,
                offsets=config.ood_offsets,
                include_offset=config.include_offset,
                x_length=id_eval_len,
                symbol_pool_size=config.symbol_pool_size,
                resample_alphabet=config.resample_alphabet,
                num_problems=config.num_eval_problems,
                eval_batch_size=config.eval_batch_size,
                seed=config.eval_seed + 3,
                device=dev,
                compute_dtype=compute_dtype,
            )
            results["ood_offsets"] = ood_off_metrics
            parts.append(
                _fmt_metrics(f"OOD(off={config.ood_offsets})", ood_off_metrics)
            )
        if verbose:
            print(f"  [eval {step_label}] " + " | ".join(parts))
        return results

    t0 = time.perf_counter()
    model.train()
    last_evals: dict[str, EvalMetrics] = {}

    is_cls = config.head == HeadMode.CLS
    for step in range(1, config.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        if supervision == SupervisionMode.SINGLE_PASS:
            assert single_pass_stream is not None
            sp_batch = collate_single_pass_batch(
                list(itertools.islice(single_pass_stream, config.batch_size))
            ).to(dev)
            with autocast_context(dev, compute_dtype):
                if is_cls:
                    sym_logits, flag_logits = model.forward_all_positions_cls(
                        sp_batch.input_ids, sp_batch.lengths
                    )
                    loss_sym = F.cross_entropy(
                        sym_logits.reshape(-1, VOCAB_SIZE),
                        sp_batch.targets.reshape(-1),
                        ignore_index=IGNORE_INDEX,
                    )
                    loss_flag = F.cross_entropy(
                        flag_logits.reshape(-1, 2),
                        sp_batch.flag_targets.reshape(-1),
                        ignore_index=IGNORE_INDEX,
                    )
                    loss = 0.5 * (loss_sym + loss_flag)
                else:
                    all_logits = model.forward_all_positions(
                        sp_batch.input_ids, sp_batch.lengths
                    )
                    loss = F.cross_entropy(
                        all_logits.reshape(-1, VOCAB_SIZE),
                        sp_batch.targets.reshape(-1),
                        ignore_index=IGNORE_INDEX,
                    )
        else:
            assert prefix_stream is not None
            p_batch = collate_prefix_batch(
                list(itertools.islice(prefix_stream, config.batch_size))
            ).to(dev)
            with autocast_context(dev, compute_dtype):
                if is_cls:
                    sym_logits, flag_logits = model.forward_cls(
                        p_batch.input_ids, p_batch.lengths
                    )
                    loss = 0.5 * (
                        F.cross_entropy(sym_logits, p_batch.targets)
                        + F.cross_entropy(flag_logits, p_batch.flag_targets)
                    )
                else:
                    logits = model(p_batch.input_ids, p_batch.lengths)
                    loss = F.cross_entropy(logits, p_batch.targets)
        loss.backward()
        if config.max_grad_norm > 0.0:
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()
        scheduler.step()

        if verbose and (
            step == 1 or step % config.log_every == 0 or step == config.max_steps
        ):
            elapsed = time.perf_counter() - t0
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"[step {step:5d}/{config.max_steps}] loss={loss.item():.4f} "
                f"lr={lr_now:.2e} ({elapsed:.1f}s)"
            )

        if step % config.eval_every == 0 or step == config.max_steps:
            last_evals = _run_evals(f"step={step}")

    return model, last_evals


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2 controlled bridge runner on equipped-crawdad (pure +2 successor)."
    )
    parser.add_argument(
        "--bridge",
        default=BridgeMode.SCOPED_ROPE.value,
        choices=[m.value for m in BridgeMode],
        help="Bridge mode connecting the frozen structural encoder to the backbone.",
    )
    parser.add_argument(
        "--position-scope",
        default=PositionScope.SCOPED_LEAF.value,
        choices=[m.value for m in PositionScope],
        help="Position/group scope for scoped_rope/scoped_pe: 'scoped_leaf' (per chunk+leaf) or 'chunk' (continuous per delimiter-delimited chunk).",
    )
    parser.add_argument(
        "--supervision",
        default=SupervisionMode.AUTO.value,
        choices=[m.value for m in SupervisionMode],
        help="Training supervision: 'auto' uses 'single_pass' (all outputs per sequence) for discrete/oracle/none bridges and 'prefix' for tree_residual.",
    )
    parser.add_argument(
        "--head",
        default=HeadMode.SUBSPACE_LM.value,
        choices=[m.value for m in HeadMode],
        help="Output head: 'subspace_lm' (parameter-free 0..255 + EOS) or 'cls' (ParallelClassificationHead((256, 2)) matching novel-mink).",
    )
    parser.add_argument(
        "--attention-mask",
        default=AttentionMaskMode.CAUSAL.value,
        choices=[m.value for m in AttentionMaskMode],
        help="Attention mask: 'causal' or 'prefix_lm' (bidirectional on prompt up to [SEP]_2, causal on outputs).",
    )
    parser.add_argument(
        "--output-pos-start",
        type=int,
        default=0,
        choices=[0, 1],
        help="Starting position index for output tokens o_0..o_{k-1} (0 = standard within-group pos; 1 = novel-mink position coupling).",
    )
    parser.add_argument(
        "--rope-layers",
        default=RopeLayerSchedule.ALL.value,
        choices=[m.value for m in RopeLayerSchedule],
        help="Which layers apply within-group RoPE (for scoped_rope/oracle_rope): all, even (0,2,4), or first (Layer 0 only).",
    )
    parser.add_argument(
        "--rope-heads",
        default=RopeHeadFraction.ALL.value,
        choices=[m.value for m in RopeHeadFraction],
        help="Which heads within each RoPE layer apply within-group RoPE: all or half (first half RoPE, second half NoPE).",
    )
    parser.add_argument(
        "--tree-ckpt",
        default=None,
        help="Path to a saved MDLStructureTree checkpoint (required for scoped_rope/scoped_pe/tree_residual).",
    )
    parser.add_argument(
        "--delimiter-max-bits", type=float, default=DEFAULT_DELIMITER_MAX_BITS
    )
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.1,
        help="Cosine schedule minimum LR fraction (set 1.0 for constant LR after warmup).",
    )
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument(
        "--alphabet-sizes",
        default="10",
        help="Comma-separated training alphabet sizes >= 2 (default: '10'; e.g. '8,10,12' for fluent-baboon).",
    )
    parser.add_argument(
        "--offsets",
        default="2",
        help="Training offsets: comma-separated non-negative ints, 'all', or 'nonzero' (default: '2'; e.g. '0,1,2,4,5,7').",
    )
    parser.add_argument(
        "--include-offset",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include [SEP] s_n [SEP] in-context offset section in the prompt (default: False).",
    )
    parser.add_argument(
        "--symbol-pool-size",
        type=int,
        default=10,
        help="Symbol pool size drawn from SymbolSet.ALL (default: 10; use 14 for fluent-baboon).",
    )
    parser.add_argument(
        "--x-lengths",
        default="8",
        help="Comma-separated training x_lengths (default: '8'; e.g. '4,6,8,10' for variable-length training).",
    )
    parser.add_argument("--ood-x-length", type=int, default=12)
    parser.add_argument(
        "--ood-alphabet-sizes",
        default=None,
        help="Optional comma-separated OOD alphabet sizes to evaluate (e.g. '9,11,14').",
    )
    parser.add_argument(
        "--ood-offsets",
        default=None,
        help="Optional OOD offsets to evaluate (e.g. '3,6').",
    )
    parser.add_argument("--num-eval-problems", type=int, default=200)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    args = parser.parse_args(argv)

    if args.tree_ckpt is not None and not Path(args.tree_ckpt).exists():
        parser.error(f"--tree-ckpt not found: {args.tree_ckpt}")
    alphabet_sizes = parse_alphabet_sizes_csv(
        args.alphabet_sizes, field_name="--alphabet-sizes"
    )
    offsets = parse_offsets_spec(args.offsets, field_name="--offsets")
    ood_alphabet_sizes = (
        parse_alphabet_sizes_csv(
            args.ood_alphabet_sizes, field_name="--ood-alphabet-sizes"
        )
        if args.ood_alphabet_sizes is not None
        else None
    )
    ood_offsets = (
        parse_offsets_spec(args.ood_offsets, field_name="--ood-offsets")
        if args.ood_offsets is not None
        else None
    )
    all_sizes = alphabet_sizes + (ood_alphabet_sizes or ())
    if args.symbol_pool_size < max(all_sizes):
        parser.error(
            f"--symbol-pool-size ({args.symbol_pool_size}) must be >= max alphabet size ({max(all_sizes)})"
        )
    x_lengths = tuple(int(p.strip()) for p in args.x_lengths.split(",") if p.strip())
    if not x_lengths or any(v < 1 for v in x_lengths):
        parser.error(f"invalid --x-lengths: {args.x_lengths!r}")

    config = Stage2Config(
        bridge=BridgeMode(args.bridge),
        position_scope=PositionScope(args.position_scope),
        supervision=SupervisionMode(args.supervision),
        head=HeadMode(args.head),
        attention_mask=AttentionMaskMode(args.attention_mask),
        output_pos_start=args.output_pos_start,
        rope_layers=RopeLayerSchedule(args.rope_layers),
        rope_heads=RopeHeadFraction(args.rope_heads),
        tree_ckpt=args.tree_ckpt,
        delimiter_max_bits=args.delimiter_max_bits,
        alphabet_sizes=alphabet_sizes,
        offsets=offsets,
        include_offset=args.include_offset,
        x_lengths=x_lengths,
        ood_x_length=args.ood_x_length,
        ood_alphabet_sizes=ood_alphabet_sizes,
        ood_offsets=ood_offsets,
        symbol_pool_size=args.symbol_pool_size,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        log_every=args.log_every,
        num_eval_problems=args.num_eval_problems,
        seed=args.seed,
    )
    train_stage2(config, device=args.device, dtype=args.dtype, verbose=True)


if __name__ == "__main__":
    main()
