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
    OutputCorruptionType,
    corrupt_output_tokens,
    iter_problems,
)
from experiments.successor.reference import reference_step
from yessir.alphabet import SymbolSet
from yessir.blocks import TransformerBlock, apply_rope
from yessir.heads import HeadType, SubspaceLMHead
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


@dataclass(frozen=True)
class Stage2Config:
    """Configuration for the Stage 2 `equipped-crawdad` controlled bridge experiment."""

    bridge: BridgeMode = BridgeMode.SCOPED_ROPE
    tree_ckpt: str | None = None
    delimiter_max_bits: float = DEFAULT_DELIMITER_MAX_BITS
    alphabet_size: int = 10
    offset: int = 2
    x_lengths: tuple[int, ...] = (8,)
    ood_x_length: int = 12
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
    """One leak-free prefix `(tokens, target)` at rollout step `k in 0..L`."""

    tokens: tuple[int, ...]
    target: int


@dataclass(frozen=True)
class PrefixBatch:
    """Right-padded batch of `PrefixExample`s."""

    input_ids: torch.Tensor  # (B, T) long
    lengths: torch.Tensor  # (B,) long
    targets: torch.Tensor  # (B,) long

    def to(self, device: torch.device | str) -> PrefixBatch:
        return PrefixBatch(
            input_ids=self.input_ids.to(device),
            lengths=self.lengths.to(device),
            targets=self.targets.to(device),
        )


def iter_prefix_examples(
    *,
    alphabet_size: int = 10,
    offset: int = 2,
    x_length: int | Sequence[int] = 8,
    symbol_pool_size: int = 10,
    resample_alphabet: bool = True,
    output_corruption_rate: float = 0.9,
    output_corruption_type: OutputCorruptionType = (
        OutputCorruptionType.WRONG_IN_ALPHABET
    ),
    seed: int = 123,
) -> Iterator[PrefixExample]:
    """Yield infinite `(prefix_tokens, next_target)` examples matching `ar` rollout steps."""
    symbol_pool = tuple(SymbolSet.ALL[:symbol_pool_size])
    x_lengths = (x_length,) if isinstance(x_length, int) else tuple(x_length)
    max_x_len = max(x_lengths)
    bos, sep, eos = int(SpecialToken.BOS), int(SpecialToken.SEP), int(SpecialToken.EOS)
    step_rng = random.Random(f"{seed}:stage2_step")
    corrupt_rng = random.Random(f"{seed}:stage2_corrupt")

    for problem in iter_problems(
        alphabet_sizes=(alphabet_size,),
        offsets=(offset,),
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

        k = step_rng.randint(0, chosen_len)
        prefix = (bos,) + problem.alphabet + (sep,) + x + (sep,) + corrupted_out[:k]
        target = clean_out[k] if k < chosen_len else eos
        yield PrefixExample(tokens=prefix, target=target)


def collate_prefix_batch(examples: Sequence[PrefixExample]) -> PrefixBatch:
    """Right-pad `PrefixExample`s with `SpecialToken.PAD` into a `PrefixBatch`."""
    if not examples:
        raise ValueError("examples must be non-empty")
    max_len = max(len(ex.tokens) for ex in examples)
    pad = int(SpecialToken.PAD)
    input_ids = torch.full((len(examples), max_len), pad, dtype=torch.long)
    lengths = torch.empty(len(examples), dtype=torch.long)
    targets = torch.empty(len(examples), dtype=torch.long)
    for idx, ex in enumerate(examples):
        seq_len = len(ex.tokens)
        input_ids[idx, :seq_len] = torch.tensor(ex.tokens, dtype=torch.long)
        lengths[idx] = seq_len
        targets[idx] = ex.target
    return PrefixBatch(input_ids=input_ids, lengths=lengths, targets=targets)


def _run_block_with_custom_rope(
    layer: TransformerBlock,
    x: torch.Tensor,
    rope_positions: torch.Tensor,
) -> torch.Tensor:
    """Run a `TransformerBlock` causally while applying RoPE with custom `(B, T)` positions."""
    batch_size, seq_len, d_model = x.shape
    attn = layer.attn
    h = layer.attn_norm(x)
    head_shape = (batch_size, seq_len, attn._n_heads, attn._d_head)
    q = attn.q_proj(h).view(head_shape).transpose(1, 2)
    k = attn.k_proj(h).view(head_shape).transpose(1, 2)
    v = attn.v_proj(h).view(head_shape).transpose(1, 2)
    q, k = apply_rope(q, k, rope_positions)
    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    merged = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
    x = x + attn.out_proj(merged)
    x = x + layer.ffn(layer.ffn_norm(x))
    return x


def _oracle_successor_structure(
    input_ids: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ground-truth `(section_ids, within_section_positions)` for `[BOS] alpha [SEP] x [SEP] o`."""
    _, max_len = input_ids.shape
    device = input_ids.device
    valid = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    valid_long = valid.long()

    is_bos = (input_ids == int(SpecialToken.BOS)) & valid
    is_sep = (input_ids == int(SpecialToken.SEP)) & valid
    chunk_ids = torch.cumsum(is_sep.long(), dim=1) * valid_long

    # Assign 6 canonical section IDs: 0=BOS, 1=alphabet, 2=[SEP]_1, 3=input, 4=[SEP]_2, 5=output.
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
        delimiter_max_bits: float = DEFAULT_DELIMITER_MAX_BITS,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 1376,
    ) -> None:
        super().__init__()
        self.bridge = BridgeMode(bridge)
        self.delimiter_max_bits = delimiter_max_bits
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

        self.backbone = Transformer(
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            head_type=HeadType.SUBSPACE_LM,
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
            groups, positions = _oracle_successor_structure(input_ids, lengths)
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
        clamped_groups = enc.scoped_group_ids.clamp(0, MAX_TOKEN_TYPES - 1)
        if self.bridge == BridgeMode.SCOPED_PE:
            x0 = self.backbone.embedding(
                input_ids,
                token_type_ids=clamped_groups,
                position_ids=enc.within_group_positions,
            )
            return x0, None

        # BridgeMode.SCOPED_ROPE: group ID in embedding + within_group_positions into RoPE.
        x0 = self.backbone.embedding(input_ids, token_type_ids=clamped_groups)
        return x0, enc.within_group_positions

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Return `(B, 256)` next-token logits at each sequence's final valid position `lengths - 1`."""
        x, rope_positions = self._build_initial_residual(input_ids, lengths)
        for layer in self.backbone.layers:
            assert isinstance(layer, TransformerBlock)
            if rope_positions is not None:
                x = _run_block_with_custom_rope(layer, x, rope_positions)
            else:
                x = layer(x)
        assert isinstance(self.backbone.head, SubspaceLMHead)
        last_indices = lengths - 1
        batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
        last_hidden = x[batch_indices, last_indices].unsqueeze(1)
        return self.backbone.head(last_hidden).squeeze(1)


@torch.no_grad()
def evaluate_stage2_rollout(
    model: StructurallyBridgedTransformer,
    *,
    alphabet_size: int,
    offset: int,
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
    bos, sep, eos = int(SpecialToken.BOS), int(SpecialToken.SEP), int(SpecialToken.EOS)
    symbol_pool = tuple(SymbolSet.ALL[:symbol_pool_size])
    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_sizes=(alphabet_size,),
                offsets=(offset,),
                x_length=x_length,
                symbol_pool=symbol_pool,
                seed=seed,
                resample_alphabet=resample_alphabet,
            ),
            num_problems,
        )
    )

    acc = MetricAccumulator()
    max_gen_steps = x_length + 2

    for batch_start in range(0, len(problems), eval_batch_size):
        chunk = problems[batch_start : batch_start + eval_batch_size]
        # Every problem in this split has identical prefix length (B + x_length + 3).
        prefixes: list[list[int]] = [[bos, *p.alphabet, sep, *p.x, sep] for p in chunk]
        generated: list[list[int]] = [[] for _ in chunk]
        active: list[int] = list(range(len(chunk)))

        for _ in range(max_gen_steps):
            if not active:
                break
            seq_len = len(prefixes[active[0]])
            input_ids = torch.tensor(
                [prefixes[i] for i in active], dtype=torch.long, device=dev
            )
            lengths = torch.full((len(active),), seq_len, dtype=torch.long, device=dev)
            with autocast_context(dev, compute_dtype):
                logits = model(input_ids, lengths)
            preds = logits.argmax(dim=-1).tolist()
            next_active: list[int] = []
            for row_idx, pred in zip(active, preds, strict=True):
                generated[row_idx].append(int(pred))
                if int(pred) != eos:
                    prefixes[row_idx].append(int(pred))
                    next_active.append(row_idx)
            active = next_active

        for problem, gen_tokens in zip(chunk, generated, strict=True):
            expected_out = [
                reference_step(problem.alphabet, problem.x, j, offset=problem.offset)[0]
                for j in range(x_length)
            ]
            step_ok = 0
            wrap_steps = 0
            wrap_ok = 0
            premature_halt = False
            for j in range(x_length):
                is_wrap = (
                    problem.alphabet.index(problem.x[j]) + offset
                ) >= alphabet_size
                if is_wrap:
                    wrap_steps += 1
                if j >= len(gen_tokens):
                    premature_halt = True
                    continue
                pred_tok = gen_tokens[j]
                if pred_tok == eos:
                    premature_halt = True
                    continue
                if pred_tok == expected_out[j]:
                    step_ok += 1
                    if is_wrap:
                        wrap_ok += 1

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
        delimiter_max_bits=config.delimiter_max_bits,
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
        print(
            f"Stage 2 successor | bridge={config.bridge.value} | x_lengths={config.x_lengths} | "
            f"device={dev} | dtype={compute_dtype} | trainable_params={n_params:,} | tree=({tree_info})"
        )

    stream = iter_prefix_examples(
        alphabet_size=config.alphabet_size,
        offset=config.offset,
        x_length=config.x_lengths,
        symbol_pool_size=config.symbol_pool_size,
        resample_alphabet=config.resample_alphabet,
        output_corruption_rate=config.output_corruption_rate,
        output_corruption_type=config.output_corruption_type,
        seed=config.seed,
    )

    id_eval_len = 8 if 8 in config.x_lengths else config.x_lengths[0]

    def _run_evals(step_label: str) -> dict[str, EvalMetrics]:
        results: dict[str, EvalMetrics] = {}
        id_metrics = evaluate_stage2_rollout(
            model,
            alphabet_size=config.alphabet_size,
            offset=config.offset,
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
            alphabet_size=config.alphabet_size,
            offset=config.offset,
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
        if verbose:
            id_wrap = (
                f"{id_metrics.wrap_around_accuracy:.1%}"
                if id_metrics.wrap_around_accuracy is not None
                else "n/a"
            )
            ood_wrap = (
                f"{ood_metrics.wrap_around_accuracy:.1%}"
                if ood_metrics.wrap_around_accuracy is not None
                else "n/a"
            )
            print(
                f"  [eval {step_label}] ID(L={id_eval_len}): "
                f"EM={id_metrics.exact_match:.1%} step={id_metrics.step_accuracy:.1%} "
                f"halt={id_metrics.halt_accuracy:.1%} wrap={id_wrap} | "
                f"OOD(L={config.ood_x_length}): "
                f"EM={ood_metrics.exact_match:.1%} step={ood_metrics.step_accuracy:.1%} "
                f"halt={ood_metrics.halt_accuracy:.1%} wrap={ood_wrap}"
            )
        return results

    t0 = time.perf_counter()
    model.train()
    last_evals: dict[str, EvalMetrics] = {}

    for step in range(1, config.max_steps + 1):
        batch = collate_prefix_batch(
            list(itertools.islice(stream, config.batch_size))
        ).to(dev)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(dev, compute_dtype):
            logits = model(batch.input_ids, batch.lengths)
            loss = F.cross_entropy(logits, batch.targets)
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
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument(
        "--x-lengths",
        default="8",
        help="Comma-separated training x_lengths (default: '8'; e.g. '6,8,10' for variable-length training).",
    )
    parser.add_argument("--ood-x-length", type=int, default=12)
    parser.add_argument("--num-eval-problems", type=int, default=200)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    args = parser.parse_args(argv)

    if args.tree_ckpt is not None and not Path(args.tree_ckpt).exists():
        parser.error(f"--tree-ckpt not found: {args.tree_ckpt}")
    x_lengths = tuple(int(p.strip()) for p in args.x_lengths.split(",") if p.strip())
    if not x_lengths or any(v < 1 for v in x_lengths):
        parser.error(f"invalid --x-lengths: {args.x_lengths!r}")

    config = Stage2Config(
        bridge=BridgeMode(args.bridge),
        tree_ckpt=args.tree_ckpt,
        delimiter_max_bits=args.delimiter_max_bits,
        x_lengths=x_lengths,
        ood_x_length=args.ood_x_length,
        batch_size=args.batch_size,
        lr=args.lr,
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
