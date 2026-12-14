# Shared Model — `SubspaceEmbedding`, Transformer & Output Heads

This specification covers the parameter-free orthogonal input embedding, Pre-LN causal Transformer backbone, KV cache, and output heads in `yessir` (`embedding.py`, `blocks.py`, `model.py`, `heads.py`).

## 1. Orthogonal `SubspaceEmbedding` (`yessir/embedding.py`)

`SubspaceEmbedding` maps integer input tensors of shape `(B, T)` (see [`inputs.md`](inputs.md)) into initial residual-stream vectors of shape `(B, T, d_model)` with **zero trainable parameters** by concatenating up to four disjoint slices:

```
  0 .. 255                +16 (optional)            +d_position (optional)     +d_scratch (optional)
 +-----------------------+-------------------------+--------------------------+----------------------+
 | Symbol (input_ids)    | Section                 | Position                 | Scratchpad (0.0s)    |
 | 256-d frozen one-hot  | (token_type_ids)        | (position_ids)           | residual workspace   |
 | (L2 norm = 1)         | 16-d one-hot (norm = 1) | sinusoidal (norm = 1)    |                      |
 +-----------------------+-------------------------+--------------------------+----------------------+
```

- **Symbol slice (`256`-d, always active)**: frozen one-hot vector over `0..255` (`VOCAB_SIZE = 256`, exact L2 norm `1.0`).
- **Section slice (`16`-d, when `use_token_type=True`)**: frozen one-hot vector over `0..15` (`MAX_TOKEN_TYPES = 16`, exact L2 norm `1.0`).
- **Position slice (`d_position`-d, non-negative even `int`, default `32`; omitted when `d_position = 0`)**: parameter-free sinusoidal positional encoding computed in `float32` using base `256.0` (tuned for section-relative spans of `~0..250` rather than Vaswani et al.'s `10,000`). For `half_pos = d_position // 2` frequency pairs `j = 0 .. half_pos - 1` with `inv_freq_j = 256^(-j / half_pos)`, each `(sin, cos)` pair has squared norm `1`, and scaling by `1 / sqrt(half_pos)` gives exact L2 norm `1.0`.
- **Residual-stream scratchpad (`d_scratch >= 0`, default `208`; omitted when `d_scratch = 0`)**: zero-initialised orthogonal channels (`0.0`s) reserved as working memory in the residual stream (not chain-of-thought sequence tokens), so intermediate layers do not have to overwrite input slices.

Why this layout:
1. Every active input slice (`symbol`, `token_type`, `position`) has exact L2 norm `1.0`, so none dominates the first `RMSNorm`.
2. Frozen one-hot token directions in coordinates `0..255` never drift, allowing a parameter-free output head (`SubspaceLMHead`) to read back token logits directly. *(Note: a frozen embedding does not by itself stop Layer 0 projections or `RMSNorm` gains from learning per-symbol biases—preventing symbol memorisation depends on resampling alphabets in the data.)*
3. Omitted slices (`use_token_type=False` or `d_position=0`) are dropped rather than zero-padded, so `d_model = 256 + (16 if use_token_type else 0) + d_position + d_scratch`. When an experiment config sets `fixed_d_model = True`, any dropped `token_type` (`16`-d) or `position` (`d_position`-d) width is added into `effective_d_scratch` so total `d_model` (e.g. `512`) stays constant across embedding modes; setting `fixed_d_model = False` leaves `effective_d_scratch = d_scratch`.

## 2. Pre-LN Causal Transformer (`yessir/blocks.py`, `yessir/model.py`)

`Transformer` stacks `n_layers` (default `6`) Pre-LN `TransformerBlock`s between `SubspaceEmbedding` and an output head:

- **Pre-LN residual path (`TransformerBlock`)**: applies `x = x + attn(attn_norm(x))` followed by `x = x + ffn(ffn_norm(x))`, preserving an unrescaled identity path from `SubspaceEmbedding` to the output head.
- **`RMSNorm(d_model, eps=1e-6, gain=True)`**: normalises `x / sqrt(mean(x^2) + eps)` in `float32` (multiplied by a unit-initialised learned vector when `gain=True`) without subtracting the mean, preserving the zero origin of the residual stream.
- **Causal `MultiHeadSelfAttention` (`n_heads` default `8`, dividing `d_model`; `d_head = d_model // n_heads`, `use_ssmax` default `False`, `use_rope` default `False`)**: bias-free `q_proj`, `k_proj`, `v_proj`, and `out_proj` (`d_model -> d_model`) evaluated via `F.scaled_dot_product_attention`. Right-padded batches use `is_causal=True` directly; left-padded batches pass `build_causal_attention_mask(key_padding_mask)` (where leading `PAD` queries attend only to their own diagonal `k_pos == q_pos` so softmax stays finite without leaking into real queries).
  - **Optional 1D RoPE (`use_rope=True`, Su et al., 2021, `apply_rope`)**: requires an even `d_head` and adds zero trainable parameters or persistent state-dict buffers. After projecting `q`, `k`, `v` and before `KVCache.update` (so cached keys are stored pre-rotated), rotates half-split dimension pairs `(x1, x2) -> (x1 * cos - x2 * sin, x1 * sin + x2 * cos)` in `float32` using inverse frequencies `inv_freq_j = 10000^(-2j / d_head)` for `j = 0 .. d_head / 2 - 1` (`ROPE_BASE = 10_000.0`), then casts back to the input dtype (`float32` or `bfloat16`). Token positions are 0-indexed unpadded sequence indices derived from `n_visible - 1` (`attn_mask.sum(dim=-1) - 1` when masked, or `start_pos .. start_pos + T - 1` when unmasked), preserving exact right-padded, left-padded, and `KVCache` parity.
  - **Optional Scalable-Softmax (`use_ssmax=True`, Nakanishi 2025)**: each head has a 1D learned scalar `ssmax_scale` initialised to `0.2` (`≈ 1 / log(150)`, matching standard softmax's initial temperature around typical training lengths and excluded from weight decay alongside `RMSNorm` gains) and rescales `q` in `float32` via `(q.float() * ssmax_scale * log(n_visible)).to(q.dtype)` after optional RoPE/KV-cache update and before SDPA—where `n_visible` is the exact unpadded visible key count per query (`attn_mask.sum(dim=-1)` when masked, or `start_pos + 1 .. start_pos + T` when unmasked)—to counteract `1 / n` attention dispersion at longer sequence lengths while preserving fused SDPA and left-padded `KVCache` parity. Composes cleanly with `use_rope=True` because scalar multiplication commutes with rotation.
- **Bias-free `SwiGLUFeedForward` (`d_ff` default `1376`)**: computes `down_proj(silu(gate_proj(x)) * up_proj(x))` with no bias terms (avoiding constant offsets in the residual stream). At `d_model = 512`, `d_ff = 1376` (`43 * 32`) matches the parameter budget `(2 / 3) * 4 * 512` of a standard `4 * d_model` two-matrix FFN; callers varying `d_model` pass `d_ff` explicitly if they want FFN width to scale with `d_model`.
- **Weight initialisation (`reset_parameters`)**: every `nn.Linear` weight is drawn from `N(0, 0.02^2)`, `RMSNorm` gains start at `1.0`, and residual output projections (`attn.out_proj` and `ffn.down_proj`) are scaled by `1 / sqrt(2 * n_layers)` (Radford et al., 2019) so initial residual variance stays independent of depth.
- **Inference `KVCache`**: pre-allocates `(B, n_heads, max_seq_len, d_head)` per-layer key/value buffers for `@torch.no_grad()` decoding (`init_kv_cache`), supporting `truncate(seq_len)` (rewinding to a shared prefix across branched queries) and `select_rows(row_indices, max_seq_len=...)` (pruning finished rows during batched rollout).

## 3. Output Heads (`yessir/heads.py`)

`Transformer` dispatches on `HeadType`:

- **`SubspaceLMHead` (`HeadType.SUBSPACE_LM`, `d_model >= 256`, parameter-free)**:
  - Applies gain-free `RMSNorm(d_model, gain=False)` to `(B, T, d_model)` hidden states and slices `[:, :, :256]` to produce `(B, T, 256)` byte logits—computing dot products against the frozen unit-vector token basis in coordinates `0..255` with zero trainable weights.
  - *Initial self-copy bias*: at step 0, residual branch outputs are small so position `t`'s final hidden state is still dominated by `SubspaceEmbedding`'s input one-hot vector (`+1` at `input_ids[b, t]`), biasing initial logits toward repeating the current input token (just like Pre-LN weight-tied `norm(h) @ W_E^T`).
- **`ParallelClassificationHead` (`HeadType.PARALLEL_CLASSIFICATION`, `num_classes=(c_0, ..., c_{H-1})`)**:
  - Applies a learned `RMSNorm(d_model, gain=True)` followed by `H` untied bias-free linear heads `nn.Linear(d_model, c_h, bias=False)` (starting near uniform logits, `loss ≈ ln(c_h)` per head).
  - Supports two modes with the exact same parameters:
    1. **Per-position (`lengths=None`)**: normalises and projects all `T` positions to `H` tensors of shape `(B, T, c_h)` for single-pass teacher-forced supervision.
    2. **Single-step (`lengths` `(B,)` provided)**: indexes the final unpadded position `hidden_states[b, lengths[b] - 1]` of each row before normalising and projecting to `(B, c_h)` at `1 / T` projection cost (used during single-step training and step-by-step greedy generation).
