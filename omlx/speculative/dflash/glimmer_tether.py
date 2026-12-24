# SPDX-License-Identifier: Apache-2.0
"""Tether block drafter for Muse Glimmer 1.5 (Myron `Qwen4TetherModel`, target_family "glimmer").

The Tether drafts a block of tokens after the newest committed token (the bonus)
from three target features at the anchor (the position before the bonus):

- the target's backbone output after its final norm,
- the K/V of the target's upper full-attention layers (NoPE on Glimmer), read
  in place from the serving cache over a sink + local window,
- the target's embedding and lm_head, borrowed, never copied.

It keeps no KV cache of its own: per row it only remembers the last hidden.
The forward mirrors `myron/tether/model.py` (v4, hc_count 1, no PLE, no GDN
readout, no selector, top-k token feedback from slot 0). Logits are the raw
lm_head scores the Tether was trained against; Glimmer's output multiplier and
softcap are monotonic, so the greedy choice does not need them.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ...model_settings import MAX_LIGHTNING_MTP_DRAFT_TOKENS
from ...patches.mlx_lm_mtp import batch_generator as bg
from .depth import DepthStats, DraftDepthController
from .vocabulary import RECENT_TOKENS, DraftVocabulary

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class GlimmerTetherConfig:
    model_type: str = "qwen4_tether"
    tether_version: int = 4
    target_model_type: str = "muse_glimmer_text"
    target_family: str = "glimmer"
    hidden_size: int = 6656
    hc_count: int = 1
    use_anchor_residual: bool = False
    clamp_feedback_gate: bool = False
    d_draft: int = 1536
    intermediate_size: int = 3072
    num_draft_layers: int = 4
    max_block_size: int = 8
    default_block_size: int = 8
    target_kv_layer_ids: tuple[int, ...] = (39, 43, 47, 51)
    target_kv_nope: tuple[bool, ...] = ()
    target_num_kv_heads: int = 2
    target_head_dim: int = 128
    cross_num_q_heads: int = 8
    self_num_heads: int = 12
    self_head_dim: int = 128
    rotary_dim: int = 128
    rope_theta: float = 500_000.0
    kv_window_size: int = 128
    kv_sink_tokens: int = 8
    rms_norm_eps: float = 1e-5
    vocab_size: int = 202048
    shortlist_k: int = 64
    feedback_from_slot0: bool = True
    use_dynamic_conv: bool = True
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    split_swiglu_proj: bool = True
    feedback_dim: int = 768
    eos_token_id: int = 200001
    # Reader of the target caches: "tether" (learned q norm, tanh gate) or "glimmer" (GlimmerKvRead: the
    # target layer's own read with the Tether's projections).
    cross_reader: str = "tether"
    qk_scale_factor: float = 0.0
    reader_post_norm_eps: float = 1e-8
    # Per target KV layer: > 0 the window seen from each draft query's position, 0 the whole context up to
    # the anchor, < 0 the first 16 positions plus the newest |w| up to the anchor. Empty: kv_window_size /
    # kv_sink_tokens for every layer.
    target_kv_windows: tuple[int, ...] = ()
    # Draft slot s queries at anchor + query_pos_offset + s.
    query_pos_offset: int = 0
    use_token_feedback: bool = True
    # A second Glimmer reader per draft layer, read before the main one (Nemotron stage-A "SSM reader" analog):
    # aux_kv_layer_ids[i] with the local window aux_kv_windows[i]. Stage C/D checkpoints drop it.
    aux_kv_layer_ids: tuple[int, ...] = ()
    aux_kv_windows: tuple[int, ...] = ()
    # Dual-state output: pre_head_norm(anchor_hidden + out_proj(final_norm(h))) under use_anchor_residual.
    residual_output_norm: bool = False
    # Token-feedback cell input: state_norm(state) (True) or the raw state (False, the dual_state reference).
    # Absent: raw with a clamped feedback gate, normed otherwise (the checkpoints written before the flag).
    feedback_norm_state_input: bool | None = None
    # Features this runtime does not implement; a checkpoint that sets them is refused.
    use_gdn_state_readout: bool = False
    use_trilinear_selector: bool = False
    use_ple_ngram: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GlimmerTetherConfig:
        valid = {f.name for f in dataclasses.fields(cls)}
        merged = {k: v for k, v in d.items() if k in valid}
        for key in ("target_kv_layer_ids",):
            if key in merged:
                merged[key] = tuple(int(x) for x in merged[key])
        if "target_kv_nope" in merged:
            merged["target_kv_nope"] = tuple(bool(x) for x in merged["target_kv_nope"])
        if "target_kv_windows" in merged:
            merged["target_kv_windows"] = tuple(int(x) for x in merged["target_kv_windows"])
        for key in ("aux_kv_layer_ids", "aux_kv_windows"):
            if key in merged:
                merged[key] = tuple(int(x) for x in merged[key])
        cfg = cls(**merged)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        unsupported = [
            name
            for name in ("use_gdn_state_readout", "use_trilinear_selector", "use_ple_ngram")
            if getattr(self, name)
        ]
        if self.tether_version < 1 or self.hc_count != 1:
            unsupported.append(f"tether_version={self.tether_version} hc_count={self.hc_count}")
        if self.use_anchor_residual and self.tether_version != 1:
            unsupported.append("use_anchor_residual outside tether_version 1")
        if self.aux_kv_layer_ids and self.cross_reader != "glimmer":
            unsupported.append("aux_kv_layer_ids without the glimmer reader")
        if self.tether_version == 1 and self.cross_reader != "glimmer":
            unsupported.append("tether_version 1 without the glimmer reader")
        if unsupported:
            raise ValueError(f"Glimmer Tether runtime does not support: {', '.join(unsupported)}")

    def layer_nope(self, index: int) -> bool:
        return bool(self.target_kv_nope[index]) if index < len(self.target_kv_nope) else False

    def layer_window(self, index: int) -> int:
        return int(self.target_kv_windows[index]) if index < len(self.target_kv_windows) else int(self.kv_window_size)

    def aux_window(self, index: int) -> int:
        return int(self.aux_kv_windows[index]) if index < len(self.aux_kv_windows) else 2048

    @property
    def feedback_normed_state(self) -> bool:
        if self.feedback_norm_state_input is None:
            return not self.clamp_feedback_gate
        return bool(self.feedback_norm_state_input)


def is_glimmer_tether_config(config: dict[str, Any]) -> bool:
    return config.get("model_type") == "qwen4_tether" and (
        config.get("target_family") == "glimmer"
        or config.get("target_model_type") == "muse_glimmer_text"
    )


# --- modules (names mirror the Myron state dict) ------------------------------


class ZeroCenteredRMSNorm(nn.Module):
    """`(1 + w) * x * rsqrt(mean(x^2) + eps)` in float32, cast back."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = mx.zeros((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        normed = xf * mx.rsqrt(mx.mean(mx.square(xf), axis=-1, keepdims=True) + self.eps)
        return (normed * (1.0 + self.weight.astype(mx.float32))).astype(x.dtype)


class PerStreamZeroCenteredRMSNorm(nn.Module):
    def __init__(self, hc_count: int, hidden_size: int, eps: float):
        super().__init__()
        self.hc_count, self.hidden_size, self.eps = hc_count, hidden_size, eps
        self.weight = mx.zeros((hc_count, hidden_size))

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        xf = x.reshape(*shape[:-1], self.hc_count, self.hidden_size).astype(mx.float32)
        normed = xf * mx.rsqrt(mx.mean(mx.square(xf), axis=-1, keepdims=True) + self.eps)
        return (normed * (1.0 + self.weight.astype(mx.float32))).astype(x.dtype).reshape(shape)


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_partial_neox_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    rot = cos.shape[-1]
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    rotated = x_rot * cos + _rotate_half(x_rot) * sin
    return mx.concatenate([rotated, x_pass], axis=-1) if x_pass.shape[-1] else rotated


class GroupedDynamicCausalConv(nn.Module):
    """Input-dependent grouped causal convolution over the block axis (two kernel sets)."""

    def __init__(self, hidden_size: int, kernel_size: int, group_size: int):
        super().__init__()
        self.hidden_size, self.kernel_size, self.group_size = hidden_size, kernel_size, group_size
        self.groups = hidden_size // group_size
        self.base_kernel = mx.zeros((2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * self.groups, bias=False)

    def _convolve(self, hidden: mx.array, dyn: mx.array, set_idx: int) -> mx.array:
        """`hidden: [N, K, H]`, `dyn: [N, K, 2, KS, G]`."""
        n, k_len, _ = hidden.shape
        blocks = hidden.reshape(n, k_len, self.groups, self.group_size).astype(mx.float32)
        base = self.base_kernel[set_idx].astype(mx.float32).reshape(self.kernel_size, self.groups, self.group_size)
        dyn_f = dyn[:, :, set_idx].astype(mx.float32)[..., None]  # [N, K, KS, G, 1]
        acc = None
        for offset in range(self.kernel_size):
            if offset == 0:
                vals = blocks
            elif offset < k_len:
                vals = mx.pad(blocks[:, :-offset], [(0, 0), (offset, 0), (0, 0), (0, 0)])
            else:
                continue
            term = (base[offset][None, None] + dyn_f[:, :, offset]) * vals
            acc = term if acc is None else acc + term
        return acc.astype(hidden.dtype).reshape(hidden.shape)

    def prepare(self, hidden: mx.array) -> tuple[mx.array, mx.array]:
        shape = hidden.shape
        flat = hidden.reshape(-1, shape[-2], shape[-1])
        dyn = self.kernel_projection(flat).reshape(
            flat.shape[0], flat.shape[1], 2, self.kernel_size, self.groups
        )
        return self._convolve(flat, dyn, 0).reshape(shape), dyn

    def finish(self, hidden: mx.array, dyn: mx.array) -> mx.array:
        shape = hidden.shape
        flat = hidden.reshape(-1, shape[-2], shape[-1])
        return self._convolve(flat, dyn, 1).reshape(shape)


class TargetKvCrossAttention(nn.Module):
    def __init__(self, cfg: GlimmerTetherConfig, nope: bool):
        super().__init__()
        self.nope = nope
        self.num_kv_heads = cfg.target_num_kv_heads
        self.num_q_heads = cfg.cross_num_q_heads
        self.head_dim = cfg.target_head_dim
        self.scale = self.head_dim**-0.5
        self.pre_norm = ZeroCenteredRMSNorm(cfg.d_draft, cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.d_draft, self.num_q_heads * self.head_dim, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, cfg.d_draft, bias=False)
        self.gate = mx.ones((cfg.d_draft,))

    def __call__(self, h, keys, values, cos_sin, mask=None):
        """`h: [B, K, d]`, `keys/values: [B, H_kv, L, D]`, `mask: [B, 1, K, L]` bool or None."""
        batch, k_len, _ = h.shape
        q = self.q_proj(self.pre_norm(h)).reshape(batch, k_len, self.num_q_heads, self.head_dim)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        if not self.nope:
            q = _apply_partial_neox_rope(q, *cos_sin)
        out = mx.fast.scaled_dot_product_attention(
            q, keys.astype(q.dtype), values.astype(q.dtype), scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(batch, k_len, -1)
        return self.o_proj(out) * mx.tanh(self.gate).astype(h.dtype)


class BlockSelfAttention(nn.Module):
    def __init__(self, cfg: GlimmerTetherConfig):
        super().__init__()
        self.num_heads, self.head_dim = cfg.self_num_heads, cfg.self_head_dim
        self.scale = self.head_dim**-0.5
        self.pre_norm = ZeroCenteredRMSNorm(cfg.d_draft, cfg.rms_norm_eps)
        self.qkv_proj = nn.Linear(cfg.d_draft, 3 * cfg.d_draft, bias=False)
        self.o_proj = nn.Linear(cfg.d_draft, cfg.d_draft, bias=False)
        self.adj_proj = nn.Linear(cfg.d_draft, cfg.d_draft, bias=False)
        self.adj_gate = mx.ones((cfg.d_draft,))

    def forward_prenormed(self, normed: mx.array) -> mx.array:
        batch, k_len, d = normed.shape
        q, k, v = mx.split(self.qkv_proj(normed), 3, axis=-1)
        q, k, v = (
            t.reshape(batch, k_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3) for t in (q, k, v)
        )
        attn = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask="causal" if k_len > 1 else None
        )
        out = self.o_proj(attn.transpose(0, 2, 1, 3).reshape(batch, k_len, d))
        if k_len > 1:
            prev = mx.pad(normed[:, :-1], [(0, 0), (1, 0), (0, 0)])
            out = out + self.adj_proj(prev) * mx.tanh(self.adj_gate).astype(normed.dtype)
        return out


class GlimmerKvRead(nn.Module):
    """Reads a Glimmer attention layer's cache the way the layer itself reads it (Myron GlimmerKvRead).

    q = rms(q_proj(pre_norm(h))) * qk_scale_factor (scaleless RMSNorm over head_dim; the stored keys are
    already normed), RoPE at the draft position on local layers (their keys are stored rotated), logits
    q.k * head_dim^-0.5, read * sigmoid(gate_proj(pre_norm(h))), o_proj, then a centered RMSNorm. The
    projections are the Tether's own; none of the target's weights is used.
    """

    def __init__(self, cfg: GlimmerTetherConfig, nope: bool):
        super().__init__()
        d = cfg.d_draft
        self.nope = nope
        self.num_kv_heads = cfg.target_num_kv_heads
        self.num_q_heads = cfg.cross_num_q_heads
        self.head_dim = cfg.target_head_dim
        self.scale = self.head_dim**-0.5
        self.qk_scale = float(cfg.qk_scale_factor or 1.0)
        self.eps = cfg.rms_norm_eps
        self.rotary_dim = cfg.rotary_dim
        self.rope_theta = cfg.rope_theta
        self.pre_norm = ZeroCenteredRMSNorm(d, cfg.rms_norm_eps)
        self.q_proj = nn.Linear(d, self.num_q_heads * self.head_dim, bias=False)
        self.gate_proj = nn.Linear(d, self.num_q_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, d, bias=False)
        self.post_norm = ZeroCenteredRMSNorm(d, cfg.reader_post_norm_eps)

    def query(self, x: mx.array, qpos0: mx.array) -> mx.array:
        """x [B, K, d] (pre-normed) -> q [B, H, K, D] at positions qpos0 .. qpos0+K-1."""
        b, k, _ = x.shape
        q = self.q_proj(x).reshape(b, k, self.num_q_heads, self.head_dim).astype(mx.float32)
        q = (q * mx.rsqrt(mx.mean(mx.square(q), axis=-1, keepdims=True) + self.eps) * self.qk_scale).astype(x.dtype)
        q = q.transpose(0, 2, 1, 3)
        if not self.nope:
            q = mx.fast.rope(q, self.rotary_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=qpos0)
        return q

    def finish(self, x: mx.array, attended: mx.array) -> mx.array:
        b, k, _ = x.shape
        att = attended.transpose(0, 2, 1, 3).reshape(b, k, -1)
        att = att * mx.sigmoid(self.gate_proj(x))
        return self.post_norm(self.o_proj(att))


class SwiGluMlp(nn.Module):
    def __init__(self, cfg: GlimmerTetherConfig):
        super().__init__()
        self.split_proj = cfg.split_swiglu_proj
        self.pre_norm = ZeroCenteredRMSNorm(cfg.d_draft, cfg.rms_norm_eps)
        if self.split_proj:
            self.gate_proj = nn.Linear(cfg.d_draft, cfg.intermediate_size, bias=False)
            self.up_proj = nn.Linear(cfg.d_draft, cfg.intermediate_size, bias=False)
        else:
            self.gate_up_proj = nn.Linear(cfg.d_draft, 2 * cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.d_draft, bias=False)

    def forward_prenormed(self, normed: mx.array) -> mx.array:
        if self.split_proj:
            gate, up = self.gate_proj(normed), self.up_proj(normed)
        else:
            gate, up = mx.split(self.gate_up_proj(normed), 2, axis=-1)
        return self.down_proj(nn.silu(gate) * up)


class TokenFeedbackCell(nn.Module):
    def __init__(self, cfg: GlimmerTetherConfig):
        super().__init__()
        self.eff_dim = cfg.feedback_dim if cfg.feedback_dim > 0 else cfg.d_draft
        self.clamp_gate = cfg.clamp_feedback_gate
        self.u_norm = ZeroCenteredRMSNorm(cfg.d_draft, cfg.rms_norm_eps)
        if cfg.feedback_dim > 0:
            self.u_proj = nn.Linear(cfg.d_draft, self.eff_dim, bias=False)
        self.tok_proj = nn.Linear(cfg.hidden_size, self.eff_dim, bias=False)
        self.gate_up = nn.Linear(3 * self.eff_dim, 2 * self.eff_dim, bias=False)
        self.state_proj = nn.Linear(self.eff_dim, self.eff_dim, bias=False)
        self.state_norm = ZeroCenteredRMSNorm(self.eff_dim, cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.eff_dim, cfg.hidden_size, bias=False)
        self.gate = mx.full((cfg.hidden_size,), 0.5)
        self.normed_state = cfg.feedback_normed_state

    def project_u(self, u: mx.array) -> mx.array:
        normed = self.u_norm(u)
        return self.u_proj(normed) if "u_proj" in self else normed

    def step(self, u_feat, prev_tok_emb, state):
        t_feat = self.tok_proj(prev_tok_emb)
        s_in = self.state_norm(state) if self.normed_state else state
        g, up = mx.split(self.gate_up(mx.concatenate([u_feat, t_feat, s_in], axis=-1)), 2, axis=-1)
        state = state + self.state_proj(nn.silu(g) * up)
        gate = mx.tanh(self.gate) if self.clamp_gate else self.gate
        return self.out_proj(self.state_norm(state)) * gate.astype(u_feat.dtype), state


class TetherLayer(nn.Module):
    def __init__(self, cfg: GlimmerTetherConfig, index: int):
        super().__init__()
        if cfg.cross_reader == "glimmer":
            self.ctx_attn = GlimmerKvRead(cfg, cfg.layer_nope(index))
            if index < len(cfg.aux_kv_layer_ids):
                self.aux_attn = GlimmerKvRead(cfg, False)
        else:
            self.ctx_attn = TargetKvCrossAttention(cfg, cfg.layer_nope(index))
        self.blk_attn = BlockSelfAttention(cfg)
        self.mlp = SwiGluMlp(cfg)
        if cfg.use_dynamic_conv:
            self.attention_conv = GroupedDynamicCausalConv(cfg.d_draft, cfg.conv_kernel_size, cfg.conv_group_size)
            self.mlp_conv = GroupedDynamicCausalConv(cfg.d_draft, cfg.conv_kernel_size, cfg.conv_group_size)

    def __call__(self, h, keys, values, cos_sin, mask=None):
        h = h + self.ctx_attn(h, keys, values, cos_sin, mask)
        return self._block_and_mlp(h)

    def _block_and_mlp(self, h):
        normed = self.blk_attn.pre_norm(h)
        if "attention_conv" in self:
            x, dyn = self.attention_conv.prepare(normed)
            h = h + self.attention_conv.finish(self.blk_attn.forward_prenormed(x), dyn)
        else:
            h = h + self.blk_attn.forward_prenormed(normed)
        normed = self.mlp.pre_norm(h)
        if "mlp_conv" in self:
            x, dyn = self.mlp_conv.prepare(normed)
            h = h + self.mlp_conv.finish(self.mlp.forward_prenormed(x), dyn)
        else:
            h = h + self.mlp.forward_prenormed(normed)
        return h


def _cross_query(attn: TargetKvCrossAttention, h: mx.array, cos_sin) -> mx.array:
    batch, k_len, _ = h.shape
    q = attn.q_proj(attn.pre_norm(h)).reshape(batch, k_len, attn.num_q_heads, attn.head_dim)
    q = attn.q_norm(q).transpose(0, 2, 1, 3)
    return q if cos_sin is None else _apply_partial_neox_rope(q, *cos_sin)


def _layer_rest(layer: TetherLayer, h: mx.array, attended: mx.array) -> mx.array:
    attn = layer.ctx_attn
    batch, k_len, _ = h.shape
    out = attended.transpose(0, 2, 1, 3).reshape(batch, k_len, -1)
    h = h + attn.o_proj(out) * mx.tanh(attn.gate).astype(h.dtype)
    return layer._block_and_mlp(h)


class GlimmerTetherModel(nn.Module):
    def __init__(self, cfg: GlimmerTetherConfig):
        super().__init__()
        self.config = cfg
        d = cfg.d_draft
        self.enorm = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if cfg.tether_version == 1:
            # Input: in_proj(cat(enorm(slot token), hnorm(anchor hidden))) + slot embedding; slot 0's token
            # is the bonus token, later slots carry a learned mask embedding.
            self.hnorm = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.in_proj = nn.Linear(2 * cfg.hidden_size, d, bias=False)
            self.mask_embeddings = mx.zeros((cfg.max_block_size, cfg.hidden_size))
        else:
            self.hc_norm = PerStreamZeroCenteredRMSNorm(cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps)
            self.hc_proj = nn.Linear(cfg.hc_count * cfg.hidden_size, 2 * d, bias=False)
            self.tok_in_proj = nn.Linear(cfg.hidden_size, d, bias=False)
            self.slot_hc_gate = mx.ones((cfg.max_block_size, d))
            self.slot_ctx_bias = mx.zeros((cfg.max_block_size, d))
            self.slot_ctx_scale = mx.full((cfg.max_block_size, d), 0.5)
            self.slot_bonus_gate = mx.ones((cfg.max_block_size, d))
        self.slot_embeddings = mx.zeros((cfg.max_block_size, d))
        self.layers = [TetherLayer(cfg, i) for i in range(cfg.num_draft_layers)]
        self.final_norm = ZeroCenteredRMSNorm(d, cfg.rms_norm_eps)
        self.out_proj = nn.Linear(d, cfg.hidden_size, bias=False)
        if not cfg.use_anchor_residual or cfg.residual_output_norm:
            self.pre_head_norm = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if cfg.use_token_feedback:
            self.token_feedback = TokenFeedbackCell(cfg)
        # Not a module child: compiled functions stay out of the parameter tree.
        object.__setattr__(self, "_compiled", {})
        self._inv_freq = 1.0 / (
            cfg.rope_theta ** (mx.arange(0, cfg.rotary_dim, 2, dtype=mx.float32) / cfg.rotary_dim)
        )

    @property
    def dtype(self) -> mx.Dtype:
        return self.slot_embeddings.dtype

    def rope_cos_sin(self, anchor_pos: mx.array, k_blk: int, dtype) -> tuple[mx.array, mx.array]:
        """`anchor_pos: [B]` -> cos/sin `[B, 1, K, rotary_dim]` at positions anchor + slot."""
        pos = anchor_pos.astype(mx.float32)[:, None] + mx.arange(k_blk, dtype=mx.float32)[None]
        freqs = pos[..., None] * self._inv_freq
        emb = mx.concatenate([freqs, freqs], axis=-1)
        return mx.cos(emb).astype(dtype)[:, None], mx.sin(emb).astype(dtype)[:, None]

    def materialize(self) -> None:
        """Evaluate every array the model holds, buffers included.

        The engine loads drafters on one thread and drafts on another, each with
        its own thread-local stream. A lazy array keeps the stream it was built
        on, and evaluating it on a thread without that stream fails.
        """
        mx.eval(self.parameters(), self._inv_freq)

    def _fn(self, name: str, build):
        # Compiled traces are per thread: each thread drafts on its own stream.
        key = (name, threading.get_ident())
        fn = self._compiled.get(key)
        if fn is None:
            fn = self._compiled[key] = mx.compile(build())
        return fn

    def _encode(self, bonus_emb, anchor_hidden, k_blk):
        dt = self.dtype
        if self.config.tether_version == 1:
            bonus = bonus_emb.astype(dt)[:, None]
            if k_blk > 1:
                masks = mx.broadcast_to(self.mask_embeddings[1:k_blk][None], (bonus.shape[0], k_blk - 1, bonus.shape[-1]))
                slot_tokens = mx.concatenate([bonus, masks.astype(dt)], axis=1)
            else:
                slot_tokens = bonus
            anchor = mx.broadcast_to(self.hnorm(anchor_hidden.astype(dt))[:, None], slot_tokens.shape)
            h = self.in_proj(mx.concatenate([self.enorm(slot_tokens), anchor], axis=-1))
            return h + self.slot_embeddings[:k_blk]
        hc_val, hc_ctx = mx.split(self.hc_proj(self.hc_norm(anchor_hidden.astype(dt))), 2, axis=-1)
        b_feat = self.tok_in_proj(self.enorm(bonus_emb.astype(dt)))
        return (
            hc_val[:, None] * self.slot_hc_gate[:k_blk]
            + nn.silu(hc_ctx[:, None] + self.slot_ctx_bias[:k_blk]) * self.slot_ctx_scale[:k_blk]
            + b_feat[:, None] * self.slot_bonus_gate[:k_blk]
            + self.slot_embeddings[:k_blk]
        )

    def forward_features_fast(self, bonus_emb, anchor_hidden, kv_pairs, anchor_pos, k_blk, masks=None):
        """`forward_features` with the element-wise chains compiled into few kernels.

        Each layer runs as: compiled query projection, the context attention, then
        one compiled residual + block attention + MLP (with their convolutions).
        The window length only reaches the attention, so the compiled parts keep
        one trace per block size.
        """
        dt = self.dtype
        h = self._fn(f"encode{k_blk}", lambda: lambda e, a: self._encode(e, a, k_blk))(bonus_emb, anchor_hidden)
        if self.config.cross_reader == "glimmer":
            return self._reader_features(h, kv_pairs, anchor_pos, k_blk, anchor_hidden)
        cos_sin = self.rope_cos_sin(anchor_pos, k_blk, dt)
        for i, layer in enumerate(self.layers):
            attn = layer.ctx_attn
            if attn.nope:
                q = self._fn(f"q{i}", lambda attn=attn: lambda x: _cross_query(attn, x, None))(h)
            else:
                q = self._fn(f"qr{i}", lambda attn=attn: lambda x, c, s: _cross_query(attn, x, (c, s)))(h, *cos_sin)
            keys, values = kv_pairs[i]
            out = mx.fast.scaled_dot_product_attention(
                q, keys.astype(q.dtype), values.astype(q.dtype), scale=attn.scale,
                mask=None if masks is None else masks[i],
            )
            h = self._fn(f"rest{i}", lambda layer=layer: lambda x, o: _layer_rest(layer, x, o))(h, out)
        tail = self._fn("tail", lambda: lambda x: self.pre_head_norm(self.out_proj(self.final_norm(x))))
        return h, tail(h)

    def _base_hidden(self, h, anchor_hidden):
        projected = self.out_proj(self.final_norm(h))
        if not self.config.use_anchor_residual:
            return self.pre_head_norm(projected)
        base = anchor_hidden.astype(projected.dtype)[:, None] + projected
        return self.pre_head_norm(base) if self.config.residual_output_norm else base

    def _reader_features(self, h, reads, anchor_pos, k_blk, anchor_hidden=None):
        """Layers with the Glimmer reader: reads[i] attends the target's cache of layer i; an auxiliary
        reader of layer i reads reads[n_main + i] first."""
        qpos0 = (anchor_pos.reshape(()) + int(self.config.query_pos_offset)).astype(mx.int32)
        n_main = len(self.config.target_kv_layer_ids)
        for i, layer in enumerate(self.layers):
            if "aux_attn" in layer:
                aux = layer.aux_attn
                x = self._fn(f"an{i}", lambda aux=aux: lambda a: aux.pre_norm(a))(h)
                q = self._fn(f"aq{i}", lambda aux=aux: lambda a, p: aux.query(a, p))(x, qpos0)
                o = reads[n_main + i](q)
                h = self._fn(f"ar{i}", lambda aux=aux: lambda a, xx, oo: a + aux.finish(xx, oo))(h, x, o)
            attn = layer.ctx_attn
            x = self._fn(f"rn{i}", lambda attn=attn: lambda a: attn.pre_norm(a))(h)
            q = self._fn(f"rq{i}", lambda attn=attn: lambda a, p: attn.query(a, p))(x, qpos0)
            o = reads[i](q)
            h = self._fn(f"rr{i}", lambda layer=layer: lambda a, xx, oo: layer._block_and_mlp(a + layer.ctx_attn.finish(xx, oo)))(h, x, o)
        if anchor_hidden is None:
            anchor_hidden = mx.zeros((h.shape[0], self.config.hidden_size), dtype=h.dtype)
        tail = self._fn("tail", lambda: lambda x, a: self._base_hidden(x, a))
        return h, tail(h, anchor_hidden)

    def forward_features(self, bonus_emb, anchor_hidden, kv_pairs, anchor_pos, k_blk, masks=None):
        """`bonus_emb, anchor_hidden: [B, H]` -> `(u_slots [B, K, d], base_hidden [B, K, H])`."""
        dt = self.dtype
        hc_val, hc_ctx = mx.split(self.hc_proj(self.hc_norm(anchor_hidden.astype(dt))), 2, axis=-1)
        b_feat = self.tok_in_proj(self.enorm(bonus_emb.astype(dt)))
        h = (
            hc_val[:, None] * self.slot_hc_gate[:k_blk]
            + nn.silu(hc_ctx[:, None] + self.slot_ctx_bias[:k_blk]) * self.slot_ctx_scale[:k_blk]
            + b_feat[:, None] * self.slot_bonus_gate[:k_blk]
            + self.slot_embeddings[:k_blk]
        )
        cos_sin = self.rope_cos_sin(anchor_pos, k_blk, dt)
        for i, layer in enumerate(self.layers):
            keys, values = kv_pairs[i]
            h = layer(h, keys, values, cos_sin, None if masks is None else masks[i])
        base_hidden = self.pre_head_norm(self.out_proj(self.final_norm(h)))
        return h, base_hidden


def load_glimmer_tether_model(path: str | Path, dtype: mx.Dtype | None = mx.bfloat16) -> GlimmerTetherModel:
    """Build the model from a Myron checkpoint dir (config.json + model.safetensors)."""
    local = Path(path)
    cfg = GlimmerTetherConfig.from_dict(json.loads((local / "config.json").read_text()))
    model = GlimmerTetherModel(cfg)
    weights: dict[str, mx.array] = {}
    for shard in sorted(local.glob("*.safetensors")):
        weights.update(mx.load(str(shard)))
    if not weights:
        raise FileNotFoundError(f"No .safetensors files in {local}")
    weights = {k: v for k, v in weights.items() if not k.startswith("rotary_emb.")}
    if dtype is not None:
        weights = {k: v.astype(dtype) for k, v in weights.items()}
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return model


# --- target access --------------------------------------------------------


_LPAD_MEMO: dict[tuple[int, int], int] = {}


def _row_extent(inner: Any, row: int) -> tuple[int, int]:
    """Physical `(start, end)` columns of a row's tokens, from host bookkeeping only.

    A batch cache's per-row offsets live on the device; reading them would wait
    for every queued kernel. The written end is a host int and the row's left
    padding is fixed until the batch changes, so it is read once per padding array.
    """
    offset = inner.offset
    if isinstance(offset, int):
        return 0, offset
    row_ends = getattr(inner, "_row_ends", None)
    if row_ends is not None:
        end = int(row_ends[row])
    elif isinstance(getattr(inner, "_phys_end", None), int):
        end = int(inner._phys_end)
    else:
        end = int(inner._idx)
    pads = getattr(inner, "left_padding", None)
    if pads is None:
        return 0, end
    key = (id(pads), row)
    lpad = _LPAD_MEMO.get(key)
    if lpad is None:
        if len(_LPAD_MEMO) > 4096:
            _LPAD_MEMO.clear()
        lpad = _LPAD_MEMO[key] = int(pads[row].item())
    return lpad, end


def _raw_kv(cache: Any):
    inner = getattr(cache, "kv_cache", cache)
    raw_k = getattr(inner, "_keys", None)
    raw_v = getattr(inner, "_values", None)
    if raw_k is None or raw_v is None:
        raw_k, raw_v = inner.keys, inner.values
    return inner, raw_k, raw_v


def window_spans(start: int, end: int, anchors: int, window: int, sink: int) -> list[tuple[int, int]]:
    """Physical columns that cover the attended window of every anchor in the last `anchors` positions.

    Training attends positions `<= anchor` among the first `sink` and the newest
    `window - sink` (all of them while the context fits the window).
    """
    local = window - sink if sink > 0 else window
    lo = max(start, end - anchors - local + 1)
    if sink <= 0:
        return [(lo, end)]
    if lo > start + sink:
        return [(start, start + sink), (lo, end)]
    return [(start, end)]


def _row_window(cache: Any, row: int, window: int, sink: int):
    inner, raw_k, raw_v = _raw_kv(cache)
    start, end = _row_extent(inner, row)
    return inner, (raw_k, raw_v), window_spans(start, end, 1, window, sink), end - start


def _slice_tokens(state: Any, row: int, spans: list[tuple[int, int]]):
    """Token columns of one row from a dense `[B, H, T, D]` array or a packed state."""
    if isinstance(state, mx.array):
        parts = [state[row : row + 1, :, a:b] for a, b in spans]
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
    fields = []
    for field in state:
        parts = [field[row : row + 1, :, a:b] for a, b in spans]
        fields.append(parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2))
    return type(state)(*fields)


def _gather_kv(inner, raw_k, raw_v, row, spans, dtype):
    keys, values = _slice_tokens(raw_k, row, spans), _slice_tokens(raw_v, row, spans)
    if not isinstance(keys, mx.array):
        if getattr(inner, "key_codec", None) is None:
            inner.rebuild_codecs(*inner.state)
        keys = inner.key_codec.dequantize(keys)
        values = inner.value_codec.dequantize(values)
    return keys.astype(dtype), values.astype(dtype)


def read_target_kv(cache: Any, row: int, window: int, sink: int, dtype) -> tuple[mx.array, mx.array, int]:
    """Return the attended `(K, V)` of one row `[1, H_kv, n, D]` and its logical length.

    Dense caches are sliced without copying the cache; 8-bit/4-bit packed caches
    (affine, TurboQuant) dequantize only the window.
    """
    inner, (raw_k, raw_v), spans, length = _row_window(cache, row, window, sink)
    keys, values = _gather_kv(inner, raw_k, raw_v, row, spans, dtype)
    return keys, values, length


def read_target_kv_for_anchor(cache: Any, row: int, window: int, sink: int, anchors: int, anchor_pos: mx.array, dtype):
    """K/V and a mask for an anchor known only on the device, among the newest `anchors` positions.

    Returns `(K, V, mask [1, 1, 1, n])`; the mask keeps exactly the window of `anchor_pos`.
    """
    inner, raw_k, raw_v = _raw_kv(cache)
    start, end = _row_extent(inner, row)
    spans = window_spans(start, end, anchors, window, sink)
    keys, values = _gather_kv(inner, raw_k, raw_v, row, spans, dtype)
    pos = mx.concatenate([mx.arange(a - start, b - start, dtype=mx.int32) for a, b in spans])
    local = window - sink if sink > 0 else window
    anc = anchor_pos.reshape(1, 1).astype(mx.int32)
    keep = (pos[None] <= anc) & (pos[None] > anc - local)
    if sink > 0:
        keep = keep | ((pos[None] < sink) & (pos[None] <= anc))
    return keys, values, keep.reshape(1, 1, 1, -1)


# Scores the C candidate rows of a quantized lm_head against the feedback delta,
# plus their base logits: one simdgroup per candidate, each lane dequantizing a
# strided share of the row's words.
_PICK_SOURCE = """
    constexpr int VPW = 32 / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr int WORDS = H / VPW;
    uint lane = thread_index_in_simdgroup;
    uint c = threadgroup_position_in_grid.x;
    uint row = ids[c];
    const device uint32_t* w = wq + ulong(row) * WORDS;
    const device T* sc = scales + ulong(row) * (H / GS);
    const device T* bi = biases + ulong(row) * (H / GS);
    float acc = 0.0f;
    for (int word = int(lane); word < WORDS; word += 32) {
        uint32_t packed = w[word];
        int col0 = word * VPW;
        float s = float(sc[col0 / GS]);
        float b = float(bi[col0 / GS]);
        for (int v = 0; v < VPW; ++v) {
            float q = float((packed >> (v * BITS)) & MASK);
            acc += (s * q + b) * float(delta[col0 + v]);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) scores[c] = acc + base[c];
"""
_PICK_KERNEL = None


def fused_pick(qhead: nn.QuantizedLinear, delta: mx.array, ids: mx.array, base: mx.array) -> tuple[mx.array, mx.array]:
    """Score one row's candidates (`delta: [H]`, `ids: [C]`, `base: [C]`) and return `(token [1], scores [C])`."""
    global _PICK_KERNEL
    if _PICK_KERNEL is None:
        _PICK_KERNEL = mx.fast.metal_kernel(
            name="omlx_tether_pick",
            input_names=["delta", "ids", "base", "wq", "scales", "biases"],
            output_names=["scores"],
            source=_PICK_SOURCE,
        )
    n_cand = int(ids.shape[0])
    (scores,) = _PICK_KERNEL(
        inputs=[delta, ids, base, qhead.weight, qhead.scales, qhead.biases],
        template=[
            ("T", qhead.scales.dtype),
            ("H", int(delta.shape[0])),
            ("BITS", int(qhead.bits)),
            ("GS", int(qhead.group_size)),
        ],
        grid=(32 * n_cand, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_cand,)],
        output_dtypes=[mx.float32],
    )
    token = mx.take(ids, mx.argmax(scores, keepdims=True))
    return token, scores


def _fused_pick_eligible(qhead, delta: mx.array) -> bool:
    return (
        qhead is not None
        and mx.default_device() == mx.gpu
        and delta.shape[0] == 1
        and int(qhead.bits) in (2, 4, 8)
        and int(delta.shape[-1]) % int(qhead.group_size) == 0
        and int(qhead.group_size) % (32 // int(qhead.bits)) == 0
    )


def _affine_head(lm_head: Any):
    for cand in (lm_head, getattr(lm_head, "_orig_linear", None)):
        if isinstance(cand, nn.QuantizedLinear) and getattr(cand, "mode", "affine") == "affine" and "bias" not in cand:
            return cand
    return None


def _ring_positions(inner: Any, size: int, length: int) -> mx.array:
    """Absolute position of every column of row 0 of a rotating (sliding) cache; -1 where no token is."""
    idx = int(inner._idx)
    offset = inner.offset if isinstance(inner.offset, int) else int(getattr(inner, "_offset", idx))
    rotated = bool(inner.rotated) if hasattr(inner, "rotated") else (offset > size and idx < size)
    cols = mx.arange(size, dtype=mx.int32)
    if rotated:
        # A wrapped ring holds the oldest positions from the write index on.
        return mx.where(cols < idx, length - idx + cols, length - idx + cols - size)
    return mx.where(cols < idx, length - idx + cols, -1)


def target_read(cache: Any, row: int, window: int, length: int, k_blk: int, query_pos_offset: int, scale: float,
                dtype) -> Any:
    """A read of one target layer's live cache for K draft queries; returns q [1, H, K, D] -> [1, H, K, D].

    window > 0: the layer's own sliding window seen from each draft query (anchor + offset + s), keys up
    to the anchor, read in place from the rotating cache (column order is not position order once it
    wraps); 0: the whole context, through the cache's own attention (8-bit KV is read packed); < 0: the
    first 16 positions plus the newest |window|. The anchor is the newest committed position.
    """
    inner, raw_k, raw_v = _raw_kv(cache)
    anchor = length - 1
    if window > 0:
        if hasattr(inner, "max_size") and hasattr(inner, "_idx"):
            size = int(raw_k.shape[2]) if isinstance(raw_k, mx.array) else int(raw_k[0].shape[2])
            pos = _ring_positions(inner, size, length)
            keys, values = _gather_kv(inner, raw_k, raw_v, row, [(0, size)], dtype)
        else:
            start, end = _row_extent(inner, row)
            pos = mx.arange(end - start, dtype=mx.int32)
            keys, values = _gather_kv(inner, raw_k, raw_v, row, [(start, end)], dtype)
        qpos = anchor + query_pos_offset + mx.arange(k_blk, dtype=mx.int32)[:, None]
        keep = (pos[None] >= 0) & (pos[None] <= anchor) & (pos[None] > qpos - window)
        mask = keep.reshape(1, 1, k_blk, -1)
        return lambda q: mx.fast.scaled_dot_product_attention(
            q, keys.astype(q.dtype), values.astype(q.dtype), scale=scale, mask=mask)
    start, end = _row_extent(inner, row)
    if window == 0:
        if getattr(inner, "key_codec", None) is not None and callable(getattr(inner, "attention", None)) and row == 0:
            return lambda q: inner.attention(q, scale=scale)
        keys, values = _gather_kv(inner, raw_k, raw_v, row, [(start, end)], dtype)
    else:
        spans = window_spans(start, end, 1, 16 - window, 16)
        keys, values = _gather_kv(inner, raw_k, raw_v, row, spans, dtype)
    return lambda q: mx.fast.scaled_dot_product_attention(q, keys.astype(q.dtype), values.astype(q.dtype), scale=scale)


def tether_draft(
    model: GlimmerTetherModel,
    *,
    embed_tokens,
    lm_head,
    anchor_hidden: mx.array,
    bonus_id: mx.array,
    kv_pairs,
    anchor_pos: mx.array,
    k_blk: int,
    masks=None,
    return_scores: bool = False,
    vocabulary=None,
    head_rows=None,
):
    """Greedy block draft with top-k token feedback. `anchor_hidden: [B, H]`, `bonus_id: [B]`.

    Returns `tokens [B, K]` (and the per-slot candidate scores and ids when asked).
    """
    cfg = model.config
    bonus_emb = embed_tokens(bonus_id)
    u_slots, base_hidden = model.forward_features_fast(bonus_emb, anchor_hidden, kv_pairs, anchor_pos, k_blk, masks)
    if head_rows is not None:
        # Only the rows of the scripts in use; columns map to token ids through head_rows.ids.
        base_logits = vocabulary.logits(base_hidden, head_rows)
    else:
        base_logits = lm_head(base_hidden)  # [B, K, V]
    k_cand = min(cfg.shortlist_k, int(base_logits.shape[-1]))
    fb = getattr(model, "token_feedback", None) if "token_feedback" in model else None
    qhead = _affine_head(lm_head)
    dense_w = getattr(lm_head, "weight", None) if isinstance(lm_head, nn.Linear) else None

    def candidates(logits):
        idx = mx.argpartition(-logits, k_cand - 1, axis=-1)[..., :k_cand].astype(mx.uint32)
        vals = mx.take_along_axis(logits, idx, axis=-1).astype(mx.float32)
        if head_rows is not None:
            idx = head_rows.ids[idx].astype(mx.uint32)
        return idx, vals

    def delta_scores(delta, ids):
        # delta: [B, H]; ids: [B, C] -> [B, C]
        if qhead is not None:
            w, s, b = qhead.weight[ids], qhead.scales[ids], qhead.biases[ids]
            out = mx.quantized_matmul(
                delta[:, None, None, :], w, s, b, transpose=True, group_size=qhead.group_size, bits=qhead.bits
            )
            return out.reshape(ids.shape).astype(mx.float32)
        if dense_w is not None:
            rows = dense_w[ids].astype(delta.dtype)  # [B, C, H]
            return (rows @ delta[:, :, None]).squeeze(-1).astype(mx.float32)
        return mx.take_along_axis(lm_head(delta), ids, axis=-1).astype(mx.float32)

    batch = int(bonus_id.shape[0])
    chosen, scores_out, ids_out = [], [], []
    if fb is None:
        # No token feedback: each slot's token is its base logits' argmax.
        best = mx.argmax(base_logits, axis=-1)
        tokens = (head_rows.ids[best] if head_rows is not None else best).astype(mx.uint32)
        if return_scores:
            return tokens, u_slots, base_hidden, base_logits, [], []
        return tokens
    step = model._fn("fb_step", lambda: lambda u, e, s: fb.step(u, model.enorm(e.astype(u.dtype)), s))
    state = mx.zeros((batch, fb.eff_dim), dtype=u_slots.dtype)
    if cfg.feedback_from_slot0:
        top_ids, top_vals = candidates(base_logits)
        u_feat = fb.project_u(u_slots)
        prev_emb = bonus_emb
        for s in range(k_blk):
            delta, state = step(u_feat[:, s], prev_emb, state)
            if _fused_pick_eligible(qhead, delta):
                nxt, scores = fused_pick(qhead, delta[0], top_ids[0, s], top_vals[0, s])
                scores = scores[None]
            else:
                scores = top_vals[:, s] + delta_scores(delta, top_ids[:, s])
                nxt = mx.take_along_axis(top_ids[:, s], mx.argmax(scores, axis=-1, keepdims=True), axis=-1)[:, 0]
            chosen.append(nxt)
            scores_out.append(scores)
            ids_out.append(top_ids[:, s])
            if s + 1 < k_blk:
                prev_emb = embed_tokens(nxt)
    else:
        tok0 = mx.argmax(base_logits[:, 0], axis=-1).astype(mx.uint32)
        if head_rows is not None:
            tok0 = head_rows.ids[tok0].astype(mx.uint32)
        chosen.append(tok0)
        if k_blk > 1:
            top_ids, top_vals = candidates(base_logits[:, 1:])
            u_feat = fb.project_u(u_slots[:, 1:])
            for s in range(k_blk - 1):
                delta, state = step(u_feat[:, s], embed_tokens(chosen[-1]), state)
                scores = top_vals[:, s] + delta_scores(delta, top_ids[:, s])
                nxt = mx.take_along_axis(top_ids[:, s], mx.argmax(scores, axis=-1, keepdims=True), axis=-1)[:, 0]
                chosen.append(nxt)
                scores_out.append(scores)
                ids_out.append(top_ids[:, s])
    tokens = mx.stack(chosen, axis=1).astype(mx.uint32)
    if return_scores:
        return tokens, u_slots, base_hidden, base_logits, scores_out, ids_out
    return tokens


# --- engine adapter ----------------------------------------------------------


class GlimmerTetherDrafter:
    """oMLX block drafter: the Lightning MTP draft-job interface over a Glimmer Tether.

    Each row keeps only its newest last-layer hidden; K/V comes from the
    target's own cache at draft time, after the cycle's rollback.
    """

    kind = "tether"

    def __init__(self, model: GlimmerTetherModel, target_language_model: Any, *, block_size: int,
                 source_path: str, adaptive: bool = True, window_size: int | None = None):
        self.model = model
        self.language_model = target_language_model
        self.source_path = source_path
        text = target_language_model.model
        n_layers = len(text.layers)
        cfg = model.config
        if max((*cfg.target_kv_layer_ids, *cfg.aux_kv_layer_ids)) >= n_layers:
            raise ValueError(f"Tether reads target layers {cfg.target_kv_layer_ids}, target has {n_layers}")
        hidden = int(getattr(getattr(target_language_model, "args", None), "hidden_size", cfg.hidden_size))
        if hidden != cfg.hidden_size:
            raise ValueError(f"Tether hidden {cfg.hidden_size} != target hidden {hidden}")
        self.final_norm = text.norm
        self.target_layer_ids = [n_layers - 1]
        self.kv_layer_ids = tuple(cfg.target_kv_layer_ids)
        self.kv_window = int(window_size or cfg.kv_window_size)
        self.kv_sink = min(int(cfg.kv_sink_tokens), max(0, self.kv_window - 1))
        self.block_size = int(block_size)
        self.depth = max(1, self.block_size - 1)
        self.adaptive = bool(adaptive)
        self.context_copy = False
        self.query_windows = False
        self.scope_uids: tuple | None = None
        self._last_hidden: dict[Any, mx.array] = {}
        self._request_seeds: dict[str, mx.array] = {}
        self._uid_requests: dict[Any, str] = {}
        self._state_batch: dict[Any, Any] = {}
        self._predraft: tuple | None = None
        self._depth_stats: DepthStats | None = None
        self.vocabulary = None
        lm_head = target_language_model.lm_head
        self._vocab = int(lm_head.weight.shape[0]) if hasattr(lm_head, "weight") else int(cfg.vocab_size)

    @property
    def window(self) -> int:
        return self.kv_window

    def depth_controller_factory(self, gen_batch: Any):
        """Per-request verify depth for greedy rows, from shared costs and acceptance.

        The Tether's slots are causal (causal block attention, causal convolutions,
        sequential feedback), so a shallower depth also drafts fewer slots.
        """
        if not (self.adaptive and bg._is_greedy(gen_batch)):
            return None
        if self._depth_stats is None:
            self._depth_stats = DepthStats(self.depth)
        stats = self._depth_stats
        margin = bg._effective_loop_tax(gen_batch.model)
        offsets = bg._prompt_priming._row_offsets(gen_batch.prompt_cache, 1)
        context = int(offsets[0]) if offsets else 0
        return lambda depth: DraftDepthController(stats, depth, context=context, exit_margin=margin)

    def _proposal_count(self, state: Any) -> int:
        count = min(self.depth, int(getattr(state, "depth", 0) or self.depth))
        controller = getattr(state, "controller", None)
        if controller is not None:
            count = max(1, min(count, int(controller.cur)))
        return count

    # row bookkeeping
    def seed(self, uid: Any, captured: Sequence[mx.array]) -> None:
        if captured:
            self._last_hidden[uid] = captured[-1][:, -1, :]

    def observe(self, uids: Iterable[Any], captured: Sequence[mx.array] | None) -> None:
        if not captured:
            return
        last = captured[-1]
        for idx, uid in enumerate(uids):
            if idx < last.shape[0]:
                self._last_hidden[uid] = last[idx : idx + 1, -1, :]

    def seed_request(self, request_id: str, captured: Sequence[mx.array], position: int | None = None, *, start: int = 0) -> None:
        del position, start
        if captured:
            self._request_seeds[request_id] = captured[-1][:, -1, :]

    def prepare_request(self, request_id: str, prompt_tokens: Any, prefix_len: int = 0) -> int:
        return 0

    def bind_uid(self, request_id: str, uid: Any) -> None:
        self._uid_requests[uid] = request_id
        seed = self._request_seeds.pop(request_id, None)
        if seed is not None:
            self._last_hidden[uid] = seed

    def release_request(self, request_id: str, tokens: Any = None) -> None:
        self._request_seeds.pop(request_id, None)

    @contextmanager
    def decode_scope(self, uids: Iterable[Any]):
        prev = self.scope_uids
        self.scope_uids = tuple(uids)
        try:
            yield
        finally:
            self.scope_uids = prev

    def release(self, uids: Iterable[Any]) -> None:
        self._predraft = None
        for uid in uids:
            self._last_hidden.pop(uid, None)
            self._state_batch.pop(uid, None)
            req = self._uid_requests.pop(uid, None)
            if req is not None:
                self._request_seeds.pop(req, None)

    def reset_rows(self) -> None:
        self._predraft = None
        self._state_batch.clear()
        self._last_hidden.clear()
        self._request_seeds.clear()
        self._uid_requests.clear()

    def clear(self) -> None:
        self.reset_rows()

    def context_length(self, uid: Any) -> int:
        return 1 if uid in self._last_hidden else 0

    def extend_context(self, state: Any, captured: Sequence[mx.array]) -> None:
        self.seed(state.uid, captured)

    # predraft: the block is drafted behind the verify, before the host reads how many rows commit.
    def predraft(self, gen_batch: Any, state: Any, captured: Sequence[mx.array], count: mx.array, anchor: mx.array) -> bool:
        return self.predraft_batch([(gen_batch, state, captured, count, anchor)])

    def predraft_batch(self, items: Sequence[tuple]) -> bool:
        self._predraft = None
        if len(items) != 1:
            return False
        gen_batch, state, captured, count, anchor = items[0]
        self._state_batch[state.uid] = gen_batch
        if not captured or self.model.config.cross_reader == "glimmer":
            # The Glimmer reader drafts after the commit (its windows follow the committed anchor).
            return False
        rows = captured[-1]  # (1, k + 1, H): every verify row
        n_rows = int(rows.shape[1])
        caches = gen_batch.prompt_cache
        first = getattr(caches[self.kv_layer_ids[0]], "kv_cache", caches[self.kv_layer_ids[0]])
        n_batch = int(first.offset.shape[0]) if isinstance(first.offset, mx.array) else 1
        row = self._cache_row(gen_batch, state.uid, n_batch, 0)
        start, end = _row_extent(first, row)
        count = count.reshape(1).astype(mx.int32)
        # The cache holds every verify row; the anchor is the last committed one.
        anchor_pos = (end - start - n_rows - 1) + count
        hidden = mx.take(rows[0], count - 1, axis=0)  # (1, H)
        dt = self.model.dtype
        kv_pairs, masks = [], []
        for l_idx in self.kv_layer_ids:
            keys, values, keep = read_target_kv_for_anchor(
                caches[l_idx], row, self.kv_window, self.kv_sink, n_rows, anchor_pos, dt
            )
            kv_pairs.append((keys, values))
            masks.append(keep)
        k_blk = self._proposal_count(state)
        tokens = self._draft(hidden, anchor.reshape(1).astype(mx.int32), kv_pairs, anchor_pos, k_blk, masks,
                             head_rows=self._head_rows(gen_batch, state))
        mx.async_eval(tokens)
        self._predraft = (state.uid, tokens, hidden)
        return True

    def adopt_predraft(self, state: Any, count: int) -> None:
        self.adopt_predraft_batch([state], [count])

    def adopt_predraft_batch(self, states: Sequence[Any], counts: Sequence[int]) -> None:
        pre, self._predraft = self._predraft, None
        if pre is None or len(states) != 1 or pre[0] != states[0].uid:
            raise RuntimeError("Glimmer Tether predraft does not match the drafting row")
        state = states[0]
        self._last_hidden[state.uid] = pre[2]
        self._commit(state, pre[1])

    def discard_predraft(self) -> None:
        self._predraft = None

    # drafting
    def _cache_row(self, gen_batch: Any, uid: Any, n_rows: int, job_idx: int) -> int:
        if n_rows <= 1:
            return 0
        uids = list(getattr(gen_batch, "uids", ()) or ())
        if uid in uids and uids.index(uid) < n_rows:
            return uids.index(uid)
        return min(job_idx, n_rows - 1)

    def draft_row(self, gen_batch: Any, uid: Any, anchor_hidden: mx.array, bonus_id: mx.array, k_blk: int, job_idx: int = 0, head_rows=None):
        caches = gen_batch.prompt_cache
        first = getattr(caches[self.kv_layer_ids[0]], "kv_cache", caches[self.kv_layer_ids[0]])
        offset = first.offset
        n_rows = int(offset.shape[0]) if isinstance(offset, mx.array) else 1
        row = self._cache_row(gen_batch, uid, n_rows, job_idx)
        dt = self.model.dtype
        cfg = self.model.config
        if cfg.cross_reader == "glimmer":
            inner = getattr(caches[self.kv_layer_ids[-1]], "kv_cache", caches[self.kv_layer_ids[-1]])
            start, end = _row_extent(inner, row)
            length = end - start
            scale = cfg.target_head_dim**-0.5
            reads = [target_read(caches[l_idx], row, cfg.layer_window(i), length, k_blk, int(cfg.query_pos_offset),
                                 scale, dt) for i, l_idx in enumerate(self.kv_layer_ids)]
            reads += [target_read(caches[l_idx], row, cfg.aux_window(i), length, k_blk, int(cfg.query_pos_offset),
                                  scale, dt) for i, l_idx in enumerate(cfg.aux_kv_layer_ids)]
            anchor_pos = mx.array([max(0, length - 1)], dtype=mx.int32)
            return self._draft(anchor_hidden, bonus_id.reshape(1).astype(mx.int32), reads, anchor_pos, k_blk,
                               head_rows=head_rows)
        kv_pairs, length = [], 0
        for l_idx in self.kv_layer_ids:
            keys, values, length = read_target_kv(caches[l_idx], row, self.kv_window, self.kv_sink, dt)
            kv_pairs.append((keys, values))
        anchor_pos = mx.array([max(0, length - 1)], dtype=mx.int32)
        return self._draft(anchor_hidden, bonus_id.reshape(1).astype(mx.int32), kv_pairs, anchor_pos, k_blk, head_rows=head_rows)

    def _head_rows(self, gen_batch: Any, state: Any):
        """The vocabulary rows to rank candidates from, by the scripts of the row's recent tokens."""
        if self.vocabulary is None or gen_batch is None:
            return None
        emitted = getattr(gen_batch, "tokens", None)
        if not emitted:
            return None
        queued = [int(entry[0]) for entry in getattr(state, "queue", ())]
        recent = [*emitted[0][-RECENT_TOKENS:], *queued][-RECENT_TOKENS:]
        if not recent:
            return None
        return self.vocabulary.select([recent])

    def _draft(self, anchor_hidden, bonus_id, kv_pairs, anchor_pos, k_blk, masks=None, head_rows=None) -> mx.array:
        return tether_draft(
            self.model,
            embed_tokens=self.language_model.model.embed_tokens,
            lm_head=self.language_model.lm_head,
            anchor_hidden=self.final_norm(anchor_hidden.reshape(1, -1)),
            bonus_id=bonus_id,
            kv_pairs=kv_pairs,
            anchor_pos=anchor_pos,
            k_blk=k_blk,
            masks=masks,
            vocabulary=self.vocabulary,
            head_rows=head_rows,
        )[0]

    def _commit(self, state: Any, tokens: mx.array) -> None:
        state.drafts = tokens.reshape(-1)
        state.draft_lps = []
        if self._sampled(state):
            # Deterministic proposer: q puts all its mass on the drafted token.
            ids = state.drafts.astype(mx.int32)[:, None]
            state.draft_accept_lps = bg.SparseDraftQ(ids, mx.zeros(ids.shape, dtype=mx.float32), self._vocab)
        else:
            state.draft_accept_lps = []
        state.block_drafts = state.drafts

    def _sampled(self, state: Any) -> bool:
        gen_batch = self._state_batch.get(state.uid)
        return gen_batch is not None and not bg._is_greedy(gen_batch)

    def draft(self, jobs: Sequence[tuple]) -> None:
        """Draft each job's next block. A job is `(gen_batch, state, captured, committed, prev_buf)`."""
        for job_idx, (gen_batch, state, captured, committed, _prev) in enumerate(jobs):
            self._state_batch[state.uid] = gen_batch
            if captured:
                self.seed(state.uid, captured)
            anchor_hidden = self._last_hidden.get(state.uid)
            if anchor_hidden is None:
                raise RuntimeError(f"Glimmer Tether has no hidden for uid={state.uid!r}")
            k_blk = self._proposal_count(state)
            tokens = self.draft_row(gen_batch, state.uid, anchor_hidden, committed.reshape(-1)[-1:], k_blk, job_idx,
                                    head_rows=self._head_rows(gen_batch, state))
            self._commit(state, tokens)
            mx.async_eval(state.drafts)


def load_glimmer_tether_drafter(path: str, target_model: Any, *, tokenizer: Any = None, block_size: int | None = None,
                                verify_mode: str | None = None, window_size: int | None = None,
                                quant_enabled: bool = False, quant_bits: int = 4,
                                quant_group_size: int = 64) -> GlimmerTetherDrafter:
    from . import quantize_drafter, resolve_verify_mode

    language_model = getattr(target_model, "language_model", target_model)
    target_dtype = getattr(getattr(language_model.model.embed_tokens, "scales", None), "dtype", None) or mx.bfloat16
    model = load_glimmer_tether_model(path, dtype=target_dtype if mx.issubdtype(target_dtype, mx.floating) else mx.bfloat16)
    if quant_enabled:
        n = quantize_drafter(model, bits=quant_bits, group_size=quant_group_size)
        logger.info("Glimmer Tether quantized: %d linear layers at %d bits", n, quant_bits)
    # Nothing lazy may outlive the loading thread's stream.
    model.materialize()
    cfg = model.config
    max_rows = getattr(language_model, "_omlx_mtp_max_verify_rows", None)
    limit = MAX_LIGHTNING_MTP_DRAFT_TOKENS + 1
    if max_rows:
        limit = min(limit, int(max_rows))
    block = min(int(block_size or cfg.default_block_size + 1), cfg.max_block_size + 1, limit)
    if block <= 1:
        raise ValueError("Tether block must cover the anchor and one proposal")
    drafter = GlimmerTetherDrafter(model, language_model, block_size=block, source_path=path,
                                   adaptive=resolve_verify_mode(verify_mode), window_size=window_size)
    if tokenizer is not None:
        drafter.vocabulary = DraftVocabulary.build(language_model.lm_head, tokenizer)
    logger.info("Glimmer Tether loaded: path=%s block=%d kv_layers=%s window=%d sink=%d",
                path, block, drafter.kv_layer_ids, drafter.kv_window, drafter.kv_sink)
    return drafter
