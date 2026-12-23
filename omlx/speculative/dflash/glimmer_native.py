# SPDX-License-Identifier: Apache-2.0
"""Glimmer-native Tether for Muse Glimmer 1.5 (Myron GlimmerNativeDrafter, model_type
"glimmer_native_tether").

The drafter is the target's own last block, layers 48-51 (three sliding RoPE layers and the global
NoPE layer 51), run on the target's own quantized weights plus small LoRA matrices, fed by an adapter
that predicts the layer-47 hidden of each draft token from the previous state and the token's
normalized embedding:

- depth 1 starts from the target's real layer-47 output at the anchor (captured during verify);
- each draft token's query attends the target's own cached K/V of the mirrored layer (the sliding
  window on layers 48-50, the whole NoPE context on layer 51) plus the K/V the draft tokens of this
  cycle produced; nothing is written to the target cache, so there is no rollback and no persistent
  drafter cache;
- the target's final norm and head (or the draft vocabulary's rows) pick the token.

Draft steps are sequential (each one is four target layers at one query row), so the cost per
cycle grows with the depth: use the adaptive depth controller.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .glimmer_tether import GlimmerTetherDrafter, _gather_kv, _raw_kv, _row_extent

logger = logging.getLogger(__name__)

LORA_TARGETS = ("q", "k", "v", "g", "o", "mg", "mu", "md")


@dataclasses.dataclass
class GlimmerNativeConfig:
    model_type: str = "glimmer_native_tether"
    hidden_size: int = 6656
    mirror_layers: tuple[int, ...] = (48, 49, 50, 51)
    sliding: tuple[bool, ...] = (True, True, True, False)
    state_layer: int = 47
    sliding_window: int = 2048
    rms_norm_eps: float = 1e-5
    lora_rank: int = 32
    lora_alpha: float = 32.0
    lora_targets: tuple[str, ...] = LORA_TARGETS
    adapter_dim: int = 2048
    adapter_blocks: int = 2
    block_size: int = 8

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GlimmerNativeConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names})


def is_glimmer_native_config(config: dict[str, Any]) -> bool:
    return config.get("model_type") == "glimmer_native_tether"


def _rms(x: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, None, eps)


class _Block(nn.Module):
    def __init__(self, a: int):
        super().__init__()
        self.norm = nn.RMSNorm(a, eps=1e-6)
        self.gate = nn.Linear(a, 2 * a, bias=False)
        self.up = nn.Linear(a, 2 * a, bias=False)
        self.down = nn.Linear(2 * a, a, bias=False)


class StateAdapter(nn.Module):
    def __init__(self, cfg: GlimmerNativeConfig):
        super().__init__()
        d, a = cfg.hidden_size, cfg.adapter_dim
        self.inp = nn.Linear(2 * d, a, bias=False)
        self.blocks = [_Block(a) for _ in range(cfg.adapter_blocks)]
        self.out_norm = nn.RMSNorm(a, eps=1e-6)
        self.out = nn.Linear(a, d, bias=False)
        self.keep = mx.ones((d,))
        self.eps = cfg.rms_norm_eps

    def __call__(self, state: mx.array, emb: mx.array) -> mx.array:
        dt = self.inp.weight.dtype
        s32 = state.astype(mx.float32)
        z = self.inp(mx.concatenate([_rms(s32, self.eps), emb.astype(mx.float32)], axis=-1).astype(dt))
        for blk in self.blocks:
            y = blk.norm(z)
            z = z + blk.down(nn.silu(blk.gate(y)) * blk.up(y))
        rms = mx.sqrt(mx.mean(mx.square(s32), axis=-1, keepdims=True))
        delta = self.out(self.out_norm(z)).astype(mx.float32) * rms
        return (self.keep.astype(mx.float32) * s32 + delta).astype(mx.bfloat16)


class Lora(nn.Module):
    def __init__(self, rank: int, in_f: int, out_f: int, scale: float):
        super().__init__()
        self.lora_a = mx.zeros((rank, in_f))
        self.lora_b = mx.zeros((out_f, rank))
        self.scale = scale

    def __call__(self, x: mx.array) -> mx.array:
        return ((x @ self.lora_a.T.astype(x.dtype)) @ self.lora_b.T.astype(x.dtype)) * self.scale


_SHAPES = {  # name -> (module path on the target layer, in, out)
    "q": ("self_attn.q_proj", 6656, 4096), "k": ("self_attn.k_proj", 6656, 256), "v": ("self_attn.v_proj", 6656, 256),
    "g": ("self_attn.gate_proj", 6656, 4096), "o": ("self_attn.o_proj", 4096, 6656),
    "mg": ("mlp.gate_proj", 6656, 19968), "mu": ("mlp.up_proj", 6656, 19968), "md": ("mlp.down_proj", 19968, 6656),
}


class MirrorLoras(nn.Module):
    def __init__(self, cfg: GlimmerNativeConfig):
        super().__init__()
        s = cfg.lora_alpha / max(1, cfg.lora_rank)
        for name in cfg.lora_targets:
            _, i, o = _SHAPES[name]
            setattr(self, name, Lora(cfg.lora_rank, i, o, s))


class GlimmerNativeModel(nn.Module):
    """Trainable parts only; the mirror layers are the target's modules, bound at call time."""

    def __init__(self, cfg: GlimmerNativeConfig):
        super().__init__()
        self.config = cfg
        self.adapter = StateAdapter(cfg)
        self.layers = [MirrorLoras(cfg) for _ in cfg.mirror_layers]


def load_glimmer_native_model(path: str | Path, dtype=mx.bfloat16) -> GlimmerNativeModel:
    local = Path(path)
    cfg = GlimmerNativeConfig.from_dict(json.loads((local / "config.json").read_text()))
    model = GlimmerNativeModel(cfg)
    weights = mx.load(str(local / "model.safetensors"))
    mapped = {}
    for k, v in weights.items():
        # Myron names: layers.{i}.{q}.lora_a / adapter.*
        mapped[k] = v.astype(dtype) if k != "adapter.keep" else v.astype(mx.float32)
    model.load_weights(list(mapped.items()), strict=True)
    mx.eval(model.parameters())
    return model


def _lin(mod: Any, lora: Lora | None, x: mx.array) -> mx.array:
    y = mod(x)
    return y if lora is None else y + lora(x)


def mirror_layer(layer: Any, loras: MirrorLoras, h: mx.array, pos: int, ctx_k: mx.array, ctx_v: mx.array,
                 draft_k: list, draft_v: list, sliding: bool) -> tuple[mx.array, mx.array, mx.array]:
    """One target decoder layer for one draft row (h [1, 1, C]) at absolute position pos.

    Attends ctx K/V [1, Hkv, n, D] (the target's cache, already RoPE'd) plus this cycle's draft K/V;
    returns (h_out, k, v) with k/v of this draft token for the next depths."""
    at = layer.self_attn
    lo = lambda n: getattr(loras, n, None)  # noqa: E731
    x = layer.input_layernorm(h)
    q = _lin(at.q_proj, lo("q"), x).reshape(1, 1, at.n_heads, at.head_dim)
    k = _lin(at.k_proj, lo("k"), x).reshape(1, 1, at.n_kv_heads, at.head_dim)
    v = _lin(at.v_proj, lo("v"), x).reshape(1, 1, at.n_kv_heads, at.head_dim)
    q = (at.qk_norm(q).astype(mx.float32) * at.qk_scale_factor).astype(v.dtype).transpose(0, 2, 1, 3)
    k = at.qk_norm(k).transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    if sliding:
        q = at.rope(q, offset=pos)
        k = at.rope(k, offset=pos)
    keys = mx.concatenate([ctx_k.astype(q.dtype), *draft_k, k], axis=2)
    values = mx.concatenate([ctx_v.astype(q.dtype), *draft_v, v], axis=2)
    o = mx.fast.scaled_dot_product_attention(q, keys, values, scale=at.scale)
    o = o.transpose(0, 2, 1, 3).reshape(1, 1, -1)
    o = o * mx.sigmoid(_lin(at.gate_proj, lo("g"), x))
    o = _lin(at.o_proj, lo("o"), o)
    h = h + layer.post_attention_layernorm(o)
    m = layer.pre_feedforward_layernorm(h)
    m = _lin(layer.mlp.down_proj, lo("md"), nn.silu(_lin(layer.mlp.gate_proj, lo("mg"), m)) * _lin(layer.mlp.up_proj, lo("mu"), m))
    return h + layer.post_feedforward_layernorm(m), k, v


def native_draft(model: GlimmerNativeModel, text_model: Any, lm_head: Any, state: mx.array, bonus_id: int,
                 anchor_pos: int, ctx: list[tuple[mx.array, mx.array]], k_blk: int, vocabulary=None, head_rows=None,
                 return_hidden: bool = False, forced: list[int] | None = None):
    """Greedy draft of k_blk tokens after the bonus. state: the target's layer-47 output at the anchor
    [1, C]; ctx[i]: the mirror layer i's K/V of positions <= anchor ([1, Hkv, n, D], sliding layers:
    the window the first draft position sees)."""
    cfg = model.config
    W = cfg.sliding_window
    layers = [text_model.layers[i] for i in cfg.mirror_layers]
    draft_k = [[] for _ in layers]
    draft_v = [[] for _ in layers]
    tok = mx.array([bonus_id], dtype=mx.uint32)
    s = state.reshape(1, 1, -1)
    out, finals = [], []
    for d in range(1, k_blk + 1):
        e = text_model.embed_norm(text_model.embed_tokens(tok)).reshape(1, 1, -1)
        h = model.adapter(s, e)
        s = h
        p = anchor_pos + d
        for i, (layer, loras) in enumerate(zip(layers, model.layers)):
            ck, cv = ctx[i]
            if cfg.sliding[i]:
                # the query at p sees real keys p-W+1 .. anchor: drop the oldest d-1 of the window
                n = ck.shape[2]
                keep = min(n, W - d)
                ck, cv = ck[:, :, n - keep :], cv[:, :, n - keep :]
            h, k, v = mirror_layer(layer, loras, h, p, ck, cv, draft_k[i], draft_v[i], cfg.sliding[i])
            draft_k[i].append(k)
            draft_v[i].append(v)
        hf = text_model.norm(h)
        finals.append(hf)
        if head_rows is not None:
            logits = vocabulary.logits(hf.reshape(1, 1, -1), head_rows).reshape(-1)
            tok = head_rows.ids[mx.argmax(logits)].reshape(1).astype(mx.uint32)
        else:
            tok = mx.argmax(lm_head(hf).reshape(-1)).reshape(1).astype(mx.uint32)
        out.append(tok)
        if forced is not None and d - 1 < len(forced):
            tok = mx.array([forced[d - 1]], dtype=mx.uint32)
    tokens = mx.concatenate(out).astype(mx.uint32)
    return (tokens, finals) if return_hidden else tokens


def read_mirror_ctx(cache: Any, sliding: bool, window: int, dtype) -> tuple[mx.array, mx.array, int]:
    """The committed K/V of one mirror layer (row 0): the newest window-1 positions on a sliding layer
    (the window of the first draft position), every position on the global layer."""
    inner, raw_k, raw_v = _raw_kv(cache)
    start, end = _row_extent(inner, 0)
    length = int(getattr(inner, "offset", end - start)) if isinstance(getattr(inner, "offset", None), int) else end - start
    if sliding and hasattr(inner, "max_size"):
        # Rotating cache: column order is not position order once it wraps; attention does not
        # depend on the order (RoPE is in the keys), only the set: the newest window-1 positions.
        n = min(int(raw_k.shape[2]) if isinstance(raw_k, mx.array) else int(raw_k[0].shape[2]), length)
        if n <= window - 1 or getattr(inner, "rotated", False):
            spans = [(0, n)]
        else:
            spans = [(n - (window - 1), n)]
    else:
        lo = max(start, end - (window - 1)) if sliding else start
        spans = [(lo, end)]
    keys, values = _gather_kv(inner, raw_k, raw_v, 0, spans, dtype)
    if sliding and keys.shape[2] > window - 1:  # wrapped ring: one position too many
        keys, values = keys[:, :, -(window - 1) :], values[:, :, -(window - 1) :]
    return keys, values, length


class GlimmerNativeDrafter(GlimmerTetherDrafter):
    """oMLX block drafter over the Glimmer-native Tether (single-row drafting, no predraft)."""

    def __init__(self, model: GlimmerNativeModel, target_language_model: Any, *, block_size: int, source_path: str,
                 adaptive: bool = True):
        self.native = model
        self.language_model = target_language_model
        self.source_path = source_path
        cfg = model.config
        text = target_language_model.model
        if len(text.layers) <= max(cfg.mirror_layers):
            raise ValueError("target is too shallow for the Glimmer-native Tether")
        self.final_norm = text.norm
        self.target_layer_ids = [cfg.state_layer]
        self.kv_layer_ids = tuple(cfg.mirror_layers)
        self.kv_window = cfg.sliding_window
        self.kv_sink = 0
        self.block_size = int(block_size)
        self.depth = max(1, self.block_size - 1)
        self.adaptive = bool(adaptive)
        self.context_copy = False
        self.query_windows = False
        self.scope_uids = None
        self._last_hidden = {}
        self._request_seeds = {}
        self._uid_requests = {}
        self._state_batch = {}
        self._predraft = None
        self._depth_stats = None
        self.vocabulary = None
        lm_head = target_language_model.lm_head
        self._vocab = int(lm_head.weight.shape[0]) if hasattr(lm_head, "weight") else 202048
        self.model = model

    def predraft_batch(self, items) -> bool:
        self._predraft = None
        return False

    def draft_row(self, gen_batch: Any, uid: Any, anchor_hidden: mx.array, bonus_id: mx.array, k_blk: int, job_idx: int = 0,
                  head_rows=None):
        caches = gen_batch.prompt_cache
        cfg = self.native.config
        ctx, length = [], 0
        for l_idx, sl in zip(cfg.mirror_layers, cfg.sliding):
            k, v, n = read_mirror_ctx(caches[l_idx], sl, cfg.sliding_window, mx.bfloat16)
            ctx.append((k, v))
            length = max(length, n)
        bid = int(bonus_id.reshape(-1)[0].item())
        return native_draft(self.native, self.language_model.model, self.language_model.lm_head,
                            anchor_hidden.reshape(1, -1), bid, max(0, length - 1), ctx, k_blk,
                            vocabulary=self.vocabulary, head_rows=head_rows)


def load_glimmer_native_drafter(path: str, target_model: Any, *, tokenizer: Any = None, block_size: int | None = None,
                                verify_mode: str | None = None, **_unused) -> GlimmerNativeDrafter:
    from . import resolve_verify_mode
    from .vocabulary import DraftVocabulary

    language_model = getattr(target_model, "language_model", target_model)
    model = load_glimmer_native_model(path)
    cfg = model.config
    block = int(block_size or cfg.block_size + 1)
    drafter = GlimmerNativeDrafter(model, language_model, block_size=block, source_path=path,
                                   adaptive=resolve_verify_mode(verify_mode))
    if tokenizer is not None:
        drafter.vocabulary = DraftVocabulary.build(language_model.lm_head, tokenizer)
    logger.info("Glimmer-native Tether loaded: path=%s block=%d mirror=%s", path, block, cfg.mirror_layers)
    return drafter
