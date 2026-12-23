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
    intermediate_size: int = 19968
    num_heads: int = 32
    num_kv_heads: int = 2
    head_dim: int = 128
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
    # The served-logit map the drafter was trained against, softcap * tanh(multiplier * z / softcap);
    # when absent, the target's own output multiplier and softcap.
    logit_multiplier: float | None = None
    logit_softcap: float | None = None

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
        return (self.keep.astype(mx.float32) * s32 + delta).astype(state.dtype)


class Lora(nn.Module):
    def __init__(self, rank: int, in_f: int, out_f: int, scale: float):
        super().__init__()
        self.lora_a = mx.zeros((rank, in_f))
        self.lora_b = mx.zeros((out_f, rank))
        self.scale = scale

    def __call__(self, x: mx.array) -> mx.array:
        return ((x @ self.lora_a.T.astype(x.dtype)) @ self.lora_b.T.astype(x.dtype)) * self.scale


_PATHS = {  # name -> module path on the target layer
    "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "g": "self_attn.gate_proj",
    "o": "self_attn.o_proj", "mg": "mlp.gate_proj", "mu": "mlp.up_proj", "md": "mlp.down_proj",
}


def _lora_shape(cfg: "GlimmerNativeConfig", name: str) -> tuple[int, int]:
    """(in, out) of the target projection a LoRA adapts."""
    c, q, kv, f = cfg.hidden_size, cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim, cfg.intermediate_size
    return {"q": (c, q), "k": (c, kv), "v": (c, kv), "g": (c, q), "o": (q, c), "mg": (c, f), "mu": (c, f), "md": (f, c)}[name]


class MirrorLoras(nn.Module):
    def __init__(self, cfg: GlimmerNativeConfig):
        super().__init__()
        s = cfg.lora_alpha / max(1, cfg.lora_rank)
        for name in cfg.lora_targets:
            i, o = _lora_shape(cfg, name)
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


def _qk_norm(at: Any, x: mx.array) -> mx.array:
    # mlx-vlm's Glimmer attention holds a weightless qk_norm module; mlx-lm's text port calls the op.
    norm = getattr(at, "qk_norm", None)
    return norm(x) if norm is not None else mx.fast.rms_norm(x, None, at.eps)


def _shared_lora(loras: "MirrorLoras", names: tuple[str, ...], x: mx.array) -> dict:
    """LoRA deltas of several projections that read the same input: one matmul for their A's."""
    present = [n for n in names if n in loras]
    if not present:
        return {}
    first = getattr(loras, present[0])
    a = mx.concatenate([getattr(loras, n).lora_a for n in present], axis=0).astype(x.dtype)
    u = x @ a.T
    r = first.lora_a.shape[0]
    return {n: (u[..., i * r : (i + 1) * r] @ getattr(loras, n).lora_b.T.astype(x.dtype)) * getattr(loras, n).scale
            for i, n in enumerate(present)}


def _plus(y: mx.array, deltas: dict, name: str) -> mx.array:
    return y + deltas[name] if name in deltas else y


def _layer_pre(layer: Any, loras: "MirrorLoras", h: mx.array, pos: mx.array, sliding: bool):
    """Norm, projections (with LoRA), QK-norm and RoPE of one draft row: returns (x, q, k, v)."""
    at = layer.self_attn
    x = layer.input_layernorm(h)
    dl = _shared_lora(loras, ("q", "k", "v"), x)
    q = _plus(at.q_proj(x), dl, "q").reshape(1, 1, at.n_heads, at.head_dim)
    k = _plus(at.k_proj(x), dl, "k").reshape(1, 1, at.n_kv_heads, at.head_dim)
    v = _plus(at.v_proj(x), dl, "v").reshape(1, 1, at.n_kv_heads, at.head_dim)
    q = (_qk_norm(at, q).astype(mx.float32) * at.qk_scale_factor).astype(v.dtype).transpose(0, 2, 1, 3)
    k = _qk_norm(at, k).transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    if sliding:
        # The offset is a device scalar: a predraft's position is known only on the GPU.
        q = mx.fast.rope(q, at.rope.dims, traditional=at.rope.traditional, base=at.rope.base,
                         scale=at.rope.scale, offset=pos)
        k = mx.fast.rope(k, at.rope.dims, traditional=at.rope.traditional, base=at.rope.base,
                         scale=at.rope.scale, offset=pos)
    return x, q, k, v


def _layer_post(layer: Any, loras: "MirrorLoras", h: mx.array, x: mx.array, attended: mx.array) -> mx.array:
    """Output gate and projection, residual, MLP (with LoRA) of one draft row."""
    at = layer.self_attn
    lo = lambda n: getattr(loras, n, None)  # noqa: E731
    o = attended.transpose(0, 2, 1, 3).reshape(1, 1, -1)
    o = o * mx.sigmoid(_lin(at.gate_proj, lo("g"), x))
    o = _lin(at.o_proj, lo("o"), o)
    h = h + layer.post_attention_layernorm(o)
    m = layer.pre_feedforward_layernorm(h)
    dm = _shared_lora(loras, ("mg", "mu"), m)
    m = _lin(layer.mlp.down_proj, lo("md"), nn.silu(_plus(layer.mlp.gate_proj(m), dm, "mg")) * _plus(layer.mlp.up_proj(m), dm, "mu"))
    return h + layer.post_feedforward_layernorm(m)


def mirror_layer(layer: Any, loras: "MirrorLoras", h: mx.array, pos, ctx_k: mx.array, ctx_v: mx.array,
                 draft_k: list, draft_v: list, sliding: bool, ctx_mask: mx.array | None = None,
                 pre=None, post=None) -> tuple[mx.array, mx.array, mx.array]:
    """One target decoder layer for one draft row (h [1, 1, C]) at absolute position pos.

    Attends ctx K/V [1, Hkv, n, D] (the target's cache, RoPE'd at the true positions), restricted by
    ctx_mask [n] (True = visible) when given, plus this cycle's draft K/V; returns (h_out, k, v)."""
    pos = pos if isinstance(pos, mx.array) else mx.array(pos, dtype=mx.int32)
    x, q, k, v = (pre or (lambda a, b: _layer_pre(layer, loras, a, b, sliding)))(h, pos)
    keys = mx.concatenate([ctx_k.astype(q.dtype), *draft_k, k], axis=2)
    values = mx.concatenate([ctx_v.astype(q.dtype), *draft_v, v], axis=2)
    mask = None
    if ctx_mask is not None:
        mask = mx.concatenate([ctx_mask, mx.ones((len(draft_k) + 1,), dtype=mx.bool_)]).reshape(1, 1, 1, -1)
    o = mx.fast.scaled_dot_product_attention(q, keys, values, scale=layer.self_attn.scale, mask=mask)
    h = (post or (lambda a, b, c: _layer_post(layer, loras, a, b, c)))(h, x, o)
    return h, k, v


def _ctx_mask(pos: mx.array, anchor: mx.array, query: mx.array, sliding: bool, window: int) -> mx.array:
    """Context columns a draft query at position query sees: committed (<= anchor) and, on a
    sliding layer, inside its window (query - window + 1 .. query)."""
    keep = (pos >= 0) & (pos <= anchor)
    if sliding:
        keep = keep & (pos >= query - (window - 1))
    return keep


def _logit_map(cfg: GlimmerNativeConfig, text_model: Any) -> tuple[float, float | None]:
    """(multiplier, softcap) of the draft distribution: the checkpoint's, else the target's served map."""
    args = getattr(text_model, "args", None)
    mult = cfg.logit_multiplier if cfg.logit_multiplier is not None else getattr(args, "output_multiplier", 1.0)
    cap = cfg.logit_softcap if cfg.logit_softcap is not None else getattr(args, "final_logit_softcapping", None)
    return float(mult or 1.0), (float(cap) if cap else None)


def native_draft(model: GlimmerNativeModel, text_model: Any, lm_head: Any, state: mx.array, bonus_id,
                 anchor_pos, ctx: list[tuple], k_blk: int, vocabulary=None, head_rows=None,
                 return_hidden: bool = False, forced: list[int] | None = None, sampler=None,
                 compiled=None, vocab_size: int | None = None):
    """Draft k_blk tokens after the bonus.

    state: the target's layer-47 output at the anchor [1, C]; bonus_id and anchor_pos: ints or
    device scalars; ctx[i]: (K, V) of mirror layer i, or (K, V, pos) with each column's absolute
    position (-1 = empty), which is then masked to what each draft query may see. Greedy without a
    sampler; with one, each token is drawn from the draft distribution (the target's scaled and
    soft-capped head) and its q row is returned. Returns tokens, or (tokens, q rows) when sampling,
    or (tokens, finals) with return_hidden."""
    cfg = model.config
    W = cfg.sliding_window
    layers = [text_model.layers[i] for i in cfg.mirror_layers]
    draft_k = [[] for _ in layers]
    draft_v = [[] for _ in layers]
    tok = (bonus_id if isinstance(bonus_id, mx.array) else mx.array([bonus_id])).reshape(1).astype(mx.uint32)
    anchor = (anchor_pos if isinstance(anchor_pos, mx.array) else mx.array(anchor_pos)).reshape(()).astype(mx.int32)
    s = state.reshape(1, 1, -1)
    fns = compiled or {}
    adapter = fns.get("adapter", model.adapter)
    out, finals, accepts = [], [], []
    for d in range(1, k_blk + 1):
        e = text_model.embed_norm(text_model.embed_tokens(tok)).reshape(1, 1, -1)
        h = adapter(s, e)
        s = h
        p = anchor + d
        for i, (layer, loras) in enumerate(zip(layers, model.layers)):
            entry = ctx[i]
            ck, cv = entry[0], entry[1]
            if len(entry) > 2:
                mask = _ctx_mask(entry[2], anchor, p, cfg.sliding[i], W)
            else:
                mask = None
                if cfg.sliding[i]:
                    # the query at p sees real keys p-W+1 .. anchor: drop the oldest d-1 of the window
                    n = ck.shape[2]
                    keep = min(n, W - d)
                    ck, cv = ck[:, :, n - keep :], cv[:, :, n - keep :]
            h, k, v = mirror_layer(layer, loras, h, p, ck, cv, draft_k[i], draft_v[i], cfg.sliding[i], mask,
                                   pre=fns.get(("pre", i)), post=fns.get(("post", i)))
            draft_k[i].append(k)
            draft_v[i].append(v)
        hf = text_model.norm(h)
        finals.append(hf)
        if sampler is None:
            if head_rows is not None:
                logits = vocabulary.logits(hf.reshape(1, 1, -1), head_rows).reshape(-1)
                tok = head_rows.ids[mx.argmax(logits)].reshape(1).astype(mx.uint32)
            else:
                tok = mx.argmax(lm_head(hf).reshape(-1)).reshape(1).astype(mx.uint32)
        else:
            from ...patches.mlx_lm_mtp import batch_generator as bg

            mult, cap = _logit_map(cfg, text_model)
            if head_rows is not None:
                part = vocabulary.logits(hf.reshape(1, 1, -1), head_rows, multiplier=mult, softcap=cap).reshape(1, -1)
                full = mx.full((1, int(vocab_size)), -float("inf"), dtype=mx.float32)
                ids = head_rows.ids.reshape(1, -1).astype(mx.int32)
                valid = mx.arange(ids.shape[1]) < head_rows.rows
                logits = mx.put_along_axis(full, mx.where(valid, ids, 0), mx.where(valid, part.astype(mx.float32), -float("inf")), axis=-1)
            else:
                logits = (lm_head(hf).reshape(1, -1) * mult).astype(mx.float32)
                if cap:
                    logits = mx.tanh(logits / cap) * cap
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            tok, accept_lp = bg._sample_draft_with_logprobs(sampler, lp)
            tok = tok.reshape(1).astype(mx.uint32)
            accepts.append(accept_lp.reshape(-1))
        out.append(tok)
        if forced is not None and d - 1 < len(forced):
            tok = mx.array([forced[d - 1]], dtype=mx.uint32)
    tokens = mx.concatenate(out).astype(mx.uint32)
    if return_hidden:
        return tokens, finals
    return (tokens, accepts) if sampler is not None else tokens


def _row_length(cache: Any) -> tuple[int, int]:
    """Physical (start, end) of row 0 of a full-attention cache, from host bookkeeping."""
    inner, _k, _v = _raw_kv(cache)
    return _row_extent(inner, 0)


def read_mirror_ctx(cache: Any, sliding: bool, length: int, dtype) -> tuple[mx.array, mx.array, mx.array]:
    """Every K/V column of mirror layer row 0 with its absolute position (-1: no token).

    A rotating (sliding) cache is a ring: once it wraps, column order is not position order, so each
    column's position comes from the write index; the draft queries' masks then keep exactly the
    window each one sees. length is the row's committed+verified token count."""
    inner, raw_k, raw_v = _raw_kv(cache)
    if sliding and hasattr(inner, "max_size") and hasattr(inner, "_idx"):
        size = int(raw_k.shape[2]) if isinstance(raw_k, mx.array) else int(raw_k[0].shape[2])
        idx = int(inner._idx)
        offset = inner.offset if isinstance(inner.offset, int) else int(getattr(inner, "_offset", length))
        if hasattr(inner, "rotated"):
            rotated = bool(inner.rotated)
        else:
            rotated = offset > size and idx < size
        cols = mx.arange(size, dtype=mx.int32)
        if rotated:
            pos = mx.where(cols < idx, length - idx + cols, length - idx + cols - size)
        else:
            pos = mx.where(cols < idx, length - idx + cols, -1)
        keys, values = _gather_kv(inner, raw_k, raw_v, 0, [(0, size)], dtype)
        return keys, values, pos
    start, end = _row_extent(inner, 0)
    keys, values = _gather_kv(inner, raw_k, raw_v, 0, [(start, end)], dtype)
    pos = mx.arange(end - start, dtype=mx.int32)
    return keys, values, pos


class GlimmerNativeDrafter(GlimmerTetherDrafter):
    """oMLX block drafter over the Glimmer-native Tether (single row; predrafts behind the verify)."""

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
        self._global_layer = next(i for i, sl in zip(cfg.mirror_layers, cfg.sliding) if not sl)
        self._compiled: dict = {}

    def _fns(self) -> dict:
        """Compiled adapter and per-layer pre/post steps, one set per thread (thread-local streams)."""
        import threading

        key = threading.get_ident()
        fns = self._compiled.get(key)
        if fns is None:
            cfg = self.native.config
            text = self.language_model.model
            fns = {"adapter": mx.compile(self.native.adapter)}
            for i, (l_idx, sl) in enumerate(zip(cfg.mirror_layers, cfg.sliding)):
                layer, loras = text.layers[l_idx], self.native.layers[i]
                fns[("pre", i)] = mx.compile(lambda h, p, a=layer, b=loras, c=sl: _layer_pre(a, b, h, p, c))
                fns[("post", i)] = mx.compile(lambda h, x, o, a=layer, b=loras: _layer_post(a, b, h, x, o))
            self._compiled[key] = fns
        return fns

    def _length(self, caches) -> int:
        start, end = _row_length(caches[self._global_layer])
        return end - start

    def _ctx(self, caches, length: int):
        cfg = self.native.config
        return [read_mirror_ctx(caches[l_idx], sl, length, mx.bfloat16) for l_idx, sl in zip(cfg.mirror_layers, cfg.sliding)]

    def _sampler(self, gen_batch, state):
        from ...patches.mlx_lm_mtp import batch_generator as bg

        if gen_batch is None or bg._is_greedy(gen_batch):
            return None
        return bg._resolve_draft_sampler(gen_batch, state)

    def _run(self, gen_batch, state, hidden, bonus, anchor, ctx, k_blk):
        out = native_draft(self.native, self.language_model.model, self.language_model.lm_head, hidden.reshape(1, -1),
                           bonus, anchor, ctx, k_blk, vocabulary=self.vocabulary,
                           head_rows=self._head_rows(gen_batch, state), sampler=self._sampler(gen_batch, state),
                           compiled=self._fns(), vocab_size=self._vocab)
        return out if isinstance(out, tuple) else (out, [])

    def draft_row(self, gen_batch: Any, uid: Any, anchor_hidden: mx.array, bonus_id: mx.array, k_blk: int, job_idx: int = 0,
                  head_rows=None):
        caches = gen_batch.prompt_cache
        length = self._length(caches)
        return native_draft(self.native, self.language_model.model, self.language_model.lm_head,
                            anchor_hidden.reshape(1, -1), bonus_id.reshape(-1)[-1:], max(0, length - 1),
                            self._ctx(caches, length), k_blk, vocabulary=self.vocabulary, head_rows=head_rows,
                            compiled=self._fns(), vocab_size=self._vocab)

    def _commit_native(self, state, tokens, accepts) -> None:
        state.drafts = tokens.reshape(-1)
        state.draft_lps = []
        state.draft_accept_lps = list(accepts)
        state.block_drafts = state.drafts

    def draft(self, jobs) -> None:
        for gen_batch, state, captured, committed, _prev in jobs:
            self._state_batch[state.uid] = gen_batch
            if captured:
                self.seed(state.uid, captured)
            hidden = self._last_hidden.get(state.uid)
            if hidden is None:
                raise RuntimeError(f"Glimmer-native Tether has no hidden for uid={state.uid!r}")
            caches = gen_batch.prompt_cache
            length = self._length(caches)
            tokens, accepts = self._run(gen_batch, state, hidden, committed.reshape(-1)[-1:], max(0, length - 1),
                                        self._ctx(caches, length), self._proposal_count(state))
            self._commit_native(state, tokens, accepts)
            mx.async_eval(state.drafts, *accepts)

    def predraft_batch(self, items) -> bool:
        """Draft the next block behind the verify: the commit count and the anchor token are device
        values, so the anchor's state row, its position and the context masks stay on the GPU."""
        self._predraft = None
        if len(items) != 1:
            return False
        gen_batch, state, captured, count, anchor_tok = items[0]
        self._state_batch[state.uid] = gen_batch
        if not captured:
            return False
        rows = captured[-1]  # (1, k + 1, C): layer-47 output of every verify row
        n_rows = int(rows.shape[1])
        caches = gen_batch.prompt_cache
        length = self._length(caches)  # holds every verify row
        count = count.reshape(1).astype(mx.int32)
        anchor = (length - n_rows - 1) + count
        hidden = mx.take(rows[0], count - 1, axis=0)
        tokens, accepts = self._run(gen_batch, state, hidden, anchor_tok.reshape(1), anchor,
                                    self._ctx(caches, length), self._proposal_count(state))
        mx.async_eval(tokens, *accepts)
        self._predraft = (state.uid, tokens, accepts, hidden)
        return True

    def adopt_predraft_batch(self, states, counts) -> None:
        pre, self._predraft = self._predraft, None
        if pre is None or len(states) != 1 or pre[0] != states[0].uid:
            raise RuntimeError("Glimmer-native predraft does not match the drafting row")
        self._last_hidden[states[0].uid] = pre[3]
        self._commit_native(states[0], pre[1], pre[2])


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
