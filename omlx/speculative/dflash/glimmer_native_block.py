# SPDX-License-Identifier: Apache-2.0
"""Block-parallel Glimmer-native Tether (Myron draft_mode "block" with the autoregressive slot head).

A cycle drafts K slots after the bonus (slot s sits at position anchor+1+s and predicts the token at
anchor+2+s):

- trunk, once for all K slots: slot 0 enters as adapter(h47[anchor], embed(bonus)), slot s >= 1 as
  adapter(h47[anchor], mask_emb[s-1]), each with its learned slot bias; the target's layers 48-51 (with
  LoRA) run over the K rows, each slot attending the target's committed K/V it would see at its own
  position (the sliding window on layers 48-50, the whole context on layer 51) and the block's own K/V
  of slots <= s;
- slot head, one light step per slot: a causal 2-layer transformer over the slots reads each slot's
  trunk state and the embedding of the token drafted before it and adds a delta to the slot's final
  hidden; the token is the best of the slot's trunk top-64 candidates (scripts-in-use rows) under the
  corrected scores, so a step scores 64 head rows, not the vocabulary;
- confidence head (when the checkpoint has one): per slot, the probability that the draft is the
  target's greedy token, from the slot head's features and the draft distribution's max-prob and
  entropy (over the candidates); the verify takes the slots before the first that falls below the
  threshold.

Sampled rows draw each slot from the draft distribution over its candidates under the checkpoint's
logit map and hand the verify the real q.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .glimmer_native import (
    GlimmerNativeConfig,
    GlimmerNativeDrafter,
    MirrorLoras,
    StateAdapter,
    _layer_post,
    _layer_pre,
    _logit_map,
    read_mirror_ctx_ordered,
)
from .glimmer_tether import _affine_head, _fused_pick_eligible, fused_pick

logger = logging.getLogger(__name__)

CANDIDATES = 64
# Tuned live on the M5 Pro, 24 GB build, T=0 (tok/s: 0.3 -> 23.8, 0.5 -> 21.9, 0.7 -> 21.1 with the
# cut applied after the block; drafting stops at the slot that falls below it).
CONF_THRESHOLD = 0.3


class _EncoderLayer(nn.Module):
    """torch.nn.TransformerEncoderLayer (norm_first, GELU, batch_first) with Myron's parameter names."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.self_attn = _Mha(dim)
        self.linear1 = nn.Linear(dim, 4 * dim)
        self.linear2 = nn.Linear(4 * dim, dim)
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)

    def step(self, x: mx.array, cache: list) -> mx.array:
        """x [1, 1, a] for the next slot; cache holds (k, v) of the earlier slots and gains this one's."""
        y = self.norm1(x)
        q, k, v = mx.split(y @ self.self_attn.in_proj_weight.T + self.self_attn.in_proj_bias, 3, axis=-1)
        hd = q.shape[-1] // self.heads
        q, k, v = (t.reshape(1, 1, self.heads, hd).transpose(0, 2, 1, 3) for t in (q, k, v))
        cache.append((k, v))
        keys = mx.concatenate([c[0] for c in cache], axis=2)
        values = mx.concatenate([c[1] for c in cache], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, keys, values, scale=hd**-0.5)
        o = o.transpose(0, 2, 1, 3).reshape(1, 1, -1)
        x = x + self.self_attn.out_proj(o)
        return x + self.linear2(nn.gelu(self.linear1(self.norm2(x))))


class _Mha(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.in_proj_weight = mx.zeros((3 * dim, dim))
        self.in_proj_bias = mx.zeros((3 * dim,))
        self.out_proj = nn.Linear(dim, dim)


class ArSlotHead(nn.Module):
    def __init__(self, cfg: GlimmerNativeConfig):
        super().__init__()
        d, a = cfg.hidden_size, cfg.ar_dim
        self.u_in = nn.Linear(d, a, bias=False)
        self.e_in = nn.Linear(d, a, bias=False)
        self.pos = mx.zeros((cfg.block_size, a))
        self.layers = [_EncoderLayer(a, cfg.ar_heads) for _ in range(cfg.ar_layers)]
        self.out_norm = nn.RMSNorm(a, eps=1e-6)
        self.out = nn.Linear(a, d, bias=False)
        self.eps = cfg.rms_norm_eps

    def trunk_in(self, trunk: mx.array) -> mx.array:
        """The token-independent part of every slot's input, for all K slots at once: [1, K, a]."""
        dt = self.u_in.weight.dtype
        k = trunk.shape[1]
        return self.u_in(mx.fast.rms_norm(trunk.astype(mx.float32), None, self.eps).astype(dt)) + self.pos[:k]

    def step(self, u_s: mx.array, prev_emb: mx.array, caches: list) -> tuple[mx.array, mx.array]:
        """One slot: u_s [1, 1, a] (its trunk_in row), prev_emb [1, 1, C] -> (delta, features)."""
        x = u_s + self.e_in(prev_emb.astype(self.e_in.weight.dtype))
        for layer, cache in zip(self.layers, caches):
            x = layer.step(x, cache)
        return self.out(self.out_norm(x)), x


class GlimmerBlockModel(nn.Module):
    """Trainable parts of the block drafter; the trunk layers are the target's, bound at call time."""

    def __init__(self, cfg: GlimmerNativeConfig):
        super().__init__()
        self.config = cfg
        k = cfg.block_size
        self.adapter = StateAdapter(cfg)
        self.layers = [MirrorLoras(cfg) for _ in cfg.mirror_layers]
        self.mask_emb = mx.zeros((k - 1, cfg.hidden_size))
        self.slot_bias = mx.zeros((k, cfg.adapter_dim))
        self.ar = ArSlotHead(cfg)
        if cfg.conf_head:
            self.conf = [nn.Linear(cfg.ar_dim + 2, 256), nn.SiLU(), nn.Linear(256, 1)]

    def adapt(self, state: mx.array, emb: mx.array, slot_bias: mx.array) -> mx.array:
        """StateAdapter with the per-slot bias added after its input projection (Myron's slot_bias)."""
        ad = self.adapter
        dt = ad.inp.weight.dtype
        s32 = state.astype(mx.float32)
        z = ad.inp(mx.concatenate([mx.fast.rms_norm(s32, None, ad.eps), emb.astype(mx.float32)], axis=-1).astype(dt))
        z = z + slot_bias.astype(z.dtype)
        for blk in ad.blocks:
            y = blk.norm(z)
            z = z + blk.down(nn.silu(blk.gate(y)) * blk.up(y))
        rms = mx.sqrt(mx.mean(mx.square(s32), axis=-1, keepdims=True))
        delta = ad.out(ad.out_norm(z)).astype(mx.float32) * rms
        return (ad.keep.astype(mx.float32) * s32 + delta).astype(state.dtype)

    def conf_prob(self, feats: mx.array, logits: mx.array) -> mx.array:
        """Probability the slot's draft is the target's greedy token; logits under the draft's logit map."""
        lp = logits.astype(mx.float32) - mx.logsumexp(logits.astype(mx.float32), axis=-1, keepdims=True)
        p = mx.exp(lp)
        pmax = mx.max(p, axis=-1, keepdims=True)
        ent = -mx.sum(mx.where(p > 0, p * lp, 0.0), axis=-1, keepdims=True)
        x = mx.concatenate([feats.reshape(1, -1).astype(mx.float32), pmax.reshape(1, 1), ent.reshape(1, 1)], axis=-1)
        for mod in self.conf:
            x = mod(x.astype(self.conf[0].weight.dtype))
        return mx.sigmoid(x.astype(mx.float32)).reshape(())


def load_glimmer_block_model(path: str | Path, dtype=mx.bfloat16) -> GlimmerBlockModel:
    local = Path(path)
    cfg = GlimmerNativeConfig.from_dict(json.loads((local / "config.json").read_text()))
    if cfg.draft_mode != "block" or not cfg.ar_head or cfg.two_pass or cfg.ar_cross:
        raise ValueError("block runtime takes draft_mode=block with the plain AR slot head (no two-pass, no ar_cross)")
    model = GlimmerBlockModel(cfg)
    weights = mx.load(str(local / "model.safetensors"))
    weights = {k: (v.astype(mx.float32) if k == "adapter.keep" else v.astype(dtype)) for k, v in weights.items()}
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return model


def _slot_masks(n_ctx: int, k: int, anchor: int, sliding: bool, window: int) -> mx.array:
    """[1, 1, K, n_ctx + K]: slot s sees the committed context it would at position anchor+1+s
    (ctx is position-ordered and ends at the anchor) and the block's slots <= s."""
    slot = mx.arange(k)[:, None]
    if sliding:
        pos = (anchor - n_ctx + 1) + mx.arange(n_ctx)[None, :]
        ctx = pos >= anchor + 2 + slot - window
    else:
        ctx = mx.ones((k, n_ctx), dtype=mx.bool_)
    block = mx.arange(k)[None, :] <= slot
    return mx.concatenate([ctx, block], axis=1).reshape(1, 1, k, n_ctx + k)


def trunk_block(model: GlimmerBlockModel, text_model: Any, state: mx.array, bonus_id: mx.array, anchor: int,
                ctx: list[tuple[mx.array, mx.array]], k: int, compiled: dict | None = None) -> mx.array:
    """The trunk over K slots: returns the pre-norm outputs h [1, K, C]."""
    cfg = model.config
    fns = compiled or {}
    bonus = text_model.embed_norm(text_model.embed_tokens(bonus_id.reshape(1))).reshape(1, -1)
    embs = mx.concatenate([bonus.astype(model.mask_emb.dtype), model.mask_emb[: k - 1]], axis=0) if k > 1 else bonus
    st = mx.broadcast_to(state.reshape(1, -1), (k, state.shape[-1]))
    h = (fns.get("adapt") or model.adapt)(st, embs, model.slot_bias[:k]).reshape(1, k, -1)
    pos = mx.array(anchor + 1, dtype=mx.int32)
    for i, (l_idx, sliding) in enumerate(zip(cfg.mirror_layers, cfg.sliding)):
        layer, loras = text_model.layers[l_idx], model.layers[i]
        pre = fns.get(("pre", i)) or (lambda a, b, L=layer, R=loras, S=sliding: _layer_pre(L, R, a, b, S))
        post = fns.get(("post", i)) or (lambda a, b, c, L=layer, R=loras: _layer_post(L, R, a, b, c))
        x, q, kk, vv = pre(h, pos)
        ck, cv = ctx[i]
        keys = mx.concatenate([ck.astype(q.dtype), kk], axis=2)
        values = mx.concatenate([cv.astype(q.dtype), vv], axis=2)
        mask = _slot_masks(int(ck.shape[2]), k, anchor, sliding, cfg.sliding_window)
        o = mx.fast.scaled_dot_product_attention(q, keys, values, scale=layer.self_attn.scale, mask=mask)
        h = post(h, x, o)
    return h


def block_draft(model: GlimmerBlockModel, text_model: Any, lm_head: Any, state: mx.array, bonus_id, anchor: int,
                ctx: list, k: int, *, vocabulary=None, head_rows=None, sampler=None, vocab_size: int | None = None,
                full_head: bool = False, forced: list[int] | None = None, compiled: dict | None = None,
                want_conf: bool = False, stop_below: float | None = None):
    """Draft K tokens after the bonus. Returns dict(tokens [K], accepts (q rows, sampled only),
    conf [K] (with a confidence head), finals (full_head only: each slot's corrected final hidden)).

    full_head scores the whole head per slot (the reference semantics, for parity); otherwise each
    slot picks among its trunk top-64 candidates (scripts-in-use rows when given)."""
    cfg = model.config
    bonus_id = (bonus_id if isinstance(bonus_id, mx.array) else mx.array([bonus_id])).reshape(1).astype(mx.uint32)
    h = trunk_block(model, text_model, state, bonus_id, anchor, ctx, k, compiled)
    fin = text_model.norm(h)  # [1, K, C]
    mult, cap = _logit_map(cfg, text_model)
    qhead = _affine_head(lm_head)
    if not full_head:
        if head_rows is not None:
            base = vocabulary.logits(fin, head_rows).reshape(k, -1)
        else:
            base = lm_head(fin).reshape(k, -1)
        idx = mx.argpartition(-base, CANDIDATES - 1, axis=-1)[:, :CANDIDATES]
        top_vals = mx.take_along_axis(base, idx, axis=-1).astype(mx.float32)
        cand = (head_rows.ids[idx] if head_rows is not None else idx).astype(mx.uint32)
        dense_w = getattr(lm_head, "weight", None) if isinstance(lm_head, nn.Linear) else None
    caches = [[] for _ in model.ar.layers]
    u = model.ar.trunk_in(h)
    tok = bonus_id
    out, accepts, confs, finals = [], [], [], []
    for s in range(k):
        prev = text_model.embed_norm(text_model.embed_tokens(tok)).reshape(1, 1, -1)
        delta, feats = model.ar.step(u[:, s : s + 1], prev, caches)
        if full_head:
            fin_s = (fin[:, s : s + 1].astype(mx.float32) + delta.astype(mx.float32)).astype(fin.dtype)
            finals.append(fin_s)
            raw = lm_head(fin_s).reshape(1, -1).astype(mx.float32)
            ids = None
        else:
            d = delta.reshape(1, -1).astype(fin.dtype)
            if _fused_pick_eligible(qhead, d):
                _t, extra = fused_pick(qhead, d[0], cand[s], mx.zeros((CANDIDATES,), dtype=mx.float32))
            elif qhead is not None:
                extra = mx.quantized_matmul(d[None], qhead.weight[cand[s]], qhead.scales[cand[s]], qhead.biases[cand[s]],
                                            transpose=True, group_size=qhead.group_size, bits=qhead.bits).reshape(-1)
            else:
                extra = (dense_w[cand[s]].astype(d.dtype) @ d.reshape(-1, 1)).reshape(-1)
            raw = (top_vals[s] + extra.astype(mx.float32)).reshape(1, -1)
            ids = cand[s]
        served = raw * mult
        if cap:
            served = mx.tanh(served / cap) * cap
        if sampler is None:
            best = mx.argmax(raw, axis=-1)
            tok = (best if ids is None else ids[best]).reshape(1).astype(mx.uint32)
        else:
            from ...patches.mlx_lm_mtp import batch_generator as bg

            if ids is None:
                row = served
            else:
                row = mx.put_along_axis(mx.full((1, int(vocab_size)), -float("inf"), dtype=mx.float32),
                                        ids.reshape(1, -1).astype(mx.int32), served, axis=-1)
            lp = row - mx.logsumexp(row, axis=-1, keepdims=True)
            tok, accept_lp = bg._sample_draft_with_logprobs(sampler, lp)
            tok = tok.reshape(1).astype(mx.uint32)
            accepts.append(accept_lp.reshape(-1))
        if want_conf and cfg.conf_head:
            confs.append(model.conf_prob(feats, served))
        out.append(tok)
        if stop_below is not None and confs and s + 1 < k and float(confs[-1].item()) < stop_below:
            # The verify would not take the slots after this one: stop drafting (one host read per slot).
            break
        if forced is not None and s < len(forced):
            tok = mx.array([forced[s]], dtype=mx.uint32)
    res = {"tokens": mx.concatenate(out).astype(mx.uint32), "accepts": accepts}
    if confs:
        res["conf"] = mx.stack(confs)
    if full_head:
        res["finals"] = finals
    return res


class GlimmerBlockDrafter(GlimmerNativeDrafter):
    """oMLX block drafter over the block-parallel Glimmer-native Tether (drafts after the commit)."""

    def __init__(self, model: GlimmerBlockModel, target_language_model: Any, *, block_size: int, source_path: str,
                 adaptive: bool = True, conf_threshold: float | None = None):
        super().__init__(model, target_language_model, block_size=block_size, source_path=source_path,
                         adaptive=adaptive)
        self.conf_threshold = (CONF_THRESHOLD if conf_threshold is None else float(conf_threshold)) \
            if model.config.conf_head else None
        self._block_fns: dict = {}

    def _block_compiled(self) -> dict:
        key = threading.get_ident()
        fns = self._block_fns.get(key)
        if fns is None:
            cfg, text = self.native.config, self.language_model.model
            fns = {"adapt": mx.compile(self.native.adapt)}
            for i, (l_idx, sl) in enumerate(zip(cfg.mirror_layers, cfg.sliding)):
                layer, loras = text.layers[l_idx], self.native.layers[i]
                fns[("pre", i)] = mx.compile(lambda h, p, a=layer, b=loras, c=sl: _layer_pre(a, b, h, p, c))
                fns[("post", i)] = mx.compile(lambda h, x, o, a=layer, b=loras: _layer_post(a, b, h, x, o))
            self._block_fns[key] = fns
        return fns

    def draft_row(self, gen_batch: Any, uid: Any, anchor_hidden: mx.array, bonus_id: mx.array, k_blk: int,
                  job_idx: int = 0, head_rows=None):
        caches = gen_batch.prompt_cache
        length = self._length(caches)
        return block_draft(self.native, self.language_model.model, self.language_model.lm_head,
                           anchor_hidden.reshape(1, -1), bonus_id.reshape(-1)[-1:], max(0, length - 1),
                           self._ctx_ordered(caches), k_blk, vocabulary=self.vocabulary, head_rows=head_rows,
                           vocab_size=self._vocab, compiled=self._block_compiled())["tokens"]

    def draft(self, jobs) -> None:
        for gen_batch, state, captured, committed, _prev in jobs:
            self._state_batch[state.uid] = gen_batch
            if captured:
                self.seed(state.uid, captured)
            hidden = self._last_hidden.get(state.uid)
            if hidden is None:
                raise RuntimeError(f"Glimmer block drafter has no hidden for uid={state.uid!r}")
            caches = gen_batch.prompt_cache
            length = self._length(caches)
            k = self._proposal_count(state)
            res = block_draft(self.native, self.language_model.model, self.language_model.lm_head,
                              hidden.reshape(1, -1), committed.reshape(-1)[-1:], max(0, length - 1),
                              self._ctx_ordered(caches), k, vocabulary=self.vocabulary,
                              head_rows=self._head_rows(gen_batch, state), sampler=self._sampler(gen_batch, state),
                              vocab_size=self._vocab, compiled=self._block_compiled(),
                              want_conf=self.conf_threshold is not None, stop_below=self.conf_threshold)
            tokens, accepts = res["tokens"], res["accepts"]
            if "conf" in res and k > 1:
                # The verify takes the slots before the first whose confidence falls below the threshold
                # (at least one); drafting stopped at that slot.
                keep = mx.cumprod((res["conf"] >= self.conf_threshold).astype(mx.int32))
                n = max(1, int(keep.sum().item()))
                tokens, accepts = tokens[:n], accepts[:n]
            self._commit_native(state, tokens, accepts)
            mx.async_eval(state.drafts, *accepts)


def load_glimmer_block_drafter(path: str, target_model: Any, *, tokenizer: Any = None, block_size: int | None = None,
                               verify_mode: str | None = None, conf_threshold: float | None = None,
                               **_unused) -> GlimmerBlockDrafter:
    from . import resolve_verify_mode
    from .vocabulary import DraftVocabulary

    language_model = getattr(target_model, "language_model", target_model)
    model = load_glimmer_block_model(path)
    cfg = model.config
    block = int(block_size or cfg.block_size + 1)
    drafter = GlimmerBlockDrafter(model, language_model, block_size=min(block, cfg.block_size + 1), source_path=path,
                                  adaptive=resolve_verify_mode(verify_mode), conf_threshold=conf_threshold)
    if tokenizer is not None:
        drafter.vocabulary = DraftVocabulary.build(language_model.lm_head, tokenizer)
    logger.info("Glimmer block drafter loaded: path=%s block=%d mirror=%s conf=%s", path, drafter.block_size,
                cfg.mirror_layers, drafter.conf_threshold)
    return drafter
