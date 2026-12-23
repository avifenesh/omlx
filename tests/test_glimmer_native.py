# SPDX-License-Identifier: Apache-2.0
"""Glimmer-native Tether: sliding-window positions after the ring wraps, predraft equivalence, 8-bit KV.

A tiny Muse Glimmer (mlx-lm text model, 52 layers, sliding window 16) and a random native drafter
run on the CPU in float32.
"""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_map

from omlx.speculative.dflash.glimmer_native import (
    GlimmerNativeConfig,
    GlimmerNativeDrafter,
    GlimmerNativeModel,
    native_draft,
    read_mirror_ctx,
)

WIN, H, V = 16, 64, 256


@pytest.fixture(autouse=True)
def _cpu():
    with mx.stream(mx.cpu):
        yield


def _target():
    from mlx_lm.models.muse_glimmer import Model, ModelArgs

    args = ModelArgs(hidden_size=H, num_hidden_layers=52, intermediate_size=128, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, vocab_size=V, sliding_window=WIN)
    mx.random.seed(0)
    model = Model(args)
    model.update(tree_map(lambda p: mx.random.normal(p.shape) * 0.2 if p.ndim > 1 else p, model.parameters()))
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model


def _native():
    cfg = GlimmerNativeConfig(hidden_size=H, intermediate_size=128, num_heads=4, num_kv_heads=2, head_dim=16,
                              sliding_window=WIN, lora_rank=4, adapter_dim=32)
    mx.random.seed(1)
    model = GlimmerNativeModel(cfg)
    model.update(tree_map(lambda p: mx.random.normal(p.shape) * 0.05, model.parameters()))
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model


class _TextView:
    """The mlx-lm text model with the attribute names the drafter reads (embed_norm, args)."""

    def __init__(self, target):
        inner = target.model
        self.layers, self.norm, self.embed_tokens = inner.layers, inner.norm, inner.embed_tokens
        self.args = target.args
        self.embed_norm = lambda x: mx.fast.rms_norm(x, None, target.args.rms_norm_eps)


def _prefill(target, tokens, cache):
    target(mx.array(tokens)[None], cache=cache)
    mx.eval([c.state for c in cache])


def _full_ctx(target, tokens):
    """Every layer in a plain cache: the reference K/V with true positions."""
    from mlx_lm.models.cache import KVCache

    cache = [KVCache() for _ in target.layers]
    _prefill(target, tokens, cache)
    return cache


def _draft(native, target, cache, length, k=6, rows=None):
    view = _TextView(target)
    ctx = [read_mirror_ctx(cache[i], sl, length, mx.float32) for i, sl in zip(native.config.mirror_layers, native.config.sliding)]
    state = mx.random.normal((1, H))
    return native_draft(native, view, target.lm_head, state, 7, length - 1, ctx, k, return_hidden=True)


@pytest.mark.parametrize("decode_steps", [0, 3, 21])
def test_ring_positions_match_full_history(decode_steps):
    """After the sliding ring wraps (by a long prefill or by single-token decode), the draft sees
    exactly the window it would see over the whole uncut history."""
    target, native = _target(), _native()
    tokens = list(range(5, 45))  # 40 > WIN
    ring = target.make_cache()
    _prefill(target, tokens, ring)
    for t in range(decode_steps):
        target(mx.array([[50 + t]]), cache=ring)
    mx.eval([c.state for c in ring])
    full = _full_ctx(target, tokens + [50 + t for t in range(decode_steps)])
    length = len(tokens) + decode_steps
    mx.random.seed(3)
    a, fa = _draft(native, target, ring, length)
    mx.random.seed(3)
    b, fb = _draft(native, target, full, length)
    assert a.tolist() == b.tolist()
    # The two caches were written by different kernels (decode steps vs one prefill).
    for x, y in zip(fa, fb):
        assert float(mx.abs(x - y).max()) < 1e-3


def test_predraft_matches_draft_after_commit():
    """A block drafted behind the verify, on the lazy commit count, equals the one drafted after it."""
    target, native = _target(), _native()
    view_lm = SimpleNamespace(model=_TextView(target), lm_head=target.lm_head)
    drafter = GlimmerNativeDrafter(native, view_lm, block_size=7, source_path="")
    rows = 7
    tokens = list(range(5, 45))
    verify = [60 + i for i in range(rows)]
    mx.random.seed(4)
    captured = [mx.random.normal((1, rows, H))]
    for count in range(1, rows + 1):
        cache = target.make_cache()
        _prefill(target, tokens, cache)
        target(mx.array([verify]), cache=cache)  # the verify writes every row
        mx.eval([c.state for c in cache])
        gb = SimpleNamespace(prompt_cache=cache, uids=[0], tokens=[tokens], samplers=[None], fallback_sampler=None)
        state = SimpleNamespace(uid=0, depth=6, controller=None, queue=[], draft_sampler=None)
        anchor_tok = mx.array([verify[count - 1] + 100])
        assert drafter.predraft(gb, state, captured, mx.array([count]), anchor_tok)
        drafter.adopt_predraft(state, count)
        early = state.drafts.tolist()
        for c in cache:
            c.trim(rows - count)
        state2 = SimpleNamespace(uid=1, depth=6, controller=None, queue=[], draft_sampler=None)
        drafter.draft([(gb, state2, [captured[0][:, :count]], anchor_tok.astype(mx.uint32), None)])
        assert early == state2.drafts.tolist(), count


def test_affine8_global_layer_reads():
    """The global mirror layer read from an 8-bit affine cache matches the dense read."""
    from omlx.affine4 import Affine8KVCache

    target, native = _target(), _native()
    tokens = list(range(5, 45))
    cache = target.make_cache()
    _prefill(target, tokens, cache)
    dense = [c for c in cache]
    quant = list(cache)
    quant[51] = Affine8KVCache.from_cache(cache[51])
    mx.random.seed(3)
    a, fa = _draft(native, target, dense, len(tokens))
    mx.random.seed(3)
    b, fb = _draft(native, target, quant, len(tokens))
    for x, y in zip(fa, fb):
        cos = float((x * y).sum() / (mx.linalg.norm(x) * mx.linalg.norm(y)))
        assert cos > 0.999


def test_sampled_q_uses_the_served_logit_map():
    """A sampled draft's q is softmax(softcap * tanh(multiplier * z / softcap)) of the head logits, with
    the checkpoint's map when it sets one and the target's otherwise."""
    from omlx.speculative.dflash.glimmer_native import _logit_map
    from omlx.utils.sampling import make_sampler

    target, native = _target(), _native()
    view = _TextView(target)
    assert _logit_map(native.config, view) == (target.args.output_multiplier, target.args.final_logit_softcapping)
    native.config.logit_multiplier, native.config.logit_softcap = 0.5, 7.0
    assert _logit_map(native.config, view) == (0.5, 7.0)
    tokens = list(range(5, 45))
    cache = target.make_cache()
    _prefill(target, tokens, cache)
    ctx = [read_mirror_ctx(cache[i], sl, len(tokens), mx.float32) for i, sl in zip(native.config.mirror_layers, native.config.sliding)]
    state = mx.random.normal((1, H))
    sampler = make_sampler(temp=1.0)
    toks, qs = native_draft(native, view, target.lm_head, state, 7, len(tokens) - 1, ctx, 1, sampler=sampler, vocab_size=V)
    _, finals = native_draft(native, view, target.lm_head, state, 7, len(tokens) - 1, ctx, 1, return_hidden=True)
    z = target.lm_head(finals[0]).reshape(-1).astype(mx.float32) * 0.5
    want = mx.tanh(z / 7.0) * 7.0
    want = want - mx.logsumexp(want)
    assert float(mx.abs(qs[0] - want).max()) < 1e-4
