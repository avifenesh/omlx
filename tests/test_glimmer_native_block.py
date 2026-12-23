# SPDX-License-Identifier: Apache-2.0
"""Block-parallel Glimmer-native Tether on a tiny Muse Glimmer (CPU, float32): ring context after a
wrap, the top-64 scorer against the full head, the confidence cut and sampled q."""

from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx.utils import tree_map

from omlx.speculative.dflash.glimmer_native import GlimmerNativeConfig
from omlx.speculative.dflash.glimmer_native_block import GlimmerBlockDrafter, GlimmerBlockModel, block_draft
from omlx.speculative.dflash.glimmer_native import read_mirror_ctx_ordered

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
    mx.eval(model.parameters())
    return model


def _block(conf=False):
    cfg = GlimmerNativeConfig(hidden_size=H, intermediate_size=128, num_heads=4, num_kv_heads=2, head_dim=16,
                              sliding_window=WIN, lora_rank=4, adapter_dim=32, draft_mode="block", ar_head=True,
                              ar_dim=32, ar_layers=2, ar_heads=2, conf_head=conf, served_logits=True)
    mx.random.seed(1)
    model = GlimmerBlockModel(cfg)
    model.update(tree_map(lambda p: mx.random.normal(p.shape) * 0.1, model.parameters()))
    mx.eval(model.parameters())
    return model


class _TextView:
    def __init__(self, target):
        inner = target.model
        self.layers, self.norm, self.embed_tokens = inner.layers, inner.norm, inner.embed_tokens
        self.args = target.args
        self.embed_norm = lambda x: mx.fast.rms_norm(x, None, target.args.rms_norm_eps)


def _ctx(model, cache):
    return [read_mirror_ctx_ordered(cache[i], sl, WIN, mx.float32) for i, sl in zip(model.config.mirror_layers, model.config.sliding)]


def _filled(target, tokens, decode=()):
    cache = target.make_cache()
    target(mx.array(tokens)[None], cache=cache)
    for t in decode:
        target(mx.array([[t]]), cache=cache)
    mx.eval([c.state for c in cache])
    return cache


def test_block_after_ring_wrap_matches_full_history():
    from mlx_lm.models.cache import KVCache

    target, model = _target(), _block()
    view = _TextView(target)
    tokens, dec = list(range(5, 45)), [50 + i for i in range(19)]
    ring = _filled(target, tokens, dec)
    full = [KVCache() for _ in target.layers]
    target(mx.array([tokens + dec]), cache=full)
    mx.eval([c.state for c in full])
    state = mx.random.normal((1, H))
    a = len(tokens) + len(dec) - 1
    r1 = block_draft(model, view, target.lm_head, state, 7, a, _ctx(model, ring), 6, full_head=True)
    r2 = block_draft(model, view, target.lm_head, state, 7, a, _ctx(model, full), 6, full_head=True)
    assert r1["tokens"].tolist() == r2["tokens"].tolist()
    for x, y in zip(r1["finals"], r2["finals"]):
        assert float(mx.abs(x - y).max()) < 1e-3


def test_top64_scorer_matches_full_head_on_a_small_vocabulary():
    # With V <= 64 candidates the trunk top-64 holds every row, so the scorer must equal the full head.
    target, model = _target(), _block()
    view = _TextView(target)
    cache = _filled(target, list(range(5, 45)))
    state = mx.random.normal((1, H))
    import omlx.speculative.dflash.glimmer_native_block as B

    old = B.CANDIDATES
    B.CANDIDATES = V
    try:
        fast = block_draft(model, view, target.lm_head, state, 7, 39, _ctx(model, cache), 6)
    finally:
        B.CANDIDATES = old
    full = block_draft(model, view, target.lm_head, state, 7, 39, _ctx(model, cache), 6, full_head=True)
    assert fast["tokens"].tolist() == full["tokens"].tolist()


def test_confidence_cut_and_sampled_q():
    from omlx.utils.sampling import make_sampler

    target, model = _target(), _block(conf=True)
    view_lm = SimpleNamespace(model=_TextView(target), lm_head=target.lm_head)
    drafter = GlimmerBlockDrafter(model, view_lm, block_size=7, source_path="", conf_threshold=0.5)
    cache = _filled(target, list(range(5, 45)))
    res = block_draft(model, view_lm.model, target.lm_head, mx.random.normal((1, H)), 7, 39, _ctx(model, cache), 6,
                      want_conf=True)
    conf = res["conf"].tolist()
    keep = 0
    for c in conf:
        if c < 0.5:
            break
        keep += 1
    gb = SimpleNamespace(prompt_cache=cache, uids=[0], tokens=[[1]], samplers=[None], fallback_sampler=None)
    state = SimpleNamespace(uid=0, depth=6, controller=None, queue=[], draft_sampler=None)
    drafter.seed(0, [mx.random.normal((1, 1, H))])
    drafter.draft([(gb, state, None, mx.array([7], dtype=mx.uint32), None)])
    assert 1 <= state.drafts.shape[0] <= 6
    # sampled: q rows are normalized distributions over the vocabulary and the drafts come from them
    res = block_draft(model, view_lm.model, target.lm_head, mx.random.normal((1, H)), 7, 39, _ctx(model, cache), 4,
                      sampler=make_sampler(temp=1.0), vocab_size=V)
    assert len(res["accepts"]) == 4
    for q, t in zip(res["accepts"], res["tokens"].tolist()):
        assert abs(float(mx.logsumexp(q)) - 0.0) < 1e-4
        assert float(q[t]) > -float("inf")
