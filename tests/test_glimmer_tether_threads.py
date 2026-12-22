# SPDX-License-Identifier: Apache-2.0
"""The Glimmer Tether drafts on a thread other than the one that loaded it.

The engine loads drafters on the global MLX thread and steps each model on its
own engine thread, each with its own thread-local stream. Anything the drafter
keeps lazy from load time (quantized weights, buffers) would be evaluated on
the loading thread's stream, which does not exist on the engine thread.
"""

import json
import threading
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from omlx.speculative.dflash.glimmer_tether import (
    GlimmerTetherConfig,
    GlimmerTetherModel,
    load_glimmer_tether_drafter,
)

H, V, LAYERS = 256, 512, 8
KV_LAYERS = (3, 7)

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal streams")


def _checkpoint(path):
    cfg = GlimmerTetherConfig(
        hidden_size=H, d_draft=256, intermediate_size=512, num_draft_layers=2,
        target_kv_layer_ids=KV_LAYERS, target_kv_nope=(True, False), target_num_kv_heads=2,
        target_head_dim=64, cross_num_q_heads=4, self_num_heads=4, self_head_dim=64,
        rotary_dim=64, vocab_size=V, feedback_dim=128, shortlist_k=16,
    )
    model = GlimmerTetherModel(cfg)
    mx.random.seed(0)
    weights = {k: mx.random.normal(v.shape) * 0.05 for k, v in tree_flatten(model.parameters())}
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    (path / "config.json").write_text(json.dumps({
        **{k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
    }))


def _target():
    embed = nn.Embedding(V, H)
    head = nn.QuantizedLinear.from_linear(nn.Linear(H, V, bias=False), group_size=64, bits=4)
    norm = nn.RMSNorm(H)
    mx.eval(embed.parameters(), head.parameters(), norm.parameters())
    return SimpleNamespace(
        model=SimpleNamespace(layers=[None] * LAYERS, norm=norm, embed_tokens=embed),
        lm_head=head,
        args=SimpleNamespace(hidden_size=H),
    )


def _in_thread(fn):
    out = {}

    def run():
        stream = mx.new_thread_local_stream(mx.gpu)
        try:
            with mx.stream(stream):
                out["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller
            out["error"] = exc

    t = threading.Thread(target=run)
    t.start()
    t.join()
    if "error" in out:
        raise out["error"]
    return out.get("value")


@pytest.mark.parametrize("quant", [False, True])
def test_draft_on_another_thread_than_load(tmp_path, quant):
    from mlx_lm.models.cache import KVCache

    _checkpoint(tmp_path)
    target = _target()
    drafter = _in_thread(
        lambda: load_glimmer_tether_drafter(
            str(tmp_path), target, quant_enabled=quant, quant_bits=4, quant_group_size=64
        )
    )

    def draft():
        caches = [None] * LAYERS
        for layer in KV_LAYERS:
            cache = KVCache()
            cache.update_and_fetch(mx.random.normal((1, 2, 40, 64)), mx.random.normal((1, 2, 40, 64)))
            caches[layer] = cache
        gen_batch = SimpleNamespace(prompt_cache=caches, uids=[0], tokens=[[1, 2]], samplers=[None], fallback_sampler=None)
        state = SimpleNamespace(uid=0, depth=drafter.depth, controller=None, queue=[])
        drafter.draft([(gen_batch, state, [mx.random.normal((1, 1, H))], mx.array([5], dtype=mx.uint32), None)])
        mx.eval(state.drafts)
        # A second engine thread (a reloaded engine) drafts with the same drafter.
        return state.drafts.tolist()

    first = _in_thread(draft)
    second = _in_thread(draft)
    assert len(first) == drafter.depth and len(second) == drafter.depth
