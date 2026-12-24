# SPDX-License-Identifier: Apache-2.0
"""Parity of the MLX Glimmer Tether against Myron's torch model (fp32).

Myron writes a random checkpoint and its draft outputs; the MLX runtime loads the
checkpoint, reads the same synthetic target K/V through a real KV cache and must
match. Needs Myron with torch: OMLX_MYRON_PYTHON and OMLX_MYRON_SRC.
"""

import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.speculative.dflash.glimmer_tether import (
    GlimmerTetherDrafter,
    is_glimmer_tether_config,
    load_glimmer_tether_model,
    read_target_kv,
    read_target_kv_for_anchor,
    tether_draft,
)

MYRON_PY = os.environ.get("OMLX_MYRON_PYTHON")
MYRON_SRC = os.environ.get("OMLX_MYRON_SRC")
pytestmark = pytest.mark.skipif(
    not (MYRON_PY and MYRON_SRC and Path(MYRON_PY).exists()),
    reason="needs OMLX_MYRON_PYTHON and OMLX_MYRON_SRC (Myron with torch)",
)

RESULTS = {}


@pytest.fixture(autouse=True)
def _cpu():
    # Metal's float32 matmul is not IEEE float32 (about 1e-3 relative), so the
    # tight comparison runs on the CPU device.
    with mx.stream(mx.cpu):
        yield


def _reference(tmp_path_factory, case):
    out = tmp_path_factory.mktemp(f"tether-{case.replace('/', '_').replace('=', '_')[-40:]}")
    script = Path(__file__).with_name("glimmer_tether_reference.py")
    env = {**os.environ, "PYTHONPATH": MYRON_SRC}
    subprocess.run([MYRON_PY, str(script), str(out), case], check=True, env=env)
    return out, dict(np.load(out / "ref.npz"))


@pytest.fixture(scope="module", params=["nope", "mixed", "all13"])
def reference(request, tmp_path_factory):
    return request.param, *_reference(tmp_path_factory, request.param)


def _kv_cache(k, v):
    from mlx_lm.models.cache import KVCache

    cache = KVCache()
    cache.update_and_fetch(mx.array(k), mx.array(v))
    return cache


def _target(ref):
    embed = nn.Embedding(*ref["embed"].shape)
    embed.weight = mx.array(ref["embed"])
    head = nn.Linear(ref["head"].shape[1], ref["head"].shape[0], bias=False)
    head.weight = mx.array(ref["head"])
    return embed, head


@pytest.mark.parametrize("ctx", ["long", "short"])
def test_draft_matches_myron(reference, ctx):
    case, out, ref = reference
    import json

    assert is_glimmer_tether_config(json.loads((out / "ckpt" / "config.json").read_text()))
    model = load_glimmer_tether_model(out / "ckpt", dtype=mx.float32)
    embed, head = _target(ref)
    cfg = model.config
    window = cfg.kv_window_size
    sink = min(cfg.kv_sink_tokens, window - 1)
    kv_pairs = []
    length = 0
    for i in range(len(cfg.target_kv_layer_ids)):
        cache = _kv_cache(ref[f"{ctx}.k"][i], ref[f"{ctx}.v"][i])
        keys, values, length = read_target_kv(cache, 0, window, sink, mx.float32)
        kv_pairs.append((keys, values))
    k_blk = cfg.default_block_size
    tokens, u, base, logits, scores, cand_ids = tether_draft(
        model,
        embed_tokens=embed,
        lm_head=head,
        anchor_hidden=mx.array(ref[f"{ctx}.anchor_hidden"]),
        bonus_id=mx.array(ref[f"{ctx}.bonus"]).astype(mx.int32),
        kv_pairs=kv_pairs,
        anchor_pos=mx.array([length - 1], dtype=mx.int32),
        k_blk=k_blk,
        return_scores=True,
    )
    def rel(a, b):
        return float(np.abs(np.array(a) - b).max() / np.abs(b).max())

    diff = {
        "u_rel": rel(u, ref[f"{ctx}.u"]),
        "base_hidden_rel": rel(base, ref[f"{ctx}.base"]),
        "logits_abs": float(np.abs(np.array(logits) - ref[f"{ctx}.logits"]).max()),
        "logits_absmax": float(np.abs(ref[f"{ctx}.logits"]).max()),
    }
    # Candidate sets come from top-k; compare scores per candidate id.
    score_diff = 0.0
    for s in range(k_blk):
        mine = dict(zip(np.array(cand_ids[s])[0].tolist(), np.array(scores[s])[0].tolist()))
        theirs = dict(zip(ref[f"{ctx}.cand_ids"][0, s].tolist(), ref[f"{ctx}.scores"][0, s].tolist()))
        assert set(mine) == set(theirs), f"slot {s} candidate sets differ"
        score_diff = max(score_diff, max(abs(mine[t] - theirs[t]) for t in mine))
    diff["draft_scores"] = score_diff
    ours, theirs = np.array(tokens)[0], ref[f"{ctx}.tokens"][0]
    diff["argmax_agree"] = f"{int((ours == theirs).sum())}/{len(theirs)}"
    print(f"[{case}/{ctx}] {diff}", file=sys.stderr)
    RESULTS[(case, ctx)] = diff
    assert diff["u_rel"] < 1e-5 and diff["base_hidden_rel"] < 1e-5
    assert diff["logits_abs"] < 1e-4 and diff["draft_scores"] < 1e-4
    assert (ours == theirs).all()


def test_quantized_cache_window_matches_dense(reference):
    _case, _out, ref = reference
    from omlx.affine4 import Affine8KVCache

    k, v = mx.array(ref["long.k"][0]), mx.array(ref["long.v"][0])
    dense = _kv_cache(ref["long.k"][0], ref["long.v"][0])
    quant = Affine8KVCache()
    quant.update_and_fetch(k, v)
    dk, dv, dl = read_target_kv(dense, 0, 1024, 16, mx.float32)
    qk, qv, ql = read_target_kv(quant, 0, 1024, 16, mx.float32)
    assert dl == ql == 2000 and dk.shape == qk.shape == (1, 2, 1024, 128)
    rel = float(mx.abs(qk - dk).max() / mx.abs(dk).max())
    assert rel < 0.02, rel
    assert float(mx.abs(qv - dv).max() / mx.abs(dv).max()) < 0.02


def test_quantized_head_feedback_matches_dense_fallback(reference):
    _case, out, ref = reference
    model = load_glimmer_tether_model(out / "ckpt", dtype=mx.float32)
    embed, head = _target(ref)
    qhead = nn.QuantizedLinear.from_linear(head, group_size=64, bits=8)

    class Wrapped(nn.Module):  # hides the QuantizedLinear so the generic path runs
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def __call__(self, x):
            return self.inner(x)

    kv = [
        read_target_kv(_kv_cache(ref["short.k"][i], ref["short.v"][i]), 0, model.config.kv_window_size,
                       model.config.kv_sink_tokens, mx.float32)[:2]
        for i in range(len(model.config.target_kv_layer_ids))
    ]
    args = dict(
        embed_tokens=embed,
        anchor_hidden=mx.array(ref["short.anchor_hidden"]),
        bonus_id=mx.array(ref["short.bonus"]).astype(mx.int32),
        kv_pairs=kv,
        anchor_pos=mx.array([299], dtype=mx.int32),
        k_blk=8,
        return_scores=True,
    )
    fast = tether_draft(model, lm_head=qhead, **args)
    slow = tether_draft(model, lm_head=Wrapped(qhead), **args)
    assert (np.array(fast[0]) == np.array(slow[0])).all()
    for a, b in zip(fast[4], slow[4]):
        assert float(mx.abs(a - b).max()) < 1e-2


@pytest.mark.parametrize("ctx", [300, 2000])
def test_predraft_matches_draft_after_commit(reference, ctx):
    """A block drafted before the host knows the commit count equals the one drafted after it."""
    from types import SimpleNamespace

    _case, out, ref = reference
    model = load_glimmer_tether_model(out / "ckpt", dtype=mx.float32)
    cfg = model.config
    embed, head = _target(ref)
    hidden = cfg.hidden_size
    norm = nn.RMSNorm(hidden)
    lm = SimpleNamespace(
        model=SimpleNamespace(layers=[None] * 52, norm=norm, embed_tokens=embed),
        lm_head=head,
        args=SimpleNamespace(hidden_size=hidden),
    )
    drafter = GlimmerTetherDrafter(model, lm, block_size=9, source_path=str(out))
    win, sink = drafter.kv_window, drafter.kv_sink
    rows = 9  # verify rows: the bonus and eight drafts
    mx.random.seed(3)
    k_all = mx.random.normal((len(cfg.target_kv_layer_ids), 1, 2, ctx + rows, 128))
    v_all = mx.random.normal((len(cfg.target_kv_layer_ids), 1, 2, ctx + rows, 128))
    captured = [mx.random.normal((1, rows, hidden))]

    def batch():
        caches = [None] * 52
        for i, l_idx in enumerate(cfg.target_kv_layer_ids):
            caches[l_idx] = _kv_cache(np.array(k_all[i]), np.array(v_all[i]))
        return SimpleNamespace(prompt_cache=caches, uids=[7], tokens=[[1]], samplers=[None], fallback_sampler=None)

    for count in range(1, rows + 1):
        anchor_tok = mx.array([int(count * 37)], dtype=mx.int32)
        state = SimpleNamespace(uid=7, depth=8, controller=None)
        assert drafter.predraft(batch(), state, captured, mx.array([count]), anchor_tok)
        drafter.adopt_predraft(state, count)
        early = np.array(state.drafts)

        gb = batch()
        for c in gb.prompt_cache:
            if c is not None:
                c.trim(rows - count)
        state2 = SimpleNamespace(uid=8, depth=8, controller=None)
        drafter.draft([(gb, state2, [captured[0][:, :count]], anchor_tok, None)])
        late = np.array(state2.drafts)
        assert (early == late).all(), (count, early, late)

        # Same features, not only the same argmax.
        anchor_pos = mx.array([ctx + count - 1])
        masked, masks, exact = [], [], []
        for i in range(len(cfg.target_kv_layer_ids)):
            full = _kv_cache(np.array(k_all[i]), np.array(v_all[i]))
            k, v, keep = read_target_kv_for_anchor(full, 0, win, sink, rows, anchor_pos, mx.float32)
            masked.append((k, v))
            masks.append(keep)
            exact.append(read_target_kv(gb.prompt_cache[cfg.target_kv_layer_ids[i]], 0, win, sink, mx.float32)[:2])
        h = norm(captured[0][:, count - 1])
        a = model.forward_features(embed(anchor_tok), h, masked, anchor_pos, 8, masks)[1]
        b = model.forward_features(embed(anchor_tok), h, exact, anchor_pos, 8)[1]
        assert float(mx.abs(a - b).max()) < 1e-4


def test_fused_pick_matches_quantized_matmul():
    """The one-kernel candidate pick equals gather + quantized_matmul + argmax (GPU only)."""
    from omlx.speculative.dflash.glimmer_tether import fused_pick

    if not mx.metal.is_available():
        pytest.skip("needs Metal")
    with mx.stream(mx.gpu):
        mx.random.seed(5)
        hidden, vocab = 6656, 2048
        for bits in (4, 8):
            head = nn.QuantizedLinear.from_linear(nn.Linear(hidden, vocab, bias=False), group_size=64, bits=bits)
            delta = (mx.random.normal((hidden,)) * 0.1).astype(mx.bfloat16)
            ids = mx.random.permutation(vocab)[:64].astype(mx.uint32)
            base = mx.random.normal((64,))
            token, scores = fused_pick(head, delta, ids, base)
            ref = mx.quantized_matmul(
                delta[None, None, :], head.weight[ids], head.scales[ids], head.biases[ids],
                transpose=True, group_size=64, bits=bits,
            ).reshape(-1).astype(mx.float32) + base
            assert float(mx.abs(scores - ref).max()) < 2e-2 * max(1.0, float(mx.abs(ref).max()))
            assert int(token.item()) == int(ids[mx.argmax(scores)].item())



# Trained checkpoints to check as well: OMLX_TETHER_CKPTS=dir1,dir2 (Myron loads the same directory).
_TRAINED = [f"ckpt={p}" for p in os.environ.get("OMLX_TETHER_CKPTS", "").split(",") if p]


@pytest.fixture(scope="module", params=["reader", "reader_abl", "v1_aux", "v1_raw", "v1_norm", *_TRAINED])
def reader_reference(request, tmp_path_factory):
    return request.param, *_reference(tmp_path_factory, request.param)


def _target_caches(k_all, v_all, sliding_flags, decode_tail=8):
    """The target's own caches over the same K/V: rotating (2048) on local layers, plain on the global one.

    The last positions go in one token at a time, so the rotating ring wraps as in decode."""
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    caches = []
    for k, v, sliding in zip(k_all, v_all, sliding_flags):
        c = RotatingKVCache(max_size=2048) if sliding else KVCache()
        n = k.shape[2]
        head = max(1, n - decode_tail)
        c.update_and_fetch(mx.array(k[:, :, :head]), mx.array(v[:, :, :head]))
        for t in range(head, n):
            c.update_and_fetch(mx.array(k[:, :, t : t + 1]), mx.array(v[:, :, t : t + 1]))
        caches.append(c)
    return caches


@pytest.mark.parametrize("ctx", ["long", "short"])
def test_glimmer_reader_matches_myron(reader_reference, ctx):
    """The Glimmer reader read from the target's live caches (wrapped ring, whole global context) gives
    Myron's draft (bool masks over the full K/V)."""
    from omlx.speculative.dflash.glimmer_tether import target_read

    case, out, ref = reader_reference
    model = load_glimmer_tether_model(out / "ckpt", dtype=mx.float32)
    cfg = model.config
    embed, head = _target(ref)
    k_all, v_all = ref[f"{ctx}.k"], ref[f"{ctx}.v"]
    length = k_all.shape[3]
    n_main = len(cfg.target_kv_layer_ids)
    sliding = [not cfg.layer_nope(i) for i in range(n_main)] + [True] * len(cfg.aux_kv_layer_ids)
    windows = [cfg.layer_window(i) for i in range(n_main)] + [cfg.aux_window(i) for i in range(len(cfg.aux_kv_layer_ids))]
    caches = _target_caches(k_all, v_all, sliding)
    k_blk = cfg.default_block_size
    reads = [target_read(c, 0, w, length, k_blk, cfg.query_pos_offset, cfg.target_head_dim**-0.5, mx.float32)
             for c, w in zip(caches, windows)]
    tokens, u, base, logits, scores, cand_ids = tether_draft(
        model, embed_tokens=embed, lm_head=head, anchor_hidden=mx.array(ref[f"{ctx}.anchor_hidden"]),
        bonus_id=mx.array(ref[f"{ctx}.bonus"]).astype(mx.int32), kv_pairs=reads,
        anchor_pos=mx.array([length - 1], dtype=mx.int32), k_blk=k_blk, return_scores=True)
    a, b = np.array(logits).reshape(k_blk, -1), ref[f"{ctx}.logits"].reshape(k_blk, -1)
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    rel = float(np.abs(np.array(base) - ref[f"{ctx}.base"]).max() / np.abs(ref[f"{ctx}.base"]).max())
    ours, theirs = np.array(tokens)[0], ref[f"{ctx}.tokens"][0]
    print(f"[{case}/{ctx}] logits cos min {cos.min():.7f} base_hidden_rel {rel:.2e} argmax {int((ours == theirs).sum())}/{len(theirs)}",
          file=sys.stderr)
    # fp32 sums over 2500 keys in a different order: relative error ~1e-4 on the base hidden.
    assert cos.min() >= 0.999999 and rel < 5e-4
    assert (ours == theirs).all()
    # Token feedback: the reranked shortlist scores, per candidate id.
    ref_ids, ref_scores = ref[f"{ctx}.cand_ids"], ref[f"{ctx}.scores"]
    assert len(scores) == ref_ids.shape[1]
    for s in range(len(scores)):
        mine = dict(zip(np.array(cand_ids[s])[0].tolist(), np.array(scores[s])[0].tolist()))
        theirs_s = dict(zip(ref_ids[0, s].tolist(), ref_scores[0, s].tolist()))
        assert set(mine) == set(theirs_s), f"slot {s} candidate sets differ"
        assert max(abs(mine[t] - theirs_s[t]) for t in mine) < 1e-3 * max(1.0, max(abs(v) for v in theirs_s.values()))
