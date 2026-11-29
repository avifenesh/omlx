# SPDX-License-Identifier: Apache-2.0
"""Batched speculative verify for Inkling 2.

Over dense caches, rows of a batched verify all keep the fewest drafts any row
accepted, so the rollback trims every row by one count. Each row must then
decode exactly as it would alone, and the packet clamp must keep each row's
output tokens valid. Over the 8-bit affine cache each row keeps its own count.
"""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import KVCache

from omlx.affine4 import Affine8KVCache
from omlx.custom_kernels.nax import is_nax_available
from omlx.patches.inkling2 import cache as windows
from omlx.patches.inkling2 import loopcd
from omlx.patches.mlx_lm_mtp.fused_batch import (
    _clamp_to_shared_accept,
    _ragged_trim_rows,
    _rows_trim_alone,
    _uniform_accept,
)
from omlx.patches.qwen35_verify_qmm import (
    apply_verify_qmm_patch,
    set_verify_qmm_armed,
)
from tests.test_inkling_vlm_mtp import (
    _FIRST_CONTROL,
    _OPEN_THINKING,
    _TINY_LOOP,
    _TINY_LOOPCD,
    _TINY_PLAIN,
    _bf16,
    _inkling2_tiny,
)


def _join(caches):
    joined = []
    for parts in zip(*caches):
        if hasattr(parts[0], "offset"):
            joined.append(type(parts[0]).merge(list(parts)))
        else:
            for part in parts[1:]:
                parts[0].extend(part)
            joined.append(parts[0])
    return joined


@pytest.mark.parametrize("accepted", [0, 3, 7])
@pytest.mark.parametrize("dims", [{}, _TINY_LOOP], ids=["plain", "looped"])
def test_batched_verify_shared_rollback_matches_each_row_alone(dims, accepted):
    model = _inkling2_tiny(sliding_window_size=16, rel_extent=16, **dims)
    assert model._omlx_drafter_single_row is False and _uniform_accept(model)
    drafts = 7
    ids = mx.random.randint(0, 300, (2, 80))
    lengths = (37, 12)
    alone, expected = [], []
    for row, n in enumerate(lengths):
        cache = model.make_cache()
        model(ids[row : row + 1, :n], cache=cache)
        alone.append(cache)
        # Reference: the accepted prefix decoded token by token, then one step.
        reference = model.make_cache()
        model(ids[row : row + 1, :n], cache=reference)
        for t in range(accepted + 1):
            model(ids[row : row + 1, n + t : n + t + 1], cache=reference)
        nxt = n + accepted + 1
        expected.append(model(ids[row : row + 1, nxt : nxt + 1], cache=reference))
    joined = _join(alone)
    block = mx.stack([ids[r, n : n + drafts + 1] for r, n in enumerate(lengths)])
    out = model(block, cache=joined, return_hidden=True, capture_layer_ids=[5])
    mx.eval(out.logits)
    assert model.rollback_speculative_cache(joined, None, [accepted, accepted], drafts + 1) == accepted
    nxt = mx.stack(
        [ids[r, n + accepted + 1 : n + accepted + 2] for r, n in enumerate(lengths)]
    )
    got = model(nxt, cache=joined)
    for row in range(2):
        diff = mx.abs(got[row : row + 1, :, :300] - expected[row][..., :300]).max().item()
        assert diff < 1e-3, (row, diff)


def test_unequal_row_counts_are_rejected():
    model = _inkling2_tiny()
    with pytest.raises(RuntimeError):
        model.rollback_speculative_cache(model.make_cache(), None, [1, 2], 8)


def test_clamp_greedy_keeps_the_target_tokens():
    depth = 3
    # [accepted, targets(depth+1), drafts(depth)]
    a = [3, 5, 6, 7, 9, 5, 6, 7]
    b = [1, 5, 8, 2, 4, 5, 3, 1]
    _clamp_to_shared_accept([a, b], None, depth)
    assert a[0] == b[0] == 1
    # Row a's token after one accepted draft is its target there, which is its draft.
    assert a[1 + 1] == a[1 + depth + 1 + 1] == 6


def test_clamp_stochastic_emits_the_accepted_draft():
    depth = 3
    # [accepted, drafts(depth), corrections(depth), bonus]
    a = [3, 11, 12, 13, 21, 22, 23, 99]
    b = [1, 31, 32, 33, 41, 42, 43, 98]
    _clamp_to_shared_accept(None, [a, b], depth)
    assert a[0] == 1 and a[1 + depth + 1] == 12  # its accepted second draft
    assert b == [1, 31, 32, 33, 41, 42, 43, 98]  # the shortest row is untouched


@pytest.mark.parametrize("dims", [{}, _TINY_LOOP], ids=["plain", "looped"])
def test_rows_with_different_counts_roll_back_alone_and_rejoin(dims):
    # A row can lower its own count after the shared clamp (stop sequence,
    # token limit): each row is split off with its verify windows, rolled
    # back alone, and the batch is rebuilt from the rows.
    model = _inkling2_tiny(sliding_window_size=16, rel_extent=16, **dims)
    drafts, counts = 7, (2, 5)
    ids = mx.random.randint(0, 300, (2, 80))
    lengths = (37, 12)
    alone, expected = [], []
    for row, n in enumerate(lengths):
        cache = model.make_cache()
        model(ids[row : row + 1, :n], cache=cache)
        alone.append(cache)
        reference = model.make_cache()
        model(ids[row : row + 1, : n + counts[row] + 1], cache=reference)
        nxt = n + counts[row] + 1
        expected.append(model(ids[row : row + 1, nxt : nxt + 1], cache=reference))
    joined = _join(alone)
    block = mx.stack([ids[r, n : n + drafts + 1] for r, n in enumerate(lengths)])
    mx.eval(model(block, cache=joined, return_hidden=True, capture_layer_ids=[5]).logits)
    rows = []
    for i, accepted in enumerate(counts):
        row = model.extract_verify_row(joined, i)
        assert model.mtp_partial_rollback(row, accepted, drafts)
        rows.append(row)
    rejoined = _join(rows)
    nxt = mx.stack(
        [ids[r, n + counts[r] + 1 : n + counts[r] + 2] for r, n in enumerate(lengths)]
    )
    got = model(nxt, cache=rejoined)
    for row in range(2):
        diff = mx.abs(got[row : row + 1, :, :300] - expected[row][..., :300]).max().item()
        assert diff < 1e-3, (row, diff)


def _kv8_cache(model):
    return [
        Affine8KVCache(bits=8, seed=3) if type(c) is KVCache else c
        for c in model.make_cache()
    ]


def _prefilled(model, ids, lengths):
    rows = []
    for row, n in enumerate(lengths):
        cache = _kv8_cache(model)
        model(ids[row : row + 1, :n], cache=cache)
        mx.eval([c.state for c in cache])
        rows.append(cache)
    return _join(rows)


def test_rows_trim_alone_over_the_8bit_cache_only():
    model = _inkling2_tiny()
    ids = mx.random.randint(0, 300, (2, 20))
    dense = []
    for row in range(2):
        cache = model.make_cache()
        model(ids[row : row + 1, : 10 + row], cache=cache)
        dense.append(cache)
    assert not _rows_trim_alone(_join(dense))
    assert _rows_trim_alone(_prefilled(model, ids, (10, 11)))


# Accepted drafts per row and cycle (7 drafts a cycle).
_ACCEPTS = [(5, 1, 3), (0, 7, 2), (7, 0, 4), (2, 6, 7), (3, 3, 0), (6, 2, 5), (1, 4, 7)]


def _verify_cycles(model, ids, lengths, tokens):
    """Logits of each row's kept verify positions, cycle by cycle, then of one
    decode step; rejected drafts open thinking."""
    drafts, vocab = 7, 300
    cache = _prefilled(model, ids, lengths)
    done, kept = [0, 0, 0], []
    for want in _ACCEPTS:
        block = [
            tokens[r][done[r] : done[r] + 1 + want[r]]
            + [_OPEN_THINKING] * (drafts - want[r])
            for r in range(3)
        ]
        set_verify_qmm_armed(True)
        try:
            logits = model(mx.array(block), cache=cache)[..., :vocab]
        finally:
            set_verify_qmm_armed(False)
        kept.append([logits[r, : want[r] + 1] for r in range(3)])
        accepted = list(want)
        with _ragged_trim_rows(cache, accepted, drafts):
            rolled = model.rollback_speculative_cache(cache, None, accepted, drafts + 1)
        assert rolled == accepted
        done = [d + a + 1 for d, a in zip(done, accepted)]
        if model.model._caches_thinking_flags:
            history = [
                ids[r, :n].tolist() + tokens[r][: done[r]]
                for r, n in enumerate(lengths)
            ]
            last = [[t for t in h if t >= _FIRST_CONTROL][-1:] for h in history]
            assert cache[-1][0][:, 0].tolist() == [c == [_OPEN_THINKING] for c in last]
    assert min(n + d for n, d in zip(lengths, done)) > 1024
    step = model(mx.array([[tokens[r][done[r]]] for r in range(3)]), cache=cache)
    kept.append([step[r, :, :vocab] for r in range(3)])
    return kept


@pytest.mark.parametrize("head_dim", [32, 128])
@pytest.mark.parametrize(
    "dims", [_TINY_PLAIN, _TINY_LOOP, _TINY_LOOPCD], ids=["plain", "looped", "loopcd"]
)
def test_rows_keep_their_own_accepted_drafts(dims, head_dim, monkeypatch):
    # Batched verify over the 8-bit cache, each row keeping its own accepted
    # drafts across window recuts and the first 1024-key chunk boundary: every
    # kept verify row has the bits of the batch's greedy decode step for its
    # token, loop controllers included.
    if mx.default_device() != mx.gpu:
        pytest.skip("q8 attention kernels")
    monkeypatch.setattr(loopcd, "FIRST_CONTROL_TOKEN", _FIRST_CONTROL)
    monkeypatch.setattr(loopcd, "THINKING_TOKEN", _OPEN_THINKING)
    model = _bf16(
        _inkling2_tiny(sliding_window_size=16, rel_extent=16, head_dim=head_dim, **dims)
    )
    nn.quantize(
        model,
        group_size=64,
        bits=8,
        class_predicate=lambda _, m: isinstance(m, nn.Linear),
    )
    lengths = (1003, 998, 1012)
    ids = mx.random.randint(0, _FIRST_CONTROL, (3, max(lengths)))
    steps = sum(max(a) + 1 for a in _ACCEPTS) + 8

    cache = _prefilled(model, ids, lengths)
    first = mx.stack(
        [
            model(ids[r : r + 1, :n], cache=_kv8_cache(model))[0, -1]
            for r, n in enumerate(lengths)
        ]
    )
    tokens = [mx.argmax(first[:, :300], axis=-1)]
    reference = []
    for _ in range(steps):
        logits = model(tokens[-1][:, None], cache=cache)[:, -1, :300]
        reference.append(logits)
        tokens.append(mx.argmax(logits, axis=-1))
    reference = mx.stack(reference, axis=1)
    tokens = mx.stack(tokens, axis=1).tolist()

    got = _verify_cycles(model, ids, lengths, tokens)
    done, expected = [0, 0, 0], []
    for want in _ACCEPTS + [(0, 0, 0)]:
        expected.append(
            [reference[r, done[r] : done[r] + want[r] + 1] for r in range(3)]
        )
        done = [d + a + 1 for d, a in zip(done, want)]
    for cycle, (rows, refs) in enumerate(zip(got, expected)):
        for r, (a, b) in enumerate(zip(rows, refs)):
            assert mx.array_equal(a, b).item(), (cycle, r)


def test_rows_short_of_the_window_end_read_as_moved_rows():
    # A row that kept fewer drafts ends short of the newest window column until
    # a re-cut; reading the state slots first moves it, with the same bits.
    if mx.default_device() != mx.gpu:
        pytest.skip("decode kernels read each row's end")
    model = _bf16(_inkling2_tiny(sliding_window_size=16, rel_extent=16, **_TINY_PLAIN))
    lengths = (40, 33, 47)
    ids = mx.random.randint(0, _FIRST_CONTROL, (3, 60))
    block = mx.stack([ids[r, n : n + 8] for r, n in enumerate(lengths)])
    nxt = mx.stack([ids[r, n + 9 : n + 10] for r, n in enumerate(lengths)])
    logits = []
    for read in (False, True):
        cache = _prefilled(model, ids, lengths)
        mx.eval(model(block, cache=cache))
        with _ragged_trim_rows(cache, [5, 1, 3], 7):
            model.rollback_speculative_cache(cache, None, [5, 1, 3], 8)
        if read:
            mx.eval([e.cache for e in cache if isinstance(e, windows.ArraysCache)])
        logits.append(model(nxt, cache=cache))
    assert mx.array_equal(logits[0], logits[1]).item()


@pytest.mark.parametrize("dims", [_TINY_PLAIN, _TINY_LOOP], ids=["plain", "looped"])
def test_rows_have_one_set_of_bits_at_every_batch_size_and_block_length(dims):
    # A row's logits do not depend on how many rows share its forward: a B=3
    # verify block equals the B=3 decode steps, each B=3 decode row equals the
    # row decoded alone, and a lone verify block equals its decode steps.
    if not is_nax_available():
        pytest.skip("tensor-unit projections")
    apply_verify_qmm_patch()
    model = _bf16(
        _inkling2_tiny(
            sliding_window_size=16,
            rel_extent=16,
            hidden_size=1024,
            head_dim=128,
            swa_head_dim=128,
            **dims,
        )
    )
    nn.quantize(
        model,
        group_size=64,
        bits=8,
        class_predicate=lambda _, m: isinstance(m, nn.Linear),
    )
    lengths = (40, 33, 47)
    ids = mx.random.randint(0, _FIRST_CONTROL, (3, 60))
    block = mx.stack([ids[r, n : n + 8] for r, n in enumerate(lengths)])

    def decode(cache, tokens):
        return mx.concatenate(
            [model(tokens[:, t : t + 1], cache=cache) for t in range(8)], axis=1
        )

    def verify(cache, tokens, row_exact):
        set_verify_qmm_armed(True, row_exact=row_exact)
        try:
            return model(tokens, cache=cache)
        finally:
            set_verify_qmm_armed(False)

    batch_decode = decode(_prefilled(model, ids, lengths), block)
    assert mx.array_equal(
        verify(_prefilled(model, ids, lengths), block, False), batch_decode
    ).item()
    for r, n in enumerate(lengths):
        alone = _kv8_cache(model)
        model(ids[r : r + 1, :n], cache=alone)
        steps = decode(alone, block[r : r + 1])
        assert mx.array_equal(steps[0], batch_decode[r]).item(), r
    alone = _kv8_cache(model)
    model(ids[:1, : lengths[0]], cache=alone)
    assert mx.array_equal(verify(alone, block[:1], True)[0], batch_decode[0]).item()


def test_decode_projection_rows_have_the_same_bits_at_every_row_count():
    # The tensor-unit projection of decode and verify rows, a partial last
    # 32-column tile included: row r of an M-row call equals the one-row call.
    if not is_nax_available():
        pytest.skip("tensor-unit projections")
    from omlx.patches.inkling2.model import _rows_linear

    proj = nn.QuantizedLinear(1024, 1048, bias=False, group_size=64, bits=8)
    codes = mx.random.randint(0, 2**32 - 1, proj.weight.shape)
    scales = mx.random.uniform(shape=proj.scales.shape) * 1e-2
    biases = mx.random.normal(proj.biases.shape) * 1e-2
    proj.update(
        {
            "weight": codes.astype(mx.uint32),
            "scales": scales.astype(mx.bfloat16),
            "biases": biases.astype(mx.bfloat16),
        }
    )
    x = mx.random.normal((60, 1024)).astype(mx.bfloat16)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        alone = mx.concatenate([_rows_linear(proj, x[r : r + 1]) for r in range(60)])
        for rows in (3, 24, 60):
            got = _rows_linear(proj, x[:rows])
            assert mx.array_equal(got, alone[:rows]).item(), rows
    finally:
        set_verify_qmm_armed(False)
    stock = mx.quantized_matmul(
        x, proj.weight, proj.scales, proj.biases, group_size=64, bits=8
    )
    assert mx.abs(alone - stock).max().item() <= 2e-2 * mx.abs(stock).max().item()


def test_an_extracted_window_row_holds_only_its_own_keys():
    # A finished row's store payload must not keep the batch's window buffers.
    model = _bf16(
        _inkling2_tiny(
            sliding_window_size=256, rel_extent=16, head_dim=128, **_TINY_PLAIN
        )
    )
    ids = mx.random.randint(0, _FIRST_CONTROL, (3, 600))
    cache = _prefilled(model, ids, (400, 330, 470))
    states = [e for e in cache if isinstance(e, windows.ArraysCache)]
    batch = sum(c.nbytes for state in states for c in state.cache if c is not None)
    rows = [state.extract(1) for state in states]
    mx.eval([row.cache for row in rows])
    own = sum(c.nbytes for row in rows for c in row.cache if c is not None)
    del cache, states
    mx.synchronize()
    held = mx.get_active_memory()
    del rows
    mx.synchronize()
    assert held - mx.get_active_memory() < own + (batch - own) // 2
