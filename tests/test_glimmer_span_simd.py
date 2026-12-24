# SPDX-License-Identifier: Apache-2.0
"""The simdgroup span kernel matches windowed causal attention, and the Glimmer sliding layers take it."""

import mlx.core as mx
import pytest

from omlx.patches.mlx_vlm_muse_glimmer_compat import apply_mlx_vlm_muse_glimmer_compat_patch
from omlx.patches.mlx_vlm_muse_glimmer_compat import span_attention, span_simd

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def _reference(q, k, v, scale, spans):
    total = k.shape[2]
    cols = mx.arange(total)[None, None, None, :]
    lo = spans[:, None, :, 0:1]
    hi = spans[:, None, :, 1:2]
    mask = (cols >= lo) & (cols < hi)
    return mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32),
        scale=scale, mask=mask,
    )


@pytest.mark.parametrize("rows", [1, 3, 5, 9, 16])
@pytest.mark.parametrize("window", [None, 300])
def test_span_simd_matches_windowed_causal_attention(rows, window):
    mx.random.seed(rows)
    total = 700 + rows - 1
    q = mx.random.normal((2, 32, rows, 128)).astype(mx.bfloat16)
    k = mx.random.normal((2, 2, total, 128)).astype(mx.bfloat16)
    v = mx.random.normal((2, 2, total, 128)).astype(mx.bfloat16)
    spans = span_attention.query_spans(((0, total), (40, total - 3)), rows, window)
    got = span_simd.span_attention(q, k, v, 128**-0.5, spans)
    ref = _reference(q, k, v, 128**-0.5, spans)
    assert mx.abs(got.astype(mx.float32) - ref).max().item() < 4e-3


def test_sliding_layers_take_the_span_kernel_without_the_tensor_unit(monkeypatch):
    apply_mlx_vlm_muse_glimmer_compat_patch()
    import mlx_vlm.models.muse_glimmer.language as language

    monkeypatch.setattr(span_attention, "available", lambda: False)
    monkeypatch.setattr(language, "faster_on_this_gpu", lambda key, candidate, stock: True)
    calls = []
    real = span_simd.span_attention
    monkeypatch.setattr(span_simd, "span_attention", lambda *a: calls.append(1) or real(*a))
    rows, window = 4, 512
    total = window + rows - 1
    q = mx.random.normal((1, 32, rows, 128)).astype(mx.bfloat16)
    k = mx.random.normal((1, 2, total, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, total, 128)).astype(mx.bfloat16)
    out = language._attention_sdpa(
        q, k, v, cache=None, scale=128**-0.5, mask=None, sliding_window=window
    )
    fused = language._attention_sdpa_fused(
        q, k, v, cache=None, scale=128**-0.5, mask=None, sliding_window=window
    )
    assert calls
    assert mx.abs(out.astype(mx.float32) - fused.astype(mx.float32)).max().item() < 1.6e-2
