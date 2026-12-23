# SPDX-License-Identifier: Apache-2.0
"""Verify projections on a GPU the fixed routes were not tuned on take the fastest timed kernel."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import qwen35_verify_qmm as vq
from omlx.utils import hardware

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def _layer(K: int, N: int) -> nn.QuantizedLinear:
    layer = nn.QuantizedLinear(K, N, bias=False, group_size=64, bits=4)
    layer.scales = layer.scales.astype(mx.bfloat16)
    layer.biases = layer.biases.astype(mx.bfloat16)
    mx.eval(layer.parameters())
    return layer


@pytest.mark.parametrize("rows", [3, 4, 5])
def test_untuned_gpu_times_the_routes_once_and_matches_stock(monkeypatch, rows):
    monkeypatch.setattr(hardware, "_GPU_GENERATION", 0)
    monkeypatch.setattr(vq, "_TIMED_ROUTES", {})
    assert vq.apply_verify_qmm_patch()
    layer = _layer(2048, 16384)
    x = (mx.random.normal((1, rows, 2048)) * 0.5).astype(mx.bfloat16)
    stock = mx.quantized_matmul(
        x.reshape(rows, 2048), layer.weight, layer.scales, layer.biases,
        transpose=True, group_size=64, bits=4,
    )
    vq.set_verify_qmm_armed(True)
    try:
        first = layer(x)
        second = layer(x)
    finally:
        vq.set_verify_qmm_armed(False)
    assert [key[:3] for key in vq._TIMED_ROUTES] == [(rows, 2048, 16384)]
    for out in (first, second):
        assert mx.allclose(
            out.reshape(rows, -1).astype(mx.float32), stock.astype(mx.float32),
            rtol=5e-2, atol=5e-2,
        ).item()


def test_tuned_gpu_keeps_the_fixed_routes(monkeypatch):
    monkeypatch.setattr(hardware, "_GPU_GENERATION", 16)
    monkeypatch.setattr(vq, "_TIMED_ROUTES", {})
    assert vq.apply_verify_qmm_patch()
    layer = _layer(2048, 16384)
    x = (mx.random.normal((1, 4, 2048)) * 0.5).astype(mx.bfloat16)
    vq.set_verify_qmm_armed(True)
    try:
        mx.eval(layer(x))
    finally:
        vq.set_verify_qmm_armed(False)
    assert vq._TIMED_ROUTES == {}
