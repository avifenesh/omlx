# SPDX-License-Identifier: Apache-2.0
"""A device that cannot load the TensorOps attention kernel is asked once, not per shape."""

import mlx.core as mx
import pytest

import omlx.affine4 as affine4
from omlx.affine4 import Affine8KVCache

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def test_unloadable_tensor_ops_kernel_is_not_rebuilt_for_each_row_count(monkeypatch):
    builds = []

    def unloadable(*args, **kwargs):
        builds.append(args)
        raise RuntimeError("[metal::Device] Unable to load kernel custom_kernel_affine8_mpp")

    monkeypatch.setattr(affine4, "_mpp_attention_kernel", unloadable)
    monkeypatch.setattr(affine4, "_TENSOR_OPS_UNLOADABLE", False)
    monkeypatch.setattr(affine4, "_NATIVE_LAUNCHABLE", {})
    monkeypatch.setattr(affine4, "is_nax_available", lambda: False)
    mx.random.seed(0)
    cache = Affine8KVCache()
    for _ in range(3):
        kv = mx.random.normal((1, 2, 1024, 128)).astype(mx.bfloat16)
        cache.update_and_fetch(kv, kv)
    keys, values = cache.state
    keys, values = cache._unwrap(keys), cache._unwrap(values)
    for rows in (1, 2, 3, 4, 5):
        q = mx.random.normal((1, 32, rows, 128)).astype(mx.bfloat16)
        out = cache.attention(q, scale=128**-0.5, mask="causal" if rows > 1 else None)
        mx.eval(out)
        assert out.shape == q.shape
    assert len(builds) == 1
