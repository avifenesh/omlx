# SPDX-License-Identifier: Apache-2.0
"""The Glimmer reader's global read through an 8-bit affine cache matches the dense read (GPU)."""

import mlx.core as mx
import pytest

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


@pytest.mark.parametrize("length,k", [(3000, 4), (3000, 8), (40000, 4)])
def test_affine8_global_read_matches_dense(length, k):
    from mlx_lm.models.cache import KVCache

    from omlx.affine4 import Affine8KVCache
    from omlx.speculative.dflash.glimmer_tether import target_read

    with mx.stream(mx.gpu):
        mx.random.seed(0)
        keys = mx.fast.rms_norm(mx.random.normal((1, 2, length, 128)), None, 1e-5).astype(mx.bfloat16)
        values = mx.random.normal((1, 2, length, 128)).astype(mx.bfloat16)
        dense, packed = KVCache(), Affine8KVCache()
        dense.update_and_fetch(keys, values)
        packed.update_and_fetch(keys, values)
        q = (mx.random.normal((1, 32, k, 128)) * 3).astype(mx.bfloat16)
        a = target_read(dense, 0, 0, length, k, 1, 128**-0.5, mx.bfloat16)(q).astype(mx.float32)
        b = target_read(packed, 0, 0, length, k, 1, 128**-0.5, mx.bfloat16)(q).astype(mx.float32)
        cos = (a * b).sum(-1) / (mx.linalg.norm(a, axis=-1) * mx.linalg.norm(b, axis=-1))
        assert float(cos.min()) > 0.999, float(cos.min())
