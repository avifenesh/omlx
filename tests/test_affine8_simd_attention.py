import mlx.core as mx
import pytest

from omlx.affine4 import Affine8KVCache, BatchAffine8KVCache, _simd_attention

pytestmark = pytest.mark.skipif(
    not (hasattr(mx, "metal") and mx.metal.is_available()), reason="needs Metal"
)


def _reference(cache, queries, keys_state, values_state, scale, mask, sinks):
    keys = cache.key_codec.dequantize(keys_state)
    values = cache.value_codec.dequantize(values_state)
    return mx.fast.scaled_dot_product_attention(
        queries.astype(mx.float32), keys, values, scale=scale, mask=mask, sinks=sinks
    )


@pytest.mark.parametrize("query_length", [1, 3, 16])
@pytest.mark.parametrize("tokens", [37, 2100])
@pytest.mark.parametrize("with_sinks", [False, True])
def test_simd_attention_matches_dequantized_reference(query_length, tokens, with_sinks):
    mx.random.seed(query_length * 7 + tokens)
    kv_heads, repeats, dim = 2, 16, 128
    cache = Affine8KVCache()
    keys = (mx.random.normal((1, kv_heads, tokens, dim)) * 3).astype(mx.bfloat16)
    values = mx.random.normal((1, kv_heads, tokens, dim)).astype(mx.bfloat16)
    keys_state, values_state = cache.update_and_fetch(keys, values)
    keys_state, values_state = cache._unwrap(keys_state), cache._unwrap(values_state)
    queries = mx.random.normal((1, kv_heads * repeats, query_length, dim))
    sinks = mx.random.normal((kv_heads * repeats,)) if with_sinks else None
    mask = "causal" if query_length > 1 else None
    scale = dim**-0.5
    for blocks in (None, 1, 3):
        output = _simd_attention(
            cache, queries, keys_state, values_state, scale, mask, sinks, blocks=blocks
        )
        assert output is not None
        expected = _reference(
            cache, queries, keys_state, values_state, scale, mask, sinks
        )
        assert mx.max(mx.abs(output - expected)).item() < 1e-4


def test_simd_attention_respects_left_padding_and_masks():
    mx.random.seed(3)
    kv_heads, repeats, dim = 2, 4, 128
    rows = []
    for length in (300, 517):
        cache = Affine8KVCache()
        cache.update_and_fetch(
            mx.random.normal((1, kv_heads, length, dim)).astype(mx.bfloat16),
            mx.random.normal((1, kv_heads, length, dim)).astype(mx.bfloat16),
        )
        rows.append(cache)
    batch = BatchAffine8KVCache.merge(rows)
    keys_state, values_state = batch.state
    keys_state, values_state = batch._unwrap(keys_state), batch._unwrap(values_state)
    tokens = keys_state.norms.shape[-1]
    queries = mx.random.normal((2, kv_heads * repeats, 2, dim))
    padding = batch.left_padding.tolist()
    valid = mx.arange(tokens)[None, :] >= mx.array(padding)[:, None]
    causal = mx.arange(2)[:, None] + tokens - 2 >= mx.arange(tokens)[None, :]
    mask = (valid[:, None, None, :] & causal[None, None]).astype(mx.bool_)
    output = _simd_attention(
        batch, queries, keys_state, values_state, dim**-0.5, "causal"
    )
    explicit = _simd_attention(
        batch, queries, keys_state, values_state, dim**-0.5, mask
    )
    expected = _reference(
        batch, queries, keys_state, values_state, dim**-0.5, mask, None
    )
    assert mx.max(mx.abs(output - expected)).item() < 1e-4
    assert mx.max(mx.abs(explicit - expected)).item() < 1e-4
