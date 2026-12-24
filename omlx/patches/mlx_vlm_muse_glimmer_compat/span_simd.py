# SPDX-License-Identifier: Apache-2.0
"""Simdgroup attention for a few query rows that each read one key span.

The same contract as span_attention (each query row reads its own [start, end)
of the keys, so causality, a sliding window, left padding and a shorter row
need no mask), for GPUs without the tensor unit. MLX's fused SDPA leaves its
vector kernel once a window or mask comes with more than two rows, which on the
24 GB VM's GPU costs 0.86 ms per sliding layer instead of 0.37.

A threadgroup holds the sixteen query heads of one KV head for one query row,
one simdgroup per head, and walks one chunk of the row's keys: each lane owns
D / 32 dimensions, a key's score is one simd sum, and the softmax runs online.
A second launch joins the chunks.
"""

from __future__ import annotations

import functools
import struct

import mlx.core as mx

GROUP = 16
MAX_ROWS = 16
CHUNK = 128

_PARTIAL = """
    const uint lane = thread_position_in_threadgroup.x;
    const uint rep = thread_position_in_threadgroup.y;
    const int block = int(threadgroup_position_in_grid.x);
    const int site = int(threadgroup_position_in_grid.z);
    const int chunk = params[0];
    const int blocks = params[1];
    const float scale = as_type<float>(params[2]);
    const int rows = params[3];
    const int r = site % rows;
    const int bh = site / rows;
    const int batch = bh / KVH;
    const int head = bh % KVH;
    const int lo = max(int(spans[(batch * rows + r) * 2]), block * chunk);
    const int hi = min(int(spans[(batch * rows + r) * 2 + 1]), (block + 1) * chunk);
    const int qh = head * 16 + int(rep);
    const device T* qp = q + ((long(batch) * KVH * 16 + qh) * rows + r) * D;
    constexpr int PER = D / 32;
    float qv[PER];
    for (int i = 0; i < PER; ++i) qv[i] = float(qp[lane * PER + i]) * scale;
    const device T* kb = k + batch * k_strides[0] + head * k_strides[1] + lane * PER;
    const device T* vb = v + batch * v_strides[0] + head * v_strides[1] + lane * PER;
    const long ks = k_strides[2];
    const long vs = v_strides[2];
    float m = -INFINITY;
    float l = 0.0f;
    float o[PER];
    for (int i = 0; i < PER; ++i) o[i] = 0.0f;
    int t = lo;
    for (; t + 4 <= hi; t += 4) {
        float s[4];
        for (int u = 0; u < 4; ++u) {
            const device T* kr = kb + long(t + u) * ks;
            float acc = 0.0f;
            for (int i = 0; i < PER; ++i) acc += qv[i] * float(kr[i]);
            s[u] = simd_sum(acc);
        }
        float nm = max(max(max(m, s[0]), max(s[1], s[2])), s[3]);
        float f = fast::exp(m - nm);
        l *= f;
        for (int i = 0; i < PER; ++i) o[i] *= f;
        for (int u = 0; u < 4; ++u) {
            float p = fast::exp(s[u] - nm);
            l += p;
            const device T* vr = vb + long(t + u) * vs;
            for (int i = 0; i < PER; ++i) o[i] += p * float(vr[i]);
        }
        m = nm;
    }
    for (; t < hi; ++t) {
        const device T* kr = kb + long(t) * ks;
        float acc = 0.0f;
        for (int i = 0; i < PER; ++i) acc += qv[i] * float(kr[i]);
        float s = simd_sum(acc);
        float nm = max(m, s);
        float f = fast::exp(m - nm);
        float p = fast::exp(s - nm);
        l = l * f + p;
        const device T* vr = vb + long(t) * vs;
        for (int i = 0; i < PER; ++i) o[i] = o[i] * f + p * float(vr[i]);
        m = nm;
    }
    const long line = (long(bh) * 16 * rows + long(rep) * rows + r) * blocks + block;
    for (int i = 0; i < PER; ++i) o_part[line * D + lane * PER + i] = o[i];
    if (lane == 0) {
        stats[line * 2] = l;
        stats[line * 2 + 1] = m;
    }
"""

_JOIN = """
    const uint d = thread_position_in_threadgroup.x;
    const long line = long(threadgroup_position_in_grid.y);
    const int blocks = params[1];
    float top = -INFINITY;
    for (int b = 0; b < blocks; ++b) {
        if (stats[(line * blocks + b) * 2] > 0.0f)
            top = max(top, stats[(line * blocks + b) * 2 + 1]);
    }
    float mass = 0.0f;
    float acc = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        long idx = line * blocks + b;
        float l = stats[idx * 2];
        if (l > 0.0f) {
            float w = fast::exp(stats[idx * 2 + 1] - top);
            mass += l * w;
            acc += o_part[idx * D + d] * w;
        }
    }
    out[line * D + d] = T(mass > 0.0f ? acc / mass : 0.0f);
"""


@functools.lru_cache(maxsize=None)
def _kernels():
    return (
        mx.fast.metal_kernel(
            name="omlx_span_simd_partial",
            input_names=["q", "k", "v", "spans", "params"],
            output_names=["o_part", "stats"],
            source=_PARTIAL,
            ensure_row_contiguous=False,
        ),
        mx.fast.metal_kernel(
            name="omlx_span_simd_join",
            input_names=["o_part", "stats", "params"],
            output_names=["out"],
            source=_JOIN,
        ),
    )


def fits(queries: mx.array, keys: mx.array) -> bool:
    return (
        mx.default_device() == mx.gpu
        and 1 <= queries.shape[2] <= MAX_ROWS
        and queries.shape[1] == GROUP * keys.shape[1]
        and queries.shape[-1] % 32 == 0
        and queries.shape[-1] <= 256
        and keys.shape[-1] == queries.shape[-1]
        and queries.dtype == keys.dtype
        and queries.dtype in (mx.bfloat16, mx.float16)
    )


def span_attention(queries, keys, values, scale: float, spans) -> mx.array:
    """queries (B, 16 * KVH, R, D) over keys and values (B, KVH, T, D); spans
    (B, R, 2) int32 holds each row's [start, end)."""
    batch, heads, rows, width = queries.shape
    kv_heads, total = keys.shape[1], keys.shape[2]
    blocks = -(-total // CHUNK)
    bits = struct.unpack("<i", struct.pack("<f", scale))[0]
    params = mx.array([CHUNK, blocks, bits, rows], dtype=mx.int32)
    partial, join = _kernels()
    lines = batch * heads * rows
    o_part, stats = partial(
        inputs=[mx.contiguous(queries), keys, values, spans, params],
        template=[("T", queries.dtype), ("D", width), ("KVH", kv_heads)],
        grid=(32 * blocks, GROUP, batch * kv_heads * rows),
        threadgroup=(32, GROUP, 1),
        output_shapes=[(lines * blocks, width), (lines * blocks, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    out = join(
        inputs=[o_part, stats, params],
        template=[("T", queries.dtype), ("D", width)],
        grid=(width, lines, 1),
        threadgroup=(width, 1, 1),
        output_shapes=[(lines, width)],
        output_dtypes=[queries.dtype],
    )[0]
    return out.reshape(batch, heads, rows, width)
