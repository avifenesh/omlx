# SPDX-License-Identifier: Apache-2.0
"""Affine matmul of up to 32 rows on GPUs whose stock kernels tile 32 rows.

``y[M, N] = x[M, K] @ dequant(W[N, K])^T``. A threadgroup owns 8 or 16 output columns
and every row, so a weight is read and dequantized once a call, and only as many
8-row matrices are multiplied as the rows fill. Its simdgroups split K. A lane reads
32 consecutive codes of one weight row per 128 inputs and dequantizes them in
registers. All sums are float32, rounded once to the activation dtype.
"""

from __future__ import annotations

import functools

import mlx.core as mx

from ..utils.hardware import get_apple_gpu_generation

BITS = (4, 5, 6, 8)
MIN_ROWS = 9
MAX_ROWS = {mx.bfloat16: 32, mx.float16: 24}
_M2_GENERATION = 14
_GROUP_SIZES = (32, 64, 128)
_MIN_OUTPUTS = 256
_WIDE_OUTPUTS = 4096
_INPUT_STEP = 128

HEADER = """
#define OMLX_UNROLL _Pragma("clang loop unroll(full)")

struct MatrixLane {
    int row;
    int column;
    MatrixLane() {
        const int lane = __metal_get_thread_index_in_simdgroup(ushort());
        row = ((lane >> 1) & 4) | ((lane & 1) << 1);
        column = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    }
    int line(int i) const thread { return row + i; }
};

template <typename T, int BITS>
struct WeightSpan {
    uint words[BITS];
    float scale;
    float bias;

    void read(const device uint* codes, const device T* scales, const device T* biases) thread {
        OMLX_UNROLL
        for (int h = 0; h < BITS; ++h) {
            words[h] = BITS % 4 == 0 ? ((const device uint4*)codes)[h / 4][h % 4] : codes[h];
        }
        scale = float(scales[0]);
        bias = float(biases[0]);
    }

    uint code(int c) const thread {
        const int bit = BITS * c, sh = bit & 31;
        uint v = words[bit >> 5] >> sh;
        if (sh + BITS > 32) v |= words[(bit >> 5) + 1] << (32 - sh);
        return v & ((1u << BITS) - 1u);
    }

    // Invariant: a half holds 1024 + code exactly.
    metal::simdgroup_matrix<float, 8, 8> pair(int j) const thread {
        const half2 q = as_type<half2>(code(j) | code(16 + j) << 16 | 0x64006400u) - 1024.0h;
        metal::simdgroup_matrix<float, 8, 8> w;
        w.thread_elements()[0] = metal::fma(float(q.x), scale, bias);
        w.thread_elements()[1] = metal::fma(float(q.y), scale, bias);
        return w;
    }
};
"""

_SOURCE = """
    using Wide = simdgroup_matrix<float, 8, 8>;
    const int M = x_shape[0];
    const int K = x_shape[1];
#ifdef OMLX_INDEXED
    const int N = ids_shape[0];
#else
    const int N = codes_shape[0];
    const int SPAN = K / S;
#endif
    const MatrixLane at;
    const int part = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int n0 = int(threadgroup_position_in_grid.x) * 8 * C + at.column;
    Wide acc[C * TILES];
    OMLX_UNROLL
    for (int i = 0; i < C * TILES; ++i) acc[i] = Wide(0.0f);
#ifdef OMLX_INDEXED
    // Match MLX's 128-wide stripes for the draft projection.
    for (int k = part * 128; k < K; k += 128 * S) {
#else
    for (int k = part * SPAN; k < (part + 1) * SPAN; k += 128) {
#endif
        vec<T, 8> xs[TILES][2][2];
        WeightSpan<T, BITS> w[C];
        OMLX_UNROLL
        for (int e = 0; e < 4 * TILES; ++e) {
            const int row = min(8 * (e / 4) + at.row + e / 2 % 2, M - 1);
            xs[e / 4][e / 2 % 2][e % 2] = ((const device vec<T, 8>*)(x + row * K + k + 16 * at.column))[e % 2];
        }
        OMLX_UNROLL
        for (int c = 0; c < C; ++c) {
#ifdef OMLX_INDEXED
            const long n = ids[n0 + 8 * c];
#else
            const long n = n0 + 8 * c;
#endif
            const long group = n * (K / GS) + (k + 16 * at.row) / GS;
            w[c].read(codes + n * (K / 32 * BITS) + (k + 16 * at.row) / 32 * BITS, scales + group, biases + group);
        }
        OMLX_UNROLL
        for (int j = 0; j < 16; ++j) {
            Wide rows[TILES];
            OMLX_UNROLL
            for (int t = 0; t < TILES; ++t) {
                rows[t].thread_elements()[0] = float(xs[t][0][j / 8][j % 8]);
                rows[t].thread_elements()[1] = float(xs[t][1][j / 8][j % 8]);
            }
            OMLX_UNROLL
            for (int c = 0; c < C; ++c) {
                const Wide weights = w[c].pair(j);
                OMLX_UNROLL
                for (int t = 0; t < TILES; ++t) {
                    simdgroup_multiply_accumulate(acc[c * TILES + t], weights, rows[t], acc[c * TILES + t]);
                }
            }
        }
    }
    threadgroup float2 sums[S * C * TILES * 32];
    OMLX_UNROLL
    for (int i = 0; i < C * TILES; ++i) {
        sums[(i * S + part) * 32 + lane] = float2(acc[i].thread_elements()[0], acc[i].thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = part; i < C * TILES; i += S) {
        float2 total = 0;
        OMLX_UNROLL
        for (int p = 0; p < S; ++p) total += sums[(i * S + p) * 32 + lane];
        if (SILU) total = total / SILU / (1.0f + exp(-total / SILU));
        const int row = 8 * (i % TILES) + at.row;
        const int n = n0 + 8 * (i / TILES);
        if (row < M) y[row * N + n] = T(total.x);
        if (row + 1 < M) y[(row + 1) * N + n] = T(total.y);
    }
"""


@functools.cache
def _kernel(indexed=False):
    return mx.fast.metal_kernel(
        name="omlx_matrix_rows_qmm" + ("_indexed" if indexed else ""),
        input_names=["x", "codes", "scales", "biases"] + (["ids"] if indexed else []),
        output_names=["y"],
        header=HEADER + ("\n#define OMLX_INDEXED\n" if indexed else ""),
        source=_SOURCE,
    )


def runs_here() -> bool:
    """Whether this GPU runs the kernel faster than the stock ones."""
    return get_apple_gpu_generation() == _M2_GENERATION


def eligible(
    rows: int, width: int, outputs: int, bits, group_size, dtype, fewest: int = MIN_ROWS
) -> bool:
    return (
        fewest <= rows <= MAX_ROWS.get(dtype, 0)
        and runs_here()
        and width % _INPUT_STEP == 0
        and outputs >= _MIN_OUTPUTS
        and outputs % 16 == 0
        and bits in BITS
        and group_size in _GROUP_SIZES
    )


def multiply(x, codes, scales, biases, *, bits: int, group_size: int, silu: int = 0):
    """``x`` (M, K) times affine weights (N, K) -> (M, N) in x's dtype.

    With ``silu`` the output is the SiLU of the product divided by it."""
    width = x.shape[1]
    wide = codes.shape[0] >= _WIDE_OUTPUTS
    columns = 2 if wide else 1
    parts = 4 if wide else 8
    while width % (_INPUT_STEP * parts):
        parts //= 2
    return _launch(x, codes, scales, biases, bits, group_size, parts, columns, silu)


def _launch(
    x, codes, scales, biases, bits, group_size, parts, columns, silu=0, ids=None
):
    rows = x.shape[0]
    outputs = codes.shape[0] if ids is None else ids.size
    return _kernel(ids is not None)(
        inputs=[x, codes, scales, biases] + ([ids] if ids is not None else []),
        template=[
            ("T", x.dtype),
            ("TILES", -(-rows // 8)),
            ("BITS", bits),
            ("GS", group_size),
            ("S", parts),
            ("C", columns),
            ("SILU", silu),
        ],
        grid=(32 * parts * (outputs // (8 * columns)), 1, 1),
        threadgroup=(32 * parts, 1, 1),
        output_shapes=[(rows, outputs)],
        output_dtypes=[x.dtype],
    )[0]


@functools.cache
def _indexed_device():
    # The virtual Metal device uses the non-NAX 4-way split for this shape.
    return mx.metal.is_available() and str(
        mx.device_info().get("architecture", "")
    ).startswith("air64_")


def indexed_logits(hidden, head, ids):
    """Read selected head rows directly, or return None to use the stock projection.

    The vocabulary planner supplies whole tiles of in-range token IDs. MLX uses
    a different reduction for one or two input rows and above sixteen rows.
    """
    width = hidden.shape[-1]
    rows = hidden.size // width
    if not (
        3 <= rows <= 16
        and width >= 1024
        and width % (4 * _INPUT_STEP) == 0
        and ids.ndim == 1
        and ids.size >= _WIDE_OUTPUTS
        and ids.size % 32 == 0
        and ids.dtype == mx.int32
        and head.mode == "affine"
        and head.group_size == 64
        and head.bits == 4
        and head.weight.dtype == mx.uint32
        and head.weight.ndim == 2
        and head.weight.shape[1] * 8 == width
        and head.scales.shape
        == head.biases.shape
        == (head.weight.shape[0], width // 64)
        and hidden.dtype == head.scales.dtype == head.biases.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
        and _indexed_device()
    ):
        return None
    output = _launch(
        hidden.reshape(rows, width),
        head.weight,
        head.scales,
        head.biases,
        bits=head.bits,
        group_size=head.group_size,
        parts=4,
        columns=4,
        ids=ids,
    )
    return output.reshape(*hidden.shape[:-1], -1)


def quantized_matmul(
    x, codes, scales, biases, *, group_size: int, bits: int, mode: str
):
    """``mx.quantized_matmul`` with transposed weights, on this kernel where it is faster."""
    rows, width = x.size // x.shape[-1], x.shape[-1]
    if (
        mode == "affine"
        and eligible(rows, width, codes.shape[0], bits, group_size, x.dtype)
        and x.dtype == scales.dtype == biases.dtype
    ):
        out = multiply(
            x.reshape(rows, width),
            codes,
            scales,
            biases,
            bits=bits,
            group_size=group_size,
        )
        return out.reshape(*x.shape[:-1], -1)
    return mx.quantized_matmul(
        x,
        codes,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )
