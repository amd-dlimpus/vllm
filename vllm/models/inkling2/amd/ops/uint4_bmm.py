# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UINT4 expert GEMMs of bf16 activations (W4A16), for AMD Quark UINT4-AWQ
exports.

The weights stay in the export's AutoAWQ layout: `weight` int32
`[E, K, N // 8]` holds the uint4 codes of eight consecutive output channels
per word, channel `c` of a word in nibble `[0, 4, 1, 5, 2, 6, 3, 7][c]`;
`zero_point` int32 `[E, K // 128, N // 8]` packs the zero points the same
way, and `scale` bf16 `[E, K // 128, N]` holds one scale per 128 inputs. A
weight is `(code - zero) * scale`.

There is no int4 MFMA: each 128-deep K block multiplies the bf16 activations
by the integers `code - zero` (exact in bf16) with fp32 accumulation, and the
product is scaled per output channel, so the weights are never rounded.
"""

import torch

from vllm.triton_utils import tl, triton

from .triton_bmm import ExpertPlan

GROUP_SIZE = 128


@triton.jit
def _unpack(words, ROWS: tl.constexpr, COLS: tl.constexpr):
    """int32 `(ROWS, COLS)` codes of AWQ-packed words `(ROWS, COLS // 8)`."""
    c = tl.arange(0, 8)
    shifts = (((c & 1) << 2) | (c >> 1)) * 4
    codes = (words[:, :, None] >> shifts[None, None, :]) & 0xF
    return tl.reshape(codes, (ROWS, COLS))


@triton.jit(do_not_specialize=["max_ctas"])
def _uint4_gemm_kernel(
    Act,
    RowIndex,
    Weight,
    Scale,
    ZeroPoint,
    Out,
    Tiles,
    max_ctas,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUP: tl.constexpr,
    GATHER: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * max_ctas):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.load(Tiles + max_ctas + tile)
    rows = tile * TILE + tl.program_id(1) * BM + tl.arange(0, BM)
    valid = rows < tl.minimum(row_end, (tile + 1) * TILE)
    src = rows.to(tl.int64)
    if GATHER:
        src = tl.load(RowIndex + rows, valid, other=0).to(tl.int64)
    cols = tl.program_id(2) * BN + tl.arange(0, BN)
    words = tl.program_id(2) * (BN // 8) + tl.arange(0, BN // 8)
    word_mask = words < N // 8
    weight = Weight + expert * K * (N // 8)
    group_rows = expert * (K // GROUP)
    acc = tl.zeros((BM, BN), tl.float32)
    for g in range(K // GROUP):
        kk = g * GROUP + tl.arange(0, GROUP)
        a = tl.load(Act + src[:, None] * K + kk[None, :], valid[:, None], other=0.0)
        packed = tl.load(
            weight + kk[:, None] * (N // 8) + words[None, :], word_mask[None, :]
        )
        zero = tl.load(
            ZeroPoint + (group_rows + g) * (N // 8) + words[None, :],
            word_mask[None, :],
        )
        scale = tl.load(Scale + (group_rows + g) * N + cols, cols < N, other=0.0)
        w = (_unpack(packed, GROUP, BN) - _unpack(zero, 1, BN)).to(tl.bfloat16)
        acc += tl.dot(a, w) * scale.to(tl.float32)[None, :]
    tl.store(
        Out + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc.to(tl.bfloat16),
        valid[:, None] & (cols < N)[None, :],
    )


def bmm(
    act: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    tiles: torch.Tensor,
    plan: ExpertPlan,
    row_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """bf16 `[plan.rows, N]` expert GEMM of bf16 rows `act` `[*, K]` (row
    `row_index[r]` for layout row `r`, or row `r`) by each tile's expert
    (`tiles`: the `moe.route` metadata), with UINT4 weights in the Quark
    export's layout. Rows past each tile's routed rows are left
    uninitialized."""
    num_experts, k, n_words = weight.shape
    n = 8 * n_words
    assert weight.dtype == torch.int32 and zero_point.dtype == torch.int32
    assert k % GROUP_SIZE == 0 and act.shape[1] == k
    assert scale.shape == (num_experts, k // GROUP_SIZE, n)
    assert zero_point.shape == (num_experts, k // GROUP_SIZE, n_words)
    assert act.dtype == torch.bfloat16 and act.is_contiguous()
    assert weight.is_contiguous() and scale.is_contiguous()
    assert zero_point.is_contiguous()
    out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
    tile = plan.tile
    block_m = min(max(tile, 16), 64)
    block_n = 64
    _uint4_gemm_kernel[
        (plan.max_ctas, triton.cdiv(tile, block_m), triton.cdiv(n, block_n))
    ](
        act,
        row_index,
        weight,
        scale,
        zero_point,
        out,
        tiles,
        max_ctas=plan.max_ctas,
        N=n,
        K=k,
        TILE=tile,
        BM=block_m,
        BN=block_n,
        GROUP=GROUP_SIZE,
        GATHER=row_index is not None,
        num_warps=4,
        num_stages=2,
    )
    return out
