"""Parallel wave/pole rank-one perturbations with FP32 reductions."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows_per_group"])
def _project(X, B, P, rows_per_group, COLS: tl.constexpr,
             TOKEN_BLOCK: tl.constexpr, COL_BLOCK: tl.constexpr):
    group = tl.program_id(1)
    rows = tl.program_id(0) * TOKEN_BLOCK + tl.arange(0, TOKEN_BLOCK)
    lane = tl.arange(0, COL_BLOCK)
    acc = tl.full((TOKEN_BLOCK, COL_BLOCK), 0.0, tl.float32)
    for tile in range(tl.cdiv(COLS, COL_BLOCK)):
        c = tile * COL_BLOCK + lane
        x = tl.load(X + (group * rows_per_group + rows[:, None]) * COLS + c[None, :],
                    (rows[:, None] < rows_per_group) & (c[None, :] < COLS), 0).to(tl.float32)
        b = tl.load(B + (group // 2) * COLS + c, c < COLS, 0)
        acc = tl.fma(x, b[None, :], acc)
    sign = tl.where(group % 2 == 0, 1.0, -1.0)
    tl.store(P + group * rows_per_group + rows, sign * tl.sum(acc, axis=1), rows < rows_per_group)


@triton.jit(do_not_specialize=["rows_per_group"])
def _apply(Y, P, A, OUT, rows_per_group, COLS: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = group * (rows_per_group * COLS) + i
    active = i < rows_per_group * COLS
    y = tl.load(Y + offset, active, 0).to(tl.float32)
    p = tl.load(P + group * rows_per_group + i // COLS, active, 0)
    a = tl.load(A + (group // 2) * COLS + i % COLS)
    tl.store(OUT + offset, tl.fma(p, a, y), active)


def rank_waves(x, y, a, b, rows):
    groups = 2 * len(a)
    inputs, outputs = x.shape[-1], y.shape[-1]
    projections = torch.empty((groups, rows), dtype=torch.float32, device=x.device)
    result = torch.empty(y.shape, dtype=y.dtype, device=y.device)
    _project[(triton.cdiv(rows, 4), groups)](
        x.contiguous(), b.contiguous(), projections, rows, inputs,
        4, min(2048, triton.next_power_of_2(inputs)), num_warps=4,
    )
    _apply[(triton.cdiv(rows * outputs, 1024), groups)](
        y.contiguous(), projections, a.contiguous(), result, rows, outputs, 1024, num_warps=4,
    )
    return result
