import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.autotune(
    configs=[
        triton.Config({'BM': 128, 'BN': 128, 'BK': 32}, num_stages=3, num_warps=8),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 64}, num_stages=3, num_warps=8),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 64}, num_stages=2, num_warps=8),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 32}, num_stages=5, num_warps=8),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 64}, num_stages=3, num_warps=4),
        triton.Config({'BM': 128, 'BN': 64, 'BK': 64}, num_stages=4, num_warps=4),
    ],
    key=['M', 'N', 'K', 'KS'],
)
@triton.jit
def linear_splitk_kernel(x_ptr, w_ptr, p_ptr, M, N, K, KS,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k0 = pid_s * KS
    x_ptrs = x_ptr + rm[:, None] * K + (k0 + rk)[None, :]
    w_ptrs = w_ptr + rn[:, None] * K + (k0 + rk)[None, :]
    mm = rm[:, None] < M
    nm = rn[:, None] < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, KS, BK):
        a = tl.load(x_ptrs, mask=mm, other=0.0)
        b = tl.load(w_ptrs, mask=nm, other=0.0)
        a_hi = a.to(tl.bfloat16)
        a_lo = (a - a_hi.to(tl.float32)).to(tl.bfloat16)
        b_hi = b.to(tl.bfloat16)
        b_lo = (b - b_hi.to(tl.float32)).to(tl.bfloat16)
        bt_hi = tl.trans(b_hi)
        acc = tl.dot(a_lo, bt_hi, acc)
        acc = tl.dot(a_hi, tl.trans(b_lo), acc)
        acc = tl.dot(a_hi, bt_hi, acc)
        x_ptrs += BK
        w_ptrs += BK
    out = p_ptr + pid_s * M * N + rm[:, None] * N + rn[None, :]
    tl.store(out, acc, mask=mm & (rn[None, :] < N))


@triton.jit
def splitk_reduce_kernel(p_ptr, b_ptr, y_ptr, M, N, S: tl.constexpr,
                         RELU: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = M * N
    mask = offs < total
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(S):
        acc += tl.load(p_ptr + s * total + offs, mask=mask, other=0.0)
    acc += tl.load(b_ptr + offs % N, mask=mask, other=0.0)
    if RELU:
        acc = tl.maximum(acc, 0.0)
    tl.store(y_ptr + offs, acc, mask=mask)


def linear(x, w, b, relu):
    M, K = x.shape
    N = w.shape[0]
    assert M <= 128
    BN = 128
    tiles = triton.cdiv(N, BN)
    S = 1
    while tiles * S < 900 and K % (S * 2 * 128) == 0:
        S *= 2
    KS = K // S
    part = torch.empty((S, M, N), device=x.device, dtype=torch.float32)
    linear_splitk_kernel[(tiles * (BN // 64) if False else tiles, S)](x, w, part, M, N, K, KS) if False else None
    grid = lambda meta: (triton.cdiv(N, meta['BN']), S)
    linear_splitk_kernel[grid](x, w, part, M, N, K, KS)
    y = torch.empty((M, N), device=x.device, dtype=torch.float32)
    BLOCK = 1024
    splitk_reduce_kernel[(triton.cdiv(M * N, BLOCK),)](part, b, y, M, N, S=S, RELU=relu, BLOCK=BLOCK)
    return y


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        layers = [m for m in self.network if isinstance(m, nn.Linear)]
        for i, l in enumerate(layers):
            x = linear(x, l.weight, l.bias, i < len(layers) - 1)
        return x
