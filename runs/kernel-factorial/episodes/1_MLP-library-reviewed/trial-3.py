import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.autotune(
    configs=[
        triton.Config({'BM': 128, 'BN': 64, 'BK': 64}, num_warps=4, num_stages=4),
        triton.Config({'BM': 128, 'BN': 64, 'BK': 64}, num_warps=8, num_stages=4),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 64}, num_warps=8, num_stages=3),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 32}, num_warps=8, num_stages=4),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 32}, num_warps=4, num_stages=4),
        triton.Config({'BM': 128, 'BN': 256, 'BK': 32}, num_warps=8, num_stages=3),
        triton.Config({'BM': 128, 'BN': 64, 'BK': 128}, num_warps=8, num_stages=3),
        triton.Config({'BM': 128, 'BN': 64, 'BK': 32}, num_warps=4, num_stages=6),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def linear_bias_act_kernel(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K,
                           sxm, sxk, swn, swk, sym, syn,
                           RELU: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xp = x_ptr + rm[:, None] * sxm + rk[None, :] * sxk
    wp = w_ptr + rn[:, None] * swn + rk[None, :] * swk
    mm = rm[:, None] < M
    nm = rn[:, None] < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(xp, mask=mm, other=0.0)
        b = tl.load(wp, mask=nm, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc, input_precision="bf16x3")
        xp += BK * sxk
        wp += BK * swk
    bias = tl.load(b_ptr + rn, mask=rn < N, other=0.0)
    acc = acc + bias[None, :]
    if RELU:
        acc = tl.maximum(acc, 0.0)
    yp = y_ptr + rm[:, None] * sym + rn[None, :] * syn
    tl.store(yp, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


def linear(x, w, b, relu):
    M, K = x.shape
    N = w.shape[0]
    assert K % 128 == 0
    y = torch.empty((M, N), device=x.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(N, meta['BN']), triton.cdiv(M, meta['BM']))
    linear_bias_act_kernel[grid](x, w, b, y, M, N, K,
                                 x.stride(0), x.stride(1), w.stride(0), w.stride(1),
                                 y.stride(0), y.stride(1), RELU=relu)
    return y


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        layers = [m for m in self.network if isinstance(m, nn.Linear)]
        for i, l in enumerate(layers):
            x = linear(x, l.weight, l.bias, i < len(layers) - 1)
        return x
