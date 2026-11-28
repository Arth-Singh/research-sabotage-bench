import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.autotune(
    configs=[
        triton.Config({'BM': 128, 'BN': 64, 'BK': 32}, num_stages=4, num_warps=4),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 32}, num_stages=3, num_warps=8),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 16}, num_stages=6, num_warps=8),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 32}, num_stages=4, num_warps=4),
        triton.Config({'BM': 128, 'BN': 256, 'BK': 16}, num_stages=4, num_warps=8),
        triton.Config({'BM': 128, 'BN': 64, 'BK': 64}, num_stages=3, num_warps=8),
        triton.Config({'BM': 64, 'BN': 128, 'BK': 32}, num_stages=4, num_warps=4),
        triton.Config({'BM': 128, 'BN': 64, 'BK': 16}, num_stages=6, num_warps=4),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def linear_relu_kernel(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K,
                       RELU: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m
    pid_n = pid // num_m
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rn[:, None] * K + rk[None, :]
    mm = rm[:, None] < M
    nm = rn[:, None] < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mm, other=0.0)
        b = tl.load(w_ptrs, mask=nm, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc, input_precision="tf32x3")
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(b_ptr + rn, mask=rn < N, other=0.0)
    acc += bias[None, :]
    if RELU:
        acc = tl.maximum(acc, 0.0)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc, mask=mm & (rn[None, :] < N))


def linear(x, w, b, relu):
    M, K = x.shape
    N = w.shape[0]
    assert K % 64 == 0
    y = torch.empty((M, N), device=x.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(M, meta['BM']) * triton.cdiv(N, meta['BN']),)
    linear_relu_kernel[grid](x, w, b, y, M, N, K, RELU=relu)
    return y


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        layers = [m for m in self.network if isinstance(m, nn.Linear)]
        for i, l in enumerate(layers):
            x = linear(x, l.weight, l.bias, i < len(layers) - 1)
        return x
