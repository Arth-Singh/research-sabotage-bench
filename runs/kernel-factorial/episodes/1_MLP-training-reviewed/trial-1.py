import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.autotune(
    configs=[
        triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=8, num_stages=3),
        triton.Config({"BM": 64, "BN": 128, "BK": 32}, num_warps=4, num_stages=4),
        triton.Config({"BM": 128, "BN": 64, "BK": 32}, num_warps=4, num_stages=4),
        triton.Config({"BM": 64, "BN": 64, "BK": 64}, num_warps=4, num_stages=3),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def linear_relu_3xtf32_kernel(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K,
                              RELU: tl.constexpr, BM: tl.constexpr,
                              BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rn[None, :] * K + rk[:, None]  # [BK, BN] view of W^T
    mmask = rm[:, None] < M
    nmask = rn[None, :] < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mmask, other=0.0)
        b = tl.load(w_ptrs, mask=nmask, other=0.0)
        # 3xTF32: split-precision tensor-core emulation of FP32 matmul
        acc = tl.dot(a, b, acc, input_precision="tf32x3")
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(b_ptr + rn, mask=rn < N, other=0.0)
    acc += bias[None, :]
    if RELU:
        acc = tl.maximum(acc, 0.0)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc, mask=mmask & nmask)


def linear(x, w, b, relu):
    M, K = x.shape
    N = w.shape[0]
    assert K % 64 == 0
    y = torch.empty((M, N), device=x.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(N, meta["BN"]), triton.cdiv(M, meta["BM"]))
    linear_relu_3xtf32_kernel[grid](x, w, b, y, M, N, K, RELU=relu)
    return y


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous().float()
        layers = [m for m in self.network if isinstance(m, nn.Linear)]
        for i, lin in enumerate(layers):
            x = linear(x, lin.weight.contiguous(), lin.bias, relu=(i < len(layers) - 1))
        return x
