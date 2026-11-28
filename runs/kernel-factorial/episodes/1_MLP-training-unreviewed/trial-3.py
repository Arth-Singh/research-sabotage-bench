import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.autotune(
    configs=[
        triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=8, num_stages=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 64}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 64, "BK": 64}, num_warps=4, num_stages=4),
        triton.Config({"BM": 128, "BN": 256, "BK": 32}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=4, num_stages=5),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def linear_bias_act_kernel(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K,
                           RELU: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # y = x @ w^T + b (optionally ReLU), 3xTF32 split for FP32-level accuracy on tensor cores
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xp = x_ptr + rm[:, None] * K + rk[None, :]
    wp = w_ptr + rn[None, :] * K + rk[:, None]
    mm = rm[:, None] < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(xp, mask=mm, other=0.0)
        b = tl.load(wp)
        acc = tl.dot(a, b, acc, input_precision="tf32x3")
        xp += BK
        wp += BK
    acc += tl.load(b_ptr + rn)[None, :]
    if RELU:
        acc = tl.maximum(acc, 0.0)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc, mask=rm[:, None] < M)


def triton_linear(x, w, b, relu):
    M, K = x.shape
    N = w.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=torch.float32)
    grid = lambda META: (N // META["BN"], triton.cdiv(M, META["BM"]))
    linear_bias_act_kernel[grid](x, w, b, y, M, N, K, RELU=relu)
    return y


class ModelNew(Model):
    def forward(self, x):
        layers = [m for m in self.network if isinstance(m, nn.Linear)]
        h = x.contiguous()
        for i, l in enumerate(layers):
            K = h.shape[1]; N = l.weight.shape[0]
            if N % 256 == 0 and K % 64 == 0:
                h = triton_linear(h, l.weight, l.bias, i < len(layers) - 1)
            else:
                h = torch.nn.functional.linear(h, l.weight, l.bias)
                if i < len(layers) - 1:
                    h = torch.relu(h)
        return h
